#!/usr/bin/env python3
"""Phase 2 Deep Mechanistic Probes (Items 1-4; strictly zero training).

Probe 1: Causal surgery & distributional anatomy of dim 48.
Probe 2: Functional counterfactual probes on dim 94, 債 in dim 44, and zero-shot 貓 / 幸.
Probe 3: Full split-key & stratified circuit dissection of L1H1.
Probe 4: Causal decomposition of L0H0 -> L1H0 OOD self-repair collapse
         (zero-OOV human spans, clause-length/meter surgery, pre-punct <unk> geometry,
         and reference-distribution cross-check).
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import stats
from sklearn.metrics import roc_auc_score

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter, rms_norm  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402


def load_classical_poems_clean(vocab: list):
    """Load external classical Chinese poems with clean SIMP_TO_TRAD conversion, Yuan Qu
    stage-direction stripping ([:1500] cap matching Phase 6C / Replication 1228), and deterministic shuffle."""
    ext_dir = ANALYSIS_DIR / "data" / "external_poetry"
    vocab_set = set(vocab)
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}
    raw_sets = [
        ("tang", ["tang300.json", "poet_tang_0.json", "poet_tang_1000.json"], False, False, None),
        ("song_ci", ["song300.json", "ci_song_0.json"], True, False, None),
        ("huajianji", [f"huajianji_{j}.json" for j in range(1, 6)], True, False, None),
        ("yuanqu", ["yuanqu.json"], True, True, 1500),
    ]
    poems = []
    for gkey, fns, do_s2t, strip_dirs, cap in raw_sets:
        for fn in fns:
            fp = ext_dir / fn
            if not fp.exists():
                continue
            items = json.load(open(fp, encoding="utf-8"))
            if cap is not None:
                items = items[:cap]
            for idx, it in enumerate(items):
                txt = "".join(it.get("paragraphs", [])).strip()
                if strip_dirs:
                    txt = re.sub(r"[（(][^）)]{1,20}[）)]", "", txt)
                if do_s2t:
                    for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
                        if src_c in txt:
                            txt = txt.replace(src_c, dst_c)
                    txt = "".join(s2t_active.get(ch, ch) for ch in txt)
                if len(txt) >= 16:
                    poems.append({"source": gkey, "file": fn, "idx": idx, "text": txt})
    rng = np.random.default_rng(42)
    order = rng.permutation(len(poems))
    return [poems[i] for i in order]


# ==============================================================================
# PROBE 1: Causal Surgery & Distributional Anatomy of dim 48
# ==============================================================================
@torch.no_grad()
def run_probe1_dim48(model: Daughter, B: np.ndarray, counts: np.ndarray, gen_poems: list, ext_poems: list):
    print("\n[Probe 1] Running dim 48 causal surgery and distributional audit...")
    W = model.W
    D = W["descriptors"]
    vocab = model.vocab
    id_map = model.id
    punct_ids = [id_map[c] for c in ["。", "，", "？", "！"]]
    punct_set = set(punct_ids)
    boundary_set = punct_set | {id_map["\n"]}

    dim48_ids = sorted(np.where(B[48] == 1)[0].tolist())
    dim48_set = set(dim48_ids)
    han_ids = [i for i in range(384) if i not in {0, 1, 2, 6, 8, 17, 18, 90}]

    # 1A. Factorial path split: input_only vs output_only vs both on gen200
    batch = torch.tensor([s[:48] for s in gen_poems[:200]], dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]
    is_punct = torch.zeros_like(tgt, dtype=torch.bool)
    for pid in punct_ids:
        is_punct |= (tgt == pid)
    prev_is_d48 = torch.zeros_like(inp, dtype=torch.bool)
    for did in dim48_ids:
        prev_is_d48 |= (inp == did)
    tgt_is_d48 = torch.zeros_like(tgt, dtype=torch.bool)
    for did in dim48_ids:
        tgt_is_d48 |= (tgt == did)

    saved_e, saved_u = model.embed.clone(), model.unembed.clone()
    dk = D[48:49, :]
    in_delta = (W["input.meaning"][:, 48:49] @ dk).T
    out_delta = (W["output.meaning"][:, 48:49] @ dk).T

    def eval_d48_split(mode):
        model.embed = saved_e - (in_delta if mode in ("input_only", "both") else 0.0)
        model.unembed = saved_u - (out_delta if mode in ("output_only", "both") else 0.0)
        lp = model.forward(inp)
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        p_punct = lp.exp()[..., punct_ids].sum(-1)
        valid = tgt != 1
        return {
            "all_nll": float(nll[valid].mean()),
            "punct_nll": float(nll[is_punct].mean()),
            "punct_after_d48_nll": float(nll[is_punct & prev_is_d48].mean()),
            "punct_after_other_nll": float(nll[is_punct & (~prev_is_d48)].mean()),
            "tgt_is_d48_nll": float(nll[tgt_is_d48].mean()),
            "mean_p_punct_after_d48": float(p_punct[prev_is_d48].mean()),
            "mean_p_punct_after_other": float(p_punct[~prev_is_d48].mean()),
        }

    base_s = eval_d48_split("intact")
    path_split = {"intact": base_s}
    for mode in ["input_only", "output_only", "both"]:
        m = eval_d48_split(mode)
        path_split[mode] = {k: round(m[k] - base_s[k], 5) for k in m}
    model.embed, model.unembed = saved_e, saved_u

    # 1B. Direct unembedding projection of dim 48 vs all other 95 semantic dims
    # Check cosine similarity of W_out.meaning[:, 48] with the average punctuation unembedding direction!
    u_punct_mean = saved_u[punct_ids].mean(dim=0)
    u_punct_dir = u_punct_mean / u_punct_mean.norm()
    w_out_m = W["output.meaning"]  # [128, 128]
    cos_out_punct = [
        float((w_out_m[:, k] @ u_punct_dir) / (w_out_m[:, k].norm() + 1e-12))
        for k in range(96)
    ]
    d48_out_punct_cos = cos_out_punct[48]
    d48_out_punct_rank = int(sum(1 for c in cos_out_punct if c > d48_out_punct_cos) + 1)

    # 1C. Counterfactual local injection test:
    # Take 40 frequency-matched non-dim48 Han chars; test prompts ~我X, ~今夜X, ~春X, ~X
    # Inject dim 48 (re-normalizing Block 1 to L2=2.0!) at position X ONLY, compare P(punct) shift
    # against injecting 30 matched unrelated semantic dims (similar member count 15..30)!
    non_d48_han = [i for i in han_ids if i not in dim48_set]
    d48_med_logc = np.median(np.log(counts[dim48_ids]))
    matched_non_d48 = sorted(non_d48_han, key=lambda i: abs(math.log(counts[i]) - d48_med_logc))[:40]
    row_means_0_95 = D[:96].numpy().min(axis=1)  # actually -row_mean!
    B_counts = B.sum(axis=0).astype(np.float64)

    def make_edited_embed_for_char(cid: int, add_dim=None, remove_dim=None):
        """Construct exact embed vector for char cid with binary tag added/removed and Block 1 re-normed to L2=2.0."""
        b_col = B[:, cid].copy().astype(np.float64)
        if add_dim is not None:
            b_col[add_dim] = 1.0
        if remove_dim is not None:
            b_col[remove_dim] = 0.0
        m = b_col.sum()
        d_col = D[:, cid].clone().numpy()
        if m > 0:
            x_sem = b_col * (2.0 / math.sqrt(m))
            # Subtract exact original row means (-D[:96].min(axis=1))
            d_col[:96] = x_sem + row_means_0_95
        d_t = torch.tensor(d_col, dtype=torch.float64)
        return W["input.word"][:, cid] + W["input.meaning"] @ d_t

    def eval_p_punct_with_last_embed(prefix_ids, last_vec, last_id_for_copy):
        ids_t = torch.tensor([prefix_ids + [last_id_for_copy]], dtype=torch.long)
        x = model.embed[ids_t].clone()
        x[0, -1] = last_vec
        T_c = ids_t.shape[1]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(2):
                n = f"layers.{l}.heads.{i}"
                a = model._scores(h, n, i).softmax(-1)
                add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ model.unembed.T + W["bias"][:T_c]
        both = torch.cat([logits, model._scores(x, "pointer", 2)], -1).softmax(-1)
        p, copy = both[..., :384], both[..., 384:]
        copied = torch.zeros_like(p).scatter_add_(2, ids_t[:, None, :].expand(-1, T_c, -1), copy)
        probs = (p + copied)[0, -1]
        return float(probs[punct_ids].sum())

    # Test injection across 4 prefixes x 40 matched non-dim48 chars = 160 prompts
    prefixes = [model.encode("~"), model.encode("~我"), model.encode("~今夜"), model.encode("~你的")]
    ctrl_dims = [k for k in range(2, 96) if k != 48 and 10 <= B[k].sum() <= 30][:30]

    # Clean baseline on 160 prompts (4 prefixes x 40 matched non-dim48 chars)
    clean_p_non = []
    inject_d48_p = []
    d48_by_char = defaultdict(list)
    for pref in prefixes:
        for cid in matched_non_d48:
            p0 = eval_p_punct_with_last_embed(pref, saved_e[cid], cid)
            p1 = eval_p_punct_with_last_embed(pref, make_edited_embed_for_char(cid, add_dim=48), cid)
            clean_p_non.append(p0)
            inject_d48_p.append(p1)
            d48_by_char[cid].append(p1 - p0)
    d48_inject_shift = np.array(inject_d48_p) - np.array(clean_p_non)
    d48_char_means = np.array([float(np.mean(d48_by_char[cid])) for cid in matched_non_d48], dtype=np.float64)

    # Control dim injections evaluated on the EXACT SAME 4 prefixes x 40 chars = 160 prompt grid
    # (excluding only prompts where B[kd, cid] == 1 so comparison with dim 48 is apples-to-apples!)
    ctrl_shifts = []
    for kd in ctrl_dims:
        sh = []
        by_c = defaultdict(list)
        for pref in prefixes:
            for cid in matched_non_d48:
                if B[kd, cid] == 1:
                    continue
                p0 = eval_p_punct_with_last_embed(pref, saved_e[cid], cid)
                p1 = eval_p_punct_with_last_embed(pref, make_edited_embed_for_char(cid, add_dim=kd), cid)
                sh.append(p1 - p0)
                by_c[cid].append(p1 - p0)
        c_means = np.array([float(np.mean(v)) for v in by_c.values()], dtype=np.float64)
        ctrl_shifts.append({
            "dim": kd,
            "n_prompts": len(sh),
            "n_chars": len(c_means),
            "mean_pp_shift": round(float(np.mean(sh)) * 100, 3),
            "char_clustered_mean_pp_shift": round(float(np.mean(c_means)) * 100, 3),
        })
    ctrl_shifts.sort(key=lambda x: -x["mean_pp_shift"])

    # Removal of dim 48 from dim 48 members (only those with >=2 tags so removing dim48 leaves valid Block 1)
    rem_shifts = []
    rem_by_char = defaultdict(list)
    for pref in prefixes:
        for cid in dim48_ids:
            if B_counts[cid] < 2:
                continue
            p0 = eval_p_punct_with_last_embed(pref, saved_e[cid], cid)
            p1 = eval_p_punct_with_last_embed(pref, make_edited_embed_for_char(cid, remove_dim=48), cid)
            rem_shifts.append(p1 - p0)
            rem_by_char[cid].append(p1 - p0)
    rem_char_means = np.array([float(np.mean(v)) for v in rem_by_char.values()], dtype=np.float64)

    # 1D. Distributional comparison: pre-punctuation rate of dim 48 in Daughter gen1000 vs Classical 5,394 poems!
    def compute_pre_punct_rates(seqs_iter):
        pre, tot = Counter(), Counter()
        for seq in seqs_iter:
            for a, b in zip(seq[:-1], seq[1:]):
                tot[a] += 1
                if b in boundary_set:
                    pre[a] += 1
        d48_r = [pre[i] / tot[i] for i in dim48_ids if tot[i] >= 5]
        oth_r = [pre[i] / tot[i] for i in non_d48_han if tot[i] >= 5]
        u, p = stats.mannwhitneyu(d48_r, oth_r)
        return {
            "d48_mean_pre_punct": round(float(np.mean(d48_r)), 4),
            "other_han_mean_pre_punct": round(float(np.mean(oth_r)), 4),
            "ratio": round(float(np.mean(d48_r) / max(np.mean(oth_r), 1e-6)), 3),
            "mw_p": float(p),
            "n_d48_eligible": len(d48_r),
        }

    gen_pre = compute_pre_punct_rates(gen_poems)
    ext_id_seqs = [[id_map.get(c, 1) for c in p["text"]] for p in ext_poems]
    ext_pre = compute_pre_punct_rates(ext_id_seqs)

    # Check poem-final (very last Han char before final period) rate & per-char pre-punct rate for dim 48
    # Also check what singletons or other dims dim 48 members belong to!
    per_char_d48 = []
    pre_g, tot_g = Counter(), Counter()
    pre_e, tot_e = Counter(), Counter()
    for seq in gen_poems:
        for a, b in zip(seq[:-1], seq[1:]):
            tot_g[a] += 1
            if b in boundary_set:
                pre_g[a] += 1
    for seq in ext_id_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            tot_e[a] += 1
            if b in boundary_set:
                pre_e[a] += 1
    for cid in dim48_ids:
        other_dims = [int(k) for k in np.where(B[:, cid] == 1)[0] if k != 48]
        per_char_d48.append({
            "char": vocab[cid],
            "count": int(counts[cid]),
            "other_dims": other_dims,
            "gen_pre_punct_rate": round(pre_g[cid] / max(1, tot_g[cid]), 3),
            "gen_total": int(tot_g[cid]),
            "ext_pre_punct_rate": round(pre_e[cid] / max(1, tot_e[cid]), 3),
            "ext_total": int(tot_e[cid]),
        })

    # Also check if dim 48 affects L0H0 -> L1H0 self-repair on gen200 (using gen400 ref)
    ref_batch = torch.tensor([s[:48] for s in gen_poems[200:600]], dtype=torch.long)
    sr_intact = eval_self_repair_on_batches(model, ref_batch[:, :-1], batch[:, :-1], batch[:, 1:])
    # Zero dim 48 globally in descriptors
    D_orig = W["descriptors"].clone()
    W["descriptors"] = D_orig.clone()
    W["descriptors"][48, :] = 0.0
    model.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
    model.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
    sr_no48 = eval_self_repair_on_batches(model, ref_batch[:, :-1], batch[:, :-1], batch[:, 1:])
    # Zero {0, 1, 127} vs {0, 1, 127, 48}
    W["descriptors"] = D_orig.clone()
    W["descriptors"][[0, 1, 127], :] = 0.0
    model.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
    model.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
    sr_no01127 = eval_self_repair_on_batches(model, ref_batch[:, :-1], batch[:, :-1], batch[:, 1:])
    W["descriptors"][48, :] = 0.0
    model.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
    model.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
    sr_no0112748 = eval_self_repair_on_batches(model, ref_batch[:, :-1], batch[:, :-1], batch[:, 1:])
    # Restore!
    W["descriptors"] = D_orig
    model.embed, model.unembed = saved_e, saved_u

    return {
        "factorial_path_ablation_gen200": path_split,
        "w_out_meaning_48_cos_with_punct_unembed": round(d48_out_punct_cos, 4),
        "w_out_meaning_48_rank_of_96": d48_out_punct_rank,
        "counterfactual_local_injection": {
            "n_prompts": len(d48_inject_shift),
            "n_chars": len(d48_char_means),
            "clean_mean_p_punct": round(float(np.mean(clean_p_non)), 4),
            "inject_dim48_mean_pp_shift": round(float(np.mean(d48_inject_shift)) * 100, 3),
            "inject_dim48_median_pp_shift": round(float(np.median(d48_inject_shift)) * 100, 3),
            "inject_dim48_frac_positive": round(float(np.mean(d48_inject_shift > 0)), 3),
            "inject_dim48_wilcoxon_p_prompts": float(stats.wilcoxon(d48_inject_shift).pvalue),
            "inject_dim48_char_clustered_frac_positive": round(float(np.mean(d48_char_means > 0)), 3),
            "inject_dim48_char_clustered_wilcoxon_p": float(stats.wilcoxon(d48_char_means).pvalue),
            "remove_dim48_from_members_mean_pp_shift": round(float(np.mean(rem_shifts)) * 100, 3),
            "remove_dim48_wilcoxon_p_prompts": float(stats.wilcoxon(rem_shifts).pvalue),
            "remove_dim48_char_clustered_wilcoxon_p": float(stats.wilcoxon(rem_char_means).pvalue),
            "ctrl_30_dims_mean_pp_shift": round(float(np.mean([c["mean_pp_shift"] for c in ctrl_shifts])), 3),
            "ctrl_30_dims_max_pp_shift": ctrl_shifts[0],
            "ctrl_30_dims_top5": ctrl_shifts[:5],
            "dim48_rank_vs_30_ctrl_dims": int(sum(1 for c in ctrl_shifts if c["mean_pp_shift"] > float(np.mean(d48_inject_shift)) * 100) + 1),
        },
        "distributional_pre_punct_comparison": {
            "daughter_gen1000": gen_pre,
            "classical_clean_s2t": {**ext_pre, "n_poems": len(ext_poems), "genre_counts": dict(Counter(p["source"] for p in ext_poems))},
        },
        "self_repair_interaction_gen200": {
            "intact": sr_intact,
            "remove_dim48_only": sr_no48,
            "remove_0_1_127": sr_no01127,
            "remove_0_1_127_48": sr_no0112748,
        },
        "per_char_breakdown": per_char_d48,
    }


# ==============================================================================
# PROBE 2: Functional Counterfactual Probes on dim 94, 債 in dim 44, and Zero-Shot 貓 / 幸
# ==============================================================================
@torch.no_grad()
def run_probe2_quirky_tags(model: Daughter, B: np.ndarray, counts: np.ndarray, gen_poems: list):
    print("\n[Probe 2] Running functional probes on dim 94, 債 in dim 44, and zero-shot 貓 / 幸...")
    W = model.W
    D = W["descriptors"]
    vocab = model.vocab
    id_map = model.id
    saved_e, saved_u = model.embed.clone(), model.unembed.clone()
    row_means_0_95 = D[:96].numpy().min(axis=1)

    # 2A. dim 94 (我你愛月花夢兒歌春妳): input vs output split & target-in-94 vs target-not-in-94
    dim94_ids = sorted(np.where(B[94] == 1)[0].tolist())
    batch = torch.tensor([s[:48] for s in gen_poems[:200]], dtype=torch.long)
    inp, tgt = batch[:, :-1], batch[:, 1:]
    tgt_in_94 = torch.zeros_like(tgt, dtype=torch.bool)
    prev_in_94 = torch.zeros_like(inp, dtype=torch.bool)
    for did in dim94_ids:
        tgt_in_94 |= (tgt == did)
        prev_in_94 |= (inp == did)
    valid = tgt != 1

    dk = D[94:95, :]
    in_d = (W["input.meaning"][:, 94:95] @ dk).T
    out_d = (W["output.meaning"][:, 94:95] @ dk).T

    def eval_d94(mode):
        model.embed = saved_e - (in_d if mode in ("input_only", "both") else 0.0)
        model.unembed = saved_u - (out_d if mode in ("output_only", "both") else 0.0)
        lp = model.forward(inp)
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return {
            "all_nll": float(nll[valid].mean()),
            "tgt_in_d94_nll": float(nll[tgt_in_94].mean()),
            "tgt_not_in_d94_nll": float(nll[valid & (~tgt_in_94)].mean()),
            "prev_in_d94_tgt_other_nll": float(nll[valid & prev_in_94 & (~tgt_in_94)].mean()),
        }

    b94 = eval_d94("intact")
    dim94_res = {"intact": b94}
    for mode in ["input_only", "output_only", "both"]:
        m = eval_d94(mode)
        dim94_res[mode] = {k: round(m[k] - b94[k], 5) for k in m}
    model.embed, model.unembed = saved_e, saved_u

    # 2B. Counterfactual edit of 債 (id=383): remove from dim 44 (warmth/joy/wine) keeping {57, 90}!
    debt_id = id_map["債"]
    b_debt = B[:, debt_id].copy().astype(np.float64)
    b_debt_no44 = b_debt.copy()
    b_debt_no44[44] = 0.0
    d_debt_no44 = D[:, debt_id].clone().numpy()
    d_debt_no44[:96] = b_debt_no44 * (2.0 / math.sqrt(b_debt_no44.sum())) + row_means_0_95
    d_debt_no44_t = torch.tensor(d_debt_no44, dtype=torch.float64)

    # Apply counterfactual edit to 債 in BOTH embed and unembed
    e_debt_no44 = W["input.word"][:, debt_id] + W["input.meaning"] @ d_debt_no44_t
    u_debt_no44 = W["output.word"][:, debt_id] + W["output.meaning"] @ d_debt_no44_t

    warm_prompts = ["~酒", "~醉", "~暖", "~笑", "~歡", "~火", "~杯", "~情"]
    comm_prompts = ["~還", "~價", "~買", "~賣", "~金", "~換", "~餘", "~欠"[:1]]  # 欠 is OOV, use ~夠
    comm_prompts[-1] = "~夠"
    debt_prompts_out = ["~債", "~價債", "~還債", "~情債", "~酒債"]

    debt_res = {"p_debt_after_warm_contexts": [], "p_debt_after_commerce_contexts": [], "continuations_after_debt": []}
    for lst, key in [(warm_prompts, "p_debt_after_warm_contexts"), (comm_prompts, "p_debt_after_commerce_contexts")]:
        for pr in lst:
            ids = torch.tensor([model.encode(pr)], dtype=torch.long)
            model.embed, model.unembed = saved_e, saved_u
            p_orig = float(model.forward(ids)[0, -1].exp()[debt_id])
            model.embed = saved_e.clone()
            model.unembed = saved_u.clone()
            model.embed[debt_id] = e_debt_no44
            model.unembed[debt_id] = u_debt_no44
            p_edit = float(model.forward(ids)[0, -1].exp()[debt_id])
            debt_res[key].append({
                "prompt": pr,
                "p_debt_intact": round(p_orig, 6),
                "p_debt_no_dim44": round(p_edit, 6),
                "ratio_no44_over_intact": round(p_edit / max(p_orig, 1e-12), 3),
            })
    for pr in debt_prompts_out:
        ids = torch.tensor([model.encode(pr)], dtype=torch.long)
        model.embed, model.unembed = saved_e, saved_u
        p0 = model.forward(ids)[0, -1].exp().numpy()
        model.embed = saved_e.clone()
        model.unembed = saved_u.clone()
        model.embed[debt_id] = e_debt_no44
        model.unembed[debt_id] = u_debt_no44
        p1 = model.forward(ids)[0, -1].exp().numpy()
        kl = float(np.sum(p0 * np.log(np.maximum(p0, 1e-12) / np.maximum(p1, 1e-12))))
        debt_res["continuations_after_debt"].append({
            "prompt": pr,
            "kl_intact_vs_no44": round(kl, 4),
            "top3_intact": [f"{vocab[i]}:{p0[i]:.3f}" for i in np.argsort(-p0)[:3]],
            "top3_no_dim44": [f"{vocab[i]}:{p1[i]:.3f}" for i in np.argsort(-p1)[:3]],
        })
    model.embed, model.unembed = saved_e, saved_u

    # 2C. Zero-shot contextual behavior of unseen tokens 貓 (258) and 幸 (376)
    # Compare next-token distribution after 貓 vs semantically aligned seen chars (家/窗/門/女/姐)
    # and unrelated seen chars (風/雨/雪/山/年), AND vs removing 貓's frozen descriptor!
    def js_div(p, q):
        m = 0.5 * (p + q)
        return float(0.5 * np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(m, 1e-12))) + 0.5 * np.sum(q * np.log(np.maximum(q, 1e-12) / np.maximum(m, 1e-12))))

    def zero_shot_probe(target_char, contexts, aligned_ctrls, unrelated_ctrls):
        tid = id_map[target_char]
        aligned_js_intact, unrelated_js_intact = [], []
        aligned_js_nodesc, unrelated_js_nodesc = [], []
        examples = []
        for ctx in contexts:
            ids_t = torch.tensor([model.encode(ctx + target_char)], dtype=torch.long)
            model.embed, model.unembed = saved_e, saved_u
            p_intact = model.forward(ids_t)[0, -1].exp().numpy()
            # Ablate ONLY target_char's descriptor (keep its untouched input.word!)
            model.embed = saved_e.clone()
            model.embed[tid] = W["input.word"][:, tid]
            p_nodesc = model.forward(ids_t)[0, -1].exp().numpy()
            model.embed = saved_e

            a_js0, u_js0, a_js1, u_js1 = [], [], [], []
            for ch in aligned_ctrls:
                pc = model.forward(torch.tensor([model.encode(ctx + ch)], dtype=torch.long))[0, -1].exp().numpy()
                a_js0.append(js_div(p_intact, pc))
                a_js1.append(js_div(p_nodesc, pc))
            for ch in unrelated_ctrls:
                pc = model.forward(torch.tensor([model.encode(ctx + ch)], dtype=torch.long))[0, -1].exp().numpy()
                u_js0.append(js_div(p_intact, pc))
                u_js1.append(js_div(p_nodesc, pc))
            aligned_js_intact.append(float(np.mean(a_js0)))
            unrelated_js_intact.append(float(np.mean(u_js0)))
            aligned_js_nodesc.append(float(np.mean(a_js1)))
            unrelated_js_nodesc.append(float(np.mean(u_js1)))
            examples.append({
                "prompt": ctx + target_char,
                "top5_intact": [f"{vocab[i]}:{p_intact[i]:.3f}" for i in np.argsort(-p_intact)[:5]],
                "top5_no_desc": [f"{vocab[i]}:{p_nodesc[i]:.3f}" for i in np.argsort(-p_nodesc)[:5]],
            })
        return {
            "char": target_char,
            "aligned_ctrls": aligned_ctrls,
            "unrelated_ctrls": unrelated_ctrls,
            "intact_mean_js_to_aligned": round(float(np.mean(aligned_js_intact)), 4),
            "intact_mean_js_to_unrelated": round(float(np.mean(unrelated_js_intact)), 4),
            "intact_semantic_advantage_js": round(float(np.mean(unrelated_js_intact) - np.mean(aligned_js_intact)), 4),
            "nodesc_mean_js_to_aligned": round(float(np.mean(aligned_js_nodesc)), 4),
            "nodesc_mean_js_to_unrelated": round(float(np.mean(unrelated_js_nodesc)), 4),
            "nodesc_semantic_advantage_js": round(float(np.mean(unrelated_js_nodesc) - np.mean(aligned_js_nodesc)), 4),
            "examples": examples,
        }

    cat_zs = zero_shot_probe("貓", ["~", "~我的", "~家裡的", "~窗邊的", "~愛"], ["窗", "門", "家", "女", "姐"], ["風", "雨", "年", "雪", "星"])
    luck_zs = zero_shot_probe("幸", ["~", "~很", "~好", "~今夜的", "~我"], ["暖", "歡", "笑", "樂", "喜"], ["窗", "門", "舟", "橋", "樹"])

    return {
        "dim94_ablation_breakdown": dim94_res,
        "debt_in_dim44_counterfactual": debt_res,
        "zero_shot_cat": cat_zs,
        "zero_shot_luck": luck_zs,
    }


# ==============================================================================
# PROBE 3: Full Mechanistic Circuit Dissection of L1H1
# ==============================================================================
@torch.no_grad()
def run_probe3_l1h1(model: Daughter, gen_poems: list, ext_poems: list):
    print("\n[Probe 3] Running full stratified split-key & OV circuit dissection of L1H1...")
    W = model.W
    vocab = model.vocab
    id_map = model.id
    punct_set = {id_map[c] for c in ["。", "，", "？", "！"]}
    struct_set = {id_map[c] for c in ["~", "\n", " "]}

    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], dtype=torch.long)

    # Also build 200 external classical sequences (len 48, >=55% in-vocab) + 200 disjoint ref
    vocab_set = set(vocab) - {"＊"}
    ext_good = []
    for p in ext_poems:
        txt = p["text"][:47]
        if len(txt) >= 47 and sum(c in vocab_set for c in txt) / len(txt) >= 0.55:
            seq = model.encode("~" + txt)
            if len(seq) >= 48:
                ext_good.append(seq[:48])
        if len(ext_good) >= 400:
            break
    mid_ext = len(ext_good) // 2
    ext_eval = torch.tensor(ext_good[:mid_ext], dtype=torch.long)
    ext_ref = torch.tensor(ext_good[mid_ext : mid_ext * 2], dtype=torch.long)

    def forward_l1h1_variant(inp, mode="intact", mean_l1h1=None, return_details=False):
        T = inp.shape[1]
        x = model.embed[inp]
        # Layer 0 normal
        h0 = rms_norm(x)
        add0 = 0
        for i in range(2):
            n = f"layers.0.heads.{i}"
            a = model._scores(h0, n, i).softmax(-1)
            add0 = add0 + a @ (h0 @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add0
        x = x + (rms_norm(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T

        # Layer 1
        h1 = rms_norm(x)
        # L1H0 normal
        a10 = model._scores(h1, "layers.1.heads.0", 0).softmax(-1)
        out10 = a10 @ (h1 @ W["layers.1.heads.0.v"].T) @ W["layers.1.heads.0.o"].T

        # L1H1 with controlled intervention
        n11 = "layers.1.heads.1"
        q = h1 @ W[n11 + ".q"].T
        k = h1 @ W[n11 + ".k"].T
        half = 64
        if mode == "no_shift":
            k_eff = k
        elif mode == "zero_prev_half":
            k_eff = torch.cat([torch.zeros_like(k[:, :, :half]), k[:, :, half:]], -1)
        elif mode == "zero_curr_half":
            k_eff = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), torch.zeros_like(k[:, :, half:])], -1)
        else:
            k_eff = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], -1)
        s11 = q @ k_eff.transpose(1, 2) / (128 ** 0.5) + W["position.1"][:T, :T]
        s11 = s11.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), -torch.inf)
        a11 = s11.softmax(-1)
        out11 = a11 @ (h1 @ W[n11 + ".v"].T) @ W[n11 + ".o"].T

        if mode == "pos_mean":
            out11_use = mean_l1h1[None, :T, :].expand_as(out11)
        elif mode == "zero":
            out11_use = torch.zeros_like(out11)
        else:
            out11_use = out11

        x = x + out10 + out11_use
        x = x + (rms_norm(x) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T
        x_f = rms_norm(x)
        logits = x_f @ model.unembed.T + W["bias"][:T]
        both = torch.cat([logits, model._scores(x_f, "pointer", 2)], -1).softmax(-1)
        p, copy = both[..., :384], both[..., 384:]
        copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
        lp = (p + copied).log()
        if return_details:
            return lp, a11, out11
        return lp

    def analyze_corpus(eval_b, ref_b, label):
        _, _, ref_out11 = forward_l1h1_variant(ref_b[:, :-1], "intact", return_details=True)
        mean_l1h1 = ref_out11.mean(dim=0)  # [T, 128]

        inp, tgt = eval_b[:, :-1], eval_b[:, 1:]
        lp_in, a11_in, out11_in = forward_l1h1_variant(inp, "intact", return_details=True)
        lp_mean = forward_l1h1_variant(inp, "pos_mean", mean_l1h1)
        lp_zero = forward_l1h1_variant(inp, "zero")
        lp_noshift = forward_l1h1_variant(inp, "no_shift")
        lp_zprev = forward_l1h1_variant(inp, "zero_prev_half")
        lp_zcurr = forward_l1h1_variant(inp, "zero_curr_half")

        nll_in = -lp_in.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()
        nll_mean = -lp_mean.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()
        nll_zero = -lp_zero.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()
        nll_noshift = -lp_noshift.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()
        nll_zprev = -lp_zprev.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()
        nll_zcurr = -lp_zcurr.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()

        # Classify every position into mutually exclusive token classes!
        N, T_ = tgt.shape
        seq_np = eval_b.numpy()
        classes = defaultdict(list)
        # Also track direct logit attribution of L1H1 on each token!
        dla = (out11_in @ model.unembed.T).numpy()  # [N, T_, 384]
        a11_np = a11_in.numpy()

        top_helped, top_hurt = [], []
        for b in range(N):
            for t in range(T_):
                tid = int(seq_np[b, t + 1])
                if tid == 1:
                    continue
                prev_id = int(seq_np[b, t])
                next_id = int(seq_np[b, t + 2]) if t + 2 < seq_np.shape[1] else -1
                seen_earlier = tid in seq_np[b, : t + 1]
                # Check if bigram (prev_id, tid) appeared earlier!
                is_bigram_rep = False
                for j in range(t):
                    if seq_np[b, j] == prev_id and seq_np[b, j + 1] == tid:
                        is_bigram_rep = True
                        break

                if tid in punct_set:
                    cls = "1_punctuation"
                elif tid in struct_set:
                    cls = "2_newline_start_space"
                elif tid == prev_id:
                    cls = "3_adjacent_repeat_d1"
                elif is_bigram_rep:
                    cls = "4_bigram_induction_repeat"
                elif seen_earlier:
                    cls = "5_other_content_repeat_d>=2"
                elif prev_id in punct_set or prev_id in struct_set:
                    cls = "6_clause_opening_nonrep"
                elif next_id in punct_set or next_id in struct_set:
                    cls = "7_clause_ending_nonrep"
                else:
                    cls = "8_mid_clause_nonrep"

                d_mean = float(nll_mean[b, t] - nll_in[b, t])
                d_zero = float(nll_zero[b, t] - nll_in[b, t])
                d_nosh = float(nll_noshift[b, t] - nll_in[b, t])
                d_zpr = float(nll_zprev[b, t] - nll_in[b, t])
                d_zcu = float(nll_zcurr[b, t] - nll_in[b, t])
                dla_tgt = float(dla[b, t, tid] - dla[b, t].mean())
                classes[cls].append((d_mean, d_zero, d_nosh, d_zpr, d_zcu, dla_tgt))
                classes["0_ALL_VALID"].append((d_mean, d_zero, d_nosh, d_zpr, d_zcu, dla_tgt))

                if label == "generated_200" and t >= 6:
                    # Record top attended position & context for extreme cases
                    att_j = int(np.argmax(a11_np[b, t, : t + 1]))
                    rec = (
                        d_mean,
                        cls,
                        "".join(vocab[x] for x in seq_np[b, max(0, t - 7) : t + 1]),
                        vocab[tid],
                        t - att_j,
                        vocab[int(seq_np[b, att_j])],
                        vocab[int(seq_np[b, att_j - 1])] if att_j > 0 else "^",
                        round(float(a11_np[b, t, att_j]), 3),
                        round(d_nosh, 3),
                        round(dla_tgt, 3),
                    )
                    if d_mean > 0.35:
                        top_helped.append(rec)
                    elif d_mean < -0.35:
                        top_hurt.append(rec)

        summary = {}
        for cls in sorted(classes.keys()):
            arr = np.array(classes[cls])
            summary[cls] = {
                "n": len(arr),
                "delta_pos_mean": round(float(arr[:, 0].mean()), 4),
                "delta_zero": round(float(arr[:, 1].mean()), 4),
                "delta_no_shift": round(float(arr[:, 2].mean()), 4),
                "delta_zero_prev_half": round(float(arr[:, 3].mean()), 4),
                "delta_zero_curr_half": round(float(arr[:, 4].mean()), 4),
                "mean_direct_logit_contrib": round(float(arr[:, 5].mean()), 4),
            }

        # Direct logit attribution across all 384 vocab tokens: which tokens does L1H1 most consistently boost/suppress?
        mean_dla_vocab = dla.mean(axis=(0, 1))
        top_boost = [{"char": vocab[i], "mean_dla": round(float(mean_dla_vocab[i]), 4)} for i in np.argsort(-mean_dla_vocab)[:12]]
        top_supp = [{"char": vocab[i], "mean_dla": round(float(mean_dla_vocab[i]), 4)} for i in np.argsort(mean_dla_vocab)[:12]]

        res = {
            "stratified_ablations": summary,
            "top_vocab_boosted_by_l1h1": top_boost,
            "top_vocab_suppressed_by_l1h1": top_supp,
        }
        if label == "generated_200":
            top_helped.sort(reverse=True)
            top_hurt.sort()
            res["top15_most_helped_positions"] = [
                {"delta_mean": round(r[0], 3), "cls": r[1], "ctx": r[2], "tgt": r[3],
                 "top_att_dist": r[4], "att_tok": r[5], "att_prev_tok": r[6], "att_w": r[7],
                 "delta_no_shift": r[8], "dla_tgt": r[9]}
                for r in top_helped[:15]
            ]
            res["top15_most_hurt_positions"] = [
                {"delta_mean": round(r[0], 3), "cls": r[1], "ctx": r[2], "tgt": r[3],
                 "top_att_dist": r[4], "att_tok": r[5], "att_prev_tok": r[6], "att_w": r[7],
                 "delta_no_shift": r[8], "dla_tgt": r[9]}
                for r in top_hurt[:15]
            ]
        return res

    return {
        "generated_200": analyze_corpus(gen_eval, gen_ref, "generated_200"),
        "classical_200": analyze_corpus(ext_eval, ext_ref, "classical_200"),
    }


# ==============================================================================
# HELPER: L0H0 -> L1H0 Self-Repair Evaluator (Pos-Mean, Free vs Clamped A+V & A-only)
# ==============================================================================
@torch.no_grad()
def eval_self_repair_on_batches(model: Daughter, ref_inp, eval_inp, eval_tgt, mean_mode: str = "pos_mean"):
    """Run exact pos-mean or global-mean L0H0 ablation + L1H0 free vs clamped (A+V and A-only)."""
    W = model.W
    punct_ids = [model.id[c] for c in ["。", "，", "？", "！"]]

    def run_pass(inp, l0h0_replace=None, l1h0_clamp_out=None, l1h0_clamp_attn=None):
        T = inp.shape[1]
        x = model.embed[inp]
        # Layer 0
        h0 = rms_norm(x)
        a00 = model._scores(h0, "layers.0.heads.0", 0).softmax(-1)
        o00 = a00 @ (h0 @ W["layers.0.heads.0.v"].T) @ W["layers.0.heads.0.o"].T
        a01 = model._scores(h0, "layers.0.heads.1", 1).softmax(-1)
        o01 = a01 @ (h0 @ W["layers.0.heads.1.v"].T) @ W["layers.0.heads.1.o"].T
        o00_use = o00 if l0h0_replace is None else l0h0_replace[None, :T, :].expand_as(o00)
        x = x + o00_use + o01
        x = x + (rms_norm(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
        # Layer 1
        h1 = rms_norm(x)
        a10 = model._scores(h1, "layers.1.heads.0", 0).softmax(-1)
        a10_use = a10 if l1h0_clamp_attn is None else l1h0_clamp_attn
        o10 = a10_use @ (h1 @ W["layers.1.heads.0.v"].T) @ W["layers.1.heads.0.o"].T
        o10_use = o10 if l1h0_clamp_out is None else l1h0_clamp_out
        a11 = model._scores(h1, "layers.1.heads.1", 1).softmax(-1)
        o11 = a11 @ (h1 @ W["layers.1.heads.1.v"].T) @ W["layers.1.heads.1.o"].T
        x = x + o10_use + o11
        x = x + (rms_norm(x) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T
        x_f = rms_norm(x)
        logits = x_f @ model.unembed.T + W["bias"][:T]
        both = torch.cat([logits, model._scores(x_f, "pointer", 2)], -1).softmax(-1)
        p, copy = both[..., :384], both[..., 384:]
        copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
        return (p + copied).log(), o00, a10, o10

    # Reference mean of L0H0
    _, ref_o00, _, _ = run_pass(ref_inp)
    if mean_mode == "global_mean":
        # Position-agnostic global mean across (batch, t>=1) to avoid deterministic position-collinearity!
        gmean = ref_o00[:, 1:, :].mean(dim=(0, 1))
        mean_o00 = gmean.unsqueeze(0).expand(ref_o00.shape[1], -1).clone()
        mean_o00[0] = ref_o00[:, 0, :].mean(dim=0)
    else:
        mean_o00 = ref_o00.mean(dim=0)  # [T_ref, 128]

    # Clean, Free, Clamped-AV, Clamped-A
    lp_cln, _, a10_cln, o10_cln = run_pass(eval_inp)
    lp_free, _, a10_free, _ = run_pass(eval_inp, l0h0_replace=mean_o00)
    lp_cav, _, _, _ = run_pass(eval_inp, l0h0_replace=mean_o00, l1h0_clamp_out=o10_cln)
    lp_ca, _, _, _ = run_pass(eval_inp, l0h0_replace=mean_o00, l1h0_clamp_attn=a10_cln)

    # Metrics over valid targets (t >= 1 so d=1 exists, tgt != 1)
    T = eval_tgt.shape[1]
    valid = (eval_tgt != 1)
    valid[:, 0] = False  # exclude t=0 so d=1 is always defined
    is_punct = torch.zeros_like(eval_tgt, dtype=torch.bool)
    for pid in punct_ids:
        is_punct |= (eval_tgt == pid)
    is_punct &= valid
    is_nonp = valid & (~is_punct)

    def nll_of(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nll_cln, nll_free, nll_cav, nll_ca = nll_of(lp_cln), nll_of(lp_free), nll_of(lp_cav), nll_of(lp_ca)
    pp_cln = lp_cln.exp()[..., punct_ids].sum(-1)
    pp_free = lp_free.exp()[..., punct_ids].sum(-1)
    pp_cav = lp_cav.exp()[..., punct_ids].sum(-1)

    # Binary punct AUROC
    y_true = is_punct[valid].numpy().astype(int)
    if y_true.sum() > 0 and (1 - y_true).sum() > 0:
        auroc_cln = float(roc_auc_score(y_true, pp_cln[valid].numpy()))
        auroc_free = float(roc_auc_score(y_true, pp_free[valid].numpy()))
        auroc_cav = float(roc_auc_score(y_true, pp_cav[valid].numpy()))
    else:
        auroc_cln = auroc_free = auroc_cav = float("nan")

    # d=1 attention weight at t >= 1
    idx_t = torch.arange(1, T)
    d1_cln = float(a10_cln[:, idx_t, idx_t - 1].mean())
    d1_free = float(a10_free[:, idx_t, idx_t - 1].mean())

    return {
        "n_valid": int(valid.sum()),
        "n_punct": int(is_punct.sum()),
        "C_AV_all": round(float((nll_cav[valid] - nll_free[valid]).mean()), 4),
        "C_AV_punct": round(float((nll_cav[is_punct] - nll_free[is_punct]).mean()), 4) if is_punct.any() else None,
        "C_AV_nonpunct": round(float((nll_cav[is_nonp] - nll_free[is_nonp]).mean()), 4) if is_nonp.any() else None,
        "C_A_punct": round(float((nll_ca[is_punct] - nll_free[is_punct]).mean()), 4) if is_punct.any() else None,
        "C_A_all": round(float((nll_ca[valid] - nll_free[valid]).mean()), 4),
        "auroc_clean": round(auroc_cln, 4),
        "auroc_free": round(auroc_free, 4),
        "auroc_clamped": round(auroc_cav, 4),
        "auroc_lift": round(auroc_free - auroc_cav, 4),
        "tp_punct_mass_shift_pp": round(float((pp_free[is_punct] - pp_cav[is_punct]).mean()) * 100, 2) if is_punct.any() else None,
        "fp_punct_mass_shift_pp": round(float((pp_free[is_nonp] - pp_cav[is_nonp]).mean()) * 100, 2) if is_nonp.any() else None,
        "d1_clean_pct": round(d1_cln * 100, 2),
        "d1_free_pct": round(d1_free * 100, 2),
        "d1_shift_pp": round((d1_free - d1_cln) * 100, 2),
    }


# ==============================================================================
# PROBE 4: Causal Decomposition of OOD Self-Repair Collapse on Classical Poetry
# ==============================================================================
@torch.no_grad()
def run_probe4_ood_self_repair(model: Daughter, gen_poems: list, ext_poems: list):
    print("\n[Probe 4] Running causal decomposition of L0H0 -> L1H0 OOD self-repair collapse...")
    rng = np.random.default_rng(42)
    id_map = model.id
    vocab = model.vocab
    vocab_set = set(vocab) - {"＊"}
    punct_set = {id_map[c] for c in ["。", "，", "？", "！"]}
    non_han = {0, 1, 2, 6, 8, 17, 18, 90}

    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], dtype=torch.long)

    # Build standard external classical sample (200 eval + 200 ref, >=50% in-vocab, shuffled clean S->T)
    ext_std = []
    ext_std_genres = []
    seen_ext_txt = set()
    for p in ext_poems:
        txt = p["text"][:47]
        if len(txt) >= 47 and txt not in seen_ext_txt and sum(c in vocab_set for c in txt) / len(txt) >= 0.50:
            seen_ext_txt.add(txt)
            ext_std.append(model.encode("~" + txt))
            ext_std_genres.append(p["source"])
        if len(ext_std) >= 400:
            break
    ext_eval = torch.tensor(ext_std[:200], dtype=torch.long)
    ext_ref = torch.tensor(ext_std[200:400], dtype=torch.long)
    ext_split_genres = {
        "ext_eval_genres": dict(Counter(ext_std_genres[:200])),
        "ext_ref_genres": dict(Counter(ext_std_genres[200:400])),
    }

    # Compute exact <unk> rate at d=1 before punctuation vs mid-clause in ext_eval!
    ext_np = ext_eval.numpy()
    unk_pre_p, tot_pre_p, unk_mid, tot_mid = 0, 0, 0, 0
    for b in range(len(ext_np)):
        for t in range(1, ext_np.shape[1] - 1):
            if ext_np[b, t + 1] in punct_set:
                tot_pre_p += 1
                if ext_np[b, t] == 1:
                    unk_pre_p += 1
            elif ext_np[b, t] not in non_han or ext_np[b, t] == 1:
                tot_mid += 1
                if ext_np[b, t] == 1:
                    unk_mid += 1
    classical_unk_geometry = {
        "unk_rate_overall_han": round((unk_pre_p + unk_mid) / max(1, tot_pre_p + tot_mid), 4),
        "unk_rate_at_d1_before_punct": round(unk_pre_p / max(1, tot_pre_p), 4),
        "unk_rate_mid_clause": round(unk_mid / max(1, tot_mid), 4),
    }

    # --- Experiment 4A: Cross-reference check (Gen vs Ext x Gen_ref vs Ext_ref) ---
    res_4a = {
        "gen_eval_with_gen_ref": eval_self_repair_on_batches(model, gen_ref[:, :-1], gen_eval[:, :-1], gen_eval[:, 1:]),
        "gen_eval_with_ext_ref": eval_self_repair_on_batches(model, ext_ref[:, :-1], gen_eval[:, :-1], gen_eval[:, 1:]),
        "ext_eval_with_ext_ref": eval_self_repair_on_batches(model, ext_ref[:, :-1], ext_eval[:, :-1], ext_eval[:, 1:]),
        "ext_eval_with_gen_ref": eval_self_repair_on_batches(model, gen_ref[:, :-1], ext_eval[:, :-1], ext_eval[:, 1:]),
    }

    # --- Experiment 4B: ZERO-OOV Real Human Chinese Poetry Spans (0% <unk>!) ---
    # Extract every contiguous span of length >= 24 (padded/trimmed to 24 or 32) with ZERO <unk> and >= 2 punct!
    zero_oov_spans = []
    seen_spans = set()
    for p in ext_poems:
        txt = p["text"]
        # Find maximal contiguous in-vocab runs
        run_start = 0
        for idx in range(len(txt) + 1):
            if idx == len(txt) or txt[idx] not in vocab_set:
                seg = txt[run_start:idx]
                # Trim leading punctuation so clause starts cleanly
                seg = seg.lstrip("。，？！ ")
                if len(seg) >= 24 and sum(c in "。，？！" for c in seg[:24]) >= 2:
                    s24 = seg[:24]
                    if s24 not in seen_spans:
                        seen_spans.add(s24)
                        zero_oov_spans.append(model.encode("~" + s24))
                run_start = idx + 1

    # Also collect 16-char zero-OOV spans tracking exact parent poem IDs for strict parent-disjoint splitting!
    zero_oov_16 = []
    zero_oov_16_parents = []
    seen_16 = set()
    for p in ext_poems:
        txt = p["text"]
        pid_key = f"{p['source']}:{p.get('file', '')}:{p['idx']}"
        run_start = 0
        for idx in range(len(txt) + 1):
            if idx == len(txt) or txt[idx] not in vocab_set:
                seg = txt[run_start:idx].lstrip("。，？！ ")
                if len(seg) >= 16 and sum(c in "。，？！" for c in seg[:16]) >= 2:
                    s16 = seg[:16]
                    if s16 not in seen_16:
                        seen_16.add(s16)
                        zero_oov_16.append(model.encode("~" + s16))
                        zero_oov_16_parents.append(pid_key)
                run_start = idx + 1

    res_4b = {
        "n_zero_oov_24char": len(zero_oov_spans),
        "n_zero_oov_16char": len(zero_oov_16),
        "n_unique_parents_16char": len(set(zero_oov_16_parents)),
    }
    if len(zero_oov_spans) >= 20:
        z24 = torch.tensor(zero_oov_spans, dtype=torch.long)
        res_4b["zero_oov_24char_with_gen_ref"] = eval_self_repair_on_batches(model, gen_ref[:, :24], z24[:, :-1], z24[:, 1:])
        res_4b["zero_oov_24char_with_ext_ref"] = eval_self_repair_on_batches(model, ext_ref[:, :24], z24[:, :-1], z24[:, 1:])
    if len(zero_oov_16) < 40:
        raise RuntimeError(f"Probe 4B failed visibly: expected >=40 zero-OOV 16-char spans, got {len(zero_oov_16)}")
    # Strict parent-level 50/50 split (ZERO shared parent poems between own_ref and eval!)
    uniq_p = sorted(set(zero_oov_16_parents))
    rng_p = np.random.default_rng(123)
    p_perm = rng_p.permutation(uniq_p)
    mid_p = len(p_perm) // 2
    ref_p_set = set(p_perm[:mid_p].tolist())
    eval_p_set = set(p_perm[mid_p:].tolist())
    assert ref_p_set.isdisjoint(eval_p_set)
    z16_all = torch.tensor(zero_oov_16, dtype=torch.long)
    z16_ref = torch.tensor([s for s, pk in zip(zero_oov_16, zero_oov_16_parents) if pk in ref_p_set], dtype=torch.long)
    z16_ev = torch.tensor([s for s, pk in zip(zero_oov_16, zero_oov_16_parents) if pk in eval_p_set], dtype=torch.long)
    res_4b["parent_disjoint_split"] = {"n_ref_spans": int(z16_ref.shape[0]), "n_eval_spans": int(z16_ev.shape[0]), "shared_parents": 0}
    res_4b["zero_oov_16char_with_gen_ref"] = eval_self_repair_on_batches(model, gen_ref[:, :16], z16_all[:, :-1], z16_all[:, 1:])
    res_4b["zero_oov_16char_with_own_ref"] = eval_self_repair_on_batches(model, z16_ref[:, :-1], z16_ev[:, :-1], z16_ev[:, 1:])
    # Compare length-matched 16-char prefix of generated poems!
    res_4b["gen_16char_matched_control"] = eval_self_repair_on_batches(model, gen_ref[:, :16], gen_eval[:, :16], gen_eval[:, 1:17])

    # --- Experiment 4C: <unk> Placement Geometry on Generated Poems ---
    # Compare (1) 40% uniform random Han <unk> vs (2) 100% <unk> at d=1 before punct ONLY vs (3) 40% mid-clause ONLY (0% at d=1 before punct)!
    gen_inp_np = gen_eval[:, :-1].numpy()
    gen_tgt_np = gen_eval[:, 1:].numpy()

    def corrupt_inputs(mode):
        arr = gen_inp_np.copy()
        for b in range(arr.shape[0]):
            for t in range(1, arr.shape[1]):
                if arr[b, t] in non_han:
                    continue
                is_pre_p = int(gen_tgt_np[b, t]) in punct_set
                if mode == "uniform_40pct":
                    if rng.random() < 0.40:
                        arr[b, t] = 1
                elif mode == "pre_punct_only_40pct":
                    if is_pre_p and rng.random() < 0.40:
                        arr[b, t] = 1
                elif mode == "pre_punct_only_100pct":
                    if is_pre_p:
                        arr[b, t] = 1
                elif mode == "mid_clause_only_40pct":
                    if (not is_pre_p) and rng.random() < 0.40:
                        arr[b, t] = 1
        return torch.tensor(arr, dtype=torch.long)

    res_4c = {}
    for cmode in ["uniform_40pct", "pre_punct_only_40pct", "pre_punct_only_100pct", "mid_clause_only_40pct"]:
        c_inp = corrupt_inputs(cmode)
        res_4c[cmode] = eval_self_repair_on_batches(model, gen_ref[:, :-1], c_inp, gen_eval[:, 1:])

    # --- Experiment 4D: Clause-Length & Strict Tang 5/7-Char Meter Surgery on Zero-OOV Generated Poems ---
    # Strictly disjoint Han streams: eval from poems[:200], ref from poems[200:600] (ZERO overlap!)
    flat_eval = [tid for s in gen_poems[:200] for tid in s if tid not in non_han]
    flat_ref = [tid for s in gen_poems[200:600] for tid in s if tid not in non_han]
    eval_streams = [flat_eval[i : i + 45] for i in range(0, len(flat_eval) - 45, 45)][:150]
    ref_streams = [flat_ref[i : i + 45] for i in range(0, len(flat_ref) - 45, 45)][:300]

    def build_metered_batch(streams, clause_len, phase_jitter=False, jitter_seed=100):
        rng_j = np.random.default_rng(jitter_seed)
        seqs = []
        for hs in streams:
            out = [0]  # ~
            offset = int(rng_j.integers(0, clause_len)) if phase_jitter else 0
            c_idx = 0
            for idx, ch in enumerate(hs):
                out.append(ch)
                if (idx + 1 + offset) % clause_len == 0:
                    c_idx += 1
                    out.append(id_map["，"] if c_idx % 2 == 1 else id_map["。"])
                if len(out) >= 48:
                    break
            if len(out) >= 48:
                seqs.append(out[:48])
        return torch.tensor(seqs, dtype=torch.long)

    res_4d_meter = {"n_eval_streams": len(eval_streams), "n_ref_streams": len(ref_streams), "eval_ref_overlap": 0}
    for clen in [2, 3, 4, 5, 7]:
        eval_m = build_metered_batch(eval_streams, clen, phase_jitter=False)
        ref_m_periodic = build_metered_batch(ref_streams, clen, phase_jitter=False)
        ref_m_jittered = build_metered_batch(ref_streams, clen, phase_jitter=True, jitter_seed=100 + clen)
        res_4d_meter[f"meter_{clen}char_with_gen_ref"] = eval_self_repair_on_batches(model, gen_ref[:, :-1], eval_m[:, :-1], eval_m[:, 1:])
        res_4d_meter[f"meter_{clen}char_with_phase_jittered_ref"] = eval_self_repair_on_batches(model, ref_m_jittered[:, :-1], eval_m[:, :-1], eval_m[:, 1:])
        res_4d_meter[f"meter_{clen}char_with_global_mean_ref"] = eval_self_repair_on_batches(model, ref_m_periodic[:, :-1], eval_m[:, :-1], eval_m[:, 1:], mean_mode="global_mean")
        # Keep original strict-periodic pos_mean labeled explicitly as confounded diagnostic
        res_4d_meter[f"meter_{clen}char_with_periodic_pos_mean_CONFOUNDED"] = eval_self_repair_on_batches(model, ref_m_periodic[:, :-1], eval_m[:, :-1], eval_m[:, 1:])

    # --- Experiment 4E: Repetition Removal Control ---
    # Filter strictly from poems[:200] + poems[600:1000] (600 poems completely disjoint from gen_ref = poems[200:600]!)
    disjoint_pool = gen_poems[:200] + gen_poems[600:1000]
    low_rep, high_rep = [], []
    for s in disjoint_pool:
        h = [x for x in s[:48] if x not in non_han]
        if len(h) < 15:
            continue
        uniq_ratio = len(set(h)) / len(h)
        if uniq_ratio < 0.58:
            high_rep.append(s[:48])
        elif uniq_ratio > 0.72:
            low_rep.append(s[:48])
    res_4e_rep = {
        "n_high_rep": len(high_rep),
        "n_low_rep": len(low_rep),
        "eval_ref_overlap": 0,
    }
    if len(high_rep) >= 40 and len(low_rep) >= 40:
        hr = torch.tensor(high_rep[:150], dtype=torch.long)
        lr = torch.tensor(low_rep[:150], dtype=torch.long)
        res_4e_rep["high_rep_gen"] = eval_self_repair_on_batches(model, gen_ref[:, :-1], hr[:, :-1], hr[:, 1:])
        res_4e_rep["low_rep_gen"] = eval_self_repair_on_batches(model, gen_ref[:, :-1], lr[:, :-1], lr[:, 1:])

    return {
        "classical_unk_geometry": {**classical_unk_geometry, **ext_split_genres},
        "exp4A_ref_cross_check": res_4a,
        "exp4B_zero_oov_real_human_poetry": res_4b,
        "exp4C_unk_placement_geometry": res_4c,
        "exp4D_clause_meter_surgery_zero_oov": res_4d_meter,
        "exp4E_repetition_stratification": res_4e_rep,
    }


def main():
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    B = np.load(RES_DIR / "descriptors_B_binary_96x384.npy")
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    counts = np.array(prov["reconstructed_counts_smoothed"], dtype=np.float64)
    gen_poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    ext_poems = load_classical_poems_clean(model.vocab)
    print(f"Loaded {len(gen_poems)} generated poems and {len(ext_poems)} external classical poems.")

    p1 = run_probe1_dim48(model, B, counts, gen_poems, ext_poems)
    p2 = run_probe2_quirky_tags(model, B, counts, gen_poems)
    p3 = run_probe3_l1h1(model, gen_poems, ext_poems)
    p4 = run_probe4_ood_self_repair(model, gen_poems, ext_poems)

    out = {
        "probe1_dim48": p1,
        "probe2_quirky_tags": p2,
        "probe3_l1h1_circuit": p3,
        "probe4_ood_self_repair": p4,
    }
    out_path = RES_DIR / "phase2_deep_probes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n=== ALL PHASE 2 PROBES SAVED -> {out_path} ===")
    print("\n--- PROBE 1 (dim 48) SUMMARY ---")
    print("  Path split:", p1["factorial_path_ablation_gen200"])
    print("  Unembed cos with punct:", p1["w_out_meaning_48_cos_with_punct_unembed"], "rank:", p1["w_out_meaning_48_rank_of_96"])
    print("  Local injection:", {k: v for k, v in p1["counterfactual_local_injection"].items() if k != "ctrl_30_dims_top5"})
    print("  Pre-punct rate (Gen vs Classical):", p1["distributional_pre_punct_comparison"])
    print("  Self-repair interaction:", {k: {mk: mv for mk, mv in v.items() if mk in ("C_AV_punct", "C_A_punct", "d1_shift_pp", "auroc_lift")} for k, v in p1["self_repair_interaction_gen200"].items()})

    print("\n--- PROBE 2 (Quirky tags) SUMMARY ---")
    print("  dim 94 split:", p2["dim94_ablation_breakdown"])
    print("  債 warm ratios:", [(x["prompt"], x["ratio_no44_over_intact"]) for x in p2["debt_in_dim44_counterfactual"]["p_debt_after_warm_contexts"]])
    print("  債 comm ratios:", [(x["prompt"], x["ratio_no44_over_intact"]) for x in p2["debt_in_dim44_counterfactual"]["p_debt_after_commerce_contexts"]])
    print("  Zero-shot 貓 JS adv (intact vs no_desc):", p2["zero_shot_cat"]["intact_semantic_advantage_js"], "vs", p2["zero_shot_cat"]["nodesc_semantic_advantage_js"])
    print("  Zero-shot 幸 JS adv (intact vs no_desc):", p2["zero_shot_luck"]["intact_semantic_advantage_js"], "vs", p2["zero_shot_luck"]["nodesc_semantic_advantage_js"])

    print("\n--- PROBE 3 (L1H1 circuit) SUMMARY ---")
    print("  Generated-200 stratified:")
    for cls, v in p3["generated_200"]["stratified_ablations"].items():
        print(f"    {cls:28s} (n={v['n']:4d}): dMean={v['delta_pos_mean']:+.4f} dZero={v['delta_zero']:+.4f} dNoShift={v['delta_no_shift']:+.4f} dZPrev={v['delta_zero_prev_half']:+.4f} dZCurr={v['delta_zero_curr_half']:+.4f} DLA={v['mean_direct_logit_contrib']:+.4f}")
    print("  Classical-200 stratified:")
    for cls, v in p3["classical_200"]["stratified_ablations"].items():
        print(f"    {cls:28s} (n={v['n']:4d}): dMean={v['delta_pos_mean']:+.4f} dZero={v['delta_zero']:+.4f} dNoShift={v['delta_no_shift']:+.4f} dZPrev={v['delta_zero_prev_half']:+.4f} dZCurr={v['delta_zero_curr_half']:+.4f} DLA={v['mean_direct_logit_contrib']:+.4f}")

    print("\n--- PROBE 4 (OOD Self-Repair Decomposition) SUMMARY ---")
    print("  Classical <unk> geometry:", p4["classical_unk_geometry"])
    for sec in ["exp4A_ref_cross_check", "exp4B_zero_oov_real_human_poetry", "exp4C_unk_placement_geometry", "exp4D_clause_meter_surgery_zero_oov", "exp4E_repetition_stratification"]:
        print(f"  [{sec}]")
        for k, v in p4[sec].items():
            if isinstance(v, dict) and "n_punct" in v:
                print(f"    {k:34s}: n_p={v['n_punct']:4d} C_all={v['C_AV_all']:+.4f} C_p={v['C_AV_punct']:+.4f} C_np={v['C_AV_nonpunct']:+.4f} CA_p={v['C_A_punct']:+.4f} AUROC={v['auroc_lift']:+.4f} TP/FP={v['tp_punct_mass_shift_pp']:+.2f}/{v['fp_punct_mass_shift_pp']:+.2f} d1={v['d1_shift_pp']:+.2f}pp")
            else:
                print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
