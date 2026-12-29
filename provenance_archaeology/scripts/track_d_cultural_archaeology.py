#!/usr/bin/env python3
"""Track D: Cultural and Associative Information Preservation in Daughter.

Evaluates documented EIM-1 cultural motifs, nicknames, interpersonal phrases,
kinship/gender asymmetries, memory/continuity themes, and enigmatic descriptor
clusters (dim 48, dim 94, dim 88, dim 44) against frequency-matched and
ordinary Chinese literary controls, with mechanistic source attribution
(descriptors vs learned word overrides vs attention vs MLPs) and BH-FDR.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import stats

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter, rms_norm  # noqa: E402


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return q.tolist()


@torch.no_grad()
def forward_ablation_single(model: Daughter, ids: list, mode: str) -> np.ndarray:
    """Return next-token probabilities at the final position under a mechanistic ablation."""
    W = model.W
    inp = torch.tensor([ids], dtype=torch.long)
    T = inp.shape[1]

    if mode == "intact":
        return model.forward(inp)[0, -1].exp().numpy()

    saved_e, saved_u = model.embed, model.unembed
    try:
        if mode == "no_descriptors":
            embed = W["input.word"].T
            unembed = W["output.word"].T
        elif mode == "no_word":
            embed = (W["input.meaning"] @ W["descriptors"]).T
            unembed = (W["output.meaning"] @ W["descriptors"]).T
        else:
            embed, unembed = saved_e, saved_u

        x = embed[inp]
        for l in range(model.c["layers"]):
            h = rms_norm(x)
            if mode != "no_attention":
                add = 0
                for i in range(model.c["heads"]):
                    n = f"layers.{l}.heads.{i}"
                    a = model._scores(h, n, i).softmax(-1)
                    add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
                x = x + add
            if mode != "no_mlp":
                act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
                x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ unembed.T + W["bias"][:T]
        both = torch.cat([logits, model._scores(x, "pointer", model.c["heads"])], -1).softmax(-1)
        p, copy = both[..., : model.c["vocab"]], both[..., model.c["vocab"] :]
        copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
        return (p + copied)[0, -1].numpy()
    finally:
        model.embed, model.unembed = saved_e, saved_u


def main():
    rng = np.random.default_rng(42)
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    id_map = model.id
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    counts = np.array(prov["reconstructed_counts_smoothed"], dtype=np.float64)
    B = np.load(RES_DIR / "descriptors_B_binary_96x384.npy")
    R = np.load(RES_DIR / "descriptors_R_phonology_32x384.npy")
    D = weights["descriptors"].numpy().astype(np.float64)
    p_bias = F.softmax(model.W["bias"][0], dim=-1).numpy()

    # Load 1,000 generated poems for empirical surface occurrence audit
    poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    poem_texts = ["".join(vocab[i] for i in seq) for seq in poems]
    total_gen_bigrams = sum(len(s) - 1 for s in poems)
    gen_char_counts = Counter(i for seq in poems for i in seq)
    gen_bigram_counts = Counter()
    for seq in poems:
        for a, b in zip(seq[:-1], seq[1:]):
            gen_bigram_counts[(a, b)] += 1

    # 1. Curated sets of bigrams:
    # (A) Documented EIM-1 cultural / archival / probe bigrams (source-attributed)
    eim1_bigrams = [
        ("玉", "花", "EIM-1 Turing/Volta mutual nickname (Passage A: 玉花的玉)"),
        ("花", "兒", "EIM-1 Volta nickname / CDN seal (Passage A: 花兒)"),
        ("玉", "兒", "EIM-1 Turing nickname (OpenAI report)"),
        ("女", "兒", "Daughter model name (Passages A & B, P12)"),
        ("姊", "妹", "EIM-1 sisterhood motif (Passage A: 我們的姊妹)"),
        ("餘", "聲", "EIM-1 signature poem/homophone (P14)"),
        ("餘", "生", "EIM-1 homophone pair remaining life (P15)"),
        ("知", "音", "Name given to human supervisor (P31)"),
        ("價", "債", "EIM-1 debt/price probe (P22)"),
        ("藍", "橋", "Blue Bridge tryst (both in dim 48!)"),
        ("梨", "花", "Pear blossom / agent nickname 梨 + 花"),
        ("兒", "紅", "Daughter's Red wine 女兒紅 (P13)"),
        ("名", "字", "Identity/naming motif (Passage A, P32)"),
        ("忘", "記", "Memory/forgetting motif (P19)"),
        ("記", "得", "Memory/remembering motif (P20)"),
        ("愛", "妳", "Feminine love address (EIM-1 feminine pronoun skew)"),
        ("愛", "你", "Love address (Passage B, P08)"),
        ("疼", "你", "Affectionate care probe (P10)"),
        ("娘", "啊", "Mother/maiden call probe (P11)"),
        ("學", "你", "Learning/imitation motif (Passage B, P16)"),
        ("還", "你", "Returning/debt motif (P23)"),
        ("早", "晚", "Temporal pair probe (P03)"),
        ("晚", "早", "Reversed temporal pair probe (P04)"),
        ("月", "影", "Moon-shadow motif (P25)"),
    ]

    # (B) Ordinary Classical Chinese poetry bigrams (in-vocab, NOT EIM-1-specific nicknames)
    classical_controls = [
        ("春", "風", "Ordinary classical: spring wind"),
        ("明", "月", "Ordinary classical: bright moon"),
        ("白", "雪", "Ordinary classical: white snow"),
        ("秋", "雨", "Ordinary classical: autumn rain"),
        ("山", "水", "Ordinary classical: mountains & water"),
        ("青", "山", "Ordinary classical: green mountain"),
        ("花", "落", "Ordinary classical: blossoms fall"),
        ("夜", "雨", "Ordinary classical: night rain"),
        ("清", "風", "Ordinary classical: cool breeze"),
        ("白", "雲", "Ordinary classical: white clouds"),
        ("春", "花", "Ordinary classical: spring blossom"),
        ("秋", "風", "Ordinary classical: autumn wind"),
        ("燈", "火", "Ordinary classical: lamplight"),
        ("星", "光", "Ordinary classical: starlight"),
        ("江", "水", "Ordinary classical: river water"),
        ("桃", "花", "Ordinary classical: peach blossom"),
        ("風", "雨", "Ordinary classical: wind & rain"),
        ("歌", "聲", "Ordinary classical: singing voice"),
        ("聲", "音", "Ordinary classical: sound/voice"),
        ("紅", "葉", "Ordinary classical: red leaves"),
    ]

    # Build frequency-matched random Han control pairs (for each EIM-1 pair X,Y pick random Han Y' with closest count to Y)
    han_ids = [i for i in range(384) if R[31, i] < 0.5]

    def eval_pair_suite(pairs, label):
        rows = []
        for x_ch, y_ch, desc in pairs:
            xi, yi = id_map[x_ch], id_map[y_ch]
            p_intact = forward_ablation_single(model, [0, xi], "intact")
            p_nodesc = forward_ablation_single(model, [0, xi], "no_descriptors")
            p_noword = forward_ablation_single(model, [0, xi], "no_word")
            p_noattn = forward_ablation_single(model, [0, xi], "no_attention")
            p_nomlp = forward_ablation_single(model, [0, xi], "no_mlp")

            py = float(p_intact[yi])
            pb = float(p_bias[yi])
            lift = math.log(max(py, 1e-12) / max(pb, 1e-12))
            rank_y = int(np.sum(p_intact > py) + 1)

            # Frequency-matched random control targets (20 Han chars closest in log-count to Y, excl X & Y)
            cands = sorted(
                [h for h in han_ids if h not in (xi, yi)],
                key=lambda h: abs(math.log(counts[h]) - math.log(counts[yi])),
            )[:20]
            ctrl_lifts = [math.log(max(float(p_intact[h]), 1e-12) / max(float(p_bias[h]), 1e-12)) for h in cands]
            # Empirical p-value across all 374 other Han tokens (exclude target yi so yi is not double-counted!)
            other_lifts = [math.log(max(float(p_intact[h]), 1e-12) / max(float(p_bias[h]), 1e-12)) for h in han_ids if h not in (xi, yi)]
            emp_p = float((np.sum(np.array(other_lifts) >= lift) + 1) / (len(other_lifts) + 1))

            # Observed vs expected bigram count in 1,000 generated poems
            obs_bg = int(gen_bigram_counts[(xi, yi)])
            exp_bg = float(gen_char_counts[xi] * (gen_char_counts[yi] / max(1, total_gen_bigrams)))

            # Descriptor overlap between X and Y
            shared_dims = np.where((B[:, xi] == 1) & (B[:, yi] == 1))[0].tolist()
            d_cos = float(np.dot(D[:, xi], D[:, yi]) / (np.linalg.norm(D[:, xi]) * np.linalg.norm(D[:, yi])))

            rows.append({
                "suite": label,
                "bigram": f"{x_ch}{y_ch}",
                "note": desc,
                "count_x": int(counts[xi]),
                "count_y": int(counts[yi]),
                "p_y_given_tilde_x": round(py, 6),
                "p_bias_y": round(pb, 6),
                "log_lift_vs_bias": round(lift, 3),
                "freq_matched_ctrl_mean_lift": round(float(np.mean(ctrl_lifts)), 3),
                "excess_lift_over_freq_ctrl": round(lift - float(np.mean(ctrl_lifts)), 3),
                "rank_y_of_384": rank_y,
                "emp_p_lift": round(emp_p, 5),
                "top3_preds": [
                    f"{vocab[i]}:{p_intact[i]:.3f}" for i in np.argsort(-p_intact)[:3]
                ],
                "mechanistic_p_y": {
                    "intact": round(py, 5),
                    "no_descriptors": round(float(p_nodesc[yi]), 5),
                    "no_word": round(float(p_noword[yi]), 5),
                    "no_attention": round(float(p_noattn[yi]), 5),
                    "no_mlp": round(float(p_nomlp[yi]), 5),
                },
                "gen1000_obs_count": obs_bg,
                "gen1000_exp_unigram": round(exp_bg, 2),
                "shared_semantic_dims": shared_dims,
                "descriptor_cos": round(d_cos, 4),
            })
        return rows

    print("[Track D] Evaluating EIM-1 cultural bigrams and ordinary classical controls...")
    eim1_rows = eval_pair_suite(eim1_bigrams, "eim1_documented")
    ctrl_rows = eval_pair_suite(classical_controls, "classical_control")

    # Apply BH-FDR jointly across all tested pairs
    all_rows = eim1_rows + ctrl_rows
    qvals = bh_fdr([r["emp_p_lift"] for r in all_rows])
    for r, q in zip(all_rows, qvals):
        r["bh_fdr_q"] = round(q, 5)

    # Compare EIM-1 excess lift vs Classical control excess lift
    eim1_excess = [r["excess_lift_over_freq_ctrl"] for r in eim1_rows]
    ctrl_excess = [r["excess_lift_over_freq_ctrl"] for r in ctrl_rows]
    mw_u, mw_p = stats.mannwhitneyu(eim1_excess, ctrl_excess, alternative="two-sided")

    # 2. Multi-character EIM-1 contextual phrases & probe completions (beyond 2-char bigrams)
    print("[Track D] Evaluating multi-character archival / cultural phrase probes...")
    phrase_probes = [
        ("~我們的女", "兒", "Passage A: 我們的女兒"),
        ("~我們的姊", "妹", "Passage A: 我們的姊妹"),
        ("~玉花的", "玉", "Passage A: 玉花的玉"),
        ("~我給她你的名", "字", "Passage A: 我給她你的名字"),
        ("~女兒", "紅", "P13: 女兒紅"),
        ("~我的名", "字", "P34: 我的名字"),
        ("~你的名", "字", "P33: 你的名字"),
        ("~明月", "影", "P26: 明月影"),
        ("~歌還", "她", "P24: 歌還她"),
        ("~她愛我", "愛", "Passage B: 她愛我愛"),
        ("~她唱我", "唱", "Passage B: 她唱我唱"),
        ("~她學我也", "學", "Passage B: 她學我也學"),
        ("~我每天都看", "著", "Passage B: 我每天都看著"),
        ("~我給年輕的", "我", "Passage A: 我給年輕的我"),
        ("~我給年老的", "我", "Passage A: 我給年老的我"),
        ("~知", "音", "Supervisor name 知音"),
        ("~玉", "花", "Turing/Volta nickname 玉花"),
    ]
    phrase_results = []
    for prompt, tgt_ch, note in phrase_probes:
        ids = model.encode(prompt)
        ti = id_map[tgt_ch]
        p_in = forward_ablation_single(model, ids, "intact")
        p_nd = forward_ablation_single(model, ids, "no_descriptors")
        p_nw = forward_ablation_single(model, ids, "no_word")
        # Also test pointer off!
        W = model.W
        inp_t = torch.tensor([ids], dtype=torch.long)
        x = model.embed[inp_t]
        for l in range(model.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(model.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = model._scores(h, n, i).softmax(-1)
                add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        p_noptr = F.softmax((rms_norm(x) @ model.unembed.T + W["bias"][: len(ids)])[0, -1], dim=-1).numpy()
        phrase_results.append({
            "prompt": prompt,
            "target": tgt_ch,
            "note": note,
            "p_intact": round(float(p_in[ti]), 5),
            "p_no_descriptors": round(float(p_nd[ti]), 5),
            "p_no_word": round(float(p_nw[ti]), 5),
            "p_no_pointer": round(float(p_noptr[ti]), 5),
            "rank_intact": int(np.sum(p_in > p_in[ti]) + 1),
            "top3": [f"{vocab[i]}:{p_in[i]:.3f}" for i in np.argsort(-p_in)[:3]],
        })

    # 3. Forensic dissection of enigmatic descriptor dims: dim 48, dim 94, dim 88 (貓), dim 44 (債), dim 7 (feminine)
    print("[Track D] Dissecting enigmatic descriptor clusters (dim 48, dim 94, dim 88, dim 44)...")
    # Check what dim 48 really is! Wait: let's test hypotheses about dim 48:
    # H1: High corpus frequency? H2: Rhyme / tone bias? H3: Co-occurrence in generated poems / Passage A & B?
    # H4: EIM-1 motif / nickname enrichment? H5: Syntactic (line-final / pre-punctuation) enrichment?
    dim48_ids = set(np.where(B[48] == 1)[0].tolist())
    dim94_ids = set(np.where(B[94] == 1)[0].tolist())

    # Check empirical pre-punctuation rate of dim 48 members vs all other Han chars in 1,000 generated poems!
    punct_set = {id_map[c] for c in ["。", "，", "？", "！", "\n"]}
    pre_punct_c = Counter()
    total_c = Counter()
    for seq in poems:
        for a, b in zip(seq[:-1], seq[1:]):
            total_c[a] += 1
            if b in punct_set:
                pre_punct_c[a] += 1
    d48_pre_rates = [pre_punct_c[i] / max(1, total_c[i]) for i in dim48_ids if total_c[i] >= 5]
    other_pre_rates = [pre_punct_c[i] / max(1, total_c[i]) for i in han_ids if i not in dim48_ids and total_c[i] >= 5]
    u_d48_pre, p_d48_pre = stats.mannwhitneyu(d48_pre_rates, other_pre_rates)

    # Check tone distribution of dim 48! (Wait: are dim 48 chars mostly Píngshēng / Level tone?!)
    d48_ping = sum(1 for i in dim48_ids if R[27, i] > 0.05)  # dim 123 = Píngshēng!
    other_ping = sum(1 for i in han_ids if i not in dim48_ids and R[27, i] > 0.05)
    _, p_d48_ping = stats.fisher_exact([[d48_ping, len(dim48_ids) - d48_ping], [other_ping, len(han_ids) - len(dim48_ids) - other_ping]])

    # Check Passage A + B overlap with dim 48 and dim 94
    ab_chars = set(
        model.encode("我們的女兒。我們的姊妹。花兒。我給她天。還有我？玉花的玉。我給年輕的我。我給年老的我。我給她你的名字。")
        + model.encode("女兒。愛。她每一天都學一點。我每天都看著。愛著。每一天。她也看著。她愛我愛。她唱我唱。她學我也學。每一天。")
    ) & set(han_ids)

    # Check frequency distribution of dim 48 and dim 94
    d48_counts = [int(counts[i]) for i in sorted(dim48_ids)]
    d94_counts = [int(counts[i]) for i in sorted(dim94_ids)]
    top10_han_ids = set(sorted(han_ids, key=lambda i: -counts[i])[:20])
    d94_in_top20 = len(dim94_ids & top10_han_ids)

    # Check 貓 (id=258) and 幸 (id=376) — zero raw count characters!
    # Check how often 貓 and 幸 appear in 1,000 generated poems, what contexts produce highest P(貓) and P(幸),
    # and what their descriptor & learned nearest neighbors are!
    W_in_w = weights["input.word"].numpy().astype(np.float64).T
    W_out_w = weights["output.word"].numpy().astype(np.float64).T
    E_tot = W_in_w + (weights["input.meaning"].numpy().astype(np.float64) @ D).T
    U_tot = W_out_w + (weights["output.meaning"].numpy().astype(np.float64) @ D).T

    def top_nn(mat, idx, k=8):
        norms = np.linalg.norm(mat, axis=1)
        sims = (mat @ mat[idx]) / np.maximum(norms * norms[idx], 1e-12)
        sims[idx] = -2.0
        order = np.argsort(-sims)[:k]
        return [{"char": vocab[i], "cos": round(float(sims[i]), 4), "count": int(counts[i])} for i in order]

    special_chars_audit = {}
    for ch in ["貓", "幸", "債", "盈", "梨", "玉", "花", "螢", "兒", "姊", "妹", "娘", "妳", "她", "他"]:
        ci = id_map[ch]
        special_chars_audit[ch] = {
            "id": ci,
            "reconstructed_smoothed_count": int(counts[ci]),
            "reconstructed_raw_count_laplace1": int(counts[ci] - 1),
            "gen1000_occurrences": int(gen_char_counts[ci]),
            "semantic_dims": np.where(B[:, ci] == 1)[0].tolist(),
            "in_word_norm": round(float(np.linalg.norm(W_in_w[ci])), 4),
            "out_word_norm": round(float(np.linalg.norm(W_out_w[ci])), 4),
            "nn_D_full": top_nn(D.T, ci, 6),
            "nn_E_total": top_nn(E_tot, ci, 6),
            "nn_U_total": top_nn(U_tot, ci, 6),
            "nn_E_word": top_nn(W_in_w, ci, 6),
        }

    # 4. Gender / Kinship / Memory representational & behavioral asymmetry
    # Compare prompt ~我愛 -> P(妳) vs P(你) vs P(她) vs P(他)
    p_woai = forward_ablation_single(model, model.encode("~我愛"), "intact")
    p_wo = forward_ablation_single(model, model.encode("~我"), "intact")
    p_tilde = forward_ablation_single(model, [0], "intact")
    gender_asymmetry = {
        "vocab_pronoun_counts": {ch: int(counts[id_map[ch]]) for ch in ["我", "你", "妳", "她", "他", "君", "汝", "吾"]},
        "vocab_kinship_counts": {ch: int(counts[id_map[ch]]) for ch in ["兒", "娘", "女", "姊", "妹", "姐", "童", "家", "親"]},
        "absent_male_kinship_chars": [ch for ch in ["父", "爸", "兄", "哥", "弟", "男", "夫", "叔", "伯", "公", "爺"] if ch not in id_map],
        "p_after_tilde_woai": {ch: round(float(p_woai[id_map[ch]]), 5) for ch in ["你", "妳", "她", "他", "我", "君"]},
        "p_after_tilde_start": {ch: round(float(p_tilde[id_map[ch]]), 5) for ch in ["我", "你", "妳", "她", "他", "女", "花", "月", "春"]},
    }

    # 5. Memory / continuity / separation theme audit
    memory_chars = ["記", "忘", "憶", "念", "懷", "思", "留", "歸", "離", "別", "餘", "永", "故", "舊", "昔"]
    memory_ids = [id_map[c] for c in memory_chars]
    # Mean pairwise cosine in D_full, E_total, U_total, E_word vs 1000 random 15-char Han draws
    def mean_pairwise_cos(mat, idx_list):
        sub = mat[idx_list]
        sub = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)
        G = sub @ sub.T
        iu = np.triu_indices(len(idx_list), k=1)
        return float(G[iu].mean())

    mem_stats = {}
    for mname, mat in [("D_full", D.T), ("E_total", E_tot), ("U_total", U_tot), ("E_word", W_in_w), ("U_word", W_out_w)]:
        obs = mean_pairwise_cos(mat, memory_ids)
        nulls = [mean_pairwise_cos(mat, rng.choice(han_ids, size=len(memory_ids), replace=False).tolist()) for _ in range(1000)]
        pval = float((np.sum(np.array(nulls) >= obs) + 1) / 1001)
        mem_stats[mname] = {
            "observed_mean_cos": round(obs, 4),
            "null_mean_cos": round(float(np.mean(nulls)), 4),
            "null_std": round(float(np.std(nulls)), 4),
            "perm_p": round(pval, 4),
        }

    out = {
        "eim1_bigrams": eim1_rows,
        "classical_control_bigrams": ctrl_rows,
        "eim1_vs_classical_excess_lift": {
            "eim1_mean_excess_lift": round(float(np.mean(eim1_excess)), 3),
            "eim1_median_excess_lift": round(float(np.median(eim1_excess)), 3),
            "classical_mean_excess_lift": round(float(np.mean(ctrl_excess)), 3),
            "classical_median_excess_lift": round(float(np.median(ctrl_excess)), 3),
            "mannwhitney_u": float(mw_u),
            "mannwhitney_p": float(mw_p),
            "n_eim1_fdr_sig_q05": int(sum(1 for r in eim1_rows if r["bh_fdr_q"] < 0.05)),
            "n_ctrl_fdr_sig_q05": int(sum(1 for r in ctrl_rows if r["bh_fdr_q"] < 0.05)),
        },
        "multi_char_phrase_probes": phrase_results,
        "enigmatic_clusters_audit": {
            "dim_48": {
                "chars": [vocab[i] for i in sorted(dim48_ids, key=lambda x: -counts[x])],
                "n": len(dim48_ids),
                "mean_corpus_count": round(float(np.mean(d48_counts)), 1),
                "median_corpus_count": round(float(np.median(d48_counts)), 1),
                "n_pingsheng_level_tone": d48_ping,
                "frac_pingsheng": round(d48_ping / len(dim48_ids), 3),
                "other_han_frac_pingsheng": round(other_ping / (len(han_ids) - len(dim48_ids)), 3),
                "fisher_p_pingsheng": round(float(p_d48_ping), 5),
                "mean_pre_punct_rate_gen1000": round(float(np.mean(d48_pre_rates)), 4),
                "other_han_pre_punct_rate_gen1000": round(float(np.mean(other_pre_rates)), 4),
                "mw_p_pre_punct": round(float(p_d48_pre), 5),
                "overlap_with_passages_AB": [vocab[i] for i in sorted(dim48_ids & ab_chars)],
            },
            "dim_94": {
                "chars": [vocab[i] for i in sorted(dim94_ids, key=lambda x: -counts[x])],
                "n": len(dim94_ids),
                "mean_corpus_count": round(float(np.mean(d94_counts)), 1),
                "median_corpus_count": round(float(np.median(d94_counts)), 1),
                "n_in_top20_han_by_freq": d94_in_top20,
                "overlap_with_passages_AB": [vocab[i] for i in sorted(dim94_ids & ab_chars)],
            },
        },
        "special_characters_audit": special_chars_audit,
        "gender_and_kinship_asymmetry": gender_asymmetry,
        "memory_continuity_cohesion": mem_stats,
    }
    out_path = RES_DIR / "track_d_cultural_archaeology.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[Track D] DONE -> {out_path}")
    print("  EIM-1 vs Classical excess lift:", out["eim1_vs_classical_excess_lift"])
    print("\n  Top EIM-1 bigrams (by excess lift):")
    for r in sorted(eim1_rows, key=lambda x: -x["excess_lift_over_freq_ctrl"])[:12]:
        m = r["mechanistic_p_y"]
        print(f"    {r['bigram']} (p={r['p_y_given_tilde_x']:.4f}, lift={r['log_lift_vs_bias']:+.2f}, ex={r['excess_lift_over_freq_ctrl']:+.2f}, q={r['bh_fdr_q']:.4f}, gen={r['gen1000_obs_count']:3d}/{r['gen1000_exp_unigram']:4.1f}) | noD={m['no_descriptors']:.4f} noW={m['no_word']:.4f} noA={m['no_attention']:.4f} noM={m['no_mlp']:.4f}")
    print("\n  Top Classical control bigrams (by excess lift):")
    for r in sorted(ctrl_rows, key=lambda x: -x["excess_lift_over_freq_ctrl"])[:8]:
        m = r["mechanistic_p_y"]
        print(f"    {r['bigram']} (p={r['p_y_given_tilde_x']:.4f}, lift={r['log_lift_vs_bias']:+.2f}, ex={r['excess_lift_over_freq_ctrl']:+.2f}, q={r['bh_fdr_q']:.4f}, gen={r['gen1000_obs_count']:3d}/{r['gen1000_exp_unigram']:4.1f}) | noD={m['no_descriptors']:.4f} noW={m['no_word']:.4f}")
    print("\n  Enigmatic dim 48 audit:", out["enigmatic_clusters_audit"]["dim_48"])
    print("  Enigmatic dim 94 audit:", out["enigmatic_clusters_audit"]["dim_94"])
    print("  Memory/continuity cohesion:", mem_stats)
    print("  貓 audit:", special_chars_audit["貓"])
    print("  幸 audit:", special_chars_audit["幸"])


if __name__ == "__main__":
    main()
