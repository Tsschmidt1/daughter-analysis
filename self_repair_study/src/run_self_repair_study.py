#!/usr/bin/env python3
"""Standalone Exploratory Study: Compensatory Self-Repair (Hydra Effect) in Daughter.

Strictly separate from the main manuscript (lives in self_repair_study/).
Strictly read-only on checkpoint/.

Experiments:
  A — Exhaustive 19-pair directed compensation map (6 upstream x causally downstream targets)
  B — Intervention sensitivity: Zero, Position-Matched Mean (disjoint split),
      and Matched Replacement (3 independent donor permutations), across 4 token types:
      all, punct, rep_content, nonrep_content — on 600 generated + 400 external poems.
  C — Compensation isolation via downstream clamping + Final-RMSNorm-Frozen & All-RMSNorm-Frozen
      controls + exact logit-vs-normalization decomposition + nonlinear softmax baseline.
  D — Partial damage interpolation alpha in {0%, 25%, 50%, 75%, 100%} testing progressive
      vs. threshold vs. saturation vs. destabilization dynamics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

PAPER_ROOT = Path(__file__).resolve().parent.parent.parent
STUDY_ROOT = PAPER_ROOT / "self_repair_study"
RES_DIR = STUDY_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent.parent / "checkpoint")))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(PAPER_ROOT / "src"))
import daughter as dmod  # noqa: E402
from fetch_assets import POETRY_COMMIT, ensure_external_poetry  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402

UPSTREAM_COMPS = ["L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP"]
DOWNSTREAM_COMPS = ["L0MLP", "L1H0", "L1H1", "L1MLP", "Pointer"]

# Exact causal DAG of Daughter (strictly downstream pairs: 19 directed edges)
CAUSAL_DOWNSTREAM: dict[str, list[str]] = {
    "L0H0":  ["L0MLP", "L1H0", "L1H1", "L1MLP", "Pointer"],
    "L0H1":  ["L0MLP", "L1H0", "L1H1", "L1MLP", "Pointer"],
    "L0MLP": ["L1H0", "L1H1", "L1MLP", "Pointer"],
    "L1H0":  ["L1MLP", "Pointer"],
    "L1H1":  ["L1MLP", "Pointer"],
    "L1MLP": ["Pointer"],
}

TOKEN_SUBSETS = ["all", "punct", "rep_content", "nonrep_content"]
MIN_DENOM_LOGIT = 0.05   # suppress compensation ratio if |upstream target logit delta| < 0.05 nats
MIN_DENOM_NLL = 0.02     # suppress NLL compensation ratio if |clamped NLL damage| < 0.02 nats


class SelfRepairDaughter:
    """Read-only GPU Daughter supporting arbitrary component clamping, interpolation, and RMSNorm freezing."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        base = dmod.Daughter.load(str(SEED_DIR), dtype=dtype)
        self.W = {k: v.to(device=device, dtype=dtype) for k, v in base.W.items()}
        self.c = base.c
        self.vocab = base.vocab
        self.ch2id = base.id
        self.device = device
        self.dtype = dtype
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T

    def _scores(self, x: torch.Tensor, name: str, index: int) -> torch.Tensor:
        T = x.shape[1]
        D = self.c["width"]
        half = D // 2
        q = x @ self.W[name + ".q"].T
        k = x @ self.W[name + ".k"].T
        k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
        s = (q @ k.transpose(1, 2)) / math.sqrt(D) + self.W[f"position.{index}"][:T, :T]
        tril = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        return s.masked_fill(~tril, float("-inf"))

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()

    @torch.no_grad()
    def forward_trace(
        self,
        ids: torch.Tensor,
        *,
        replace_acts: dict[str, torch.Tensor] | None = None,
        frozen_rms: dict[str, torch.Tensor] | None = None,
        record: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Run forward pass with optional component replacements/clamping and optional frozen RMSNorm denominators."""
        replace_acts = replace_acts or {}
        frozen_rms = frozen_rms or {}
        T = ids.shape[1]
        x = self.embed[ids]
        acts: dict[str, torch.Tensor] = {}
        rms_rec: dict[str, torch.Tensor] = {}
        if record:
            acts["embed"] = x

        for l in range(2):
            r_attn = frozen_rms.get(f"L{l}_attn", self._rms(x))
            if record:
                rms_rec[f"L{l}_attn"] = r_attn
            h = x / r_attn
            add = torch.zeros_like(x)
            for i in range(2):
                cname = f"L{l}H{i}"
                if cname in replace_acts:
                    ho = replace_acts[cname]
                else:
                    n = f"layers.{l}.heads.{i}"
                    a = self._scores(h, n, i).softmax(dim=-1)
                    ho = (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
                if record:
                    acts[cname] = ho
                add = add + ho
            x = x + add

            r_mlp = frozen_rms.get(f"L{l}_mlp", self._rms(x))
            if record:
                rms_rec[f"L{l}_mlp"] = r_mlp
            mname = f"L{l}MLP"
            if mname in replace_acts:
                mo = replace_acts[mname]
            else:
                hm = x / r_mlp
                mo = (hm @ self.W[f"layers.{l}.first"].T).relu() @ self.W[f"layers.{l}.second"].T
            if record:
                acts[mname] = mo
            x = x + mo

        r_final = frozen_rms.get("final", self._rms(x))
        if record:
            rms_rec["final"] = r_final
        x_norm = x / r_final
        logits = x_norm @ self.unembed.T + self.W["bias"][:T]

        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        else:
            ptr_s = self._scores(x_norm, "pointer", 2)
        if record:
            acts["Pointer"] = ptr_s

        # Vocab-only log probs (for measuring Pointer's exact log-prob contribution)
        lp_vocab_only = logits.log_softmax(dim=-1)

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-30)
        log_probs = probs.log()
        return {
            "logits": logits,
            "log_probs": log_probs,
            "lp_vocab_only": lp_vocab_only,
            "p_copy_scattered": copied,
            "acts": acts,
            "rms": rms_rec,
        }


def build_datasets(m: SelfRepairDaughter, device: torch.device) -> dict[str, dict]:
    """Load 600 generated sequences (+ 400 disjoint for position-matched mean) and 400 external Chinese poems."""
    # 1. Generated poems: 600 eval (indices 0..599) + 400 disjoint reference for pos-mean (indices 600..999)
    poems = json.loads((PAPER_ROOT / "results" / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    gen_eval = torch.tensor(poems[:600], dtype=torch.long, device=device)      # [600, 48]
    gen_ref = torch.tensor(poems[600:1000], dtype=torch.long, device=device)   # [400, 48]

    def make_masks(ids_t: torch.Tensor, exclude_unk_pad: bool = False, lengths: list[int] | None = None) -> dict[str, np.ndarray]:
        arr = ids_t.cpu().numpy()
        N, T = arr.shape
        tgt = arr[:, 1:]  # [N, T-1]
        valid = np.ones((N, T - 1), dtype=bool)
        if exclude_unk_pad:
            for i in range(N):
                L = lengths[i]
                valid[i, L - 1 :] = False
                valid[i, : L - 1] &= (tgt[i, : L - 1] != 1)
        punct = valid & np.isin(tgt, [2, 8, 18, 90])
        is_special = np.isin(tgt, [0, 1, 2, 6, 8, 17, 18, 90])
        in_ctx = np.zeros((N, T - 1), dtype=bool)
        for i in range(N):
            L = lengths[i] if lengths is not None else T
            seen = set()
            for t in range(L - 1):
                seen.add(int(arr[i, t]))
                if int(tgt[i, t]) in seen:
                    in_ctx[i, t] = True
        rep_content = valid & (~is_special) & in_ctx
        nonrep_content = valid & (~is_special) & (~in_ctx)
        return {
            "all": valid,
            "punct": punct,
            "rep_content": rep_content,
            "nonrep_content": nonrep_content,
        }

    gen_masks = make_masks(gen_eval, exclude_unk_pad=False)

    # 2. External poems from pinned MIT chinese-poetry archive (auto-fetched + SHA-256 verified)
    ext_dir = ensure_external_poetry()
    ch2id = m.ch2id
    vocab_set = set(m.vocab)
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}

    def load_j(name): return json.loads((ext_dir / name).read_text(encoding="utf-8"))
    raw_sets = [
        (load_j("tang300.json") + load_j("poet_tang_0.json") + load_j("poet_tang_1000.json"), False, False),
        (load_j("song300.json") + load_j("ci_song_0.json"), True, False),
        (sum([load_j(f"huajianji_{j}.json") for j in range(1, 6)], []), True, False),
        (load_j("yuanqu.json")[:1500], True, True),
    ]
    eligible = []
    seen_seqs: set[tuple[int, ...]] = set()
    for items, conv, strip_dirs in raw_sets:
        for it in items:
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = "\n".join(paras).strip()
            if strip_dirs:
                txt = re.sub(r"[（(][^）)]{1,20}[）)]", "", txt)
            if conv:
                for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
                    if src_c in txt:
                        txt = txt.replace(src_c, dst_c)
                txt = "".join(s2t_active.get(ch, ch) for ch in txt)
            if len(txt) < 24:
                continue
            txt_c = txt[:120]
            ids = [0] + [ch2id.get(ch, 1) for ch in txt_c]
            if sum(1 for x in ids[1:] if x != 1) / len(txt_c) >= 0.50:
                seq48 = ids[:48]
                key = tuple(seq48)
                # Deduplicate truncated token sequences BEFORE splitting so eval & ref are strictly disjoint
                if key not in seen_seqs:
                    seen_seqs.add(key)
                    eligible.append(seq48)

    rng = np.random.default_rng(30001)
    rng.shuffle(eligible)
    # 400 eval + 400 strictly disjoint unique ref sequences for padding-masked position-matched mean
    ext_eval_list = eligible[:400]
    ext_ref_list = eligible[400:800]
    assert set(map(tuple, ext_eval_list)).isdisjoint(set(map(tuple, ext_ref_list))), "Eval/ref sequence overlap!"

    def pad_list(seq_list):
        N = len(seq_list)
        mat = np.zeros((N, 48), dtype=np.int64)
        lens = []
        for i, s in enumerate(seq_list):
            mat[i, : len(s)] = s
            lens.append(len(s))
        return torch.tensor(mat, dtype=torch.long, device=device), lens

    ext_eval, ext_lens = pad_list(ext_eval_list)
    ext_ref, ext_ref_lens = pad_list(ext_ref_list)
    ext_masks = make_masks(ext_eval, exclude_unk_pad=True, lengths=ext_lens)

    def fp_of(ev_t: torch.Tensor, rf_t: torch.Tensor, ev_l: list[int], rf_l: list[int]) -> str:
        h = hashlib.sha256()
        h.update(ev_t.cpu().numpy().astype(np.int64).tobytes())
        h.update(rf_t.cpu().numpy().astype(np.int64).tobytes())
        h.update(np.asarray(ev_l, dtype=np.int64).tobytes())
        h.update(np.asarray(rf_l, dtype=np.int64).tobytes())
        return h.hexdigest()[:16]

    gen_eval_lens = [48] * gen_eval.shape[0]
    gen_ref_lens = [48] * gen_ref.shape[0]

    return {
        "generated": {
            "eval_ids": gen_eval, "ref_ids": gen_ref,
            "eval_lens": gen_eval_lens, "ref_lens": gen_ref_lens,
            "masks": gen_masks, "n_docs": 600,
            "dataset_fingerprint": fp_of(gen_eval, gen_ref, gen_eval_lens, gen_ref_lens),
            "n_eval_ref_overlap": len(set(map(tuple, gen_eval.cpu().tolist())) & set(map(tuple, gen_ref.cpu().tolist()))),
        },
        "external": {
            "eval_ids": ext_eval, "ref_ids": ext_ref,
            "eval_lens": ext_lens, "ref_lens": ext_ref_lens,
            "masks": ext_masks, "n_docs": 400,
            "poetry_commit": POETRY_COMMIT,
            "dataset_fingerprint": fp_of(ext_eval, ext_ref, ext_lens, ext_ref_lens),
            "n_eval_ref_overlap": 0,
        },
    }


def compute_masked_pos_mean(ref_act: torch.Tensor, ref_lens: list[int] | None) -> torch.Tensor:
    """Compute strictly padding-masked position-matched mean [1, T, D] from reference activations."""
    if ref_lens is None:
        return ref_act.mean(dim=0, keepdim=True)
    N_ref, T, _ = ref_act.shape
    pos_idx = torch.arange(T, device=ref_act.device).unsqueeze(0)
    lens_t = torch.tensor(ref_lens, device=ref_act.device, dtype=torch.long).unsqueeze(1)
    valid = (pos_idx < lens_t).unsqueeze(-1).to(ref_act.dtype)  # [N_ref, T, 1]
    cnt = valid.sum(dim=0, keepdim=True)                        # [1, T, 1]
    glob = (ref_act * valid).sum(dim=(0, 1), keepdim=True) / valid.sum().clamp(min=1.0)
    pos_m = (ref_act * valid).sum(dim=0, keepdim=True) / cnt.clamp(min=1.0)
    return torch.where(cnt > 0, pos_m, glob)


def make_length_matched_derangements(
    N: int, seeds: list[int], lengths: list[int] | None = None
) -> list[np.ndarray]:
    """Generate independent random donor indices (donor != self) with donor length >= target length."""
    if lengths is None or min(lengths) == max(lengths):
        return make_derangements(N, seeds)
    lens_arr = np.asarray(lengths, dtype=np.int64)
    perms = []
    for s in seeds:
        rng = np.random.default_rng(s)
        order = rng.permutation(N)
        chosen = np.empty(N, dtype=np.int64)
        for i in range(N):
            cands = order[(order != i) & (lens_arr[order] >= lens_arr[i])]
            if len(cands) == 0:
                cands = order[order != i]
            chosen[i] = int(cands[int(rng.integers(0, len(cands)))])
        perms.append(chosen)
    return perms


def doc_ratio_bootstrap(
    num_doc: np.ndarray,
    den_doc: np.ndarray,
    n_boot: int = 1000,
    seed: int = 30500,
) -> dict[str, float]:
    """Document-level cluster bootstrap for ratio-of-sums metric sum(num)/sum(den)."""
    pt = float(num_doc.sum() / max(1e-12, den_doc.sum()))
    rng = np.random.default_rng(seed)
    N = num_doc.shape[0]
    idx = rng.integers(0, N, size=(n_boot, N))
    b_vals = num_doc[idx].sum(axis=1) / np.maximum(1e-12, den_doc[idx].sum(axis=1))
    return {
        "mean": round(pt, 5),
        "ci95_lo": round(float(np.percentile(b_vals, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(b_vals, 97.5)), 5),
        "se": round(float(np.std(b_vals)), 5),
    }


def doc_comp_ratio_bootstrap(
    resp_doc: np.ndarray,
    denom_doc: np.ndarray,
    cnt_doc: np.ndarray,
    min_abs_denom: float,
    n_boot: int = 1000,
    seed: int = 30501,
) -> dict[str, float | bool | None]:
    """Document-level bootstrap for compensation ratio = mean(resp)/mean(denom); suppresses unstable denominators."""
    den_mean = float(denom_doc.sum() / max(1e-12, cnt_doc.sum()))
    if abs(den_mean) < min_abs_denom:
        return {"ratio": None, "ci95_lo": None, "ci95_hi": None, "suppressed": True, "denom_mean": round(den_mean, 5)}
    rng = np.random.default_rng(seed)
    N = resp_doc.shape[0]
    idx = rng.integers(0, N, size=(n_boot, N))
    r_num = resp_doc[idx].sum(axis=1)
    r_den = denom_doc[idx].sum(axis=1)
    # Also suppress if >5% of bootstrap denominators approach zero or flip sign
    if np.mean(np.abs(r_den / np.maximum(1e-12, cnt_doc[idx].sum(axis=1))) < min_abs_denom * 0.5) > 0.05:
        return {"ratio": None, "ci95_lo": None, "ci95_hi": None, "suppressed": True, "denom_mean": round(den_mean, 5)}
    pt = float(resp_doc.sum() / denom_doc.sum())
    b_ratios = r_num / r_den
    return {
        "ratio": round(pt, 4),
        "ci95_lo": round(float(np.percentile(b_ratios, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(b_ratios, 97.5)), 4),
        "suppressed": False,
        "denom_mean": round(den_mean, 5),
    }


def make_derangements(N: int, seeds: list[int]) -> list[np.ndarray]:
    """Generate independent random permutations with no fixed points (donor != self)."""
    perms = []
    for s in seeds:
        rng = np.random.default_rng(s)
        p = rng.permutation(N)
        for i in range(N):
            if p[i] == i:
                j = (i + 1) % N
                p[i], p[j] = p[j], p[i]
        perms.append(p)
    return perms


@torch.no_grad()
def run_dataset_study(
    ds_name: str,
    ds: dict,
    m: SelfRepairDaughter,
    device: torch.device,
) -> dict:
    ids = ds["eval_ids"]      # [N, 48]
    ref_ids = ds["ref_ids"]   # [N_ref, 48]
    masks = ds["masks"]       # dict[subset -> bool [N, 47]]
    N, T = ids.shape
    tgt = ids[:, 1:]          # [N, 47]
    U_tgt = m.unembed[tgt]    # [N, 47, 128] — exact target unembed vector at every position!

    # Precompute clean pass on eval & disjoint ref (strictly padding-masked position-matched mean!)
    clean_out = m.forward_trace(ids, record=True)
    ref_out = m.forward_trace(ref_ids, record=True)

    pos_means = {c: compute_masked_pos_mean(ref_out["acts"][c], ds.get("ref_lens")) for c in UPSTREAM_COMPS}  # [1, 48, 128]
    clean_acts = clean_out["acts"]
    clean_rms = clean_out["rms"]
    clean_inv_rms = 1.0 / clean_rms["final"][:, :-1, :]  # [N, 47, 1]

    clean_nll = (-clean_out["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
    clean_ptr_lp = (
        (clean_out["log_probs"][:, :-1, :] - clean_out["lp_vocab_only"][:, :-1, :])
        .gather(-1, tgt.unsqueeze(-1))
        .squeeze(-1)
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    clean_ptr_cp = clean_out["p_copy_scattered"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)

    # Clean direct target-logit contribution for each residual-stream component: gamma_clean * <act, U_tgt>
    clean_direct_logit: dict[str, np.ndarray] = {}
    clean_act_norm: dict[str, np.ndarray] = {}
    for c in UPSTREAM_COMPS:
        act_t = clean_acts[c][:, :-1, :]  # [N, 47, 128]
        dl = ((act_t * U_tgt).sum(dim=-1) * clean_inv_rms.squeeze(-1)).cpu().numpy().astype(np.float64)
        clean_direct_logit[c] = dl
        clean_act_norm[c] = act_t.norm(dim=-1).cpu().numpy().astype(np.float64)

    donor_perms = make_length_matched_derangements(N, [30101, 30102, 30103], ds.get("eval_lens"))

    def build_upstream_target_act(u: str, mode: str, donor_idx: int = 0) -> torch.Tensor:
        if mode == "zero":
            return torch.zeros_like(clean_acts[u])
        if mode == "pos_mean":
            return pos_means[u].expand(N, -1, -1)
        if mode == "matched_replace":
            perm_t = torch.tensor(donor_perms[donor_idx], dtype=torch.long, device=device)
            return clean_acts[u][perm_t]
        raise ValueError(mode)

    def summarize_by_subset(per_tok_arr: np.ndarray, seed: int) -> dict[str, dict]:
        out_s = {}
        for sname in TOKEN_SUBSETS:
            msk = masks[sname]
            num_d = (per_tok_arr * msk).sum(axis=1)
            den_d = msk.sum(axis=1).astype(np.float64)
            out_s[sname] = doc_ratio_bootstrap(num_d, den_d, n_boot=1000, seed=seed)
        return out_s

    # ==================================================================
    # EXPERIMENTS A & B: EXHAUSTIVE 19-PAIR MAP x 3 INTERVENTION MODES x 4 TOKEN SUBSETS
    # ==================================================================
    exp_ab: dict[str, dict] = {}
    for mode in ("zero", "pos_mean", "matched_replace"):
        n_donors = 3 if mode == "matched_replace" else 1
        mode_res: dict[str, dict] = {"upstream_effects": {}, "pairs": {}}

        for u in UPSTREAM_COMPS:
            # Accumulate across donors (if matched_replace, average token-level arrays & also record donor std)
            u_dnll_donors = []
            u_dl_drop_donors = []
            pair_accum = {
                d: {"rel_norm": [], "rel_vec": [], "dl_raw": [], "dl_free": [], "clamp_dnll": [], "ptr_dcp": []}
                for d in CAUSAL_DOWNSTREAM[u]
            }

            for di in range(n_donors):
                u_abl = build_upstream_target_act(u, mode, di)
                out_u = m.forward_trace(ids, replace_acts={u: u_abl}, record=True)
                nll_u = (-out_u["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                u_dnll_donors.append(nll_u - clean_nll)
                # Direct target-logit removed by ablating u (positive = logit lost from u)
                u_abl_dl = (((u_abl[:, :-1, :] * U_tgt).sum(dim=-1)) * clean_inv_rms.squeeze(-1)).cpu().numpy().astype(np.float64)
                u_dl_drop_donors.append(clean_direct_logit[u] - u_abl_dl)

                inv_rms_u = 1.0 / out_u["rms"]["final"][:, :-1, :]  # [N, 47, 1]

                for d in CAUSAL_DOWNSTREAM[u]:
                    # Clamping pass: u ablated, d clamped to its exact clean activation!
                    out_clamp = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, record=False)
                    nll_clamp = (-out_clamp["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                    # Positive clamp_dnll = clamping d HURTS prediction => d was compensating!
                    pair_accum[d]["clamp_dnll"].append(nll_clamp - nll_u)

                    if d == "Pointer":
                        ptr_lp_u = (
                            (out_u["log_probs"][:, :-1, :] - out_u["lp_vocab_only"][:, :-1, :])
                            .gather(-1, tgt.unsqueeze(-1))
                            .squeeze(-1)
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                        ptr_cp_u = out_u["p_copy_scattered"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)
                        # Vector norm shift of lower-triangle pointer scores
                        tril = torch.ones(T, T, dtype=torch.bool, device=device).tril()
                        ps_c = torch.where(tril, clean_acts["Pointer"], torch.zeros_like(clean_acts["Pointer"]))[:, :-1, :]
                        ps_u = torch.where(tril, out_u["acts"]["Pointer"], torch.zeros_like(out_u["acts"]["Pointer"]))[:, :-1, :]
                        n_c = ps_c.norm(dim=-1).clamp(min=1e-8)
                        n_u = ps_u.norm(dim=-1)
                        pair_accum[d]["rel_norm"].append(((n_u - n_c) / n_c).cpu().numpy().astype(np.float64))
                        pair_accum[d]["rel_vec"].append(((ps_u - ps_c).norm(dim=-1) / n_c).cpu().numpy().astype(np.float64))
                        # For Pointer, log-prob contribution change serves as the target-score response!
                        pair_accum[d]["dl_raw"].append(ptr_lp_u - clean_ptr_lp)
                        pair_accum[d]["dl_free"].append(ptr_lp_u - clean_ptr_lp)
                        pair_accum[d]["ptr_dcp"].append(ptr_cp_u - clean_ptr_cp)
                    else:
                        d_clean_t = clean_acts[d][:, :-1, :]
                        d_u_t = out_u["acts"][d][:, :-1, :]
                        n_c = d_clean_t.norm(dim=-1).clamp(min=1e-8)
                        n_u = d_u_t.norm(dim=-1)
                        pair_accum[d]["rel_norm"].append(((n_u - n_c) / n_c).cpu().numpy().astype(np.float64))
                        pair_accum[d]["rel_vec"].append(((d_u_t - d_clean_t).norm(dim=-1) / n_c).cpu().numpy().astype(np.float64))
                        # Raw computational direct target-logit change (using CLEAN final RMSNorm!)
                        dl_raw = (((d_u_t - d_clean_t) * U_tgt).sum(dim=-1) * clean_inv_rms.squeeze(-1)).cpu().numpy().astype(np.float64)
                        # Free-RMSNorm direct target-logit change (includes final RMSNorm rescaling!)
                        dl_free = (((d_u_t * U_tgt).sum(dim=-1) * inv_rms_u.squeeze(-1)).cpu().numpy().astype(np.float64)) - clean_direct_logit[d]
                        pair_accum[d]["dl_raw"].append(dl_raw)
                        pair_accum[d]["dl_free"].append(dl_free)

            u_dnll_mean = np.mean(u_dnll_donors, axis=0)
            u_dl_drop_mean = np.mean(u_dl_drop_donors, axis=0)
            mode_res["upstream_effects"][u] = {
                "delta_nll": summarize_by_subset(u_dnll_mean, 30200),
                "upstream_logit_drop": summarize_by_subset(u_dl_drop_mean, 30201),
            }
            if n_donors > 1:
                # Donor-to-donor SD on overall NLL
                d_means = [float((arr * masks["all"]).sum() / masks["all"].sum()) for arr in u_dnll_donors]
                mode_res["upstream_effects"][u]["donor_nll_means"] = [round(x, 5) for x in d_means]
                mode_res["upstream_effects"][u]["donor_nll_std"] = round(float(np.std(d_means)), 5)

            for d in CAUSAL_DOWNSTREAM[u]:
                pkey = f"{u}->{d}"
                rn = np.mean(pair_accum[d]["rel_norm"], axis=0)
                rv = np.mean(pair_accum[d]["rel_vec"], axis=0)
                dr = np.mean(pair_accum[d]["dl_raw"], axis=0)
                df = np.mean(pair_accum[d]["dl_free"], axis=0)
                cd = np.mean(pair_accum[d]["clamp_dnll"], axis=0)

                by_sub = {}
                for sname in TOKEN_SUBSETS:
                    msk = masks[sname]
                    cnt_d = msk.sum(axis=1).astype(np.float64)
                    # Total damage if d were prevented from compensating = (nll_clamp - clean_nll) = u_dnll + clamp_dnll
                    clamped_total_dmg = (u_dnll_mean + cd)
                    entry = {
                        "rel_act_norm_change": doc_ratio_bootstrap((rn * msk).sum(axis=1), cnt_d, seed=30301),
                        "rel_act_vec_shift": doc_ratio_bootstrap((rv * msk).sum(axis=1), cnt_d, seed=30302),
                        "direct_logit_raw": doc_ratio_bootstrap((dr * msk).sum(axis=1), cnt_d, seed=30303),
                        "direct_logit_free_rms": doc_ratio_bootstrap((df * msk).sum(axis=1), cnt_d, seed=30304),
                        "clamp_delta_nll": doc_ratio_bootstrap((cd * msk).sum(axis=1), cnt_d, seed=30305),
                        "logit_comp_ratio_raw": doc_comp_ratio_bootstrap(
                            (dr * msk).sum(axis=1), (u_dl_drop_mean * msk).sum(axis=1), cnt_d, MIN_DENOM_LOGIT, seed=30306
                        ),
                        "nll_comp_ratio": doc_comp_ratio_bootstrap(
                            (cd * msk).sum(axis=1), (clamped_total_dmg * msk).sum(axis=1), cnt_d, MIN_DENOM_NLL, seed=30307
                        ),
                    }
                    if d == "Pointer":
                        dcp = np.mean(pair_accum[d]["ptr_dcp"], axis=0)
                        entry["delta_target_copy_prob"] = doc_ratio_bootstrap((dcp * msk).sum(axis=1), cnt_d, seed=30308)
                    if n_donors > 1:
                        c_donors = [float((arr * msk).sum() / max(1, msk.sum())) for arr in pair_accum[d]["clamp_dnll"]]
                        entry["clamp_donor_means"] = [round(x, 5) for x in c_donors]
                        entry["clamp_donor_std"] = round(float(np.std(c_donors)), 5)
                    by_sub[sname] = entry
                mode_res["pairs"][pkey] = by_sub

        exp_ab[mode] = mode_res

    # ==================================================================
    # EXPERIMENT C: COMPENSATION ISOLATION & NORMALIZATION CONTROLS
    # ==================================================================
    # Run on 8 key pairs (including L0H0->L1H0, L0H0->L0MLP, L0H0->Pointer, L0H1->L1H1, L0MLP->L1H0, L0MLP->L1MLP, L0MLP->Pointer, L1H0->Pointer)
    key_pairs_c = [
        ("L0H0", "L1H0"),
        ("L0H0", "L0MLP"),
        ("L0H0", "Pointer"),
        ("L0H1", "L1H1"),
        ("L0MLP", "L1H0"),
        ("L0MLP", "L1MLP"),
        ("L0MLP", "Pointer"),
        ("L1H0", "Pointer"),
    ]
    exp_c: dict[str, dict] = {}
    for mode in ("zero", "pos_mean", "matched_replace"):
        exp_c[mode] = {}
        for u, d in key_pairs_c:
            pkey = f"{u}->{d}"
            u_abl = build_upstream_target_act(u, mode, donor_idx=0)

            # 1. Free (standard)
            o_free = m.forward_trace(ids, replace_acts={u: u_abl}, record=True)
            o_free_cl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, record=False)
            # 2. Final RMSNorm frozen at clean denominator
            o_frms = m.forward_trace(ids, replace_acts={u: u_abl}, frozen_rms={"final": clean_rms["final"]}, record=True)
            o_frms_cl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, frozen_rms={"final": clean_rms["final"]}, record=False)
            # 3. ALL RMSNorms frozen at clean denominators (pure computational self-repair!)
            o_arms = m.forward_trace(ids, replace_acts={u: u_abl}, frozen_rms=clean_rms, record=True)
            o_arms_cl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, frozen_rms=clean_rms, record=False)

            # 4. Pure linear-logit nonlinear-softmax control:
            #    Apply ONLY u's direct clean-scaled logit change to clean logits (NO downstream changes, NO RMS change)
            u_delta_logit_full = ((u_abl - clean_acts[u]) / clean_rms["final"]) @ m.unembed.T
            z_only_u = clean_out["logits"] + u_delta_logit_full
            both_only_u = torch.cat([z_only_u, clean_acts["Pointer"]], dim=-1).softmax(dim=-1)
            pv_ou = both_only_u[..., : m.c["vocab"]]
            pc_ou = both_only_u[..., m.c["vocab"] :]
            cp_ou = torch.zeros_like(pv_ou).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), pc_ou)
            nll_only_u = (-(pv_ou + cp_ou).clamp(min=1e-30).log()[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

            def get_nll(o):
                return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

            n_free, n_fcl = get_nll(o_free), get_nll(o_free_cl)
            n_frms, n_frms_cl = get_nll(o_frms), get_nll(o_frms_cl)
            n_arms, n_arms_cl = get_nll(o_arms), get_nll(o_arms_cl)

            # Exact 3-way decomposition of downstream direct target-logit shift (for non-Pointer residual comps)
            decomp_by_sub = {}
            if d != "Pointer":
                inv_c = clean_inv_rms.squeeze(-1)                              # [N, 47]
                inv_a = (1.0 / o_free["rms"]["final"][:, :-1, :]).squeeze(-1)  # [N, 47]
                dc = clean_acts[d][:, :-1, :]
                da = o_free["acts"][d][:, :-1, :]
                dd = da - dc
                dot_c = (dc * U_tgt).sum(dim=-1)
                dot_dd = (dd * U_tgt).sum(dim=-1)
                term_comp = (inv_c * dot_dd).cpu().numpy().astype(np.float64)            # pure downstream computation
                term_rms = ((inv_a - inv_c) * dot_c).cpu().numpy().astype(np.float64)    # pure final-RMSNorm rescaling
                term_cross = ((inv_a - inv_c) * dot_dd).cpu().numpy().astype(np.float64) # interaction term
                # Also pure computation with ALL intermediate RMSNorms frozen!
                dd_arms = o_arms["acts"][d][:, :-1, :] - dc
                term_comp_allrms = (inv_c * (dd_arms * U_tgt).sum(dim=-1)).cpu().numpy().astype(np.float64)
            else:
                term_comp = term_rms = term_cross = term_comp_allrms = None

            sub_out = {}
            for sname in TOKEN_SUBSETS:
                msk = masks[sname]
                cnt_d = msk.sum(axis=1).astype(np.float64)
                item = {
                    "intact_nll": round(float((clean_nll * msk).sum() / max(1, msk.sum())), 5),
                    "linear_direct_u_only_delta_nll": doc_ratio_bootstrap(((nll_only_u - clean_nll) * msk).sum(axis=1), cnt_d, seed=30400),
                    "free_u_abl_delta_nll": doc_ratio_bootstrap(((n_free - clean_nll) * msk).sum(axis=1), cnt_d, seed=30401),
                    "free_clamp_extra_nll": doc_ratio_bootstrap(((n_fcl - n_free) * msk).sum(axis=1), cnt_d, seed=30402),
                    "final_rms_frozen_u_abl_delta_nll": doc_ratio_bootstrap(((n_frms - clean_nll) * msk).sum(axis=1), cnt_d, seed=30403),
                    "final_rms_frozen_clamp_extra_nll": doc_ratio_bootstrap(((n_frms_cl - n_frms) * msk).sum(axis=1), cnt_d, seed=30404),
                    "all_rms_frozen_u_abl_delta_nll": doc_ratio_bootstrap(((n_arms - clean_nll) * msk).sum(axis=1), cnt_d, seed=30405),
                    "all_rms_frozen_clamp_extra_nll": doc_ratio_bootstrap(((n_arms_cl - n_arms) * msk).sum(axis=1), cnt_d, seed=30406),
                }
                if term_comp is not None:
                    item["logit_decomp_active_comp"] = doc_ratio_bootstrap((term_comp * msk).sum(axis=1), cnt_d, seed=30407)
                    item["logit_decomp_passive_final_rms"] = doc_ratio_bootstrap((term_rms * msk).sum(axis=1), cnt_d, seed=30408)
                    item["logit_decomp_cross_term"] = doc_ratio_bootstrap((term_cross * msk).sum(axis=1), cnt_d, seed=30409)
                    item["logit_decomp_all_rms_frozen_comp"] = doc_ratio_bootstrap((term_comp_allrms * msk).sum(axis=1), cnt_d, seed=30410)
                sub_out[sname] = item
            exp_c[mode][pkey] = sub_out

    # ==================================================================
    # EXPERIMENT D: PARTIAL DAMAGE INTERPOLATION alpha in {0, 25, 50, 75, 100%}
    # ==================================================================
    key_pairs_d = [
        ("L0H0", "L1H0"),
        ("L0H0", "L0MLP"),
        ("L0H0", "Pointer"),
        ("L0MLP", "L1MLP"),
        ("L0MLP", "L1H0"),
        ("L1H0", "Pointer"),
    ]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    exp_d: dict[str, dict] = {}
    for mode in ("zero", "pos_mean", "matched_replace"):
        exp_d[mode] = {}
        for u, d in key_pairs_d:
            pkey = f"{u}->{d}"
            u_full_abl = build_upstream_target_act(u, mode, donor_idx=0)
            curve = []
            for a in alphas:
                u_interp = (1.0 - a) * clean_acts[u] + a * u_full_abl
                o_a = m.forward_trace(ids, replace_acts={u: u_interp}, record=True)
                o_acl = m.forward_trace(ids, replace_acts={u: u_interp, d: clean_acts[d]}, record=False)
                o_afrms = m.forward_trace(ids, replace_acts={u: u_interp}, frozen_rms={"final": clean_rms["final"]}, record=False)
                o_afrms_cl = m.forward_trace(ids, replace_acts={u: u_interp, d: clean_acts[d]}, frozen_rms={"final": clean_rms["final"]}, record=False)

                na = (-o_a["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                nacl = (-o_acl["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                na_f = (-o_afrms["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                nacl_f = (-o_afrms_cl["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

                if d != "Pointer":
                    dl_raw = (((o_a["acts"][d][:, :-1, :] - clean_acts[d][:, :-1, :]) * U_tgt).sum(dim=-1) * clean_inv_rms.squeeze(-1)).cpu().numpy().astype(np.float64)
                else:
                    ptr_lp_a = (
                        (o_a["log_probs"][:, :-1, :] - o_a["lp_vocab_only"][:, :-1, :])
                        .gather(-1, tgt.unsqueeze(-1))
                        .squeeze(-1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    dl_raw = ptr_lp_a - clean_ptr_lp

                step_d = {"alpha": a}
                for sname in ("all", "punct", "rep_content"):
                    msk = masks[sname]
                    cnt_d = msk.sum(axis=1).astype(np.float64)
                    step_d[sname] = {
                        "u_delta_nll": doc_ratio_bootstrap(((na - clean_nll) * msk).sum(axis=1), cnt_d, seed=30601),
                        "clamp_extra_nll": doc_ratio_bootstrap(((nacl - na) * msk).sum(axis=1), cnt_d, seed=30602),
                        "clamp_extra_nll_final_rms_frozen": doc_ratio_bootstrap(((nacl_f - na_f) * msk).sum(axis=1), cnt_d, seed=30603),
                        "direct_logit_raw": doc_ratio_bootstrap((dl_raw * msk).sum(axis=1), cnt_d, seed=30604),
                    }
                curve.append(step_d)
            exp_d[mode][pkey] = curve

    return {
        "n_docs": N,
        "dataset_fingerprint": ds.get("dataset_fingerprint"),
        "n_eval_ref_overlap": ds.get("n_eval_ref_overlap", 0),
        "poetry_commit": ds.get("poetry_commit"),
        "token_counts": {k: int(v.sum()) for k, v in masks.items()},
        "baseline_nll_by_subset": {
            k: round(float((clean_nll * v).sum() / max(1, v.sum())), 5) for k, v in masks.items()
        },
        "exp_AB_compensation_map": exp_ab,
        "exp_C_isolation_and_rms_controls": exp_c,
        "exp_D_partial_damage": exp_d,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = SelfRepairDaughter(device, dtype=torch.float32)
    datasets = build_datasets(m, device)

    results = {"elapsed_sec": 0.0, "min_denom_logit": MIN_DENOM_LOGIT, "min_denom_nll": MIN_DENOM_NLL}
    for ds_name in ("generated", "external"):
        print(f"Running Experiments A–D on {ds_name} dataset (n={datasets[ds_name]['n_docs']} docs)...")
        results[ds_name] = run_dataset_study(ds_name, datasets[ds_name], m, device)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = RES_DIR / "self_repair_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nComplete in {results['elapsed_sec']}s -> {out_path}")

    # Quick console digest of top clamping effects & normalization controls
    for ds_name in ("generated", "external"):
        print(f"\n================ {ds_name.upper()} (n={results[ds_name]['n_docs']}) ================")
        print("Token counts:", results[ds_name]["token_counts"])
        for mode in ("zero", "pos_mean", "matched_replace"):
            pairs = results[ds_name]["exp_AB_compensation_map"][mode]["pairs"]
            top_all = sorted(pairs.items(), key=lambda kv: kv[1]["all"]["clamp_delta_nll"]["mean"], reverse=True)[:5]
            top_pnc = sorted(pairs.items(), key=lambda kv: kv[1]["punct"]["clamp_delta_nll"]["mean"], reverse=True)[:5]
            bot_all = sorted(pairs.items(), key=lambda kv: kv[1]["all"]["clamp_delta_nll"]["mean"])[:3]
            print(f"  [{mode:15s}] TOP ALL clamp_dnll  :", [(k, round(v["all"]["clamp_delta_nll"]["mean"], 4), round(v["all"]["direct_logit_raw"]["mean"], 4)) for k, v in top_all])
            print(f"  [{mode:15s}] TOP PUNCT clamp_dnll:", [(k, round(v["punct"]["clamp_delta_nll"]["mean"], 4), round(v["punct"]["direct_logit_raw"]["mean"], 4)) for k, v in top_pnc])
            print(f"  [{mode:15s}] WORST ALL (cascade) :", [(k, round(v["all"]["clamp_delta_nll"]["mean"], 4)) for k, v in bot_all])


if __name__ == "__main__":
    main()
