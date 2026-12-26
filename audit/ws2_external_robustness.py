#!/usr/bin/env python3
"""Workstream 2 — External Corpus Unknown-Token (<unk> / ＊) Robustness Analysis.

Investigates whether mapping out-of-vocabulary characters to <unk> (id = 1, ＊)
distorts Daughter's external Chinese poetry evaluation in phase6c_cdn_and_external_corpus.py:
  1. Direct diagnostic of <unk> distortion mechanics (bias prior, P_copy leakage onto <unk>,
     spurious <unk>->X and <unk>-><unk> split-key bigram triggers, head attention leakage
     and entropy, and controlled synthetic <unk>-bigram probe).
  2. Treatment 1: Poem coverage threshold sweep (50%, 60%, 70%, 80%, 90%, 100%) across all
     5,394 external poems with selection-effect diagnostics (genre mix, length, punct ratio,
     repetition rate, frequency-rank profile).
  3. Treatment 2: Contiguous maximal fully in-vocabulary sequences (zero <unk> anywhere;
     min lengths >=8, >=12, >=16, >=24) + causal comparison against OOV-stripped and
     output-<unk>-masked variants of the exact phase6c 400-poem set + native Tang checks.
  4. Treatment 3: Clean-prefix target scoring across the full 5,394-poem corpus stratified
     by exact clean suffix length k = 0, >=1, >=2, >=4, >=8, >=16, and full-prefix clean
     (plus non-overlapping bins).
  5. Re-evaluation of ALL central mechanistic findings under each treatment with 1,000x
     poem/sequence-level cluster bootstrap 95% CIs:
       - Exact 2^7 = 128 Shapley values & pairwise interactions (Zero & Mean baselines)
       - Experiment A: 2x2 split-key induction isolation (Transformer vs Pointer shift)
       - Experiment B: 2x2 L0H0 <-> L1H0 conditional punctuation backup (Zero, Mean, Repl.)
       - Word-table vs Descriptor-projection punctuation ablation split
       - Rare-character copy-vs-vocab lift (High / Mid / Rare frequency tiers)
       - Head-level <unk> attention & copy leakage.
  6. Generates 3 publication-grade SVG figures under audit/figures/.

Audit invariants:
  - Strictly read-only on checkpoint
  - Never modifies any existing file in 
  - Writes only to audit/ws2_external_robustness.json and audit/figures/fig_ext_robustness_*.svg
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
DATA_DIR = ROOT / "data" / "external_poetry"
AUDIT_DIR = ROOT / "audit"
FIG_DIR = AUDIT_DIR / "figures"
JSON_OUT = AUDIT_DIR / "ws2_external_robustness.json"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(ROOT / "src"))
import daughter as dmod  # noqa: E402
from phase5_mechanistic import COMP_NAMES  # noqa: E402
from phase6a_stats_patching_shapley import build_shapley_weight_matrices  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_DAUGHTER  # noqa: E402

PUNCT_IDS = {2, 8, 18, 90}  # 。 ， ？ ！
SPECIAL_NON_CONTENT_IDS = {0, 1, 2, 6, 8, 17, 18, 90}  # ~ ＊ 。 \n ， space ？ ！
GENRE_ORDER = [
    "classical_tang_native_trad",
    "romantic_song_ci_trad_mapped",
    "romantic_huajianji_trad_mapped",
    "vernacular_yuanqu_trad_mapped",
]


class RobustnessDaughter:
    """Read-only GPU Daughter with shift toggling, component hooks, and attention recording."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        base = dmod.Daughter.load(str(SEED_DIR), dtype=dtype)
        self.W = {k: v.to(device=device, dtype=dtype) for k, v in base.W.items()}
        self.c = base.c
        self.vocab = base.vocab
        self.ch2id = base.id
        self.device = device
        self.dtype = dtype

        self.in_word = self.W["input.word"].T
        self.in_desc = (self.W["input.meaning"] @ self.W["descriptors"]).T
        self.out_word = self.W["output.word"].T
        self.out_desc = (self.W["output.meaning"] @ self.W["descriptors"]).T
        self.embed = self.in_word + self.in_desc
        self.unembed = self.out_word + self.out_desc

        b0 = self.W["bias"][0].detach().cpu().numpy()
        self.bias0 = b0
        self.rank_of = np.empty(384, dtype=np.int64)
        self.rank_of[np.argsort(b0)[::-1]] = np.arange(384)

    def _scores(self, x: torch.Tensor, name: str, index: int, use_shift: bool = True) -> torch.Tensor:
        T = x.shape[1]
        D = self.c["width"]
        half = D // 2
        q = x @ self.W[name + ".q"].T
        k = x @ self.W[name + ".k"].T
        if use_shift:
            k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
        s = (q @ k.transpose(1, 2)) / math.sqrt(D) + self.W[f"position.{index}"][:T, :T]
        tril = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        return s.masked_fill(~tril, float("-inf"))

    @torch.no_grad()
    def forward_full(
        self,
        ids: torch.Tensor,
        *,
        no_shift_heads: set[str] | None = None,
        disable: set[str] | None = None,
        replace_acts: dict[str, torch.Tensor] | None = None,
        embed_override: torch.Tensor | None = None,
        unembed_override: torch.Tensor | None = None,
        mask_unk_output: bool = False,
        record_comps: bool = False,
        record_attn: bool = False,
    ) -> dict[str, Any]:
        no_shift_heads = no_shift_heads or set()
        disable = disable or set()
        replace_acts = replace_acts or {}
        T = ids.shape[1]
        emb_mat = self.embed if embed_override is None else embed_override
        unemb_mat = self.unembed if unembed_override is None else unembed_override

        x = emb_mat[ids]
        comps: dict[str, torch.Tensor] = {}
        attns: dict[str, torch.Tensor] = {}

        for l in range(2):
            h = dmod.rms_norm(x)
            add = torch.zeros_like(x)
            for i in range(2):
                cname = f"L{l}H{i}"
                if cname in replace_acts:
                    ho = replace_acts[cname]
                elif cname in disable:
                    ho = torch.zeros_like(x)
                else:
                    n = f"layers.{l}.heads.{i}"
                    a = self._scores(h, n, i, use_shift=(cname not in no_shift_heads)).softmax(dim=-1)
                    if record_attn:
                        attns[cname] = a
                    ho = (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
                if record_comps:
                    comps[cname] = ho
                add = add + ho
            x = x + add

            mname = f"L{l}MLP"
            if mname in replace_acts:
                mo = replace_acts[mname]
            elif mname in disable:
                mo = torch.zeros_like(x)
            else:
                act = (dmod.rms_norm(x) @ self.W[f"layers.{l}.first"].T).relu()
                mo = act @ self.W[f"layers.{l}.second"].T
            if record_comps:
                comps[mname] = mo
            x = x + mo

        x_norm = dmod.rms_norm(x)
        logits = x_norm @ unemb_mat.T + self.W["bias"][:T]
        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        elif "Pointer" in disable:
            ptr_s = torch.full((ids.shape[0], T, T), float("-inf"), dtype=self.dtype, device=self.device)
        else:
            ptr_s = self._scores(x_norm, "pointer", 2, use_shift=("Pointer" not in no_shift_heads))
        if record_comps:
            comps["Pointer"] = ptr_s

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-30)

        if mask_unk_output:
            probs = probs.clone()
            probs[..., 1] = 0.0
            probs = (probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-30)

        out: dict[str, Any] = {
            "probs": probs,
            "log_probs": probs.log(),
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "ptr_s": ptr_s,
            "comps": comps,
        }
        if record_attn:
            out["attns"] = attns
        return out


# ==============================================================================
# CORPUS LOADING (exact mirror of phase6c_cdn_and_external_corpus.py)
# ==============================================================================

def load_external_corpora(ch2id: dict[str, int]) -> list[dict[str, Any]]:
    tang300 = json.loads((DATA_DIR / "tang300.json").read_text(encoding="utf-8"))
    tang0 = json.loads((DATA_DIR / "poet_tang_0.json").read_text(encoding="utf-8"))
    tang1 = json.loads((DATA_DIR / "poet_tang_1000.json").read_text(encoding="utf-8"))
    song300 = json.loads((DATA_DIR / "song300.json").read_text(encoding="utf-8"))
    song0 = json.loads((DATA_DIR / "ci_song_0.json").read_text(encoding="utf-8"))
    huajian = []
    for j in range(1, 6):
        huajian.extend(json.loads((DATA_DIR / f"huajianji_{j}.json").read_text(encoding="utf-8")))
    yuanqu = json.loads((DATA_DIR / "yuanqu.json").read_text(encoding="utf-8"))

    raw_corpora = [
        ("classical_tang_native_trad", tang300 + tang0 + tang1, False),
        ("romantic_song_ci_trad_mapped", song300 + song0, True),
        ("romantic_huajianji_trad_mapped", huajian, True),
        ("vernacular_yuanqu_trad_mapped", yuanqu[:1500], True),
    ]

    poems: list[dict[str, Any]] = []
    idx = 0
    for cname, items, do_conv in raw_corpora:
        for it in items:
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = "\n".join(paras).strip()
            if do_conv:
                txt = "".join(SIMP_TO_TRAD_DAUGHTER.get(ch, ch) for ch in txt)
            if len(txt) < 16:
                continue
            txt_clip = txt[:120]
            ids_clip = [0] + [ch2id.get(ch, 1) for ch in txt_clip]
            n_ch = len(txt_clip)
            n_in = sum(1 for tid in ids_clip[1:] if tid != 1)
            cov120 = n_in / n_ch

            ids48 = ids_clip[:48]
            n_in48 = sum(1 for tid in ids48[1:] if tid != 1)
            cov48 = n_in48 / max(1, len(ids48) - 1)

            ids_full = [ch2id.get(ch, 1) for ch in txt]
            poems.append(
                {
                    "poem_idx": idx,
                    "genre": cname,
                    "is_native_tang": (not do_conv),
                    "full_len": len(txt),
                    "clip_len": n_ch,
                    "ids_clip": ids_clip,
                    "ids48": ids48,
                    "ids_full": ids_full,
                    "cov120": cov120,
                    "cov48": cov48,
                }
            )
            idx += 1
    return poems


def reconstruct_phase6c_400(poems: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reproduce the EXACT 400-poem evaluation sample from phase6c_cdn_and_external_corpus.py."""
    eligible = [p for p in poems if p["cov120"] >= 0.50 and len(p["ids_clip"]) >= 24]
    # phase6c did: sel_all = [(g, s[:48]) for g, s in eligible_seqs if len(s) >= 24]
    # rng_ext = np.random.default_rng(10950); rng_ext.shuffle(sel_all); sel_eval = sel_all[:400]
    order = np.arange(len(eligible))
    rng_ext = np.random.default_rng(10950)
    rng_ext.shuffle(order)
    return [eligible[i] for i in order[: min(400, len(eligible))]]


def extract_contiguous_clean(poems: list[dict[str, Any]], min_len: int) -> list[dict[str, Any]]:
    """Extract all maximal contiguous zero-<unk> substrings of length >= min_len (prefixed with BOS=0)."""
    seqs: list[dict[str, Any]] = []
    for p in poems:
        cur: list[int] = []
        for tid in p["ids_full"]:
            if tid != 1:
                cur.append(tid)
            else:
                if len(cur) >= min_len:
                    seqs.append(
                        {
                            "poem_idx": p["poem_idx"],
                            "genre": p["genre"],
                            "is_native_tang": p["is_native_tang"],
                            "ids": [0] + cur[:47],  # cap at 48 total incl BOS
                            "raw_span_len": len(cur),
                        }
                    )
                cur = []
        if len(cur) >= min_len:
            seqs.append(
                {
                    "poem_idx": p["poem_idx"],
                    "genre": p["genre"],
                    "is_native_tang": p["is_native_tang"],
                    "ids": [0] + cur[:47],
                    "raw_span_len": len(cur),
                }
            )
    return seqs


# ==============================================================================
# BOOTSTRAP & DATASET PACKING UTILITIES
# ==============================================================================

def pack_sequences(
    items: list[dict[str, Any]],
    *,
    seq_key: str = "ids48",
    max_len: int = 48,
    strip_oov: bool = False,
) -> dict[str, Any]:
    """Pack variable-length token sequences into padded arrays with strict target masks."""
    n = len(items)
    t_max = min(max_len, max((len(it[seq_key]) for it in items), default=2))
    if strip_oov:
        stripped = []
        for it in items:
            s = [0] + [tid for tid in it["ids_clip"][1:] if tid != 1]
            stripped.append(s[:max_len])
        t_max = min(max_len, max((len(s) for s in stripped), default=2))
    else:
        stripped = [it[seq_key][:max_len] for it in items]

    ids = np.zeros((n, t_max), dtype=np.int64)
    tok_valid = np.zeros((n, t_max), dtype=bool)
    valid_tgt = np.zeros((n, t_max - 1), dtype=bool)
    punct_tgt = np.zeros((n, t_max - 1), dtype=bool)
    copy_tgt = np.zeros((n, t_max - 1), dtype=bool)
    content_copy_tgt = np.zeros((n, t_max - 1), dtype=bool)
    unk_tgt = np.zeros((n, t_max - 1), dtype=bool)
    lengths = np.zeros(n, dtype=np.int64)
    genres = [it["genre"] for it in items]

    for i, s in enumerate(stripped):
        L = len(s)
        lengths[i] = L
        ids[i, :L] = s
        tok_valid[i, :L] = True
        for t in range(L - 1):
            tgt = s[t + 1]
            if tgt == 1:
                unk_tgt[i, t] = True
            else:
                valid_tgt[i, t] = True
                if tgt in PUNCT_IDS:
                    punct_tgt[i, t] = True
                if tgt in s[: t + 1]:
                    copy_tgt[i, t] = True
                    if tgt not in SPECIAL_NON_CONTENT_IDS:
                        content_copy_tgt[i, t] = True

    return {
        "N": n,
        "T": t_max,
        "ids": ids,
        "tok_valid": tok_valid,
        "valid_tgt": valid_tgt,
        "punct_tgt": punct_tgt,
        "copy_tgt": copy_tgt,
        "content_copy_tgt": content_copy_tgt,
        "unk_tgt": unk_tgt,
        "lengths": lengths,
        "genres": genres,
    }


def ratio_bootstrap_ci(
    sums: np.ndarray,
    cnts: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster bootstrap 95% CI for ratio-of-means sum(sums)/sum(cnts) over poems/sequences."""
    tot_c = float(cnts.sum())
    if tot_c <= 0 or len(sums) == 0:
        return {"point": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    pt = float(sums.sum() / tot_c)
    if len(sums) < 2:
        return {"point": round(pt, 5), "ci95_lo": round(pt, 5), "ci95_hi": round(pt, 5)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    num = sums[idx].sum(axis=1)
    den = np.maximum(cnts[idx].sum(axis=1), 1e-12)
    vals = num / den
    return {
        "point": round(pt, 5),
        "ci95_lo": round(float(np.percentile(vals, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(vals, 97.5)), 5),
    }


def paired_ratio_diff_bootstrap_ci(
    sums_a: np.ndarray,
    sums_b: np.ndarray,
    cnts: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster bootstrap 95% CI for (sum_a - sum_b) / sum(cnts)."""
    return ratio_bootstrap_ci(sums_a - sums_b, cnts, n_boot=n_boot, seed=seed)


def selection_diagnostics(pack: dict[str, Any], rank_of: np.ndarray, bias0: np.ndarray) -> dict[str, Any]:
    """Compute comprehensive sample-size and selection-effect diagnostics for a packed dataset."""
    ids = pack["ids"]
    valid_tgt = pack["valid_tgt"]
    punct_tgt = pack["punct_tgt"]
    copy_tgt = pack["copy_tgt"]
    content_copy_tgt = pack["content_copy_tgt"]
    tok_valid = pack["tok_valid"]
    N = pack["N"]

    genre_counts = {g: 0 for g in GENRE_ORDER}
    for g in pack["genres"]:
        genre_counts[g] = genre_counts.get(g, 0) + 1
    tang_n = genre_counts["classical_tang_native_trad"]
    conv_n = N - tang_n

    # Context <unk> rate (excluding BOS position 0 and padding)
    ctx_mask = tok_valid[:, 1:]
    n_ctx_toks = int(ctx_mask.sum())
    n_ctx_unk = int(((ids[:, 1:] == 1) & ctx_mask).sum())

    n_valid = int(valid_tgt.sum())
    n_punct = int(punct_tgt.sum())
    n_rep = int(copy_tgt.sum())
    n_crep = int(content_copy_tgt.sum())

    # Frequency profile of in-vocab targets (excluding punctuation/specials for content profile, plus all in-vocab)
    tgts = ids[:, 1:]
    all_v_tgts = tgts[valid_tgt]
    content_mask = valid_tgt & (~np.isin(tgts, list(SPECIAL_NON_CONTENT_IDS)))
    ct_tgts = tgts[content_mask]

    if len(ct_tgts) > 0:
        ct_ranks = rank_of[ct_tgts]
        ct_bias = bias0[ct_tgts]
        tier_hi = float(np.mean(ct_ranks <= 50))
        tier_mid = float(np.mean((ct_ranks > 50) & (ct_ranks <= 200)))
        tier_rare = float(np.mean(ct_ranks > 200))
        mean_ct_rank = float(np.mean(ct_ranks))
        med_ct_rank = float(np.median(ct_ranks))
        mean_ct_bias = float(np.mean(ct_bias))
    else:
        tier_hi = tier_mid = tier_rare = mean_ct_rank = med_ct_rank = mean_ct_bias = 0.0

    return {
        "n_sequences": N,
        "n_native_tang": tang_n,
        "n_converted": conv_n,
        "tang_share": round(tang_n / max(1, N), 4),
        "genre_counts": genre_counts,
        "mean_seq_len_incl_bos": round(float(pack["lengths"].mean()), 2) if N > 0 else 0.0,
        "ctx_unk_rate": round(n_ctx_unk / max(1, n_ctx_toks), 4),
        "n_invocab_targets": n_valid,
        "n_punct_targets": n_punct,
        "n_repeat_targets": n_rep,
        "n_content_repeat_targets": n_crep,
        "punct_ratio": round(n_punct / max(1, n_valid), 4),
        "repeat_rate": round(n_rep / max(1, n_valid), 4),
        "content_repeat_rate": round(n_crep / max(1, int(content_mask.sum())), 4),
        "mean_all_target_bias_rank": round(float(rank_of[all_v_tgts].mean()), 2) if len(all_v_tgts) else 0.0,
        "mean_content_bias_rank": round(mean_ct_rank, 2),
        "median_content_bias_rank": round(med_ct_rank, 1),
        "mean_content_bias": round(mean_ct_bias, 4),
        "content_freq_tier_shares": {
            "high_0_50": round(tier_hi, 4),
            "mid_51_200": round(tier_mid, 4),
            "rare_201_383": round(tier_rare, 4),
        },
    }


# ==============================================================================
# BATCHED FULL MECHANISTIC SUITE ON ANY PACKED DATASET
# ==============================================================================

def run_mechanistic_suite(
    m: RobustnessDaughter,
    pack: dict[str, Any],
    *,
    label: str,
    batch_size: int = 512,
    mask_unk_output: bool = False,
    run_shapley: bool = True,
    n_boot: int = 1000,
    seed_base: int = 30000,
    use_unmasked_phase6c_means: bool = False,
) -> dict[str, Any]:
    """Run all central mechanistic evaluations + <unk> attention/copy leakage with bootstrap 95% CIs."""
    t0 = time.perf_counter()
    N = pack["N"]
    T = pack["T"]
    ids_np = pack["ids"]
    tok_valid_np = pack["tok_valid"]
    valid_tgt_np = pack["valid_tgt"]
    punct_tgt_np = pack["punct_tgt"]
    copy_tgt_np = pack["copy_tgt"]
    ccopy_tgt_np = pack["content_copy_tgt"]

    sel_diag = selection_diagnostics(pack, m.rank_of, m.bias0)
    if N == 0 or int(valid_tgt_np.sum()) == 0:
        return {"label": label, "selection": sel_diag, "skipped": True}

    ids_t = torch.tensor(ids_np, dtype=torch.long, device=m.device)
    tgt_t = ids_t[:, 1:]
    valid_cnts = valid_tgt_np.sum(axis=1).astype(np.float64)
    punct_cnts = punct_tgt_np.sum(axis=1).astype(np.float64)
    copy_cnts = copy_tgt_np.sum(axis=1).astype(np.float64)
    ccopy_cnts = ccopy_tgt_np.sum(axis=1).astype(np.float64)

    # 1. Baseline pass: record components, attentions, NLL, copy leakage, rare-char probs
    base_nll = np.zeros((N, T - 1), dtype=np.float64)
    p_copy_total_mat = np.zeros((N, T - 1), dtype=np.float64)
    p_copy_on_unk_mat = np.zeros((N, T - 1), dtype=np.float64)
    p_copy_on_valid_mat = np.zeros((N, T - 1), dtype=np.float64)
    p_vocab_unk_mat = np.zeros((N, T - 1), dtype=np.float64)
    p_total_unk_mat = np.zeros((N, T - 1), dtype=np.float64)

    head_names = ["L0H0", "L0H1", "L1H0", "L1H1"]
    attn_unk_mass = {h: np.zeros((N, T - 1), dtype=np.float64) for h in head_names}
    attn_entropy = {h: np.zeros((N, T - 1), dtype=np.float64) for h in head_names}
    ptr_norm_unk_mass = np.zeros((N, T - 1), dtype=np.float64)

    # For mean activations & matched replacement
    comp_sum_pos = {k: torch.zeros((T, 128), dtype=torch.float64, device=m.device) for k in COMP_NAMES if k != "Pointer"}
    pos_counts = torch.tensor(tok_valid_np.sum(axis=0), dtype=torch.float64, device=m.device).clamp(min=1.0).unsqueeze(-1)
    comp_global_sum = {k: torch.zeros((128,), dtype=torch.float64, device=m.device) for k in COMP_NAMES if k != "Pointer"}
    total_valid_toks = float(tok_valid_np.sum())

    # Store L0H0 and L1H0 activations on CPU (or GPU if N<=3000) for exact matched-replacement Exp B
    saved_l0h0 = torch.empty((N, T, 128), dtype=torch.float32, device=m.device)
    saved_l1h0 = torch.empty((N, T, 128), dtype=torch.float32, device=m.device)

    # Rare-char repeat per-poem accumulators
    tier_names = ["high_rank_0_50", "mid_rank_51_200", "rare_rank_201_383"]
    tier_pc_sums = {tn: np.zeros(N, dtype=np.float64) for tn in tier_names}
    tier_pv_sums = {tn: np.zeros(N, dtype=np.float64) for tn in tier_names}
    tier_cnts = {tn: np.zeros(N, dtype=np.float64) for tn in tier_names}

    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        cb = ids_t[s0:s1]
        tb = tgt_t[s0:s1]
        tv_b = torch.tensor(tok_valid_np[s0:s1], dtype=torch.float64, device=m.device).unsqueeze(-1)
        out = m.forward_full(cb, mask_unk_output=mask_unk_output, record_comps=True, record_attn=True)

        nll_b = (-out["log_probs"][:, :-1, :].gather(-1, tb.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        base_nll[s0:s1] = nll_b

        pc_b = out["p_copy"][:, :-1, :]  # [B, T-1, T]
        pv_b = out["p_vocab"][:, :-1, :]  # [B, T-1, 384]
        pr_b = out["probs"][:, :-1, :]
        is_unk_ctx = (cb == 1).unsqueeze(1).to(pc_b.dtype)  # [B, 1, T]

        pc_tot = pc_b.sum(dim=-1)
        pc_unk = (pc_b * is_unk_ctx).sum(dim=-1)
        p_copy_total_mat[s0:s1] = pc_tot.cpu().numpy()
        p_copy_on_unk_mat[s0:s1] = pc_unk.cpu().numpy()
        p_copy_on_valid_mat[s0:s1] = (pc_tot - pc_unk).cpu().numpy()
        p_vocab_unk_mat[s0:s1] = pv_b[:, :, 1].cpu().numpy()
        p_total_unk_mat[s0:s1] = pr_b[:, :, 1].cpu().numpy()

        pc_norm_unk = pc_unk / pc_tot.clamp(min=1e-12)
        ptr_norm_unk_mass[s0:s1] = pc_norm_unk.cpu().numpy()

        for h in head_names:
            a = out["attns"][h][:, :-1, :]  # [B, T-1, T]
            attn_unk_mass[h][s0:s1] = (a * is_unk_ctx).sum(dim=-1).cpu().numpy()
            ent = -(a * a.clamp(min=1e-30).log2()).sum(dim=-1)
            attn_entropy[h][s0:s1] = ent.cpu().numpy()

        saved_l0h0[s0:s1] = out["comps"]["L0H0"]
        saved_l1h0[s0:s1] = out["comps"]["L1H0"]
        for k in comp_sum_pos:
            c_act = out["comps"][k].to(torch.float64)
            if use_unmasked_phase6c_means:
                comp_sum_pos[k] += c_act.sum(dim=0)
                comp_global_sum[k] += c_act.sum(dim=(0, 1))
            else:
                comp_sum_pos[k] += (c_act * tv_b).sum(dim=0)
                comp_global_sum[k] += (c_act * tv_b).sum(dim=(0, 1))

        # Rare-char natural repeats (strictly non-special content repeats, exact same filter as phase6c D5)
        pc_np = pc_b.cpu().numpy()
        pv_np = pv_b.cpu().numpy()
        for bi in range(s1 - s0):
            gi = s0 + bi
            for t in range(T - 1):
                if not ccopy_tgt_np[gi, t]:
                    continue
                tgt = int(ids_np[gi, t + 1])
                rk = int(m.rank_of[tgt])
                pv_val = float(pv_np[bi, t, tgt])
                pc_val = float(pc_np[bi, t, : t + 1][ids_np[gi, : t + 1] == tgt].sum())
                if rk <= 50:
                    bk = "high_rank_0_50"
                elif rk <= 200:
                    bk = "mid_rank_51_200"
                else:
                    bk = "rare_rank_201_383"
                tier_pc_sums[bk][gi] += pc_val
                tier_pv_sums[bk][gi] += pv_val
                tier_cnts[bk][gi] += 1.0

    if use_unmasked_phase6c_means:
        pos_means = {k: (v / float(N)).to(torch.float32) for k, v in comp_sum_pos.items()}
        global_means = {k: pos_means[k].mean(dim=0, keepdim=True).unsqueeze(0) for k in comp_sum_pos}
    else:
        pos_means = {k: (v / pos_counts).to(torch.float32) for k, v in comp_sum_pos.items()}
        global_means = {
            k: (v / max(1.0, total_valid_toks)).to(torch.float32).view(1, 1, 128)
            for k, v in comp_global_sum.items()
        }

    # Baseline metrics with bootstrap CIs
    base_all_s = (base_nll * valid_tgt_np).sum(axis=1)
    base_pnc_s = (base_nll * punct_tgt_np).sum(axis=1)
    base_cpy_s = (base_nll * copy_tgt_np).sum(axis=1)
    base_ccpy_s = (base_nll * ccopy_tgt_np).sum(axis=1)

    baseline_metrics = {
        "nll_overall": ratio_bootstrap_ci(base_all_s, valid_cnts, n_boot, seed_base + 1),
        "nll_punct": ratio_bootstrap_ci(base_pnc_s, punct_cnts, n_boot, seed_base + 2),
        "nll_copy": ratio_bootstrap_ci(base_cpy_s, copy_cnts, n_boot, seed_base + 3),
        "nll_content_copy": ratio_bootstrap_ci(base_ccpy_s, ccopy_cnts, n_boot, seed_base + 4),
        "copy_mass_total": ratio_bootstrap_ci((p_copy_total_mat * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 5),
        "copy_mass_on_unk": ratio_bootstrap_ci((p_copy_on_unk_mat * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 6),
        "copy_mass_on_valid": ratio_bootstrap_ci((p_copy_on_valid_mat * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 7),
        "p_vocab_unk_at_valid_tgt": ratio_bootstrap_ci((p_vocab_unk_mat * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 8),
        "p_total_unk_at_valid_tgt": ratio_bootstrap_ci((p_total_unk_mat * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 9),
        "unk_share_of_copy_mass": ratio_bootstrap_ci((ptr_norm_unk_mass * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 10),
        "attn_unk_mass": {
            h: ratio_bootstrap_ci((attn_unk_mass[h] * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 11 + i)
            for i, h in enumerate(head_names)
        },
        "attn_entropy_bits": {
            h: ratio_bootstrap_ci((attn_entropy[h] * valid_tgt_np).sum(axis=1), valid_cnts, n_boot, seed_base + 20 + i)
            for i, h in enumerate(head_names)
        },
    }

    # Helper to run a batched forward and return NLL matrix + copy mass sum per poem
    def eval_nll_batched(**kwargs) -> tuple[np.ndarray, np.ndarray]:
        nll_out = np.zeros((N, T - 1), dtype=np.float64)
        cm_out = np.zeros((N, T - 1), dtype=np.float64)
        rep_full = kwargs.pop("replace_acts_full", None)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            cb = ids_t[s0:s1]
            tb = tgt_t[s0:s1]
            rep_b = None
            if rep_full is not None:
                rep_b = {k: v[s0:s1] if v.shape[0] == N else v.expand(s1 - s0, T, -1) for k, v in rep_full.items()}
            o = m.forward_full(cb, replace_acts=rep_b, mask_unk_output=mask_unk_output, **kwargs)
            nll_out[s0:s1] = (-o["log_probs"][:, :-1, :].gather(-1, tb.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
            cm_out[s0:s1] = o["p_copy"][:, :-1, :].sum(dim=-1).cpu().numpy()
        return nll_out, cm_out

    # 2. Exact 2^7 = 128 Shapley Lattice (Zero & Mean)
    shapley_res = {}
    if run_shapley:
        W_phi, W_int, pairs = build_shapley_weight_matrices(len(COMP_NAMES))
        idx_l0h0_l1h0 = pairs.index((0, 2))
        idx_l0h0_l0mlp = pairs.index((0, 4))

        for b_idx, btype in enumerate(("zero", "mean")):
            n_m = 1 << len(COMP_NAMES)
            all_s = np.zeros((n_m, N), dtype=np.float64)
            pnc_s = np.zeros((n_m, N), dtype=np.float64)
            cpy_s = np.zeros((n_m, N), dtype=np.float64)
            ccpy_s = np.zeros((n_m, N), dtype=np.float64)
            for mask in range(n_m):
                disabled = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
                if btype == "zero":
                    nll_m, _ = eval_nll_batched(disable=disabled)
                else:
                    dis = {"Pointer"} if "Pointer" in disabled else set()
                    rep = {c: global_means[c] for c in disabled if c != "Pointer"}
                    nll_m, _ = eval_nll_batched(disable=dis, replace_acts_full=rep)
                all_s[mask] = -(nll_m * valid_tgt_np).sum(axis=1)
                pnc_s[mask] = -(nll_m * punct_tgt_np).sum(axis=1)
                cpy_s[mask] = -(nll_m * copy_tgt_np).sum(axis=1)
                ccpy_s[mask] = -(nll_m * ccopy_tgt_np).sum(axis=1)

            rng_b = np.random.default_rng(seed_base + 100 + b_idx)
            b_idx_mat = rng_b.integers(0, N, size=(n_boot, N))
            b_out = {}
            for mname, s_mat, c_vec in [
                ("poem_neg_nll", all_s, valid_cnts),
                ("punct_neg_nll", pnc_s, punct_cnts),
                ("copy_neg_nll", cpy_s, copy_cnts),
                ("content_copy_neg_nll", ccpy_s, ccopy_cnts),
            ]:
                if float(c_vec.sum()) <= 0:
                    b_out[mname] = {"empty": True}
                    continue
                v_pt = s_mat.sum(axis=1) / c_vec.sum()
                denom_bt = np.maximum(c_vec[b_idx_mat].sum(axis=1, keepdims=True), 1e-12)
                v_bt = (s_mat[:, b_idx_mat].sum(axis=2).T) / denom_bt
                phi_pt = W_phi @ v_pt
                phi_bt = v_bt @ W_phi.T
                int_pt = W_int @ v_pt
                int_bt = v_bt @ W_int.T

                order_ranks = np.argsort(phi_pt)[::-1]
                rank_map = {COMP_NAMES[int(ci)]: int(r + 1) for r, ci in enumerate(order_ranks)}

                b_out[mname] = {
                    "shapley": {
                        COMP_NAMES[i]: {
                            "point": round(float(phi_pt[i]), 4),
                            "ci95_lo": round(float(np.percentile(phi_bt[:, i], 2.5)), 4),
                            "ci95_hi": round(float(np.percentile(phi_bt[:, i], 97.5)), 4),
                            "rank": rank_map[COMP_NAMES[i]],
                        }
                        for i in range(7)
                    },
                    "L0H0_L1H0_interaction": {
                        "point": round(float(int_pt[idx_l0h0_l1h0]), 4),
                        "ci95_lo": round(float(np.percentile(int_bt[:, idx_l0h0_l1h0], 2.5)), 4),
                        "ci95_hi": round(float(np.percentile(int_bt[:, idx_l0h0_l1h0], 97.5)), 4),
                    },
                    "L0H0_L0MLP_interaction": {
                        "point": round(float(int_pt[idx_l0h0_l0mlp]), 4),
                        "ci95_lo": round(float(np.percentile(int_bt[:, idx_l0h0_l0mlp], 2.5)), 4),
                        "ci95_hi": round(float(np.percentile(int_bt[:, idx_l0h0_l0mlp], 97.5)), 4),
                    },
                    "efficiency_err": float(abs(phi_pt.sum() - (v_pt[-1] - v_pt[0]))),
                }
            shapley_res[btype] = b_out

    # 3. Experiment A: 2x2 Split-Key Induction Isolation
    exp_a = {}
    split_sums = {}
    for ci, (cname, no_sh) in enumerate(
        [
            ("baseline", set()),
            ("A_no_tfm_shift", {"L0H0", "L0H1", "L1H0", "L1H1"}),
            ("B_no_ptr_shift", {"Pointer"}),
            ("C_no_both_shift", {"L0H0", "L0H1", "L1H0", "L1H1", "Pointer"}),
        ]
    ):
        if cname == "baseline":
            nll_c = base_nll
            cm_c = p_copy_total_mat
        else:
            nll_c, cm_c = eval_nll_batched(no_shift_heads=no_sh)
        s_all = (nll_c * valid_tgt_np).sum(axis=1)
        s_cpy = (nll_c * copy_tgt_np).sum(axis=1)
        s_ccpy = (nll_c * ccopy_tgt_np).sum(axis=1)
        s_cm = (cm_c * valid_tgt_np).sum(axis=1)
        split_sums[cname] = (s_all, s_cpy, s_ccpy)
        exp_a[cname] = {
            "nll": ratio_bootstrap_ci(s_all, valid_cnts, n_boot, seed_base + 200 + ci * 10),
            "delta_nll": paired_ratio_diff_bootstrap_ci(s_all, base_all_s, valid_cnts, n_boot, seed_base + 201 + ci * 10),
            "copy_nll": ratio_bootstrap_ci(s_cpy, copy_cnts, n_boot, seed_base + 202 + ci * 10),
            "delta_copy_nll": paired_ratio_diff_bootstrap_ci(s_cpy, base_cpy_s, copy_cnts, n_boot, seed_base + 203 + ci * 10),
            "delta_content_copy_nll": paired_ratio_diff_bootstrap_ci(s_ccpy, base_ccpy_s, ccopy_cnts, n_boot, seed_base + 204 + ci * 10),
            "copy_mass": ratio_bootstrap_ci(s_cm, valid_cnts, n_boot, seed_base + 205 + ci * 10),
        }
    # Pointer fraction of total split-key repeat collapse
    ptr_d = exp_a["B_no_ptr_shift"]["delta_copy_nll"]["point"]
    both_d = exp_a["C_no_both_shift"]["delta_copy_nll"]["point"]
    exp_a["ptr_share_of_copy_shift_collapse"] = round(ptr_d / both_d, 4) if abs(both_d) > 1e-6 else None

    # 4. Experiment B: 2x2 Conditional Punctuation Backup (L0H0 <-> L1H0; Zero, Mean, Replacement)
    exp_b = {}
    if float(punct_cnts.sum()) > 0:
        roll_l0h0 = torch.roll(saved_l0h0, shifts=1, dims=0)
        roll_l1h0 = torch.roll(saved_l1h0, shifts=1, dims=0)
        for mi, mode in enumerate(("zero", "mean", "matched_replace")):
            cfg_sums = {}
            for cfg, off in [("on_on", set()), ("off_on", {"L0H0"}), ("on_off", {"L1H0"}), ("off_off", {"L0H0", "L1H0"})]:
                if cfg == "on_on":
                    nll_c = base_nll
                elif mode == "zero":
                    nll_c, _ = eval_nll_batched(disable=off)
                elif mode == "mean":
                    rep = {c: pos_means[c].unsqueeze(0) for c in off}
                    nll_c, _ = eval_nll_batched(replace_acts_full=rep)
                else:
                    rep = {}
                    if "L0H0" in off:
                        rep["L0H0"] = roll_l0h0
                    if "L1H0" in off:
                        rep["L1H0"] = roll_l1h0
                    nll_c, _ = eval_nll_batched(replace_acts_full=rep)
                cfg_sums[cfg] = (nll_c * punct_tgt_np).sum(axis=1)

            dmg_on_s = cfg_sums["on_off"] - cfg_sums["on_on"]
            dmg_off_s = cfg_sums["off_off"] - cfg_sums["off_on"]
            sup_s = dmg_off_s - dmg_on_s

            # Per-poem superadditivity for Wilcoxon (over poems with >=1 punct target)
            has_p = punct_cnts > 0
            poem_sup = sup_s[has_p] / punct_cnts[has_p]
            if len(poem_sup) >= 6 and np.any(poem_sup != 0):
                _, pval = stats.wilcoxon(poem_sup, alternative="greater")
                pval = float(pval)
            else:
                pval = None

            d_on = ratio_bootstrap_ci(dmg_on_s, punct_cnts, n_boot, seed_base + 300 + mi * 10)
            d_off = ratio_bootstrap_ci(dmg_off_s, punct_cnts, n_boot, seed_base + 301 + mi * 10)
            sup_ci = ratio_bootstrap_ci(sup_s, punct_cnts, n_boot, seed_base + 302 + mi * 10)
            exp_b[mode] = {
                "punct_nll_on_on": round(float(cfg_sums["on_on"].sum() / punct_cnts.sum()), 4),
                "punct_nll_off_on": round(float(cfg_sums["off_on"].sum() / punct_cnts.sum()), 4),
                "punct_nll_on_off": round(float(cfg_sums["on_off"].sum() / punct_cnts.sum()), 4),
                "punct_nll_off_off": round(float(cfg_sums["off_off"].sum() / punct_cnts.sum()), 4),
                "L1H0_dmg_when_L0H0_ON": d_on,
                "L1H0_dmg_when_L0H0_OFF": d_off,
                "backup_superadditivity": sup_ci,
                "ratio_off_to_on": round(d_off["point"] / d_on["point"], 2) if abs(d_on["point"]) > 1e-6 else None,
                "wilcoxon_p_greater": pval,
                "n_poems_with_punct": int(has_p.sum()),
            }

    # 5. Word-Table vs Descriptor-Projection Punctuation Ablation Split
    exp_d4 = {}
    for di, (dmode, em, um) in enumerate(
        [
            ("no_both_desc", m.in_word, m.out_word),
            ("no_input_desc", m.in_word, m.unembed),
            ("no_output_desc", m.embed, m.out_word),
            ("no_both_word", m.in_desc, m.out_desc),
        ]
    ):
        nll_d, _ = eval_nll_batched(embed_override=em, unembed_override=um)
        s_all = (nll_d * valid_tgt_np).sum(axis=1)
        s_pnc = (nll_d * punct_tgt_np).sum(axis=1)
        exp_d4[dmode] = {
            "nll": ratio_bootstrap_ci(s_all, valid_cnts, n_boot, seed_base + 400 + di * 10),
            "delta_nll": paired_ratio_diff_bootstrap_ci(s_all, base_all_s, valid_cnts, n_boot, seed_base + 401 + di * 10),
            "delta_punct_nll": paired_ratio_diff_bootstrap_ci(s_pnc, base_pnc_s, punct_cnts, n_boot, seed_base + 402 + di * 10),
        }

    # 6. Rare-Character Copy-vs-Vocab Lift with Poem-Level Bootstrap 95% CIs
    exp_d5 = {}
    for ti, tn in enumerate(tier_names):
        c_vec = tier_cnts[tn]
        n_occ = int(c_vec.sum())
        if n_occ == 0:
            exp_d5[tn] = {"n_occurrences": 0}
            continue
        pc_ci = ratio_bootstrap_ci(tier_pc_sums[tn], c_vec, n_boot, seed_base + 500 + ti * 10)
        pv_ci = ratio_bootstrap_ci(tier_pv_sums[tn], c_vec, n_boot, seed_base + 501 + ti * 10)
        # Bootstrap ratio (sum pc / sum pv) directly at poem/sequence level
        rng_r = np.random.default_rng(seed_base + 502 + ti * 10)
        idx_r = rng_r.integers(0, N, size=(n_boot, N))
        pc_bt = tier_pc_sums[tn][idx_r].sum(axis=1)
        pv_bt = tier_pv_sums[tn][idx_r].sum(axis=1)
        valid_bt = pv_bt > 1e-12
        pt_ratio = float(tier_pc_sums[tn].sum() / max(tier_pv_sums[tn].sum(), 1e-12))
        if valid_bt.sum() >= 20:
            ratios = pc_bt[valid_bt] / pv_bt[valid_bt]
            r_lo = float(np.percentile(ratios, 2.5))
            r_hi = float(np.percentile(ratios, 97.5))
        else:
            r_lo = r_hi = pt_ratio
        exp_d5[tn] = {
            "n_occurrences": n_occ,
            "mean_copy_prob": pc_ci,
            "mean_vocab_prob": pv_ci,
            "copy_to_vocab_ratio": {
                "point": round(pt_ratio, 2),
                "ci95_lo": round(r_lo, 2),
                "ci95_hi": round(r_hi, 2),
            },
        }

    return {
        "label": label,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mask_unk_output": mask_unk_output,
        "selection": sel_diag,
        "baseline": baseline_metrics,
        "shapley": shapley_res,
        "exp_a_split_key": exp_a,
        "exp_b_punct_backup": exp_b,
        "exp_d4_desc_vs_word": exp_d4,
        "exp_d5_rare_char_copy": exp_d5,
    }


# ==============================================================================
# SECTION 1: DIRECT <unk> DISTORTION MECHANICS DIAGNOSTIC
# ==============================================================================

def run_unk_distortion_diagnostics(
    m: RobustnessDaughter,
    pack_400: dict[str, Any],
    batch_size: int = 256,
) -> dict[str, Any]:
    """Quantify exact <unk> bias prior, copy leakage, spurious <unk>-bigram triggers, and target/prefix effects."""
    t0 = time.perf_counter()
    # 1A. Static model properties of <unk> (id=1)
    p_bias = np.exp(m.bias0 - m.bias0.max())
    p_bias = p_bias / p_bias.sum()
    unk_rank = int(m.rank_of[1]) + 1  # 1-indexed
    emb_norms = m.embed.norm(dim=-1).cpu().numpy()
    in_word_norms = m.in_word.norm(dim=-1).cpu().numpy()
    in_desc_norms = m.in_desc.norm(dim=-1).cpu().numpy()
    unemb_norms = m.unembed.norm(dim=-1).cpu().numpy()

    static_unk = {
        "token_id": 1,
        "char": m.vocab[1],
        "bias_value": round(float(m.bias0[1]), 5),
        "bias_softmax_prob": round(float(p_bias[1]), 5),
        "minimal_integer_count_out_of_57714": round(float(p_bias[1] * 57714.0), 2),
        "bias_frequency_rank_1_to_384": unk_rank,
        "embed_norm_unk": round(float(emb_norms[1]), 4),
        "embed_norm_vocab_mean": round(float(emb_norms.mean()), 4),
        "in_word_norm_unk": round(float(in_word_norms[1]), 4),
        "in_desc_norm_unk": round(float(in_desc_norms[1]), 4),
        "unembed_norm_unk": round(float(unemb_norms[1]), 4),
        "unembed_norm_vocab_mean": round(float(unemb_norms.mean()), 4),
    }

    # 1B. Empirical analysis on the exact phase6c 400-poem set:
    #     - Per-(t, j) copy probability & pointer logit stratified by <unk> bigram trigger conditions (d >= 2)
    #     - Stratification of NLL, copy mass, entropy, single-component Zero/Mean ablations by:
    #       (a) x_t == <unk> vs x_t != <unk> (on in-vocab targets)
    #       (b) target y == <unk> vs y != <unk>
    ids_np = pack_400["ids"]
    N, T = pack_400["N"], pack_400["T"]
    tok_valid = pack_400["tok_valid"]
    valid_tgt = pack_400["valid_tgt"]
    unk_tgt = pack_400["unk_tgt"]
    ids_t = torch.tensor(ids_np, dtype=torch.long, device=m.device)
    tgt_t = ids_t[:, 1:]

    out_base = m.forward_full(ids_t, record_comps=True, record_attn=True)
    out_nosh = m.forward_full(ids_t, no_shift_heads={"Pointer"})

    pc_base = out_base["p_copy"].cpu().numpy()  # [N, T, T]
    ps_base = out_base["ptr_s"].cpu().numpy()
    pc_nosh = out_nosh["p_copy"].cpu().numpy()
    ps_nosh = out_nosh["ptr_s"].cpu().numpy()
    nll_base = (-out_base["log_probs"][:, :-1, :].gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
    pv_base = out_base["p_vocab"].cpu().numpy()
    pr_base = out_base["probs"].cpu().numpy()

    # Stratify (t, j) pairs for d = t - j >= 2 and j >= 1 (so x_{j-1} exists and is non-BOS or BOS)
    # Only include valid non-padded positions t <= L-2
    cats = [
        "genuine_invocab_bigram_match_copy_valid",      # x_t != 1, x_{j-1} == x_t, x_j != 1
        "genuine_invocab_bigram_match_copy_unk",        # x_t != 1, x_{j-1} == x_t, x_j == 1
        "spurious_unk_bigram_match_copy_valid",         # x_t == 1, x_{j-1} == 1, x_j != 1
        "spurious_unk_bigram_match_copy_unk",           # x_t == 1, x_{j-1} == 1, x_j == 1
        "mismatch_valid_query_copy_valid",              # x_t != 1, x_{j-1} != x_t, x_j != 1
        "mismatch_valid_query_copy_unk",                # x_t != 1, x_{j-1} != x_t, x_j == 1
        "mismatch_unk_query_copy_valid",                # x_t == 1, x_{j-1} != 1, x_j != 1
        "mismatch_unk_query_copy_unk",                  # x_t == 1, x_{j-1} != 1, x_j == 1
    ]
    cat_stats = {
        c: {"n": 0, "pc_base": 0.0, "ps_base": 0.0, "pc_nosh": 0.0, "ps_nosh": 0.0, "d_sum": 0.0, "hit_tgt": 0}
        for c in cats
    }
    # Also track total copy mass coming from spurious <unk> bigram matches vs genuine matches when x_t == <unk> vs x_t != <unk>
    spurious_mass_when_xt_unk = []
    total_mass_when_xt_unk = []
    unk_copy_mass_when_xt_unk = []
    unk_copy_mass_when_xt_valid = []
    total_mass_when_xt_valid = []
    spurious_wrong_char_mass = []

    for i in range(N):
        L = int(pack_400["lengths"][i])
        for t in range(2, L - 1):
            if not valid_tgt[i, t]:
                continue
            xt = int(ids_np[i, t])
            yt = int(ids_np[i, t + 1])
            tot_m = float(pc_base[i, t, : t + 1].sum())
            unk_m = float(pc_base[i, t, : t + 1][ids_np[i, : t + 1] == 1].sum())
            if xt == 1:
                total_mass_when_xt_unk.append(tot_m)
                unk_copy_mass_when_xt_unk.append(unk_m)
                spur_m = 0.0
                spur_wrong = 0.0
            else:
                total_mass_when_xt_valid.append(tot_m)
                unk_copy_mass_when_xt_valid.append(unk_m)
            for j in range(1, t - 1):  # d = t - j >= 2
                prev_j = int(ids_np[i, j - 1])
                xj = int(ids_np[i, j])
                d = t - j
                if xt != 1:
                    if prev_j == xt:
                        key = "genuine_invocab_bigram_match_copy_unk" if xj == 1 else "genuine_invocab_bigram_match_copy_valid"
                    else:
                        key = "mismatch_valid_query_copy_unk" if xj == 1 else "mismatch_valid_query_copy_valid"
                else:
                    if prev_j == 1:
                        key = "spurious_unk_bigram_match_copy_unk" if xj == 1 else "spurious_unk_bigram_match_copy_valid"
                        spur_m += float(pc_base[i, t, j])
                        if xj != yt:
                            spur_wrong += float(pc_base[i, t, j])
                    else:
                        key = "mismatch_unk_query_copy_unk" if xj == 1 else "mismatch_unk_query_copy_valid"
                cs = cat_stats[key]
                cs["n"] += 1
                cs["pc_base"] += float(pc_base[i, t, j])
                cs["ps_base"] += float(ps_base[i, t, j])
                cs["pc_nosh"] += float(pc_nosh[i, t, j])
                cs["ps_nosh"] += float(ps_nosh[i, t, j])
                cs["d_sum"] += float(d)
                if xj == yt:
                    cs["hit_tgt"] += 1
            if xt == 1:
                spurious_mass_when_xt_unk.append(spur_m)
                spurious_wrong_char_mass.append(spur_wrong)

    empirical_triggers = {}
    for c, cs in cat_stats.items():
        n = max(1, cs["n"])
        empirical_triggers[c] = {
            "n_pairs": cs["n"],
            "mean_dist": round(cs["d_sum"] / n, 2),
            "mean_p_copy_base": round(cs["pc_base"] / n, 6),
            "mean_ptr_logit_base": round(cs["ps_base"] / n, 4),
            "mean_p_copy_no_ptr_shift": round(cs["pc_nosh"] / n, 6),
            "mean_ptr_logit_no_ptr_shift": round(cs["ps_nosh"] / n, 4),
            "shift_ratio": round((cs["pc_base"] / n) / max(cs["pc_nosh"] / n, 1e-12), 2),
            "target_hit_rate": round(cs["hit_tgt"] / n, 4),
        }

    # 1C. Controlled Synthetic <unk>-Bigram Probe (exact distance control d = 2, 5, 16)
    rng = np.random.default_rng(31000)
    fillers = [m.ch2id[c] for c in "風雲山水的了也在來去春秋冬夏夜天" if c in m.ch2id]
    targets_80 = [int(i) for i in rng.choice(np.arange(15, 340), size=80, replace=False)]
    a_trig, c_mis = m.ch2id["的"], m.ch2id["不"]
    synth_probe = {}
    for d in (2, 5, 16):
        b_gen, b_spur_v, b_spur_u, b_mis_v, b_mis_u = [], [], [], [], []
        for ti, tgt in enumerate(targets_80):
            fl = [f for f in fillers if f not in (tgt, a_trig, c_mis)]
            pad = [fl[(ti + k) % len(fl)] for k in range(d - 1)]
            b_gen.append([0, a_trig, tgt] + pad + [a_trig])         # genuine A->B, query A
            b_spur_v.append([0, 1, tgt] + pad + [1])                # spurious <unk>->B, query <unk>
            b_spur_u.append([0, 1, 1] + pad + [1])                  # spurious <unk>-><unk>, query <unk>
            b_mis_v.append([0, c_mis, tgt] + pad + [a_trig])        # mismatch C->B, query A
            b_mis_u.append([0, c_mis, tgt] + pad + [1])             # mismatch C->B, query <unk>
        d_res = {}
        for pname, seqs in [
            ("genuine_A_to_B", b_gen),
            ("spurious_UNK_to_B", b_spur_v),
            ("spurious_UNK_to_UNK", b_spur_u),
            ("mismatch_C_to_B_query_A", b_mis_v),
            ("mismatch_C_to_B_query_UNK", b_mis_u),
        ]:
            t_in = torch.tensor(seqs, dtype=torch.long, device=m.device)
            ob = m.forward_full(t_in)
            on = m.forward_full(t_in, no_shift_heads={"Pointer"})
            # Copy prob placed specifically on position j=2 (the target slot right after trigger at j=1)
            pc_b_j = ob["p_copy"][:, -1, 2].cpu().numpy()
            pc_n_j = on["p_copy"][:, -1, 2].cpu().numpy()
            ps_b_j = ob["ptr_s"][:, -1, 2].cpu().numpy()
            ps_n_j = on["ptr_s"][:, -1, 2].cpu().numpy()
            d_res[pname] = {
                "mean_p_copy_base": round(float(pc_b_j.mean()), 6),
                "mean_p_copy_no_ptr_shift": round(float(pc_n_j.mean()), 6),
                "mean_ptr_logit_base": round(float(ps_b_j.mean()), 4),
                "mean_ptr_logit_no_ptr_shift": round(float(ps_n_j.mean()), 4),
            }
        # Compute lift ratios at this exact distance
        d_res["genuine_bigram_lift"] = round(
            d_res["genuine_A_to_B"]["mean_p_copy_base"] / max(d_res["mismatch_C_to_B_query_A"]["mean_p_copy_base"], 1e-12), 2
        )
        d_res["spurious_unk_to_B_lift"] = round(
            d_res["spurious_UNK_to_B"]["mean_p_copy_base"] / max(d_res["mismatch_C_to_B_query_UNK"]["mean_p_copy_base"], 1e-12), 2
        )
        d_res["spurious_unk_to_UNK_lift"] = round(
            d_res["spurious_UNK_to_UNK"]["mean_p_copy_base"] / max(d_res["mismatch_C_to_B_query_UNK"]["mean_p_copy_base"], 1e-12), 2
        )
        d_res["spurious_unk_to_B_lift_no_ptr_shift"] = round(
            d_res["spurious_UNK_to_B"]["mean_p_copy_no_ptr_shift"]
            / max(d_res["mismatch_C_to_B_query_UNK"]["mean_p_copy_no_ptr_shift"], 1e-12),
            2,
        )
        synth_probe[f"d={d}"] = d_res

    # 1D. Stratify NLL, copy mass, attention entropy, and single-component Zero/Mean ablations
    #     by (a) x_t == <unk> vs x_t != <unk> (on in-vocab targets) and (b) target y == <unk> vs y != <unk>
    tv_t = torch.tensor(tok_valid, dtype=torch.float64, device=m.device).unsqueeze(-1)
    gmeans = {
        k: ((out_base["comps"][k].to(torch.float64) * tv_t).sum(dim=(0, 1)) / max(1.0, float(tok_valid.sum())))
        .to(torch.float32)
        .view(1, 1, 128)
        for k in COMP_NAMES
        if k != "Pointer"
    }

    xt_is_unk = ids_np[:, :-1] == 1
    mask_prev_unk = valid_tgt & xt_is_unk
    mask_prev_valid = valid_tgt & (~xt_is_unk) & (np.arange(T - 1)[None, :] >= 1)
    mask_tgt_unk = unk_tgt

    strata = {
        "valid_tgt_after_unk": mask_prev_unk,
        "valid_tgt_after_invocab": mask_prev_valid,
        "unk_tgt_all": mask_tgt_unk,
        "valid_tgt_all": valid_tgt,
    }
    strata_summary = {}
    head_names = ["L0H0", "L0H1", "L1H0", "L1H1"]
    is_unk_ctx_np = (ids_np == 1)[:, None, :]
    attn_np = {h: out_base["attns"][h][:, :-1, :].cpu().numpy() for h in head_names}

    # Single-component Zero & Mean ablations
    single_zero_nll = {}
    single_mean_nll = {}
    for comp in COMP_NAMES:
        oz = m.forward_full(ids_t, disable={comp})
        single_zero_nll[comp] = (-oz["log_probs"][:, :-1, :].gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        if comp == "Pointer":
            single_mean_nll[comp] = single_zero_nll[comp]
        else:
            om = m.forward_full(ids_t, replace_acts={comp: gmeans[comp].expand(N, T, -1)})
            single_mean_nll[comp] = (-om["log_probs"][:, :-1, :].gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)).cpu().numpy()

    for sname, smask in strata.items():
        cnt = int(smask.sum())
        if cnt == 0:
            continue
        pc_tot = pc_base[:, :-1, :].sum(axis=-1)
        pc_unk = (pc_base[:, :-1, :] * is_unk_ctx_np).sum(axis=-1)
        ent_h = {}
        unk_att_h = {}
        for h in head_names:
            a = attn_np[h]
            ent = -(a * np.log2(np.clip(a, 1e-30, 1.0))).sum(axis=-1)
            ent_h[h] = round(float(ent[smask].mean()), 4)
            unk_att_h[h] = round(float((a * is_unk_ctx_np).sum(axis=-1)[smask].mean()), 4)
        strata_summary[sname] = {
            "n_targets": cnt,
            "punct_share": round(float((pack_400["punct_tgt"] & smask).sum() / cnt), 4),
            "baseline_nll": round(float(nll_base[smask].mean()), 4),
            "copy_mass_total": round(float(pc_tot[smask].mean()), 4),
            "copy_mass_on_unk": round(float(pc_unk[smask].mean()), 4),
            "p_vocab_unk": round(float(pv_base[:, :-1, 1][smask].mean()), 4),
            "p_total_unk": round(float(pr_base[:, :-1, 1][smask].mean()), 4),
            "attn_entropy_bits": ent_h,
            "attn_unk_mass": unk_att_h,
            "single_ablation_delta_nll_zero": {
                c: round(float((single_zero_nll[c][smask] - nll_base[smask]).mean()), 4) for c in COMP_NAMES
            },
            "single_ablation_delta_nll_mean": {
                c: round(float((single_mean_nll[c][smask] - nll_base[smask]).mean()), 4) for c in COMP_NAMES
            },
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "static_unk_properties": static_unk,
        "query_unk_copy_summary": {
            "when_xt_is_unk": {
                "n_positions": len(total_mass_when_xt_unk),
                "mean_total_copy_mass": round(float(np.mean(total_mass_when_xt_unk)), 4),
                "mean_copy_mass_on_unk_tokens": round(float(np.mean(unk_copy_mass_when_xt_unk)), 4),
                "mean_spurious_unk_bigram_copy_mass_d_ge_2": round(float(np.mean(spurious_mass_when_xt_unk)), 4),
                "mean_spurious_wrong_char_copy_mass_d_ge_2": round(float(np.mean(spurious_wrong_char_mass)), 4),
            },
            "when_xt_is_valid": {
                "n_positions": len(total_mass_when_xt_valid),
                "mean_total_copy_mass": round(float(np.mean(total_mass_when_xt_valid)), 4),
                "mean_copy_mass_on_unk_tokens": round(float(np.mean(unk_copy_mass_when_xt_valid)), 4),
            },
        },
        "empirical_bigram_trigger_matrix_d_ge_2": empirical_triggers,
        "synthetic_unk_bigram_probe": synth_probe,
        "target_and_prefix_stratification": strata_summary,
    }


# ==============================================================================
# SECTION 4: TREATMENT 3 — CLEAN-PREFIX STRATIFICATION ON FULL 5,394 POEMS
# ==============================================================================

def run_clean_prefix_stratification(
    m: RobustnessDaughter,
    poems: list[dict[str, Any]],
    *,
    batch_size: int = 512,
    n_boot: int = 1000,
    seed_base: int = 50000,
) -> dict[str, Any]:
    """Stratify all in-vocab targets across all 5,394 poems by exact clean preceding suffix length k."""
    t0 = time.perf_counter()
    pack = pack_sequences(poems, seq_key="ids48", max_len=48)
    N, T = pack["N"], pack["T"]
    ids_np = pack["ids"]
    tok_valid_np = pack["tok_valid"]
    valid_tgt_np = pack["valid_tgt"]
    punct_tgt_np = pack["punct_tgt"]
    copy_tgt_np = pack["copy_tgt"]
    ccopy_tgt_np = pack["content_copy_tgt"]

    # Compute exact clean suffix length k at each position t (for t >= 1, predicting ids[t+1])
    # k = 0 means x_t == <unk>; k >= 1 means x_t, ..., x_{t-k+1} are all != <unk> (excluding BOS at 0).
    clean_k = np.full((N, T - 1), -1, dtype=np.int64)
    full_prefix_clean = np.zeros((N, T - 1), dtype=bool)
    for i in range(N):
        L = int(pack["lengths"][i])
        run = 0
        seen_unk = False
        for t in range(1, L - 1):
            if ids_np[i, t] == 1:
                run = 0
                seen_unk = True
            else:
                run += 1
            clean_k[i, t] = run
            if not seen_unk:
                full_prefix_clean[i, t] = True

    # Define cumulative bins (requested in prompt) + disjoint bins (for clean monotonic visualization)
    bin_defs = [
        ("k=0", (clean_k == 0)),
        ("k>=1", (clean_k >= 1)),
        ("k>=2", (clean_k >= 2)),
        ("k>=4", (clean_k >= 4)),
        ("k>=8", (clean_k >= 8)),
        ("k>=16", (clean_k >= 16)),
        ("full_prefix_clean", full_prefix_clean),
        # Non-overlapping bins for monotonic diagnostics
        ("disjoint_k=1", (clean_k == 1)),
        ("disjoint_k=2_3", (clean_k >= 2) & (clean_k <= 3)),
        ("disjoint_k=4_7", (clean_k >= 4) & (clean_k <= 7)),
        ("disjoint_k=8_15", (clean_k >= 8) & (clean_k <= 15)),
    ]
    bin_masks = {bn: (valid_tgt_np & bm) for bn, bm in bin_defs}
    bin_pnc_masks = {bn: (punct_tgt_np & bm) for bn, bm in bin_defs}
    bin_cpy_masks = {bn: (copy_tgt_np & bm) for bn, bm in bin_defs}
    bin_ccpy_masks = {bn: (ccopy_tgt_np & bm) for bn, bm in bin_defs}

    ids_t = torch.tensor(ids_np, dtype=torch.long, device=m.device)
    tgt_t = ids_t[:, 1:]

    # Baseline pass: compute means, attentions, copy mass, rare-char probs
    base_nll = np.zeros((N, T - 1), dtype=np.float64)
    pc_tot = np.zeros((N, T - 1), dtype=np.float64)
    pc_unk = np.zeros((N, T - 1), dtype=np.float64)
    p_unk_tot = np.zeros((N, T - 1), dtype=np.float64)
    head_names = ["L0H0", "L0H1", "L1H0", "L1H1"]
    att_unk = {h: np.zeros((N, T - 1), dtype=np.float64) for h in head_names}
    att_ent = {h: np.zeros((N, T - 1), dtype=np.float64) for h in head_names}

    comp_sum_pos = {k: torch.zeros((T, 128), dtype=torch.float64, device=m.device) for k in COMP_NAMES if k != "Pointer"}
    pos_counts = torch.tensor(tok_valid_np.sum(axis=0), dtype=torch.float64, device=m.device).clamp(min=1.0).unsqueeze(-1)
    comp_global_sum = {k: torch.zeros((128,), dtype=torch.float64, device=m.device) for k in COMP_NAMES if k != "Pointer"}
    total_valid_toks = float(tok_valid_np.sum())

    # Store L0H0/L1H0 on CPU to save VRAM for N=5,394 (5394*48*128*4 = 132 MB each)
    saved_l0h0 = torch.empty((N, T, 128), dtype=torch.float32)
    saved_l1h0 = torch.empty((N, T, 128), dtype=torch.float32)

    tier_names = ["high_rank_0_50", "mid_rank_51_200", "rare_rank_201_383"]
    # Per-bin rare-char accumulators
    bin_rare = {
        bn: {tn: [np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)] for tn in tier_names}
        for bn, _ in bin_defs
    }

    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        cb = ids_t[s0:s1]
        tb = tgt_t[s0:s1]
        tv_b = torch.tensor(tok_valid_np[s0:s1], dtype=torch.float64, device=m.device).unsqueeze(-1)
        out = m.forward_full(cb, record_comps=True, record_attn=True)

        base_nll[s0:s1] = (-out["log_probs"][:, :-1, :].gather(-1, tb.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        pc_b = out["p_copy"][:, :-1, :]
        pv_b = out["p_vocab"][:, :-1, :]
        is_unk_ctx = (cb == 1).unsqueeze(1).to(pc_b.dtype)
        pc_tot[s0:s1] = pc_b.sum(dim=-1).cpu().numpy()
        pc_unk[s0:s1] = (pc_b * is_unk_ctx).sum(dim=-1).cpu().numpy()
        p_unk_tot[s0:s1] = out["probs"][:, :-1, 1].cpu().numpy()

        for h in head_names:
            a = out["attns"][h][:, :-1, :]
            att_unk[h][s0:s1] = (a * is_unk_ctx).sum(dim=-1).cpu().numpy()
            att_ent[h][s0:s1] = (-(a * a.clamp(min=1e-30).log2()).sum(dim=-1)).cpu().numpy()

        saved_l0h0[s0:s1] = out["comps"]["L0H0"].cpu()
        saved_l1h0[s0:s1] = out["comps"]["L1H0"].cpu()
        for k in comp_sum_pos:
            c_act = out["comps"][k].to(torch.float64)
            comp_sum_pos[k] += (c_act * tv_b).sum(dim=0)
            comp_global_sum[k] += (c_act * tv_b).sum(dim=(0, 1))

        # Rare-char per bin (vectorized extraction over ccopy positions)
        pc_np = pc_b.cpu().numpy()
        pv_np = pv_b.cpu().numpy()
        cc_idx = np.argwhere(ccopy_tgt_np[s0:s1])
        for bi, t in cc_idx:
            gi = s0 + int(bi)
            ti = int(t)
            tgt = int(ids_np[gi, ti + 1])
            rk = int(m.rank_of[tgt])
            bk = "high_rank_0_50" if rk <= 50 else ("mid_rank_51_200" if rk <= 200 else "rare_rank_201_383")
            pv_val = float(pv_np[bi, ti, tgt])
            pc_val = float(pc_np[bi, ti, : ti + 1][ids_np[gi, : ti + 1] == tgt].sum())
            for bn, _ in bin_defs:
                if bin_ccpy_masks[bn][gi, ti]:
                    bin_rare[bn][bk][0][gi] += pc_val
                    bin_rare[bn][bk][1][gi] += pv_val
                    bin_rare[bn][bk][2][gi] += 1.0

    pos_means = {k: (v / pos_counts).to(torch.float32) for k, v in comp_sum_pos.items()}
    global_means = {
        k: (v / max(1.0, total_valid_toks)).to(torch.float32).view(1, 1, 128)
        for k, v in comp_global_sum.items()
    }

    def eval_nll_all(**kwargs) -> np.ndarray:
        out_nll = np.zeros((N, T - 1), dtype=np.float64)
        rep_full = kwargs.pop("replace_acts_full", None)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            cb = ids_t[s0:s1]
            tb = tgt_t[s0:s1]
            rep_b = None
            if rep_full is not None:
                rep_b = {
                    k: (v[s0:s1].to(m.device) if v.shape[0] == N else v.expand(s1 - s0, T, -1))
                    for k, v in rep_full.items()
                }
            o = m.forward_full(cb, replace_acts=rep_b, **kwargs)
            out_nll[s0:s1] = (-o["log_probs"][:, :-1, :].gather(-1, tb.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        return out_nll

    # Run 128 coalitions (Zero & Mean) ONCE across all 5,394 poems, accumulating per-bin poem sums!
    W_phi, W_int, pairs = build_shapley_weight_matrices(len(COMP_NAMES))
    idx_l0h0_l1h0 = pairs.index((0, 2))
    primary_bins = ["k=0", "k>=1", "k>=2", "k>=4", "k>=8", "k>=16", "full_prefix_clean"]

    bin_cnts = {bn: bin_masks[bn].sum(axis=1).astype(np.float64) for bn, _ in bin_defs}
    bin_pnc_cnts = {bn: bin_pnc_masks[bn].sum(axis=1).astype(np.float64) for bn, _ in bin_defs}
    bin_cpy_cnts = {bn: bin_cpy_masks[bn].sum(axis=1).astype(np.float64) for bn, _ in bin_defs}

    shap_accum = {
        btype: {
            bn: {
                "all": np.zeros((128, N), dtype=np.float64),
                "pnc": np.zeros((128, N), dtype=np.float64),
                "cpy": np.zeros((128, N), dtype=np.float64),
            }
            for bn in primary_bins
        }
        for btype in ("zero", "mean")
    }

    for btype in ("zero", "mean"):
        for mask in range(128):
            disabled = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
            if btype == "zero":
                nll_m = eval_nll_all(disable=disabled)
            else:
                dis = {"Pointer"} if "Pointer" in disabled else set()
                rep = {c: global_means[c] for c in disabled if c != "Pointer"}
                nll_m = eval_nll_all(disable=dis, replace_acts_full=rep)
            for bn in primary_bins:
                shap_accum[btype][bn]["all"][mask] = -(nll_m * bin_masks[bn]).sum(axis=1)
                shap_accum[btype][bn]["pnc"][mask] = -(nll_m * bin_pnc_masks[bn]).sum(axis=1)
                shap_accum[btype][bn]["cpy"][mask] = -(nll_m * bin_cpy_masks[bn]).sum(axis=1)

    # Experiment A (split-key) across all bins
    nll_a_tfm = eval_nll_all(no_shift_heads={"L0H0", "L0H1", "L1H0", "L1H1"})
    nll_a_ptr = eval_nll_all(no_shift_heads={"Pointer"})
    nll_a_both = eval_nll_all(no_shift_heads={"L0H0", "L0H1", "L1H0", "L1H1", "Pointer"})

    # Experiment B (L0H0 <-> L1H0 backup) across all bins
    roll_l0 = torch.roll(saved_l0h0, shifts=1, dims=0)
    roll_l1 = torch.roll(saved_l1h0, shifts=1, dims=0)
    b_nlls = {}
    for mode in ("zero", "mean", "matched_replace"):
        b_nlls[mode] = {"on_on": base_nll}
        for cfg, off in [("off_on", {"L0H0"}), ("on_off", {"L1H0"}), ("off_off", {"L0H0", "L1H0"})]:
            if mode == "zero":
                b_nlls[mode][cfg] = eval_nll_all(disable=off)
            elif mode == "mean":
                b_nlls[mode][cfg] = eval_nll_all(replace_acts_full={c: pos_means[c].unsqueeze(0) for c in off})
            else:
                rep = {}
                if "L0H0" in off:
                    rep["L0H0"] = roll_l0
                if "L1H0" in off:
                    rep["L1H0"] = roll_l1
                b_nlls[mode][cfg] = eval_nll_all(replace_acts_full=rep)

    # Experiment D4 (desc vs word) across all bins
    d4_nlls = {
        "no_both_desc": eval_nll_all(embed_override=m.in_word, unembed_override=m.out_word),
        "no_both_word": eval_nll_all(embed_override=m.in_desc, unembed_override=m.out_desc),
    }

    # Assemble per-bin results with poem-level bootstrap 95% CIs
    bins_out = {}
    for bi_idx, (bn, _) in enumerate(bin_defs):
        bm = bin_masks[bn]
        pm = bin_pnc_masks[bn]
        cm = bin_cpy_masks[bn]
        cv = bin_cnts[bn]
        pv = bin_pnc_cnts[bn]
        cpv = bin_cpy_cnts[bn]
        n_tgt = int(cv.sum())
        n_pnc = int(pv.sum())
        n_cpy = int(cpv.sum())
        n_poems_contrib = int((cv > 0).sum())

        tgts_bin = ids_np[:, 1:][bm]
        mean_rk = float(m.rank_of[tgts_bin].mean()) if len(tgts_bin) else 0.0

        b_entry: dict[str, Any] = {
            "n_targets": n_tgt,
            "n_poems_contributing": n_poems_contrib,
            "n_punct": n_pnc,
            "n_repeats": n_cpy,
            "punct_ratio": round(n_pnc / max(1, n_tgt), 4),
            "repeat_rate": round(n_cpy / max(1, n_tgt), 4),
            "mean_target_bias_rank": round(mean_rk, 2),
            "baseline_nll": ratio_bootstrap_ci((base_nll * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 1),
            "baseline_punct_nll": ratio_bootstrap_ci((base_nll * pm).sum(axis=1), pv, n_boot, seed_base + bi_idx * 50 + 2),
            "baseline_copy_nll": ratio_bootstrap_ci((base_nll * cm).sum(axis=1), cpv, n_boot, seed_base + bi_idx * 50 + 3),
            "copy_mass_total": ratio_bootstrap_ci((pc_tot * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 4),
            "copy_mass_on_unk": ratio_bootstrap_ci((pc_unk * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 5),
            "p_total_unk": ratio_bootstrap_ci((p_unk_tot * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 6),
            "attn_unk_mass": {
                h: ratio_bootstrap_ci((att_unk[h] * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 10 + j)
                for j, h in enumerate(head_names)
            },
            "attn_entropy_bits": {
                h: ratio_bootstrap_ci((att_ent[h] * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 20 + j)
                for j, h in enumerate(head_names)
            },
            "exp_a_split_key": {
                "delta_nll_no_tfm": paired_ratio_diff_bootstrap_ci((nll_a_tfm * bm).sum(axis=1), (base_nll * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 30),
                "delta_nll_no_ptr": paired_ratio_diff_bootstrap_ci((nll_a_ptr * bm).sum(axis=1), (base_nll * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 31),
                "delta_nll_no_both": paired_ratio_diff_bootstrap_ci((nll_a_both * bm).sum(axis=1), (base_nll * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 32),
                "delta_copy_nll_no_tfm": paired_ratio_diff_bootstrap_ci((nll_a_tfm * cm).sum(axis=1), (base_nll * cm).sum(axis=1), cpv, n_boot, seed_base + bi_idx * 50 + 33),
                "delta_copy_nll_no_ptr": paired_ratio_diff_bootstrap_ci((nll_a_ptr * cm).sum(axis=1), (base_nll * cm).sum(axis=1), cpv, n_boot, seed_base + bi_idx * 50 + 34),
                "delta_copy_nll_no_both": paired_ratio_diff_bootstrap_ci((nll_a_both * cm).sum(axis=1), (base_nll * cm).sum(axis=1), cpv, n_boot, seed_base + bi_idx * 50 + 35),
            },
            "exp_b_punct_backup": {},
            "exp_d4_desc_vs_word": {
                dmode: {
                    "delta_nll": paired_ratio_diff_bootstrap_ci((dnll * bm).sum(axis=1), (base_nll * bm).sum(axis=1), cv, n_boot, seed_base + bi_idx * 50 + 40 + di),
                    "delta_punct_nll": paired_ratio_diff_bootstrap_ci((dnll * pm).sum(axis=1), (base_nll * pm).sum(axis=1), pv, n_boot, seed_base + bi_idx * 50 + 44 + di),
                }
                for di, (dmode, dnll) in enumerate(d4_nlls.items())
            },
            "exp_d5_rare_char_copy": {},
        }

        if n_pnc > 0:
            for mode in ("zero", "mean", "matched_replace"):
                s_oo = (b_nlls[mode]["on_on"] * pm).sum(axis=1)
                s_fo = (b_nlls[mode]["off_on"] * pm).sum(axis=1)
                s_of = (b_nlls[mode]["on_off"] * pm).sum(axis=1)
                s_ff = (b_nlls[mode]["off_off"] * pm).sum(axis=1)
                d_on = s_of - s_oo
                d_off = s_ff - s_fo
                sup = d_off - d_on
                b_entry["exp_b_punct_backup"][mode] = {
                    "L1H0_dmg_when_L0H0_ON": ratio_bootstrap_ci(d_on, pv, n_boot, seed_base + bi_idx * 50 + 46),
                    "L1H0_dmg_when_L0H0_OFF": ratio_bootstrap_ci(d_off, pv, n_boot, seed_base + bi_idx * 50 + 47),
                    "backup_superadditivity": ratio_bootstrap_ci(sup, pv, n_boot, seed_base + bi_idx * 50 + 48),
                }

        for tn in tier_names:
            pcs, pvs, cnts = bin_rare[bn][tn]
            n_occ = int(cnts.sum())
            if n_occ == 0:
                b_entry["exp_d5_rare_char_copy"][tn] = {"n_occurrences": 0}
            else:
                pt_ratio = float(pcs.sum() / max(pvs.sum(), 1e-12))
                b_entry["exp_d5_rare_char_copy"][tn] = {
                    "n_occurrences": n_occ,
                    "mean_copy_prob": round(float(pcs.sum() / n_occ), 5),
                    "mean_vocab_prob": round(float(pvs.sum() / n_occ), 5),
                    "copy_to_vocab_ratio": round(pt_ratio, 2),
                }

        # Shapley on primary bins (bootstrap over contributing poems for speed & numerical cleanliness!)
        if bn in primary_bins:
            b_entry["shapley"] = {}
            for btype in ("zero", "mean"):
                sh_b = {}
                for mkey, c_vec in [("all", cv), ("pnc", pv), ("cpy", cpv)]:
                    if float(c_vec.sum()) <= 0:
                        sh_b[mkey] = {"empty": True}
                        continue
                    active = c_vec > 0
                    s_act = shap_accum[btype][bn][mkey][:, active]
                    c_act = c_vec[active]
                    n_act = int(active.sum())
                    v_pt = s_act.sum(axis=1) / c_act.sum()
                    phi_pt = W_phi @ v_pt
                    int_pt = W_int @ v_pt
                    if n_act >= 2:
                        rng_b = np.random.default_rng(seed_base + bi_idx * 100 + (0 if btype == "zero" else 50))
                        idx_b = rng_b.integers(0, n_act, size=(n_boot, n_act))
                        v_bt = (s_act[:, idx_b].sum(axis=2).T) / np.maximum(c_act[idx_b].sum(axis=1, keepdims=True), 1e-12)
                        phi_bt = v_bt @ W_phi.T
                        int_bt = v_bt @ W_int.T
                    else:
                        phi_bt = phi_pt[None, :]
                        int_bt = int_pt[None, :]
                    order_r = np.argsort(phi_pt)[::-1]
                    rmap = {COMP_NAMES[int(ci)]: int(r + 1) for r, ci in enumerate(order_r)}
                    sh_b[mkey] = {
                        "shapley": {
                            COMP_NAMES[i]: {
                                "point": round(float(phi_pt[i]), 4),
                                "ci95_lo": round(float(np.percentile(phi_bt[:, i], 2.5)), 4),
                                "ci95_hi": round(float(np.percentile(phi_bt[:, i], 97.5)), 4),
                                "rank": rmap[COMP_NAMES[i]],
                            }
                            for i in range(7)
                        },
                        "L0H0_L1H0_interaction": {
                            "point": round(float(int_pt[idx_l0h0_l1h0]), 4),
                            "ci95_lo": round(float(np.percentile(int_bt[:, idx_l0h0_l1h0], 2.5)), 4),
                            "ci95_hi": round(float(np.percentile(int_bt[:, idx_l0h0_l1h0], 97.5)), 4),
                        },
                    }
                b_entry["shapley"][btype] = sh_b

        bins_out[bn] = b_entry

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_poems_scanned": N,
        "bins": bins_out,
    }


# ==============================================================================
# SVG FIGURE GENERATION (matching figures/fig*.svg publication style)
# ==============================================================================

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
BLUE = "#1d4ed8"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
PINK = "#be185d"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT = "#e2e8f0"
BG = "#ffffff"
PANEL = "#f8fafc"


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def svg_wrap(w: int, h: int, body: str, title: str = "") -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        f'<title>{esc(title)}</title>\n'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n'
        f'{body}\n</svg>\n'
    )


def svg_header(w: int, tag: str, title: str, subtitle: str) -> str:
    return (
        f'<text x="28" y="28" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.8">{esc(tag)}</text>\n'
        f'<text x="28" y="50" font-size="17.5" font-weight="700" fill="#0f172a">{esc(title)}</text>\n'
        f'<text x="28" y="68" font-size="11" fill="{MUTED}">{esc(subtitle)}</text>\n'
        f'<line x1="28" y1="78" x2="{w-28}" y2="78" stroke="{LIGHT}" stroke-width="1"/>\n'
    )


def generate_all_svgs(res: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_thresholds(res)
    make_fig_unk_mechanics(res)
    make_fig_shapley_comparison(res)


def make_fig_thresholds(res: dict[str, Any]) -> None:
    """Figure 1: Coverage Threshold Sweep (50%-100% + Contiguous Clean) — Sample Sizes, Selection Bias & Effect Sizes."""
    w, h = 1120, 560
    b = [
        svg_header(
            w,
            "ROBUSTNESS FIGURE 1 · COVERAGE THRESHOLD SWEEP & ZERO-<UNK> CONTIGUOUS SEQUENCES",
            "Sample Attrition, Selection Effects & Core Mechanistic Stability Across Vocabulary Thresholds",
            "5,394 public-domain Chinese poems (MIT chinese-poetry) | Error bars = 1,000x poem/sequence-level bootstrap 95% CIs",
        )
    ]

    # Panel A: Sample Attrition (50%->100%) + Tang Genre Shift
    ax, ay, aw, ah = 58, 114, 315, 190
    b.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">A. Poem Count &amp; Native Tang Share (50%–100%)</text>')
    sweep_counts = res["treatment1_coverage_sweep_counts"]["ge16_all_poems"]
    ths = ["50%", "60%", "70%", "80%", "90%", "100%"]
    max_log = math.log10(5500)
    def sy_cnt(c):
        return ay + ah if c <= 0 else ay + ah - (math.log10(c + 1) / max_log) * (ah - 24)
    for tick in [1, 10, 100, 1000]:
        gy = sy_cnt(tick)
        b.append(f'<line x1="{ax}" y1="{gy:.1f}" x2="{ax+aw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{ax-6}" y="{gy+3:.1f}" text-anchor="end" font-size="8.5" fill="{MUTED}">{tick:,}</text>')
    bw = 32
    for i, th in enumerate(ths):
        d = sweep_counts[th]
        tot, tang = d["total"], d["native_tang"]
        conv = tot - tang
        x0 = ax + 18 + i * 48
        if tot > 0:
            y_top = sy_cnt(tot)
            bar_h = (ay + ah) - y_top
            tang_h = bar_h * (tang / tot)
            b.append(f'<rect x="{x0}" y="{y_top:.1f}" width="{bw}" height="{bar_h:.1f}" rx="2" fill="{TEAL}" opacity="0.85"/>')
            b.append(f'<rect x="{x0}" y="{ay+ah-tang_h:.1f}" width="{bw}" height="{tang_h:.1f}" rx="2" fill="{BLUE}" opacity="0.9"/>')
            b.append(f'<text x="{x0+bw/2}" y="{y_top-4:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#0f172a">{tot:,}</text>')
        else:
            b.append(f'<text x="{x0+bw/2}" y="{ay+ah-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{RED}">0</text>')
        b.append(f'<text x="{x0+bw/2}" y="{ay+ah+13}" text-anchor="middle" font-size="8.5" fill="{SLATE}">{th}</text>')
        tsh = f"{int(round(100*tang/tot))}%" if tot > 0 else "—"
        b.append(f'<text x="{x0+bw/2}" y="{ay+ah+24}" text-anchor="middle" font-size="7.5" fill="{BLUE}">{tsh}</text>')
    b.append(f'<rect x="{ax+168}" y="{ay+8}" width="8" height="8" rx="1.5" fill="{BLUE}"/>')
    b.append(f'<text x="{ax+180}" y="{ay+15}" font-size="8" fill="#0f172a">Native Tang</text>')
    b.append(f'<rect x="{ax+240}" y="{ay+8}" width="8" height="8" rx="1.5" fill="{TEAL}"/>')
    b.append(f'<text x="{ax+252}" y="{ay+15}" font-size="8" fill="#0f172a">Converted</text>')
    b.append(f'<text x="{ax+aw/2}" y="{ay+ah+36}" text-anchor="middle" font-size="8.3" fill="{MUTED}">Bottom % = Native Tang share (rises 39% → 72% → 100%)</text>')

    # Panel B: Selection Bias Profile Across Treatments
    bx, by, bw_p, bh = 420, 114, 315, 190
    b.append(f'<rect x="{bx}" y="{by}" width="{bw_p}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{bx+bw_p/2}" y="{by-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">B. Selection Effects Across Treatments</text>')
    t_keys = [
        ("≥50%", res["treatments"]["cov_ge50_phase6c400"]),
        ("≥60%", res["treatments"]["cov_ge60"]),
        ("≥70%", res["treatments"]["cov_ge70"]),
        ("≥80%", res["treatments"]["cov_ge80"]),
        ("Strip", res["treatments"]["oov_stripped_400"]),
        ("Clean≥8", res["treatments"]["contig_ge8"]),
        ("Clean≥12", res["treatments"]["contig_ge12"]),
    ]
    # Plot 3 normalized curves: ctx_unk_rate (%), punct_ratio (%), rare_tier_share (%)
    xs_b = [bx + 24 + i * ((bw_p - 48) / (len(t_keys) - 1)) for i in range(len(t_keys))]
    def sy_pct(v): return by + bh - (v / 0.50) * (bh - 22)
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        gy = sy_pct(tick)
        b.append(f'<line x1="{bx}" y1="{gy:.1f}" x2="{bx+bw_p}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{bx-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8.2" fill="{MUTED}">{int(tick*100)}%</text>')
    series_b = [
        ("Context <unk> rate", [d["selection"]["ctx_unk_rate"] for _, d in t_keys], RED),
        ("Punctuation ratio", [d["selection"]["punct_ratio"] for _, d in t_keys], BLUE),
        ("Repeat target rate", [d["selection"]["repeat_rate"] for _, d in t_keys], PURPLE),
        ("Rare-char content share", [d["selection"]["content_freq_tier_shares"]["rare_201_383"] for _, d in t_keys], TEAL),
    ]
    for sname, vals, col in series_b:
        pts = " ".join(f"{xs_b[i]:.1f},{sy_pct(vals[i]):.1f}" for i in range(len(vals)))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        for i, v in enumerate(vals):
            b.append(f'<circle cx="{xs_b[i]:.1f}" cy="{sy_pct(v):.1f}" r="3" fill="{col}" stroke="#fff" stroke-width="0.8"/>')
    for i, (lbl, _) in enumerate(t_keys):
        b.append(f'<text x="{xs_b[i]:.1f}" y="{by+bh+13}" text-anchor="middle" font-size="8" fill="{SLATE}">{esc(lbl)}</text>')
    # Legend for Panel B
    for idx_l, (sname, _, col) in enumerate(series_b):
        lx = bx + 10 + (idx_l % 2) * 150
        ly = by + 11 + (idx_l // 2) * 13
        b.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+12}" y2="{ly}" stroke="{col}" stroke-width="2.2"/>')
        b.append(f'<text x="{lx+16}" y="{ly+3}" font-size="7.8" fill="#0f172a">{esc(sname)}</text>')

    # Panel C: Baseline NLL & Copy Mass Across Treatments
    cx, cy, cw, ch = 782, 114, 310, 190
    b.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{cx+cw/2}" y="{cy-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">C. Overall NLL &amp; Output-&lt;unk&gt; Leak (P_unk)</text>')
    xs_c = [cx + 24 + i * ((cw - 48) / (len(t_keys) - 1)) for i in range(len(t_keys))]
    def sy_nll(v): return cy + ch - ((v - 4.5) / 1.1) * (ch - 22)
    for tick in [4.6, 4.8, 5.0, 5.2, 5.4]:
        gy = sy_nll(tick)
        b.append(f'<line x1="{cx}" y1="{gy:.1f}" x2="{cx+cw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{cx-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8.2" fill="{MUTED}">{tick:.1f}</text>')
    nll_vals = [d["baseline"]["nll_overall"] for _, d in t_keys]
    pts_n = " ".join(f"{xs_c[i]:.1f},{sy_nll(v['point']):.1f}" for i, v in enumerate(nll_vals))
    b.append(f'<polyline points="{pts_n}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    for i, v in enumerate(nll_vals):
        b.append(f'<line x1="{xs_c[i]:.1f}" y1="{sy_nll(v["ci95_lo"]):.1f}" x2="{xs_c[i]:.1f}" y2="{sy_nll(v["ci95_hi"]):.1f}" stroke="{BLUE}" stroke-width="1.4"/>')
        b.append(f'<circle cx="{xs_c[i]:.1f}" cy="{sy_nll(v["point"]):.1f}" r="3.4" fill="{BLUE}" stroke="#fff" stroke-width="0.8"/>')
        dy_lbl = -8 if i not in (3, 6) else 13
        b.append(f'<text x="{xs_c[i]:.1f}" y="{sy_nll(v["point"])+dy_lbl:.1f}" text-anchor="middle" font-size="7.5" font-weight="600" fill="{BLUE}">{v["point"]:.2f}</text>')
        b.append(f'<text x="{xs_c[i]:.1f}" y="{cy+ch+13}" text-anchor="middle" font-size="8" fill="{SLATE}">{esc(t_keys[i][0])}</text>')
    # Also note masked-output NLL reference line
    m_nll = res["treatments"]["unk_masked_output_400"]["baseline"]["nll_overall"]["point"]
    ym = sy_nll(m_nll)
    b.append(f'<line x1="{cx}" y1="{ym:.1f}" x2="{cx+cw}" y2="{ym:.1f}" stroke="{TEAL}" stroke-dasharray="4 3" stroke-width="1.3"/>')
    b.append(f'<text x="{cx+cw-5}" y="{ym-4:.1f}" text-anchor="end" font-size="7.6" font-weight="600" fill="{TEAL}">Mask &lt;unk&gt; out = {m_nll:.2f}</text>')
    b.append(f'<text x="{cx+cw/2}" y="{cy+ch+26}" text-anchor="middle" font-size="8" fill="{MUTED}">Flat 4.94–5.00 on full poems; shorter Clean≥8/12 lack long context</text>')

    # Bottom Row: 3 Mechanistic Effect-Size Panels across all 7 treatments (with 95% CIs!)
    bot_y, bot_h = 358, 162
    panels_bot = [
        (
            "D. L0H0 ↔ L1H0 Punct Backup Super-Additivity (Mean)",
            58,
            315,
            [
                (lbl, d["exp_b_punct_backup"]["mean"]["backup_superadditivity"])
                for lbl, d in t_keys
            ],
            TEAL,
            0.0,
            0.34,
            "All 7 treatments > 0 (nats; strengthens to +0.21–0.26 w/o <unk>)",
        ),
        (
            "E. Split-Key Shift on Repeats (Pink=Ptr · Slate=Tfm)",
            420,
            315,
            [
                (lbl, d["exp_a_split_key"]["B_no_ptr_shift"]["delta_copy_nll"], d["exp_a_split_key"]["A_no_tfm_shift"]["delta_copy_nll"])
                for lbl, d in t_keys
            ],
            PINK,
            0.0,
            0.44,
            "Ptr dominates all regimes; Tfm rises on clean spans (51–58% Ptr)",
        ),
        (
            "F. Word vs. Descriptor Punct Ablation (Red=Word · Teal=Desc)",
            782,
            310,
            [
                (lbl, d["exp_d4_desc_vs_word"]["no_both_word"]["delta_punct_nll"], d["exp_d4_desc_vs_word"]["no_both_desc"]["delta_punct_nll"])
                for lbl, d in t_keys
            ],
            RED,
            -0.88,
            1.40,
            "Word > Desc in all 7 regimes, but 22x gap shrinks as <unk> drops",
        ),
    ]

    for p_idx, pinfo in enumerate(panels_bot):
        title_p, px, pw_p, items_p, col_p, vmin, vmax, foot = pinfo
        b.append(f'<rect x="{px}" y="{bot_y}" width="{pw_p}" height="{bot_h}" fill="{PANEL}" stroke="{LIGHT}"/>')
        b.append(f'<text x="{px+pw_p/2}" y="{bot_y-8}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">{esc(title_p)}</text>')
        def syp(v, v0=vmin, v1=vmax):
            return bot_y + bot_h - ((v - v0) / (v1 - v0)) * (bot_h - 18)
        y0 = syp(0.0)
        b.append(f'<line x1="{px}" y1="{y0:.1f}" x2="{px+pw_p}" y2="{y0:.1f}" stroke="#475569" stroke-width="1"/>')
        step = (vmax - vmin) / 4.0
        for k_t in range(5):
            tv = vmin + k_t * step
            gy = syp(tv)
            b.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw_p}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.7"/>')
            b.append(f'<text x="{px-5}" y="{gy+3:.1f}" text-anchor="end" font-size="7.8" fill="{MUTED}">{tv:+.2f}</text>')
        step_x = (pw_p - 24) / len(items_p)
        for i, it in enumerate(items_p):
            xc = px + 12 + (i + 0.5) * step_x
            if p_idx == 0:
                lbl, ci = it
                pt, lo, hi = ci["point"], ci["ci95_lo"], ci["ci95_hi"]
                yb0, yb1 = min(y0, syp(pt)), max(y0, syp(pt))
                b.append(f'<rect x="{xc-11:.1f}" y="{yb0:.1f}" width="22" height="{max(1.5, yb1-yb0):.1f}" rx="2" fill="{col_p}" opacity="0.86"/>')
                b.append(f'<line x1="{xc:.1f}" y1="{syp(lo):.1f}" x2="{xc:.1f}" y2="{syp(hi):.1f}" stroke="#0f172a" stroke-width="1.4"/>')
                b.append(f'<text x="{xc:.1f}" y="{min(yb0, syp(hi))-3:.1f}" text-anchor="middle" font-size="7.3" font-weight="600" fill="#0f172a">{pt:+.2f}</text>')
                b.append(f'<text x="{xc:.1f}" y="{bot_y+bot_h+12}" text-anchor="middle" font-size="7.8" fill="{SLATE}">{esc(lbl)}</text>')
            else:
                lbl, ci_1, ci_2 = it
                c1, c2 = (PINK, SLATE) if p_idx == 1 else (RED, TEAL)
                for ci_sub, dx, col_s in [(ci_1, -6, c1), (ci_2, 6, c2)]:
                    pt, lo, hi = ci_sub["point"], ci_sub["ci95_lo"], ci_sub["ci95_hi"]
                    yb0, yb1 = min(y0, syp(pt)), max(y0, syp(pt))
                    b.append(f'<rect x="{xc+dx-5:.1f}" y="{yb0:.1f}" width="10" height="{max(1.5, yb1-yb0):.1f}" rx="1.5" fill="{col_s}" opacity="0.88"/>')
                    b.append(f'<line x1="{xc+dx:.1f}" y1="{syp(lo):.1f}" x2="{xc+dx:.1f}" y2="{syp(hi):.1f}" stroke="#0f172a" stroke-width="1.2"/>')
                b.append(f'<text x="{xc:.1f}" y="{bot_y+bot_h+12}" text-anchor="middle" font-size="7.8" fill="{SLATE}">{esc(lbl)}</text>')
        b.append(f'<text x="{px+pw_p/2}" y="{bot_y+bot_h+26}" text-anchor="middle" font-size="7.8" fill="{MUTED}">{esc(foot)}</text>')

    (FIG_DIR / "fig_ext_robustness_thresholds.svg").write_text(
        svg_wrap(w, h, "".join(b), "External Robustness: Coverage Thresholds & Zero-<unk> Contiguous"),
        encoding="utf-8",
    )


def make_fig_unk_mechanics(res: dict[str, Any]) -> None:
    """Figure 2: <unk> Attention/Copy Leakage, Spurious Bigram Triggers & Clean-Prefix Stratification."""
    w, h = 1120, 540
    b = [
        svg_header(
            w,
            "ROBUSTNESS FIGURE 2 · <UNK> DISTORTION MECHANICS & CLEAN-PREFIX STRATIFICATION",
            "How Out-of-Vocabulary <unk> (＊) Leaks Copy/Attention Mass and Creates Spurious Split-Key Triggers",
            "Left/Center: Direct <unk> mechanism diagnostics on phase6c 400 poems & controlled probes | Right/Bottom: Full 5,394-poem clean-prefix sweep",
        )
    ]

    # Panel A: Head Attention & Copy Mass Falling onto <unk> vs Context Density
    ax, ay, aw, ah = 60, 114, 315, 185
    b.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">A. Attention / Copy Mass on &lt;unk&gt; vs. Density</text>')
    base400 = res["treatments"]["cov_ge50_phase6c400"]
    unk_dens = base400["selection"]["ctx_unk_rate"]
    bars_a = [
        ("L0H0", base400["baseline"]["attn_unk_mass"]["L0H0"]["point"], BLUE),
        ("L0H1", base400["baseline"]["attn_unk_mass"]["L0H1"]["point"], TEAL),
        ("L1H0", base400["baseline"]["attn_unk_mass"]["L1H0"]["point"], ORANGE),
        ("L1H1", base400["baseline"]["attn_unk_mass"]["L1H1"]["point"], PURPLE),
        ("Ptr Share", base400["baseline"]["unk_share_of_copy_mass"]["point"], RED),
    ]
    def sya(v): return ay + ah - (v / 0.55) * (ah - 20)
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        gy = sya(tick)
        b.append(f'<line x1="{ax}" y1="{gy:.1f}" x2="{ax+aw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{ax-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8.2" fill="{MUTED}">{int(tick*100)}%</text>')
    yd = sya(unk_dens)
    b.append(f'<line x1="{ax}" y1="{yd:.1f}" x2="{ax+aw}" y2="{yd:.1f}" stroke="#0f172a" stroke-dasharray="4 3" stroke-width="1.3"/>')
    b.append(f'<text x="{ax+aw-4}" y="{yd-4:.1f}" text-anchor="end" font-size="8" font-weight="700" fill="#0f172a">Context &lt;unk&gt; = {100*unk_dens:.1f}%</text>')
    for i, (lbl, val, col) in enumerate(bars_a):
        x0 = ax + 18 + i * 58
        yt = sya(val)
        b.append(f'<rect x="{x0}" y="{yt:.1f}" width="34" height="{(ay+ah)-yt:.1f}" rx="2" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{x0+17}" y="{yt-4:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#0f172a">{100*val:.1f}%</text>')
        b.append(f'<text x="{x0+17}" y="{ay+ah+13}" text-anchor="middle" font-size="8.4" fill="{SLATE}">{esc(lbl)}</text>')
    b.append(f'<text x="{ax+aw/2}" y="{ay+ah+26}" text-anchor="middle" font-size="7.9" fill="{MUTED}">29.5% of Pointer copy mass lands on &lt;unk&gt; (16.6% total P(&lt;unk&gt;))</text>')

    # Panel B: Synthetic Spurious <unk> Bigram Probe (d=5, Base vs No Ptr Shift)
    bx, by, bw, bh = 420, 114, 315, 185
    b.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{bx+bw/2}" y="{by-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">B. Synthetic Bigram Probe (d=5): Genuine vs. &lt;unk&gt;</text>')
    sp5 = res["section1_unk_mechanics"]["synthetic_unk_bigram_probe"]["d=5"]
    rows_b = [
        ("Genuine A→B", sp5["genuine_A_to_B"], BLUE),
        ("Spurious ＊→B", sp5["spurious_UNK_to_B"], RED),
        ("Spurious ＊→＊", sp5["spurious_UNK_to_UNK"], ORANGE),
        ("Mismatch (q=A)", sp5["mismatch_C_to_B_query_A"], MUTED),
        ("Mismatch (q=＊)", sp5["mismatch_C_to_B_query_UNK"], SLATE),
    ]
    max_p = max(max(r[1]["mean_p_copy_base"], r[1]["mean_p_copy_no_ptr_shift"]) for r in rows_b) * 1.25
    rh_b = (bh - 18) / len(rows_b)
    for i, (lbl, dd, col) in enumerate(rows_b):
        yt = by + 12 + i * rh_b
        b.append(f'<text x="{bx+88}" y="{yt+14}" text-anchor="end" font-size="8.3" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
        w1 = (dd["mean_p_copy_base"] / max(max_p, 1e-6)) * (bw - 150)
        w2 = (dd["mean_p_copy_no_ptr_shift"] / max(max_p, 1e-6)) * (bw - 150)
        b.append(f'<rect x="{bx+94}" y="{yt+2}" width="{max(1.5, w1):.1f}" height="10" rx="1.5" fill="{col}" opacity="0.9"/>')
        b.append(f'<text x="{bx+98+w1:.1f}" y="{yt+10}" font-size="7.7" font-weight="600" fill="#0f172a">{100*dd["mean_p_copy_base"]:.2f}%</text>')
        b.append(f'<rect x="{bx+94}" y="{yt+14}" width="{max(1.5, w2):.1f}" height="8" rx="1.5" fill="#94a3b8" opacity="0.8"/>')
        b.append(f'<text x="{bx+98+w2:.1f}" y="{yt+21}" font-size="7.2" fill="{MUTED}">{100*dd["mean_p_copy_no_ptr_shift"]:.2f}% (no shift)</text>')
    b.append(f'<text x="{bx+bw/2}" y="{by+bh+15}" text-anchor="middle" font-size="8.1" fill="{RED}" font-weight="600">Spurious ＊→B = {sp5["spurious_unk_to_B_lift"]:.1f}x lift (drops to {sp5["spurious_unk_to_B_lift_no_ptr_shift"]:.1f}x w/o Ptr shift)</text>')
    b.append(f'<text x="{bx+bw/2}" y="{by+bh+26}" text-anchor="middle" font-size="7.8" fill="{MUTED}">Empirically at k=0: 8.7% copy mass from spurious ＊→X (7.7% wrong)</text>')

    # Panel C: Clean-Prefix Stratification — NLL & P(<unk>) across k (Full 5,394 Poems)
    cx, cy, cw, ch = 782, 114, 310, 185
    b.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{cx+cw/2}" y="{cy-10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">C. Clean-Prefix Sweep (5,394 Poems): NLL vs. k</text>')
    cp = res["treatment3_clean_prefix"]["bins"]
    k_bins = ["k=0", "k>=1", "k>=2", "k>=4", "k>=8", "k>=16", "full_prefix_clean"]
    k_lbls = ["k=0", "≥1", "≥2", "≥4", "≥8", "≥16", "Full"]
    xs_k = [cx + 22 + i * ((cw - 44) / (len(k_bins) - 1)) for i in range(len(k_bins))]
    def sy_kn(v): return cy + ch - ((v - 4.1) / 2.0) * (ch - 20)
    for tick in [4.5, 5.0, 5.5, 6.0]:
        gy = sy_kn(tick)
        b.append(f'<line x1="{cx}" y1="{gy:.1f}" x2="{cx+cw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{cx-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8.2" fill="{MUTED}">{tick:.1f}</text>')
    pts_k = " ".join(f"{xs_k[i]:.1f},{sy_kn(cp[kb]['baseline_nll']['point']):.1f}" for i, kb in enumerate(k_bins))
    b.append(f'<polyline points="{pts_k}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    for i, kb in enumerate(k_bins):
        v = cp[kb]["baseline_nll"]
        b.append(f'<line x1="{xs_k[i]:.1f}" y1="{sy_kn(v["ci95_lo"]):.1f}" x2="{xs_k[i]:.1f}" y2="{sy_kn(v["ci95_hi"]):.1f}" stroke="{BLUE}" stroke-width="1.4"/>')
        b.append(f'<circle cx="{xs_k[i]:.1f}" cy="{sy_kn(v["point"]):.1f}" r="3.4" fill="{BLUE}" stroke="#fff" stroke-width="0.8"/>')
        dy_k = -8 if i != 1 else 13
        b.append(f'<text x="{xs_k[i]:.1f}" y="{sy_kn(v["point"])+dy_k:.1f}" text-anchor="middle" font-size="7.4" font-weight="600" fill="{BLUE}">{v["point"]:.2f}</text>')
        b.append(f'<text x="{xs_k[i]:.1f}" y="{cy+ch+13}" text-anchor="middle" font-size="8" fill="{SLATE}">{k_lbls[i]}</text>')
    b.append(f'<text x="{cx+cw/2}" y="{cy+ch+26}" text-anchor="middle" font-size="7.8" fill="{MUTED}">Full = poem start (only 6.3% punct, 3.8% repeats → higher NLL)</text>')

    # Bottom Row: Clean-Prefix Mechanistic Curves across k=0..Full
    by2, bh2 = 354, 152
    # D: L1H0 Punct Shapley Mean vs Zero across k
    dx, dw = 60, 480
    b.append(f'<rect x="{dx}" y="{by2}" width="{dw}" height="{bh2}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{dx+dw/2}" y="{by2-8}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">D. L1H0 Punctuation Shapley (Mean vs. Zero) Across Clean-Prefix Length k</text>')
    xs_d = [dx + 34 + i * ((dw - 68) / (len(k_bins) - 1)) for i in range(len(k_bins))]
    def syd(v): return by2 + bh2 - ((v + 0.25) / 1.45) * (bh2 - 18)
    b.append(f'<line x1="{dx}" y1="{syd(0):.1f}" x2="{dx+dw}" y2="{syd(0):.1f}" stroke="#475569" stroke-width="1"/>')
    for tick in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = syd(tick)
        b.append(f'<line x1="{dx}" y1="{gy:.1f}" x2="{dx+dw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.7"/>')
        b.append(f'<text x="{dx-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8" fill="{MUTED}">{tick:+.1f}</text>')
    for btype, col, lbl_l, dx_off in [("mean", BLUE, "L1H0 Mean Baseline", -3), ("zero", ORANGE, "L1H0 Zero Baseline", 3)]:
        pts = " ".join(f"{xs_d[i]+dx_off:.1f},{syd(cp[kb]['shapley'][btype]['pnc']['shapley']['L1H0']['point']):.1f}" for i, kb in enumerate(k_bins))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for i, kb in enumerate(k_bins):
            d_s = cp[kb]["shapley"][btype]["pnc"]["shapley"]["L1H0"]
            xx = xs_d[i] + dx_off
            b.append(f'<line x1="{xx:.1f}" y1="{syd(d_s["ci95_lo"]):.1f}" x2="{xx:.1f}" y2="{syd(d_s["ci95_hi"]):.1f}" stroke="{col}" stroke-width="1.4"/>')
            b.append(f'<circle cx="{xx:.1f}" cy="{syd(d_s["point"]):.1f}" r="3.4" fill="{col}" stroke="#fff" stroke-width="0.8"/>')
    for i, kl in enumerate(k_lbls):
        b.append(f'<text x="{xs_d[i]:.1f}" y="{by2+bh2+13}" text-anchor="middle" font-size="8.4" fill="{SLATE}">{kl}</text>')
    b.append(f'<rect x="{dx+14}" y="{by2+8}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{dx+27}" y="{by2+16}" font-size="8.4" fill="#0f172a">L1H0 Mean Baseline (95% CI)</text>')
    b.append(f'<rect x="{dx+180}" y="{by2+8}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{dx+193}" y="{by2+16}" font-size="8.4" fill="#0f172a">L1H0 Zero Baseline (95% CI)</text>')
    b.append(f'<text x="{dx+dw/2}" y="{by2+bh2+26}" text-anchor="middle" font-size="8" fill="{MUTED}">Wide 0.36–0.73 nat Mean–Zero gap persists at EVERY clean-prefix length</text>')

    # E: Pointer Shapley (Overall vs Repeats) & Copy Leakage on <unk> Across k
    ex, ew = 590, 502
    b.append(f'<rect x="{ex}" y="{by2}" width="{ew}" height="{bh2}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ex+ew/2}" y="{by2-8}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">E. Pointer Shapley (Repeats vs. Overall) &amp; Copy Mass on &lt;unk&gt; Across k</text>')
    xs_e = [ex + 34 + i * ((ew - 68) / (len(k_bins) - 1)) for i in range(len(k_bins))]
    def sye(v): return by2 + bh2 - ((v + 0.12) / 2.02) * (bh2 - 18)
    b.append(f'<line x1="{ex}" y1="{sye(0):.1f}" x2="{ex+ew}" y2="{sye(0):.1f}" stroke="#475569" stroke-width="1"/>')
    for tick in [0.0, 0.4, 0.8, 1.2, 1.6]:
        gy = sye(tick)
        b.append(f'<line x1="{ex}" y1="{gy:.1f}" x2="{ex+ew}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.7"/>')
        b.append(f'<text x="{ex-5}" y="{gy+3:.1f}" text-anchor="end" font-size="8" fill="{MUTED}">{tick:+.1f}</text>')
    for mkey, col, lbl_l, dx_off in [
        ("cpy", PINK, "Pointer Shapley (Repeats, Mean)", -3),
        ("all", TEAL, "Pointer Shapley (Overall, Mean)", 3),
    ]:
        pts = " ".join(f"{xs_e[i]+dx_off:.1f},{sye(cp[kb]['shapley']['mean'][mkey]['shapley']['Pointer']['point']):.1f}" for i, kb in enumerate(k_bins))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for i, kb in enumerate(k_bins):
            d_s = cp[kb]["shapley"]["mean"][mkey]["shapley"]["Pointer"]
            xx = xs_e[i] + dx_off
            b.append(f'<line x1="{xx:.1f}" y1="{sye(d_s["ci95_lo"]):.1f}" x2="{xx:.1f}" y2="{sye(d_s["ci95_hi"]):.1f}" stroke="{col}" stroke-width="1.4"/>')
            b.append(f'<circle cx="{xx:.1f}" cy="{sye(d_s["point"]):.1f}" r="3.4" fill="{col}" stroke="#fff" stroke-width="0.8"/>')
    pts_u = " ".join(f"{xs_e[i]:.1f},{sye(cp[kb]['copy_mass_on_unk']['point']):.1f}" for i, kb in enumerate(k_bins))
    b.append(f'<polyline points="{pts_u}" fill="none" stroke="{RED}" stroke-dasharray="4 3" stroke-width="1.8"/>')
    for i, kl in enumerate(k_lbls):
        b.append(f'<text x="{xs_e[i]:.1f}" y="{by2+bh2+13}" text-anchor="middle" font-size="8.4" fill="{SLATE}">{kl}</text>')
    b.append(f'<rect x="{ex+12}" y="{by2+8}" width="9" height="9" rx="2" fill="{PINK}"/>')
    b.append(f'<text x="{ex+25}" y="{by2+16}" font-size="8.2" fill="#0f172a">Ptr Repeats (+0.36 → +1.56)</text>')
    b.append(f'<rect x="{ex+165}" y="{by2+8}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{ex+178}" y="{by2+16}" font-size="8.2" fill="#0f172a">Ptr Overall (-0.015 → +0.14)</text>')
    b.append(f'<line x1="{ex+332}" y1="{by2+12}" x2="{ex+348}" y2="{by2+12}" stroke="{RED}" stroke-dasharray="4 3" stroke-width="2"/>')
    b.append(f'<text x="{ex+352}" y="{by2+16}" font-size="8.2" fill="#0f172a">P_copy(&lt;unk&gt;)</text>')
    b.append(f'<text x="{ex+ew/2}" y="{by2+bh2+26}" text-anchor="middle" font-size="8" fill="{MUTED}">Pointer hurts overall NLL ONLY at k=0 (-0.015); jumps to #1 on repeats for all k≥1</text>')

    (FIG_DIR / "fig_ext_robustness_unk_mechanics.svg").write_text(
        svg_wrap(w, h, "".join(b), "External Robustness: <unk> Distortion Mechanics & Clean-Prefix Stratification"),
        encoding="utf-8",
    )


def make_fig_shapley_comparison(res: dict[str, Any]) -> None:
    """Figure 3: Exact 128-Coalition Shapley (Mean vs Zero) — >=50% Placeholder vs >=80% Strict vs Zero-<unk> Contiguous."""
    w, h = 1120, 560
    b = [
        svg_header(
            w,
            "ROBUSTNESS FIGURE 3 · EXACT 2^7 = 128 SHAPLEY COMPARISON (ZERO-<UNK> ROBUSTNESS)",
            "Exact Component Attributions: <unk>-Placeholder (≥50%) vs. Strict (≥80%) vs. Zero-<unk> Contiguous Sequences",
            "Comparing Mean vs. Zero baselines on Overall NLL, Punctuation NLL, and Repeated-Token NLL (1,000x cluster bootstrap 95% CIs)",
        )
    ]

    datasets = [
        ("≥50% Placeholder (n=400)", res["treatments"]["cov_ge50_phase6c400"], BLUE),
        ("≥80% Strict (n=50)", res["treatments"]["cov_ge80"], TEAL),
        ("Zero-<unk> Contig ≥8 (n=2,736)", res["treatments"]["contig_ge8"], PINK),
    ]
    panels = [
        ("A. Overall Poem NLL (Mean Baseline)", "poem_neg_nll", "mean", 66, 114, 316, 200, -0.07, 0.23),
        ("B. Punctuation NLL (Mean Baseline)", "punct_neg_nll", "mean", 426, 114, 316, 200, -0.38, 0.86),
        ("C. Repeated-Token NLL (Mean Baseline)", "copy_neg_nll", "mean", 786, 114, 306, 200, -0.10, 1.32),
    ]
    for title_p, mkey, btype, px, py, pw, ph, vmin, vmax in panels:
        b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>')
        b.append(f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">{esc(title_p)}</text>')
        def sx(v, v0=vmin, v1=vmax, x0=px, wp=pw):
            return x0 + (v - v0) / (v1 - v0) * wp
        xz = sx(0.0)
        b.append(f'<line x1="{xz:.1f}" y1="{py}" x2="{xz:.1f}" y2="{py+ph}" stroke="#475569" stroke-width="1.1"/>')
        row_h = (ph - 12) / len(COMP_NAMES)
        for ci, comp in enumerate(COMP_NAMES):
            yt = py + 6 + ci * row_h
            b.append(f'<text x="{px-6}" y="{yt+16}" text-anchor="end" font-size="9" font-weight="700" fill="#0f172a">{comp}</text>')
            for di, (_, dsrc, col) in enumerate(datasets):
                sh = dsrc["shapley"][btype][mkey]["shapley"][comp]
                pt, lo, hi = sh["point"], sh["ci95_lo"], sh["ci95_hi"]
                x0, x1 = min(xz, sx(pt)), max(xz, sx(pt))
                yy = yt + 2 + di * 7.5
                b.append(f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{max(1.2, x1-x0):.1f}" height="6.2" rx="1.2" fill="{col}" opacity="0.88"/>')
                b.append(f'<line x1="{sx(lo):.1f}" y1="{yy+3.1:.1f}" x2="{sx(hi):.1f}" y2="{yy+3.1:.1f}" stroke="#0f172a" stroke-width="1.1"/>')
        for tk in np.linspace(vmin, vmax, 5):
            gx = sx(float(tk))
            b.append(f'<text x="{gx:.1f}" y="{py+ph+13}" text-anchor="middle" font-size="7.8" fill="{MUTED}">{tk:+.2f}</text>')

    # Legend bar between top and bottom
    for di, (dlbl, _, col) in enumerate(datasets):
        lx = 165 + di * 280
        b.append(f'<rect x="{lx}" y="336" width="11" height="11" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lx+16}" y="345" font-size="9.5" font-weight="600" fill="#0f172a">{esc(dlbl)}</text>')

    # Bottom row: Zero vs Mean Baseline Sensitivity on Punctuation across the 3 datasets
    b_panels = [
        ("D. Punctuation: Mean vs. Zero (≥50% Placeholder)", datasets[0][1], 66),
        ("E. Punctuation: Mean vs. Zero (≥80% Strict)", datasets[1][1], 426),
        ("F. Punctuation: Mean vs. Zero (Zero-<unk> Contig ≥8)", datasets[2][1], 786),
    ]
    by, bh, bw = 376, 150, 306
    vmin_b, vmax_b = -0.38, 1.22
    for title_p, dsrc, px in b_panels:
        b.append(f'<rect x="{px}" y="{by}" width="{bw}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
        b.append(f'<text x="{px+bw/2}" y="{by-8}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">{esc(title_p)}</text>')
        def sxb(v, x0=px):
            return x0 + (v - vmin_b) / (vmax_b - vmin_b) * bw
        xz = sxb(0.0)
        b.append(f'<line x1="{xz:.1f}" y1="{by}" x2="{xz:.1f}" y2="{by+bh}" stroke="#475569" stroke-width="1.1"/>')
        row_h = (bh - 10) / len(COMP_NAMES)
        for ci, comp in enumerate(COMP_NAMES):
            yt = by + 5 + ci * row_h
            is_hi = comp in ("L1H0", "L1H1", "L0MLP")
            if is_hi:
                b.append(f'<rect x="{px+2}" y="{yt-1}" width="{bw-4}" height="{row_h-1:.1f}" rx="2" fill="#fef3c7" opacity="0.6"/>')
            b.append(f'<text x="{px-6}" y="{yt+13}" text-anchor="end" font-size="8.6" font-weight="700" fill="{"#b45309" if is_hi else "#0f172a"}">{comp}</text>')
            for btype, col, dy_b in [("mean", BLUE, 1.5), ("zero", ORANGE, 10.5)]:
                sh = dsrc["shapley"][btype]["punct_neg_nll"]["shapley"][comp]
                pt, lo, hi = sh["point"], sh["ci95_lo"], sh["ci95_hi"]
                x0, x1 = min(xz, sxb(pt)), max(xz, sxb(pt))
                b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b:.1f}" width="{max(1.2, x1-x0):.1f}" height="7.2" rx="1.2" fill="{col}" opacity="0.88"/>')
                b.append(f'<line x1="{sxb(lo):.1f}" y1="{yt+dy_b+3.6:.1f}" x2="{sxb(hi):.1f}" y2="{yt+dy_b+3.6:.1f}" stroke="#0f172a" stroke-width="1.1"/>')
        for tk in [-0.3, 0.0, 0.3, 0.6, 0.9, 1.2]:
            gx = sxb(tk)
            b.append(f'<text x="{gx:.1f}" y="{by+bh+12}" text-anchor="middle" font-size="7.6" fill="{MUTED}">{tk:+.1f}</text>')

    b.append(f'<rect x="285" y="{h-16}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="298" y="{h-8}" font-size="8.8" fill="#0f172a">Bottom Panels: Mean Baseline (Blue)</text>')
    b.append(f'<rect x="495" y="{h-16}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="508" y="{h-8}" font-size="8.8" fill="#0f172a">Zero Baseline (Orange) | Yellow = L1H0, L1H1, L0MLP Baseline Sensitivity (Zero-&lt;unk&gt; reproduces both L1H0 &amp; L1H1 flips!)</text>')

    (FIG_DIR / "fig_ext_robustness_shapley_comparison.svg").write_text(
        svg_wrap(w, h, "".join(b), "External Robustness: Exact 128-Coalition Shapley Comparison"),
        encoding="utf-8",
    )


# ==============================================================================
# MAIN ORCHESTRATION
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true", help="Regenerate SVGs from existing JSON only.")
    args = parser.parse_args()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        res = json.loads(JSON_OUT.read_text(encoding="utf-8"))
        generate_all_svgs(res)
        print("Regenerated 3 SVG figures from existing JSON.")
        return

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WS2] Initializing RobustnessDaughter on {device}...")
    m = RobustnessDaughter(device, dtype=torch.float32)

    print("[WS2] Loading all 5,394 external Chinese poems (exact phase6c corpus & S->T map)...")
    poems = load_external_corpora(m.ch2id)
    print(f"      Loaded {len(poems)} poems with len>=16.")

    # Coverage sweep counts (50%, 60%, 70%, 80%, 90%, 100%) on cov120 (phase6c) & cov48 (48-tok eval window)
    thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    sweep_counts: dict[str, Any] = {"ge16_all_poems": {}, "ge24_eval_poems": {}, "cov48_window_ge24": {}}
    for th in thresholds:
        k = f"{int(th*100)}%"
        for bucket_name, filt in [
            ("ge16_all_poems", lambda p, t=th: p["cov120"] >= t - 1e-12),
            ("ge24_eval_poems", lambda p, t=th: p["cov120"] >= t - 1e-12 and len(p["ids_clip"]) >= 24),
            ("cov48_window_ge24", lambda p, t=th: p["cov48"] >= t - 1e-12 and len(p["ids_clip"]) >= 24),
        ]:
            sub = [p for p in poems if filt(p)]
            tang_n = sum(1 for p in sub if p["is_native_tang"])
            by_g = {g: sum(1 for p in sub if p["genre"] == g) for g in GENRE_ORDER}
            sweep_counts[bucket_name][k] = {
                "total": len(sub),
                "native_tang": tang_n,
                "converted": len(sub) - tang_n,
                "genre_counts": by_g,
            }

    # Exact phase6c 400-poem set
    poems_400 = reconstruct_phase6c_400(poems)
    pack_400 = pack_sequences(poems_400, seq_key="ids48", max_len=48)
    print(
        f"[WS2] Reconstructed exact phase6c 400-poem set: N={pack_400['N']}, "
        f"in_vocab={int(pack_400['valid_tgt'].sum())}, punct={int(pack_400['punct_tgt'].sum())}, "
        f"copy={int(pack_400['copy_tgt'].sum())}"
    )

    # Section 1: Direct <unk> Distortion Mechanics
    print("[WS2] Section 1: Running direct <unk> distortion mechanics & synthetic <unk>-bigram probe...")
    sec1 = run_unk_distortion_diagnostics(m, pack_400)

    # Prepare all Treatment 1 & Treatment 2 datasets
    # Treatment 1: Coverage threshold sweep
    rng_s = np.random.default_rng(32000)
    ge60_all = [p for p in poems if p["cov120"] >= 0.60 - 1e-12 and len(p["ids_clip"]) >= 24]
    idx60 = rng_s.choice(len(ge60_all), size=min(500, len(ge60_all)), replace=False)
    poems_60 = [ge60_all[int(i)] for i in sorted(idx60)]
    poems_70 = [p for p in poems if p["cov120"] >= 0.70 - 1e-12 and len(p["ids_clip"]) >= 24]
    poems_80 = [p for p in poems if p["cov120"] >= 0.80 - 1e-12]  # all 50 poems (47 with len>=24)
    poems_90 = [p for p in poems if p["cov120"] >= 0.90 - 1e-12]  # all 3 poems
    poems_cov48_ge80 = [p for p in poems if p["cov48"] >= 0.80 - 1e-12 and len(p["ids_clip"]) >= 24]
    poems_cov48_ge90 = [p for p in poems if p["cov48"] >= 0.90 - 1e-12 and len(p["ids_clip"]) >= 24]

    # Treatment 2: Contiguous zero-<unk> sequences
    contig_ge8 = extract_contiguous_clean(poems, 8)
    contig_ge12 = extract_contiguous_clean(poems, 12)
    contig_ge16 = extract_contiguous_clean(poems, 16)
    contig_ge24 = extract_contiguous_clean(poems, 24)

    # Native zero-conversion Tang clean checks
    tang_ge50 = [p for p in poems if p["is_native_tang"] and p["cov120"] >= 0.50 - 1e-12 and len(p["ids_clip"]) >= 24][:400]
    tang_ge70 = [p for p in poems if p["is_native_tang"] and p["cov120"] >= 0.70 - 1e-12 and len(p["ids_clip"]) >= 24]
    tang_contig_ge8 = [s for s in contig_ge8 if s["is_native_tang"]]

    treatment_specs = [
        # Exact phase6c 400 reproduction (with both unmasked means check & clean masked means)
        ("cov_ge50_phase6c400", pack_400, False, True, False),
        ("cov_ge50_phase6c400_exact_unmasked_means", pack_400, False, True, True),
        # Causal <unk> controls on the exact same 400 poems
        ("unk_masked_output_400", pack_400, True, True, False),
        ("oov_stripped_400", pack_sequences(poems_400, strip_oov=True, max_len=48), False, True, False),
        # Coverage threshold sweep
        ("cov_ge60", pack_sequences(poems_60, seq_key="ids48", max_len=48), False, True, False),
        ("cov_ge70", pack_sequences(poems_70, seq_key="ids48", max_len=48), False, True, False),
        ("cov_ge80", pack_sequences(poems_80, seq_key="ids48", max_len=48), False, True, False),
        ("cov_ge90", pack_sequences(poems_90, seq_key="ids48", max_len=48), False, False, False),
        ("cov48_ge80", pack_sequences(poems_cov48_ge80, seq_key="ids48", max_len=48), False, True, False),
        ("cov48_ge90", pack_sequences(poems_cov48_ge90, seq_key="ids48", max_len=48), False, True, False),
        # Contiguous zero-<unk> sequences
        ("contig_ge8", pack_sequences(contig_ge8, seq_key="ids", max_len=48), False, True, False),
        ("contig_ge12", pack_sequences(contig_ge12, seq_key="ids", max_len=48), False, True, False),
        ("contig_ge16", pack_sequences(contig_ge16, seq_key="ids", max_len=48), False, True, False),
        ("contig_ge24", pack_sequences(contig_ge24, seq_key="ids", max_len=48), False, False, False),
        # Native zero-conversion Tang controls
        ("tang_native_ge50", pack_sequences(tang_ge50, seq_key="ids48", max_len=48), False, True, False),
        ("tang_native_ge70", pack_sequences(tang_ge70, seq_key="ids48", max_len=48), False, True, False),
        ("tang_native_contig_ge8", pack_sequences(tang_contig_ge8, seq_key="ids", max_len=48), False, True, False),
    ]

    treatments_out = {}
    for ti, (tname, tpack, mask_u, do_shap, unm_means) in enumerate(treatment_specs):
        print(f"[WS2] Running treatment '{tname}' (N={tpack['N']}, targets={int(tpack['valid_tgt'].sum())})...")
        treatments_out[tname] = run_mechanistic_suite(
            m,
            tpack,
            label=tname,
            mask_unk_output=mask_u,
            run_shapley=do_shap,
            seed_base=35000 + ti * 1000,
            use_unmasked_phase6c_means=unm_means,
        )

    # Section 4: Treatment 3 — Clean-prefix stratification across ALL 5,394 poems
    print("[WS2] Treatment 3: Running clean-prefix stratification across all 5,394 poems (128 coalitions Zero & Mean)...")
    treat3 = run_clean_prefix_stratification(m, poems)

    out = {
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "device": str(device),
        "corpus_total_poems_ge16": len(poems),
        "treatment1_coverage_sweep_counts": sweep_counts,
        "section1_unk_mechanics": sec1,
        "treatments": treatments_out,
        "treatment3_clean_prefix": treat3,
    }
    JSON_OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WS2] Wrote {JSON_OUT} in {out['total_elapsed_sec']}s.")

    print("[WS2] Generating 3 publication-grade SVG figures...")
    generate_all_svgs(out)
    print("[WS2] All done!")


if __name__ == "__main__":
    main()
