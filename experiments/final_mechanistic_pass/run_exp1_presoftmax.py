#!/usr/bin/env python3
"""Experiment 1 — Pre-Softmax Decomposition of L0H0 -> L1H0 Attention Redistribution.

Implements Sections 1.1 – 1.5 of the Final Mechanistic Investigation:
  1.1 Complete activation instrumentation of L1H0 across 5 architectural configs
      (A_original, L0H0_neutral_only, L1H0_neutral_only, A_D_all_neutral, H1_random_L1H0)
      under Position-Matched Mean ablation (primary) and Zero ablation (robustness check).
  1.2 Raw scaled QK logits, row-centered logits, per-position category means, between-category
      logit gaps (Han vs. non-Han / PrevPunct / BOS / Struct / Unk), and post-softmax weights
      across all linguistic categories, reported separately for punct vs. non-punct targets
      (plus external classical 200 poems for <unk> coverage).
  1.3 Exact bilinear decomposition ΔS_raw = ΔS_Q + ΔS_K + ΔS_QK, split-key [:64] vs [64:]
      decomposition, RMSNorm-frozen vs. free Q decomposition, and Query/Key direction vs.
      magnitude decomposition.
  1.4 Causal pre-softmax & Q/K interventions (Han–nonHan logit gap restoration, within-cat
      vs. cat-mass swaps, Q-direction vs. Q-magnitude restoration, K-subset restoration)
      benchmarked against 20 random token-group controls matched for category size,
      positional distance, and initial clean attention mass, with 95% sequence bootstrap CIs.
"""
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402

FROZEN_KEYS = {"descriptors", "bias", "position.0", "position.1", "position.2"}


def rms_norm_with_denom(x: torch.Tensor, frozen_inv_rms: torch.Tensor = None):
    if frozen_inv_rms is not None:
        return x * frozen_inv_rms, frozen_inv_rms
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return x * inv_rms, inv_rms


def split_key_shift(k: torch.Tensor) -> torch.Tensor:
    half = k.shape[-1] // 2
    return torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)


def split_key_scores(h: torch.Tensor, W: dict, prefix: str, pos_mat: torch.Tensor, causal_mask: torch.Tensor):
    q = h @ W[prefix + ".q"].T
    k = h @ W[prefix + ".k"].T
    ks = split_key_shift(k)
    T = h.shape[1]
    s_raw = (q @ ks.transpose(1, 2)) / math.sqrt(h.shape[-1])
    s_tot = (s_raw + pos_mat[:T, :T]).masked_fill(~causal_mask[:T, :T], -torch.inf)
    return s_tot, s_raw, q, k, ks


@torch.no_grad()
def forward_l1h0_full(
    inp: torch.Tensor,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    pos_map: dict,
    l0h0_replace: torch.Tensor = None,
    l1h0_override_q: torch.Tensor = None,
    l1h0_override_ks: torch.Tensor = None,
    l1h0_override_s_raw: torch.Tensor = None,
    l1h0_override_attn: torch.Tensor = None,
    l1h0_override_out: torch.Tensor = None,
    frozen_rms: dict = None,
    return_cache: bool = False,
):
    T = inp.shape[1]
    x = embed[inp]

    # Layer 0 attention
    h0, rms0_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_a"])
    s00, _, _, _, _ = split_key_scores(h0, W, "layers.0.heads.0", pos_map["L0H0"], causal_mask)
    o00 = (s00.softmax(-1) @ (h0 @ W["layers.0.heads.0.v"].T)) @ W["layers.0.heads.0.o"].T
    o00_use = o00 if l0h0_replace is None else l0h0_replace[None, :T, :].expand_as(o00)

    s01, _, _, _, _ = split_key_scores(h0, W, "layers.0.heads.1", pos_map["L0H1"], causal_mask)
    o01 = (s01.softmax(-1) @ (h0 @ W["layers.0.heads.1.v"].T)) @ W["layers.0.heads.1.o"].T
    x = x + o00_use + o01

    # Layer 0 MLP
    h0m, rms0_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_m"])
    x = x + (h0m @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T

    # Layer 1 incoming residual & RMSNorm
    x_in_l1 = x
    h1, rms1_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_a"])

    # L1H0 complete instrumentation
    q10 = (h1 @ W["layers.1.heads.0.q"].T) if l1h0_override_q is None else l1h0_override_q
    k10_raw = h1 @ W["layers.1.heads.0.k"].T
    ks10 = split_key_shift(k10_raw) if l1h0_override_ks is None else l1h0_override_ks
    v10 = h1 @ W["layers.1.heads.0.v"].T

    if l1h0_override_s_raw is not None:
        s10_raw = l1h0_override_s_raw
    else:
        s10_raw = (q10 @ ks10.transpose(1, 2)) / math.sqrt(h1.shape[-1])
    pos10 = pos_map["L1H0"][:T, :T]
    s10_pre = (s10_raw + pos10).masked_fill(~causal_mask[:T, :T], -torch.inf)
    a10 = s10_pre.softmax(-1) if l1h0_override_attn is None else l1h0_override_attn
    av10 = a10 @ v10
    o10 = av10 @ W["layers.1.heads.0.o"].T
    o10_use = o10 if l1h0_override_out is None else l1h0_override_out

    # L1H1 normal
    s11, _, _, _, _ = split_key_scores(h1, W, "layers.1.heads.1", pos_map["L1H1"], causal_mask)
    o11 = (s11.softmax(-1) @ (h1 @ W["layers.1.heads.1.v"].T)) @ W["layers.1.heads.1.o"].T
    x = x + o10_use + o11

    # Layer 1 MLP
    h1m, rms1_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_m"])
    x = x + (h1m @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T

    # Final readout + Pointer
    xf, rms_f = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms_f"])
    logits = xf @ unembed.T + W["bias"][:T]
    sp, _, _, _, _ = split_key_scores(xf, W, "pointer", pos_map["Pointer"], causal_mask)
    both = torch.cat([logits, sp], dim=-1).softmax(-1)
    p, copy = both[..., :384], both[..., 384:]
    copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
    lp = (p + copied).clamp_min(1e-30).log()

    if return_cache:
        return lp, {
            "o00": o00, "x_in_l1": x_in_l1, "h1": h1,
            "q10": q10, "k10_raw": k10_raw, "ks10": ks10, "v10": v10,
            "s10_raw": s10_raw, "s10_pre": s10_pre, "a10": a10,
            "av10": av10, "o10": o10,
            "rms": {"rms0_a": rms0_a, "rms0_m": rms0_m, "rms1_a": rms1_a, "rms1_m": rms1_m, "rms_f": rms_f},
        }
    return lp


def build_category_masks(eval_inp: torch.Tensor, D: torch.Tensor, causal_mask: torch.Tensor, id_map: dict, punct_ids_t: torch.Tensor):
    N, T = eval_inp.shape
    dev = eval_inp.device
    tril = causal_mask[:T, :T].unsqueeze(0).expand(N, T, T)
    t_idx = torch.arange(T, device=dev)[None, :, None]
    j_idx = torch.arange(T, device=dev)[None, None, :]
    dist = t_idx - j_idx

    struct_ids_t = torch.tensor([id_map["\n"], id_map[" "]], device=dev, dtype=torch.long)
    non_han_t = torch.tensor([0, 1, 2, 6, 8, 17, 18, 90], device=dev, dtype=torch.long)
    src_tok = eval_inp[:, None, :].expand(N, T, T)
    cur_tok = eval_inp[:, :, None].expand(N, T, T)

    Dn = D / (D.norm(dim=0, keepdim=True) + 1e-12)
    desc_cos = Dn.T @ Dn

    m_bos = (j_idx == 0) & tril
    m_punct = (src_tok.unsqueeze(-1) == punct_ids_t).any(dim=-1) & tril & (~m_bos)
    m_struct = (src_tok.unsqueeze(-1) == struct_ids_t).any(dim=-1) & tril & (~m_bos)
    m_unk = (src_tok == 1) & tril & (~m_bos)
    m_nonhan = (src_tok.unsqueeze(-1) == non_han_t).any(dim=-1) & tril
    m_other_nonhan = m_nonhan & (~m_bos) & (~m_punct) & (~m_struct) & (~m_unk)
    m_han = (~m_nonhan) & tril
    m_d1 = (dist == 1) & tril
    m_d0 = (dist == 0) & tril
    m_repeat = (src_tok == cur_tok) & (j_idx < t_idx) & m_han
    m_semsim = (desc_cos[cur_tok, src_tok] > 0.5) & (src_tok != cur_tok) & (j_idx < t_idx) & m_han

    return {
        "han": m_han,
        "non_han": m_nonhan,
        "punct": m_punct,
        "bos": m_bos,
        "struct": m_struct,
        "unk": m_unk,
        "other_nonhan": m_other_nonhan,
        "d1_prev": m_d1,
        "d0_self": m_d0,
        "repeat_han": m_repeat,
        "semsim_han": m_semsim,
        "tril": tril,
    }


def row_center_scores(s_mat: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
    """Subtract per-row causal mean over j <= t so additive softmax-invariant shifts cancel."""
    counts = tril.sum(dim=-1, keepdim=True).clamp_min(1).to(s_mat.dtype)
    row_mean = (s_mat * tril).sum(dim=-1, keepdim=True) / counts
    return (s_mat - row_mean) * tril


def cat_mean_score(mat: torch.Tensor, cat_mask: torch.Tensor, q_mask: torch.Tensor):
    """Per-row average score over positions in cat_mask, averaged over queries in q_mask where cat_mask is non-empty."""
    cnt = cat_mask.sum(dim=-1)  # [N, T]
    has = (cnt > 0) & q_mask
    if not has.any():
        return None, 0.0, 0
    row_avg = (mat * cat_mask).sum(dim=-1)[has] / cnt[has].to(mat.dtype)
    mean_n_pos = float(cnt[q_mask].float().mean().item())
    return float(row_avg.mean().item()), mean_n_pos, int(has.sum().item())


def bootstrap_ci_ratio_of_sums(seq_num: np.ndarray, seq_den: np.ndarray, n_boot: int = 1000, seed: int = 42):
    """Exact poem-cluster ratio-of-sums bootstrap CI matching pooled token-level point estimates."""
    rng = np.random.default_rng(seed)
    n = len(seq_num)
    if n == 0 or float(seq_den.sum()) <= 0:
        return None
    idx = rng.integers(0, n, size=(n_boot, n))
    num_b = seq_num[idx].sum(axis=1)
    den_b = np.maximum(seq_den[idx].sum(axis=1), 1e-12)
    vals = num_b / den_b
    return [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]


@torch.no_grad()
def analyze_config_presoftmax(
    cfg_name: str,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    pos_map: dict,
    ref_inp: torch.Tensor,
    eval_inp: torch.Tensor,
    eval_tgt: torch.Tensor,
    punct_ids_t: torch.Tensor,
    id_map: dict,
    ablation_mode: str = "pos_mean",
    run_causal_suite: bool = False,
):
    N, T = eval_inp.shape
    dev = eval_inp.device
    masks = build_category_masks(eval_inp, W["descriptors"], causal_mask, id_map, punct_ids_t)
    tril = masks["tril"]

    valid = eval_tgt != 1
    valid[:, 0] = False
    is_punct = (eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid
    is_nonp = valid & (~is_punct)

    # Compute L0H0 replacement tensor
    if ablation_mode == "pos_mean":
        _, rc = forward_l1h0_full(ref_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
        l0_rep = rc["o00"].mean(dim=0)
    elif ablation_mode == "zero":
        l0_rep = torch.zeros(T, 128, device=dev, dtype=embed.dtype)
    else:
        raise ValueError(ablation_mode)

    lp_cln, cln = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
    lp_free, free = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, return_cache=True)
    lp_cav = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_out=cln["o10"])
    lp_ca = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_attn=cln["a10"])

    # Also compute RMSNorm1-frozen Q to isolate normalization vs residual-stream change in Q!
    _, free_rms1_frz = forward_l1h0_full(
        eval_inp, W, embed, unembed, causal_mask, pos_map,
        l0h0_replace=l0_rep, frozen_rms=cln["rms"], return_cache=True
    )

    def nll_of(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nll_cln, nll_free, nll_cav, nll_ca = nll_of(lp_cln), nll_of(lp_free), nll_of(lp_cav), nll_of(lp_ca)
    full_CA_p = float((nll_ca[is_punct] - nll_free[is_punct]).mean().item())
    full_CAV_p = float((nll_cav[is_punct] - nll_free[is_punct]).mean().item())

    # 1.2 Pre-softmax centered logits, raw logits, and post-softmax weights by category
    s_raw_c, s_raw_f = cln["s10_raw"], free["s10_raw"]
    s_cen_c, s_cen_f = row_center_scores(s_raw_c, tril), row_center_scores(s_raw_f, tril)
    s_pre_safe_c = torch.where(tril, cln["s10_pre"], torch.zeros_like(s_raw_c))
    s_pre_safe_f = torch.where(tril, free["s10_pre"], torch.zeros_like(s_raw_f))
    s_precen_c, s_precen_f = row_center_scores(s_pre_safe_c, tril), row_center_scores(s_pre_safe_f, tril)

    a_c, a_f = cln["a10"], free["a10"]

    cat_names = ["han", "non_han", "punct", "bos", "struct", "unk", "other_nonhan", "d1_prev", "d0_self", "repeat_han", "semsim_han"]

    def summarize_categories(q_mask):
        tbl = {}
        for cn in cat_names:
            m = masks[cn]
            rc_v, npos, n_has = cat_mean_score(s_raw_c, m, q_mask)
            rf_v, _, _ = cat_mean_score(s_raw_f, m, q_mask)
            cc_v, _, _ = cat_mean_score(s_cen_c, m, q_mask)
            cf_v, _, _ = cat_mean_score(s_cen_f, m, q_mask)
            pc_v, _, _ = cat_mean_score(s_precen_c, m, q_mask)
            pf_v, _, _ = cat_mean_score(s_precen_f, m, q_mask)
            ac_v = float((a_c * m).sum(dim=-1)[q_mask].mean().item()) * 100.0
            af_v = float((a_f * m).sum(dim=-1)[q_mask].mean().item()) * 100.0
            # Per-position mean probability weight (controls for number of positions in category!)
            ap_c, _, _ = cat_mean_score(a_c * 100.0, m, q_mask)
            ap_f, _, _ = cat_mean_score(a_f * 100.0, m, q_mask)
            tbl[cn] = {
                "mean_n_pos": round(npos, 2),
                "n_queries_present": n_has,
                "raw_clean": None if rc_v is None else round(rc_v, 4),
                "raw_free": None if rf_v is None else round(rf_v, 4),
                "raw_delta": None if rc_v is None else round(rf_v - rc_v, 4),
                "centered_raw_clean": None if cc_v is None else round(cc_v, 4),
                "centered_raw_free": None if cf_v is None else round(cf_v, 4),
                "centered_raw_delta": None if cc_v is None else round(cf_v - cc_v, 4),
                "centered_presoftmax_delta": None if pc_v is None else round(pf_v - pc_v, 4),
                "attn_total_clean_pct": round(ac_v, 2),
                "attn_total_free_pct": round(af_v, 2),
                "attn_total_shift_pp": round(af_v - ac_v, 2),
                "attn_per_pos_clean_pct": None if ap_c is None else round(ap_c, 3),
                "attn_per_pos_free_pct": None if ap_f is None else round(ap_f, 3),
                "attn_per_pos_shift_pp": None if ap_c is None else round(ap_f - ap_c, 3),
            }
        # Explicit pairwise between-category score gaps (invariant to additive row shifts!)
        gaps = {}
        for gname, m1, m2 in [
            ("Han_minus_nonHan", masks["han"], masks["non_han"]),
            ("Han_minus_PrevPunct", masks["han"], masks["punct"]),
            ("Han_minus_BOS", masks["han"], masks["bos"]),
            ("d1_minus_PrevPunct", masks["d1_prev"], masks["punct"]),
            ("d1_minus_otherHan", masks["d1_prev"], masks["han"] & (~masks["d1_prev"])),
        ]:
            c1, c2 = m1.sum(dim=-1), m2.sum(dim=-1)
            ok = (c1 > 0) & (c2 > 0) & q_mask
            if ok.any():
                g_c = ((s_raw_c * m1).sum(-1)[ok] / c1[ok]) - ((s_raw_c * m2).sum(-1)[ok] / c2[ok])
                g_f = ((s_raw_f * m1).sum(-1)[ok] / c1[ok]) - ((s_raw_f * m2).sum(-1)[ok] / c2[ok])
                gp_c = ((s_pre_safe_c * m1).sum(-1)[ok] / c1[ok]) - ((s_pre_safe_c * m2).sum(-1)[ok] / c2[ok])
                gp_f = ((s_pre_safe_f * m1).sum(-1)[ok] / c1[ok]) - ((s_pre_safe_f * m2).sum(-1)[ok] / c2[ok])
                # Exact poem-cluster ratio-of-sums bootstrap matching pooled token-level raw_gap_delta!
                seq_num, seq_den = [], []
                for b in range(N):
                    ob = ok[b]
                    if ob.any():
                        v1 = ((s_raw_f[b] * m1[b]).sum(-1)[ob] / c1[b, ob]) - ((s_raw_f[b] * m2[b]).sum(-1)[ob] / c2[b, ob])
                        v0 = ((s_raw_c[b] * m1[b]).sum(-1)[ob] / c1[b, ob]) - ((s_raw_c[b] * m2[b]).sum(-1)[ob] / c2[b, ob])
                        seq_num.append(float((v1 - v0).sum().item()))
                        seq_den.append(float(ob.sum().item()))
                gaps[gname] = {
                    "raw_gap_clean": round(float(g_c.mean().item()), 4),
                    "raw_gap_free": round(float(g_f.mean().item()), 4),
                    "raw_gap_delta": round(float((g_f - g_c).mean().item()), 4),
                    "raw_gap_delta_ci95": bootstrap_ci_ratio_of_sums(np.array(seq_num), np.array(seq_den)) if seq_num else None,
                    "presoftmax_gap_clean": round(float(gp_c.mean().item()), 4),
                    "presoftmax_gap_free": round(float(gp_f.mean().item()), 4),
                    "presoftmax_gap_delta": round(float((gp_f - gp_c).mean().item()), 4),
                }
        # Score dispersion (row std of raw scores -> checks general logit magnitude/temperature)
        def row_std(mat):
            cnt = tril.sum(dim=-1, keepdim=True).clamp_min(1).to(mat.dtype)
            mu = (mat * tril).sum(dim=-1, keepdim=True) / cnt
            var = (((mat - mu) ** 2) * tril).sum(dim=-1) / cnt.squeeze(-1)
            return float(var[q_mask].sqrt().mean().item())
        return {
            "categories": tbl,
            "between_category_gaps": gaps,
            "raw_score_row_std_clean": round(row_std(s_raw_c), 4),
            "raw_score_row_std_free": round(row_std(s_raw_f), 4),
        }

    # 1.3 Exact Bilinear Decomposition of ΔS_raw = ΔS_Q + ΔS_K + ΔS_QK
    #     AND Split-Key [:64] vs [64:] decomposition, RMSNorm decomposition, Direction vs Magnitude!
    inv_sqrt_d = 1.0 / math.sqrt(128.0)
    qc, qf = cln["q10"], free["q10"]
    kc, kf = cln["ks10"], free["ks10"]
    dq, dk = qf - qc, kf - kc

    dS_total = s_raw_f - s_raw_c
    dS_Q = (dq @ kc.transpose(1, 2)) * inv_sqrt_d
    dS_K = (qc @ dk.transpose(1, 2)) * inv_sqrt_d
    dS_QK = (dq @ dk.transpose(1, 2)) * inv_sqrt_d
    max_ident_err = float((dS_total - (dS_Q + dS_K + dS_QK)).abs().max().item())

    # Split-key halves of ΔS_Q and ΔS_total
    dS_total_prev64 = ((qf[:, :, :64] @ kf[:, :, :64].transpose(1, 2)) - (qc[:, :, :64] @ kc[:, :, :64].transpose(1, 2))) * inv_sqrt_d
    dS_total_curr64 = ((qf[:, :, 64:] @ kf[:, :, 64:].transpose(1, 2)) - (qc[:, :, 64:] @ kc[:, :, 64:].transpose(1, 2))) * inv_sqrt_d
    dS_Q_prev64 = (dq[:, :, :64] @ kc[:, :, :64].transpose(1, 2)) * inv_sqrt_d
    dS_Q_curr64 = (dq[:, :, 64:] @ kc[:, :, 64:].transpose(1, 2)) * inv_sqrt_d

    # RMSNorm1-frozen Query vs. free Query
    dq_rms_frozen = free_rms1_frz["q10"] - qc
    dS_Q_rms_frozen = (dq_rms_frozen @ kc.transpose(1, 2)) * inv_sqrt_d
    dS_Q_rms_only = dS_Q - dS_Q_rms_frozen

    # Query Direction vs. Magnitude decomposition
    qc_norm = qc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    qf_norm = qf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q_dir_only = (qf / qf_norm) * qc_norm   # free direction, clean magnitude
    q_mag_only = (qc / qc_norm) * qf_norm   # clean direction, free magnitude
    dS_Q_dir_only = ((q_dir_only - qc) @ kc.transpose(1, 2)) * inv_sqrt_d
    dS_Q_mag_only = ((q_mag_only - qc) @ kc.transpose(1, 2)) * inv_sqrt_d
    dS_Q_dir_mag_inter = dS_Q - dS_Q_dir_only - dS_Q_mag_only

    # Key Direction vs. Magnitude decomposition
    kc_norm = kc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    kf_norm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k_dir_only = (kf / kf_norm) * kc_norm
    k_mag_only = (kc / kc_norm) * kf_norm
    dS_K_dir_only = (qc @ (k_dir_only - kc).transpose(1, 2)) * inv_sqrt_d
    dS_K_mag_only = (qc @ (k_mag_only - kc).transpose(1, 2)) * inv_sqrt_d

    def gap_of(delta_mat, m1, m2, q_mask):
        c1, c2 = m1.sum(dim=-1), m2.sum(dim=-1)
        ok = (c1 > 0) & (c2 > 0) & q_mask
        v = ((delta_mat * m1).sum(-1)[ok] / c1[ok]) - ((delta_mat * m2).sum(-1)[ok] / c2[ok])
        return round(float(v.mean().item()), 4)

    def decomp_for_gap(m1, m2, q_mask):
        tot = gap_of(dS_total, m1, m2, q_mask)
        return {
            "total_delta_gap": tot,
            "query_term_dS_Q": gap_of(dS_Q, m1, m2, q_mask),
            "key_term_dS_K": gap_of(dS_K, m1, m2, q_mask),
            "interaction_dS_QK": gap_of(dS_QK, m1, m2, q_mask),
            "total_prev64_half": gap_of(dS_total_prev64, m1, m2, q_mask),
            "total_curr64_half": gap_of(dS_total_curr64, m1, m2, q_mask),
            "query_prev64_half": gap_of(dS_Q_prev64, m1, m2, q_mask),
            "query_curr64_half": gap_of(dS_Q_curr64, m1, m2, q_mask),
            "query_rms_frozen": gap_of(dS_Q_rms_frozen, m1, m2, q_mask),
            "query_rms_scaling_part": gap_of(dS_Q_rms_only, m1, m2, q_mask),
            "query_direction_only": gap_of(dS_Q_dir_only, m1, m2, q_mask),
            "query_magnitude_only": gap_of(dS_Q_mag_only, m1, m2, q_mask),
            "query_dir_mag_interaction": gap_of(dS_Q_dir_mag_inter, m1, m2, q_mask),
            "key_direction_only": gap_of(dS_K_dir_only, m1, m2, q_mask),
            "key_magnitude_only": gap_of(dS_K_mag_only, m1, m2, q_mask),
        }

    # Query vector geometry stats at punct vs non-punct
    q_cos = F.cosine_similarity(qc, qf, dim=-1)
    q_geom = {}
    for qlbl, qm in [("punct", is_punct), ("nonpunct", is_nonp)]:
        q_geom[qlbl] = {
            "q_norm_clean": round(float(qc_norm.squeeze(-1)[qm].mean().item()), 4),
            "q_norm_free": round(float(qf_norm.squeeze(-1)[qm].mean().item()), 4),
            "q_norm_ratio": round(float((qf_norm / qc_norm).squeeze(-1)[qm].mean().item()), 4),
            "q_cosine_clean_vs_free": round(float(q_cos[qm].mean().item()), 4),
            "k_norm_clean": round(float(kc_norm.squeeze(-1)[qm].mean().item()), 4),
            "k_norm_free": round(float(kf_norm.squeeze(-1)[qm].mean().item()), 4),
            "dq_norm_prev64_frac": round(float((dq[:, :, :64].pow(2).sum(-1) / (dq.pow(2).sum(-1) + 1e-12))[qm].mean().item()), 4),
        }

    bilinear_decomp = {
        "max_algebraic_identity_err": max_ident_err,
        "query_key_geometry": q_geom,
        "punct_targets_Han_minus_nonHan": decomp_for_gap(masks["han"], masks["non_han"], is_punct),
        "punct_targets_Han_minus_PrevPunct": decomp_for_gap(masks["han"], masks["punct"], is_punct),
        "punct_targets_Han_minus_BOS": decomp_for_gap(masks["han"], masks["bos"], is_punct),
        "nonpunct_targets_Han_minus_nonHan": decomp_for_gap(masks["han"], masks["non_han"], is_nonp),
    }

    out = {
        "config": cfg_name,
        "ablation_mode": ablation_mode,
        "baseline_nll_all": round(float(nll_cln[valid].mean().item()), 4),
        "D_init_punct": round(float((nll_cav[is_punct] - nll_cln[is_punct]).mean().item()), 4),
        "C_AV_punct": round(full_CAV_p, 4),
        "C_A_punct": round(full_CA_p, 4),
        "punct_targets": summarize_categories(is_punct),
        "nonpunct_targets": summarize_categories(is_nonp),
        "bilinear_decomposition": bilinear_decomp,
    }

    # 1.4 Targeted Causal Interventions + Matched Random Token Group Controls
    if run_causal_suite:
        pp_cln = lp_cln.exp().index_select(-1, punct_ids_t).sum(-1)
        pp_cav = lp_cav.exp().index_select(-1, punct_ids_t).sum(-1)
        pp_ca = lp_ca.exp().index_select(-1, punct_ids_t).sum(-1)
        y_true_np = is_punct[valid].detach().cpu().numpy().astype(np.int32)
        auroc_cav = float(roc_auc_score(y_true_np, pp_cav[valid].detach().cpu().numpy()))
        auroc_ca = float(roc_auc_score(y_true_np, pp_ca[valid].detach().cpu().numpy()))
        idx_t = torch.arange(1, T, device=dev)

        def eval_intervention(lp_int, a_int):
            nll_i = nll_of(lp_int)
            pp_i = lp_int.exp().index_select(-1, punct_ids_t).sum(-1)
            auc_i = float(roc_auc_score(y_true_np, pp_i[valid].detach().cpu().numpy()))
            eps = 1e-12
            ent_p = float((-(a_int * (a_int + eps).log()).sum(-1))[is_punct].mean().item())
            d1_i = float(a_int[:, idx_t, idx_t - 1].mean().item()) * 100.0
            d1_c = float(a_c[:, idx_t, idx_t - 1].mean().item()) * 100.0
            ca_rem_p = float((nll_ca[is_punct] - nll_i[is_punct]).mean().item())
            cav_rem_p = float((nll_cav[is_punct] - nll_i[is_punct]).mean().item())
            drop_from_free_p = float((nll_i[is_punct] - nll_free[is_punct]).mean().item())
            # Exact poem-cluster ratio-of-sums bootstrap matching pooled token-level drop_from_free_p!
            seq_num, seq_den = [], []
            for b in range(N):
                pb = is_punct[b]
                if pb.any():
                    seq_num.append(float((nll_i[b, pb] - nll_free[b, pb]).sum().item()))
                    seq_den.append(float(pb.sum().item()))
            return {
                "all_nll": round(float(nll_i[valid].mean().item()), 4),
                "punct_nll": round(float(nll_i[is_punct].mean().item()), 4),
                "C_A_punct_retained": round(ca_rem_p, 4),
                "C_A_punct_pct_retained": round(100.0 * ca_rem_p / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
                "drop_from_free_punct": round(drop_from_free_p, 4),
                "drop_from_free_ci95": bootstrap_ci_ratio_of_sums(np.array(seq_num), np.array(seq_den)),
                "C_AV_punct_vs_clamped": round(cav_rem_p, 4),
                "auroc": round(auc_i, 4),
                "auroc_lift_vs_qk_clamped": round(auc_i - auroc_ca, 4),
                "auroc_lift_vs_av_clamped": round(auc_i - auroc_cav, 4),
                "auroc_lift_vs_clamped": round(auc_i - auroc_cav, 4),
                "tp_punct_shift_pp": round(float((pp_i[is_punct] - pp_cav[is_punct]).mean().item()) * 100.0, 2),
                "fp_punct_shift_pp": round(float((pp_i[is_nonp] - pp_cav[is_nonp]).mean().item()) * 100.0, 2),
                "entropy_punct_nats": round(ent_p, 3),
                "d1_shift_pp": round(d1_i - d1_c, 2),
            }

        interventions = {}
        interventions["0_free_baseline"] = eval_intervention(lp_free, a_f)
        interventions["0_qk_clamped_baseline"] = eval_intervention(lp_ca, a_c)

        # (a) Restore clean mean pre-softmax gap between Han and non-Han (additive shift on non-Han logits ONLY)
        m_nh, m_h = masks["non_han"], masks["han"]
        c_nh, c_h = m_nh.sum(dim=-1, keepdim=True), m_h.sum(dim=-1, keepdim=True)
        both_ok = (c_nh > 0) & (c_h > 0)
        gap_c_row = ((s_raw_c * m_h).sum(-1, keepdim=True) / c_h.clamp_min(1)) - ((s_raw_c * m_nh).sum(-1, keepdim=True) / c_nh.clamp_min(1))
        gap_f_row = ((s_raw_f * m_h).sum(-1, keepdim=True) / c_h.clamp_min(1)) - ((s_raw_f * m_nh).sum(-1, keepdim=True) / c_nh.clamp_min(1))
        delta_gap_row = torch.where(both_ok, gap_f_row - gap_c_row, torch.zeros_like(gap_c_row))
        # Adding +delta_gap_row to non-Han logits restores mean(S_H) - mean(S_NH) exactly to clean!
        s_raw_gap_restored = s_raw_f + torch.where(m_nh, delta_gap_row, torch.zeros_like(s_raw_f))
        lp_gr, gr_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_s_raw=s_raw_gap_restored, return_cache=True)
        interventions["1_restore_Han_nonHan_logit_gap"] = eval_intervention(lp_gr, gr_c["a10"])

        # (a2) Sufficiency version: start from s_raw_c, ONLY inject -delta_gap_row onto non-Han logits!
        s_raw_gap_only = s_raw_c - torch.where(m_nh, delta_gap_row, torch.zeros_like(s_raw_c))
        lp_go, go_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_s_raw=s_raw_gap_only, return_cache=True)
        interventions["2_inject_ONLY_Han_nonHan_logit_gap"] = eval_intervention(lp_go, go_c["a10"])

        # (b) Restore clean within-category distributions while preserving altered Han/non-Han total mass
        def cat_mass_swap(m_cat, mode):
            cm = (a_c * m_cat).sum(dim=-1, keepdim=True)
            fm = (a_f * m_cat).sum(dim=-1, keepdim=True)
            ok = (cm > 1e-9) & ((1 - cm) > 1e-9) & (fm > 1e-9) & ((1 - fm) > 1e-9)
            if mode == "keep_free_mass_clean_within":
                return torch.where(ok, torch.where(m_cat, a_c * (fm / (cm + 1e-12)), a_c * ((1 - fm) / (1 - cm + 1e-12))), a_c)
            elif mode == "keep_clean_mass_free_within":
                return torch.where(ok, torch.where(m_cat, a_f * (cm / (fm + 1e-12)), a_f * ((1 - cm) / (1 - fm + 1e-12))), a_f)
            raise ValueError(mode)

        a_kmcw = cat_mass_swap(m_nh, "keep_free_mass_clean_within")
        lp_kmcw = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_attn=a_kmcw)
        interventions["3_clean_within_altered_cat_mass"] = eval_intervention(lp_kmcw, a_kmcw)

        a_kcmw = cat_mass_swap(m_nh, "keep_clean_mass_free_within")
        lp_kcmw = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_attn=a_kcmw)
        interventions["4_clean_cat_mass_altered_within"] = eval_intervention(lp_kcmw, a_kcmw)

        # (c) Query direction vs magnitude restoration (keeping free keys)
        # Restore clean Q direction (keep free magnitude) -> q_mag_only
        lp_rqd, rqd_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_q=q_mag_only, return_cache=True)
        interventions["5_restore_Q_direction_keep_free_mag"] = eval_intervention(lp_rqd, rqd_c["a10"])

        # Restore clean Q magnitude (keep free direction) -> q_dir_only
        lp_rqm, rqm_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_q=q_dir_only, return_cache=True)
        interventions["6_restore_Q_magnitude_keep_free_dir"] = eval_intervention(lp_rqm, rqm_c["a10"])

        # (d) Key restorations: all keys, non-Han keys only, Han keys only
        lp_rka, rka_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_ks=kc, return_cache=True)
        interventions["7_restore_all_Keys_keep_free_Q"] = eval_intervention(lp_rka, rka_c["a10"])

        non_han_pos = (eval_inp.unsqueeze(-1) == torch.tensor([0, 1, 2, 6, 8, 17, 18, 90], device=dev)).any(dim=-1)  # [N, T]
        ks_rest_nh = torch.where(non_han_pos.unsqueeze(-1), kc, kf)
        lp_rknh, rknh_c = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_ks=ks_rest_nh, return_cache=True)
        interventions["8_restore_nonHan_Keys_only"] = eval_intervention(lp_rknh, rknh_c["a10"])

        # (e) TRULY MASS-MATCHED & MAGNITUDE-MATCHED RANDOM TOKEN GROUP CONTROLS (N = 20 draws!)
        # For every causal query row (b, t), randomly permute causal positions 0..t and select the
        # prefix whose cumulative clean attention mass matches target_nonHan clean mass closest!
        # Also test a MAGNITUDE-MATCHED scalar shift (applying the exact Han-nonHan delta_gap_row onto rm)!
        rng = np.random.default_rng(777)
        rand_nec_drops, rand_suf_recovs, rand_gap_drops, rand_mag_matched_drops = [], [], [], []
        rand_clean_masses, rand_mean_dists = [], []
        m_nh_np = m_nh.detach().cpu().numpy()
        a_c_np = a_c.detach().cpu().numpy()
        tril_np = tril.detach().cpu().numpy()
        target_mass_np = (a_c_np * m_nh_np).sum(axis=-1)  # [N, T]
        dist_t = (torch.arange(T, device=dev)[None, :, None] - torch.arange(T, device=dev)[None, None, :]).clamp_min(0).float()

        for seed_i in range(20):
            rand_mask_np = np.zeros_like(m_nh_np, dtype=bool)
            for b in range(N):
                for t in range(1, T):
                    tgt_m = target_mass_np[b, t]
                    if tgt_m <= 1e-9 or tgt_m >= 1.0 - 1e-9:
                        continue
                    perm = rng.permutation(t + 1)
                    cs = np.cumsum(a_c_np[b, t, perm])
                    # Choose prefix length k in [1, t] minimizing |cs[k-1] - tgt_m|
                    best_k = int(np.argmin(np.abs(cs[:t] - tgt_m))) + 1
                    rand_mask_np[b, t, perm[:best_k]] = True
            rand_mask_np &= tril_np
            rm = torch.tensor(rand_mask_np, device=dev, dtype=torch.bool)

            # Check match quality (clean mass & distance, masking empty rows properly!)
            rm_cnt = rm.sum(-1)
            rm_ok = (rm_cnt > 0) & is_punct
            rand_clean_masses.append(float((a_c * rm).sum(-1)[rm_ok].mean().item()) * 100.0)
            rm_d = ((dist_t * rm).sum(-1)[rm_ok] / rm_cnt[rm_ok].float()).mean().item()
            rand_mean_dists.append(float(rm_d))

            # Necessity (keep clean mass on mass-matched random group, free within)
            a_r_nec = cat_mass_swap(rm, "keep_clean_mass_free_within")
            lp_rn = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_attn=a_r_nec)
            rand_nec_drops.append(float((nll_of(lp_rn)[is_punct] - nll_free[is_punct]).mean().item()))

            # Sufficiency (keep free mass on mass-matched random group, clean within)
            a_r_suf = cat_mass_swap(rm, "keep_free_mass_clean_within")
            lp_rs = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_attn=a_r_suf)
            rand_suf_recovs.append(float((nll_ca[is_punct] - nll_of(lp_rs)[is_punct]).mean().item()))

            # (i) Natural random-group gap restoration (E[dg_r] ~ 0)
            rm_c = (~rm) & tril
            cr1, cr2 = rm.sum(-1, keepdim=True), rm_c.sum(-1, keepdim=True)
            ok_r = (cr1 > 0) & (cr2 > 0)
            gc_r = ((s_raw_c * rm_c).sum(-1, keepdim=True) / cr2.clamp_min(1)) - ((s_raw_c * rm).sum(-1, keepdim=True) / cr1.clamp_min(1))
            gf_r = ((s_raw_f * rm_c).sum(-1, keepdim=True) / cr2.clamp_min(1)) - ((s_raw_f * rm).sum(-1, keepdim=True) / cr1.clamp_min(1))
            dg_r = torch.where(ok_r, gf_r - gc_r, torch.zeros_like(gc_r))
            sr_r = s_raw_f + torch.where(rm, dg_r, torch.zeros_like(s_raw_f))
            lp_rg = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_s_raw=sr_r)
            rand_gap_drops.append(float((nll_of(lp_rg)[is_punct] - nll_free[is_punct]).mean().item()))

            # (ii) PERTURBATION-MAGNITUDE-MATCHED random scalar shift: add the EXACT SAME +delta_gap_row onto random group rm!
            sr_rmag = s_raw_f + torch.where(rm, delta_gap_row, torch.zeros_like(s_raw_f))
            lp_rmag = forward_l1h0_full(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=l0_rep, l1h0_override_s_raw=sr_rmag)
            rand_mag_matched_drops.append(float((nll_of(lp_rmag)[is_punct] - nll_free[is_punct]).mean().item()))

        nh_clean_mass = float((a_c * m_nh).sum(-1)[is_punct].mean().item()) * 100.0
        nh_cnt = m_nh.sum(-1)
        nh_ok = (nh_cnt > 0) & is_punct
        nh_mean_dist = float(((dist_t * m_nh).sum(-1)[nh_ok] / nh_cnt[nh_ok].float()).mean().item())

        interventions["9_matched_random_group_controls_n20"] = {
            "target_nonHan_clean_mass_pct": round(nh_clean_mass, 2),
            "random_group_clean_mass_mean_pct": round(float(np.mean(rand_clean_masses)), 2),
            "target_nonHan_mean_dist": round(nh_mean_dist, 2),
            "random_group_mean_dist": round(float(np.mean(rand_mean_dists)), 2),
            "random_necessity_drop_mean": round(float(np.mean(rand_nec_drops)), 4),
            "random_necessity_drop_std": round(float(np.std(rand_nec_drops, ddof=1)), 4),
            "random_necessity_pct_of_C_A": round(100.0 * float(np.mean(rand_nec_drops)) / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            "random_sufficiency_recov_mean": round(float(np.mean(rand_suf_recovs)), 4),
            "random_sufficiency_pct_of_C_A": round(100.0 * float(np.mean(rand_suf_recovs)) / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            "random_natural_logit_gap_drop_mean": round(float(np.mean(rand_gap_drops)), 4),
            "random_natural_logit_gap_drop_std": round(float(np.std(rand_gap_drops, ddof=1)), 4),
            "random_natural_logit_gap_pct_of_C_A": round(100.0 * float(np.mean(rand_gap_drops)) / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            "random_mag_matched_logit_shift_drop_mean": round(float(np.mean(rand_mag_matched_drops)), 4),
            "random_mag_matched_logit_shift_drop_std": round(float(np.std(rand_mag_matched_drops, ddof=1)), 4),
            "random_mag_matched_logit_shift_pct_of_C_A": round(100.0 * float(np.mean(rand_mag_matched_drops)) / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            # Legacy keys kept for downstream figure script compatibility
            "random_logit_gap_drop_mean": round(float(np.mean(rand_gap_drops)), 4),
            "random_logit_gap_drop_std": round(float(np.std(rand_gap_drops, ddof=1)), 4),
            "random_logit_gap_pct_of_C_A": round(100.0 * float(np.mean(rand_gap_drops)) / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
        }
        out["causal_interventions"] = interventions

    return out


def load_classical_200(vocab, id_map, device):
    """Load 200 eval + 200 ref external classical poems with clean SIMP_TO_TRAD, Yuan Qu stripping, and deterministic shuffle."""
    ext_dir = ANALYSIS_DIR / "data" / "external_poetry"
    vocab_set = set(vocab) - {"＊"}
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}
    raw_sets = [
        ("tang", ["tang300.json", "poet_tang_0.json", "poet_tang_1000.json"], False, False, None),
        ("song_ci", ["song300.json", "ci_song_0.json"], True, False, None),
        ("huajianji", [f"huajianji_{j}.json" for j in range(1, 6)], True, False, None),
        ("yuanqu", ["yuanqu.json"], True, True, 1500),
    ]
    cands = []
    for gkey, fns, do_s2t, strip_dirs, cap in raw_sets:
        for fn in fns:
            fp = ext_dir / fn
            if not fp.exists():
                continue
            items = json.load(open(fp, encoding="utf-8"))
            if cap is not None:
                items = items[:cap]
            for it in items:
                txt = "".join(it.get("paragraphs", [])).strip()
                if strip_dirs:
                    txt = re.sub(r"[（(][^）)]{1,20}[）)]", "", txt)
                if do_s2t:
                    for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
                        if src_c in txt:
                            txt = txt.replace(src_c, dst_c)
                    txt = "".join(s2t_active.get(ch, ch) for ch in txt)
                seg = txt[:47]
                if len(seg) >= 47 and sum(c in vocab_set for c in seg) / len(seg) >= 0.50:
                    cands.append((gkey, seg, [id_map.get(c, 1) for c in ("~" + seg)][:48]))
    rng = np.random.default_rng(42)
    order = rng.permutation(len(cands))
    seqs, genres = [], []
    seen = set()
    for idx in order:
        gkey, seg, ids = cands[idx]
        if seg in seen:
            continue
        seen.add(seg)
        seqs.append(ids)
        genres.append(gkey)
        if len(seqs) >= 400:
            break
    genre_info = {
        "ext_eval_genres": dict(Counter(genres[:200])),
        "ext_ref_genres": dict(Counter(genres[200:400])),
    }
    return (
        torch.tensor(seqs[:200], device=device, dtype=torch.long),
        torch.tensor(seqs[200:400], device=device, dtype=torch.long),
        genre_info,
    )


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    print(f"Running Experiment 1 (Pre-Softmax Decomposition) on {device} ({dtype})")

    raw_W = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    base_W = {k: v.to(device=device, dtype=dtype) for k, v in raw_W.items()}
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    id_map = {c: i for i, c in enumerate(vocab)}
    punct_ids_t = torch.tensor([id_map[c] for c in ["。", "，", "？", "！"]], device=device, dtype=torch.long)

    causal_mask = torch.ones(128, 128, device=device, dtype=torch.bool).tril()
    neutral_pos = torch.where(
        causal_mask,
        torch.zeros(128, 128, device=device, dtype=dtype),
        torch.full((128, 128), -100000.0, device=device, dtype=dtype),
    )

    gen_poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], device=device, dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], device=device, dtype=torch.long)
    gen_ref_inp, gen_eval_inp, gen_eval_tgt = gen_ref[:, :-1], gen_eval[:, :-1], gen_eval[:, 1:]

    embed = (base_W["input.word"] + base_W["input.meaning"] @ base_W["descriptors"]).T
    unembed = (base_W["output.word"] + base_W["output.meaning"] @ base_W["descriptors"]).T

    p0, p1, p2, pn = base_W["position.0"], base_W["position.1"], base_W["position.2"], neutral_pos
    configs = [
        ("A_original",              {"L0H0": p0, "L1H0": p0, "L0H1": p1, "L1H1": p1, "Pointer": p2}, True),
        ("L0H0_neutral_only",       {"L0H0": pn, "L1H0": p0, "L0H1": p1, "L1H1": p1, "Pointer": p2}, False),
        ("L1H0_neutral_only",       {"L0H0": p0, "L1H0": pn, "L0H1": p1, "L1H1": p1, "Pointer": p2}, True),
        ("A_D_all_neutral",         {"L0H0": pn, "L1H0": pn, "L0H1": pn, "L1H1": pn, "Pointer": pn}, True),
    ]

    results = {"pos_mean": {}, "zero_ablation_check": {}, "external_classical_unk_check": {}, "random_L1H0_H1_control": {}}

    for name, pm, do_causal in configs:
        r_m = analyze_config_presoftmax(
            name, base_W, embed, unembed, causal_mask, pm,
            gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, id_map,
            ablation_mode="pos_mean", run_causal_suite=do_causal,
        )
        results["pos_mean"][name] = r_m
        g_p = r_m["punct_targets"]["between_category_gaps"]["Han_minus_nonHan"]
        g_np = r_m["nonpunct_targets"]["between_category_gaps"]["Han_minus_nonHan"]
        bd = r_m["bilinear_decomposition"]["punct_targets_Han_minus_nonHan"]
        print(
            f"\n[{name} | pos_mean] C_A_p={r_m['C_A_punct']:+.4f} | "
            f"ΔGap(Han-nonHan) punct={g_p['raw_gap_delta']:+.4f} {g_p['raw_gap_delta_ci95']} vs nonp={g_np['raw_gap_delta']:+.4f}"
        )
        print(
            f"  Bilinear: dS_Q={bd['query_term_dS_Q']:+.4f}, dS_K={bd['key_term_dS_K']:+.4f}, dS_QK={bd['interaction_dS_QK']:+.4f} | "
            f"prev64={bd['total_prev64_half']:+.4f} curr64={bd['total_curr64_half']:+.4f} | "
            f"Q_dir={bd['query_direction_only']:+.4f} Q_mag={bd['query_magnitude_only']:+.4f} | "
            f"Q_rmsFrz={bd['query_rms_frozen']:+.4f}"
        )
        c_p = r_m["punct_targets"]["categories"]
        print(
            f"  Centered raw Δ (punct): Han={c_p['han']['centered_raw_delta']:+.4f}, "
            f"nonHan={c_p['non_han']['centered_raw_delta']:+.4f}, "
            f"PrevPunct={c_p['punct']['centered_raw_delta']:+.4f}, BOS={c_p['bos']['centered_raw_delta']:+.4f}, "
            f"d1={c_p['d1_prev']['centered_raw_delta']:+.4f}"
        )
        if do_causal:
            ci = r_m["causal_interventions"]
            for ck in ["1_restore_Han_nonHan_logit_gap", "2_inject_ONLY_Han_nonHan_logit_gap",
                       "3_clean_within_altered_cat_mass", "4_clean_cat_mass_altered_within",
                       "5_restore_Q_direction_keep_free_mag", "6_restore_Q_magnitude_keep_free_dir",
                       "7_restore_all_Keys_keep_free_Q", "8_restore_nonHan_Keys_only"]:
                v = ci[ck]
                print(f"    {ck:38s}: C_A_ret={v['C_A_punct_retained']:+.4f} ({v['C_A_punct_pct_retained']}%) drop={v['drop_from_free_punct']:+.4f} ΔAUC={v['auroc_lift_vs_clamped']:+.4f} d1={v['d1_shift_pp']:+.2f}pp")
            rc = ci["9_matched_random_group_controls_n20"]
            print(f"    Matched random ctrl (n=20)            : nec_drop={rc['random_necessity_drop_mean']:+.4f} ({rc['random_necessity_pct_of_C_A']}%) | suf_recov={rc['random_sufficiency_recov_mean']:+.4f} ({rc['random_sufficiency_pct_of_C_A']}%) | gap_drop={rc['random_logit_gap_drop_mean']:+.4f} ({rc['random_logit_gap_pct_of_C_A']}%)")

        # Robustness check: Zero ablation
        r_z = analyze_config_presoftmax(
            name, base_W, embed, unembed, causal_mask, pm,
            gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, id_map,
            ablation_mode="zero", run_causal_suite=(name in ("A_original", "A_D_all_neutral")),
        )
        results["zero_ablation_check"][name] = r_z
        gz = r_z["punct_targets"]["between_category_gaps"]["Han_minus_nonHan"]["raw_gap_delta"]
        print(f"  [Zero-ablation check] C_A_p={r_z['C_A_punct']:+.4f} ΔGap(Han-nonHan)={gz:+.4f}")

    # Check <unk> category on External Classical 200 poems (clean S->T, shuffled, using MATCHED ext_ref!)
    ext_eval, ext_ref, ext_genre_info = load_classical_200(vocab, id_map, device)
    r_ext = analyze_config_presoftmax(
        "A_original_classical200_ext_ref", base_W, embed, unembed, causal_mask, configs[0][1],
        ext_ref[:, :-1], ext_eval[:, :-1], ext_eval[:, 1:], punct_ids_t, id_map,
        ablation_mode="pos_mean", run_causal_suite=False,
    )
    r_ext["genre_balance"] = ext_genre_info
    r_ext_genref = analyze_config_presoftmax(
        "A_original_classical200_gen_ref", base_W, embed, unembed, causal_mask, configs[0][1],
        gen_ref_inp, ext_eval[:, :-1], ext_eval[:, 1:], punct_ids_t, id_map,
        ablation_mode="pos_mean", run_causal_suite=False,
    )
    results["external_classical_unk_check"] = r_ext
    results["external_classical_unk_check_with_gen_ref"] = r_ext_genref
    ce = r_ext["punct_targets"]["categories"]
    print(
        f"\n[External Classical-200 <unk> check | MATCHED ext_ref] C_A_p={r_ext['C_A_punct']:+.4f} D_init_p={r_ext['D_init_punct']:+.4f} | "
        f"unk n_pos={ce['unk']['mean_n_pos']} | centered Δ: Han={ce['han']['centered_raw_delta']:+.4f}, "
        f"unk={ce['unk']['centered_raw_delta']:+.4f}, punct={ce['punct']['centered_raw_delta']:+.4f} | "
        f"attn shift: unk={ce['unk']['attn_total_shift_pp']:+.2f}pp, punct={ce['punct']['attn_total_shift_pp']:+.2f}pp"
    )
    ceg = r_ext_genref["punct_targets"]["categories"]
    print(
        f"[External Classical-200 <unk> check | CROSS gen_ref]   C_A_p={r_ext_genref['C_A_punct']:+.4f} D_init_p={r_ext_genref['D_init_punct']:+.4f} | "
        f"centered Δ: Han={ceg['han']['centered_raw_delta']:+.4f}, unk={ceg['unk']['centered_raw_delta']:+.4f}, punct={ceg['punct']['centered_raw_delta']:+.4f}"
    )

    # Randomized L1H0 (H1) control (10 seeds) for pre-softmax ΔGap comparison
    l1h0_keys = {"layers.1.heads.0.q", "layers.1.heads.0.k", "layers.1.heads.0.v", "layers.1.heads.0.o"}
    h1_gaps, h1_ca = [], []
    for s_i in range(10):
        g = torch.Generator(device=device)
        g.manual_seed(40000 + s_i)
        W_h = {k: v.clone() for k, v in base_W.items()}
        for tk in l1h0_keys:
            sd = float(base_W[tk].std(unbiased=True).item())
            W_h[tk] = torch.randn(W_h[tk].shape, generator=g, device=device, dtype=dtype) * sd
        rh = analyze_config_presoftmax(
            f"H1_seed{s_i}", W_h, embed, unembed, causal_mask, configs[0][1],
            gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, id_map,
            ablation_mode="pos_mean", run_causal_suite=False,
        )
        h1_gaps.append(rh["punct_targets"]["between_category_gaps"]["Han_minus_nonHan"]["raw_gap_delta"])
        h1_ca.append(rh["C_A_punct"])
    results["random_L1H0_H1_control"] = {
        "n_seeds": 10,
        "C_A_punct_mean": round(float(np.mean(h1_ca)), 5),
        "C_A_punct_std": round(float(np.std(h1_ca, ddof=1)), 5),
        "delta_Han_minus_nonHan_gap_mean": round(float(np.mean(h1_gaps)), 5),
        "delta_Han_minus_nonHan_gap_std": round(float(np.std(h1_gaps, ddof=1)), 5),
    }
    print(f"\n[H1 random L1H0 control (n=10)] C_A_p={results['random_L1H0_H1_control']['C_A_punct_mean']:+.5f} | ΔGap(Han-nonHan)={results['random_L1H0_H1_control']['delta_Han_minus_nonHan_gap_mean']:+.5f} ± {results['random_L1H0_H1_control']['delta_Han_minus_nonHan_gap_std']:.5f}")

    results["meta"] = {"device": str(device), "dtype": "float64", "elapsed_seconds": round(time.time() - t0, 2)}
    out_path = OUT_DIR / "exp1_presoftmax_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved Experiment 1 -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
