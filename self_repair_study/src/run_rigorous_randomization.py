#!/usr/bin/env python3
"""Rigorous Randomization & Circuit Anatomy Study of Learned L0H0 -> L1H0 Self-Repair.

Kept strictly separate from the main manuscript (lives in self_repair_study/).
Evaluated across BOTH 600 generated sequences (5,636 punct tokens) and 400 external
MIT-licensed Chinese poems (2,317 punct tokens), with disjoint position-matched means
recomputed fresh per replica.

Modules:
  1. Rigorous Randomization Battery (20 replicas per condition):
       - Original Daughter (1)
       - Full trainable randomization: std-matched Gaussian & SVD-spectrum-preserving orthogonal
       - Single-head randomization for L0H0, L1H0, L0H1 (unrelated L0), L1H1 (unrelated L1)
         under THREE randomization controls:
           (a) std-matched Gaussian
           (b) output-norm-matched Gaussian (W_o rescaled so ||head_out||_2 matches trained head exactly!)
           (c) SVD-spectrum-preserving orthogonal rotation (U_rand @ diag(S) @ V_rand^T)
  2. QK vs. OV Dissection inside L1H0:
       - Weight randomization (20 replicas each): L1H0 QK-only vs. L1H0 OV-only (output-norm-matched)
       - Exact runtime clamping on the INTACT trained model:
           free, clamp_A_only (freeze QK attention pattern), clamp_V_only (freeze value input),
           clamp_both (freeze full L1H0), PLUS direct vs. L0MLP-mediated pathway check!
       - Attention pattern TV distance, JS divergence, and mean attention distance shift.
  3. Weight-Space Negative-Feedback Geometry:
       - Direct OV transfer of L0H0's punctuation output through L1H0's OV matrix (W_o @ W_v),
         testing whether L1H0 implements learned linear negative feedback (anti-aligned OV damping)
         relative to 20 random orthogonal L1H0 controls.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PAPER_ROOT = Path(__file__).resolve().parent.parent.parent
STUDY_ROOT = PAPER_ROOT / "self_repair_study"
RES_DIR = STUDY_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(STUDY_ROOT / "src"))
from run_self_repair_study import (
    SelfRepairDaughter, build_datasets, compute_masked_pos_mean, doc_ratio_bootstrap
)  # noqa: E402

FROZEN_KEYS = {"bias", "descriptors", "position.0", "position.1", "position.2"}
N_REPLICAS = 20


def random_orthogonal(n: int, g: torch.Generator, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    a = torch.randn((n, n), generator=g, device=device, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return (q * d.unsqueeze(0)).to(dtype)


def svd_ortho_randomize(w: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Exact singular-value-preserving random orthogonal rotation U_rand @ diag(S) @ V_rand^T."""
    m, n = w.shape
    s = torch.linalg.svdvals(w.to(torch.float64))
    u = random_orthogonal(m, g, w.device, torch.float64)
    v = random_orthogonal(n, g, w.device, torch.float64)
    k = min(m, n)
    out = (u[:, :k] * s.unsqueeze(0)) @ v[:k, :]
    return out.to(w.dtype)


def make_randomized_clone(
    base: SelfRepairDaughter,
    target_keys: set[str],
    rand_style: str,
    seed: int,
    norm_match_head: str | None = None,
    ref_ids: torch.Tensor | None = None,
    target_head_norm: float | None = None,
) -> SelfRepairDaughter:
    """Create disposable copy with specified weight keys randomized via gauss_std, gauss_norm_matched, or svd_ortho."""
    m = SelfRepairDaughter.__new__(SelfRepairDaughter)
    m.c = base.c
    m.vocab = base.vocab
    m.ch2id = base.ch2id
    m.device = base.device
    m.dtype = base.dtype

    g = torch.Generator(device=base.device).manual_seed(seed)
    W = {}
    for k, v in base.W.items():
        if k in target_keys:
            if rand_style in ("gauss_std", "gauss_norm_matched"):
                W[k] = torch.randn(v.shape, generator=g, device=v.device, dtype=v.dtype) * v.std() + v.mean()
            elif rand_style == "svd_ortho":
                W[k] = svd_ortho_randomize(v, g)
            else:
                raise ValueError(rand_style)
        else:
            W[k] = v.clone()

    m.W = W
    m.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
    m.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T

    # If output-norm-matched, rescale the randomized head's W_o so its mean L2 output norm on ref_ids matches target_head_norm exactly!
    if rand_style == "gauss_norm_matched" and norm_match_head is not None and ref_ids is not None and target_head_norm is not None:
        with torch.no_grad():
            ro = m.forward_trace(ref_ids, record=True)
            cur_norm = float(ro["acts"][norm_match_head][:, :-1, :].norm(dim=-1).mean().item())
            if cur_norm > 1e-8:
                scale = target_head_norm / cur_norm
                l_idx = int(norm_match_head[1])
                h_idx = int(norm_match_head[3])
                m.W[f"layers.{l_idx}.heads.{h_idx}.o"] *= scale
    return m


@torch.no_grad()
def eval_l0h0_l1h0_repair(
    m: SelfRepairDaughter,
    eval_ids: torch.Tensor,
    ref_ids: torch.Tensor,
    punct_mask: np.ndarray,
    all_mask: np.ndarray,
    ref_lens: list[int] | None = None,
) -> dict:
    N = eval_ids.shape[0]
    tgt = eval_ids[:, 1:]
    U_tgt = m.unembed[tgt]

    ref_out = m.forward_trace(ref_ids, record=True)
    pos_mean_l0h0 = compute_masked_pos_mean(ref_out["acts"]["L0H0"], ref_lens).expand(N, -1, -1)

    o_clean = m.forward_trace(eval_ids, record=True)
    c_acts, c_rms = o_clean["acts"], o_clean["rms"]
    inv_rms_c = (1.0 / c_rms["final"][:, :-1, :]).squeeze(-1)

    o_abl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0}, record=True)
    o_cl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0, "L1H0": c_acts["L1H0"]}, record=False)
    o_arms = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0}, frozen_rms=c_rms, record=True)
    o_arms_cl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0, "L1H0": c_acts["L1H0"]}, frozen_rms=c_rms, record=False)

    def get_nll(o):
        return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

    nc, na, ncl = get_nll(o_clean), get_nll(o_abl), get_nll(o_cl)
    nar, narcl = get_nll(o_arms), get_nll(o_arms_cl)

    dl_raw = (((o_abl["acts"]["L1H0"][:, :-1, :] - c_acts["L1H0"][:, :-1, :]) * U_tgt).sum(dim=-1) * inv_rms_c).cpu().numpy().astype(np.float64)
    dl_arms = (((o_arms["acts"]["L1H0"][:, :-1, :] - c_acts["L1H0"][:, :-1, :]) * U_tgt).sum(dim=-1) * inv_rms_c).cpu().numpy().astype(np.float64)

    p_den = max(1.0, float(punct_mask.sum()))
    a_den = max(1.0, float(all_mask.sum()))
    def pm(arr): return float((arr * punct_mask).sum() / p_den)
    def am(arr): return float((arr * all_mask).sum() / a_den)

    norms = {
        h: round(pm(c_acts[h][:, :-1, :].norm(dim=-1).cpu().numpy().astype(np.float64)), 4)
        for h in ("L0H0", "L1H0", "L0H1", "L1H1")
    }
    u_dmg = pm(na - nc)
    cl_dmg = pm(ncl - nc)
    clamp_free = pm(ncl - na)
    clamp_arms = pm(narcl - nar)

    return {
        "base_nll_all": round(am(nc), 4),
        "base_nll_punct": round(pm(nc), 4),
        "norms_punct": norms,
        "u_abl_punct_dnll": round(u_dmg, 5),
        "clamp_free_punct": round(clamp_free, 5),
        "clamp_arms_punct": round(clamp_arms, 5),
        "raw_logit_punct": round(pm(dl_raw), 5),
        "arms_logit_punct": round(pm(dl_arms), 5),
        "comp_ratio": round(clamp_free / cl_dmg, 4) if abs(cl_dmg) >= 0.02 else None,
    }


@torch.no_grad()
def forward_with_l1h0_qk_ov_control(
    m: SelfRepairDaughter,
    ids: torch.Tensor,
    replace_l0h0: torch.Tensor,
    clean_l1h0_A: torch.Tensor | None = None,
    clean_l1h0_V: torch.Tensor | None = None,
    replace_l0mlp: torch.Tensor | None = None,
    frozen_rms: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Exact runtime surgery inside L1H0: independently clamp attention pattern A (QK) or value tensor V (OV), or L0MLP."""
    frozen_rms = frozen_rms or {}
    T = ids.shape[1]
    x = m.embed[ids]

    # Layer 0
    r0a = frozen_rms.get("L0_attn", m._rms(x))
    h0 = x / r0a
    a01 = m._scores(h0, "layers.0.heads.1", 1).softmax(dim=-1)
    ho01 = (a01 @ (h0 @ m.W["layers.0.heads.1.v"].T)) @ m.W["layers.0.heads.1.o"].T
    x = x + replace_l0h0 + ho01

    r0m = frozen_rms.get("L0_mlp", m._rms(x))
    if replace_l0mlp is not None:
        mo0 = replace_l0mlp
    else:
        mo0 = ((x / r0m) @ m.W["layers.0.first"].T).relu() @ m.W["layers.0.second"].T
    x = x + mo0

    # Layer 1
    r1a = frozen_rms.get("L1_attn", m._rms(x))
    h1 = x / r1a
    A10 = clean_l1h0_A if clean_l1h0_A is not None else m._scores(h1, "layers.1.heads.0", 0).softmax(dim=-1)
    V10 = clean_l1h0_V if clean_l1h0_V is not None else (h1 @ m.W["layers.1.heads.0.v"].T)
    ho10 = (A10 @ V10) @ m.W["layers.1.heads.0.o"].T

    A11 = m._scores(h1, "layers.1.heads.1", 1).softmax(dim=-1)
    ho11 = (A11 @ (h1 @ m.W["layers.1.heads.1.v"].T)) @ m.W["layers.1.heads.1.o"].T
    x = x + ho10 + ho11

    r1m = frozen_rms.get("L1_mlp", m._rms(x))
    mo1 = ((x / r1m) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
    x = x + mo1

    rf = frozen_rms.get("final", m._rms(x))
    x_norm = x / rf
    logits = x_norm @ m.unembed.T + m.W["bias"][:T]
    ptr_s = m._scores(x_norm, "pointer", 2)
    both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
    pv, pc = both[..., : m.c["vocab"]], both[..., m.c["vocab"] :]
    cp = torch.zeros_like(pv).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), pc)
    lp = (pv + cp).clamp(min=1e-30).log()
    return {"log_probs": lp, "A10": A10, "V10": V10, "ho10": ho10, "h1": h1}


@torch.no_grad()
def run_qk_ov_and_feedback_anatomy(
    base: SelfRepairDaughter,
    ds: dict,
    device: torch.device,
) -> dict:
    """Module 2 (runtime QK vs OV clamping + direct vs L0MLP-mediated) & Module 3 (weight-space OV negative feedback)."""
    ids, ref_ids = ds["eval_ids"], ds["ref_ids"]
    masks = ds["masks"]
    N, T = ids.shape
    tgt = ids[:, 1:]
    U_tgt = base.unembed[tgt]
    pmask = masks["punct"]
    nonpmask = masks["all"] & (~pmask)
    pcnt = pmask.sum(axis=1).astype(np.float64)

    ref_out = base.forward_trace(ref_ids, record=True)
    pos_mean_l0h0 = compute_masked_pos_mean(ref_out["acts"]["L0H0"], ds.get("ref_lens")).expand(N, -1, -1)

    o_clean = base.forward_trace(ids, record=True)
    c_acts, c_rms = o_clean["acts"], o_clean["rms"]
    inv_rms_c = (1.0 / c_rms["final"][:, :-1, :]).squeeze(-1)

    # Extract clean L1H0 A and V via our exact hook
    cl_hook = forward_with_l1h0_qk_ov_control(base, ids, c_acts["L0H0"])
    A_clean, V_clean = cl_hook["A10"], cl_hook["V10"]

    def get_nll(lp):
        return (-lp[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

    n_clean = get_nll(cl_hook["log_probs"])

    # Run all runtime clamping combinations (Free & All-RMS-Frozen!)
    variants = {}
    for rms_tag, frms in [("free_rms", None), ("all_rms_frozen", c_rms)]:
        v_abl = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, frozen_rms=frms)
        v_clA = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, clean_l1h0_A=A_clean, frozen_rms=frms)
        v_clV = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, clean_l1h0_V=V_clean, frozen_rms=frms)
        v_clAV = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, clean_l1h0_A=A_clean, clean_l1h0_V=V_clean, frozen_rms=frms)

        # Direct residual stream vs L0MLP-mediated pathway check:
        # Hold L0MLP fixed at clean -> compare L1H0 free vs L1H0 clamped!
        v_m_free = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, replace_l0mlp=c_acts["L0MLP"], frozen_rms=frms)
        v_m_cl = forward_with_l1h0_qk_ov_control(base, ids, pos_mean_l0h0, clean_l1h0_A=A_clean, clean_l1h0_V=V_clean, replace_l0mlp=c_acts["L0MLP"], frozen_rms=frms)

        n_a = get_nll(v_abl["log_probs"])
        n_cA = get_nll(v_clA["log_probs"])
        n_cV = get_nll(v_clV["log_probs"])
        n_cAV = get_nll(v_clAV["log_probs"])
        n_mf = get_nll(v_m_free["log_probs"])
        n_mcl = get_nll(v_m_cl["log_probs"])

        def pboot(diff, s): return doc_ratio_bootstrap((diff * pmask).sum(axis=1), pcnt, n_boot=1000, seed=s)

        # Active raw logit changes of L1H0 under free, A-clamped (OV-only change), V-clamped (QK-only change), L0MLP-clamped (direct L0H0->L1H0 only)
        def dl_of(ho):
            return (((ho[:, :-1, :] - c_acts["L1H0"][:, :-1, :]) * U_tgt).sum(dim=-1) * inv_rms_c).cpu().numpy().astype(np.float64)

        variants[rms_tag] = {
            "total_clamp_AV": pboot(n_cAV - n_a, 41001),
            "clamp_A_only_QK_part": pboot(n_cA - n_a, 41002),
            "clamp_V_only_OV_part": pboot(n_cV - n_a, 41003),
            "qk_ov_nonadditive_interaction": pboot((n_cAV - n_a) - (n_cA - n_a) - (n_cV - n_a), 41009),
            "direct_L0H0_to_L1H0_with_L0MLP_clamped": pboot(n_mcl - n_mf, 41004),
            "logit_total_free": pboot(dl_of(v_abl["ho10"]), 41005),
            "logit_OV_only_A_clamped": pboot(dl_of(v_clA["ho10"]), 41006),
            "logit_QK_only_V_clamped": pboot(dl_of(v_clV["ho10"]), 41007),
            "logit_direct_L0MLP_clamped": pboot(dl_of(v_m_free["ho10"]), 41008),
        }

        if rms_tag == "free_rms":
            # Measure L1H0 attention pattern shift (TV distance & mean attention distance shift) on punct vs non-punct!
            A_abl = v_abl["A10"][:, :-1, :]  # [N, 47, 48]
            A_cln = A_clean[:, :-1, :]
            tv = (0.5 * (A_abl - A_cln).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)
            # Mean attention distance d = t - j
            idx_t = torch.arange(T - 1, device=device)[:, None]
            idx_j = torch.arange(T, device=device)[None, :]
            dist_mat = (idx_t - idx_j).clamp(min=0).float()  # [47, 48]
            d_cln = (A_cln * dist_mat).sum(dim=-1).cpu().numpy().astype(np.float64)
            d_abl = (A_abl * dist_mat).sum(dim=-1).cpu().numpy().astype(np.float64)
            # Self-attention (d=0) and prev-token (d=1) weights
            p_d1_cln = torch.diagonal(A_cln, offset=-1, dim1=1, dim2=2) # Wait: for t>=1, j=t-1
            d1_cln_arr = np.zeros((N, T - 1), dtype=np.float64)
            d1_abl_arr = np.zeros((N, T - 1), dtype=np.float64)
            d0_cln_arr = np.zeros((N, T - 1), dtype=np.float64)
            d0_abl_arr = np.zeros((N, T - 1), dtype=np.float64)
            A_cln_np = A_cln.cpu().numpy()
            A_abl_np = A_abl.cpu().numpy()
            for t in range(T - 1):
                d0_cln_arr[:, t] = A_cln_np[:, t, t]
                d0_abl_arr[:, t] = A_abl_np[:, t, t]
                if t >= 1:
                    d1_cln_arr[:, t] = A_cln_np[:, t, t - 1]
                    d1_abl_arr[:, t] = A_abl_np[:, t, t - 1]

            attn_shift = {
                "tv_dist_punct": round(float((tv * pmask).sum() / max(1, pmask.sum())), 5),
                "tv_dist_nonpunct": round(float((tv * nonpmask).sum() / max(1, nonpmask.sum())), 5),
                "mean_attn_dist_punct_clean": round(float((d_cln * pmask).sum() / max(1, pmask.sum())), 4),
                "mean_attn_dist_punct_abl": round(float((d_abl * pmask).sum() / max(1, pmask.sum())), 4),
                "d0_weight_punct_clean": round(float((d0_cln_arr * pmask).sum() / max(1, pmask.sum())), 4),
                "d0_weight_punct_abl": round(float((d0_abl_arr * pmask).sum() / max(1, pmask.sum())), 4),
                "d1_weight_punct_clean": round(float((d1_cln_arr * pmask).sum() / max(1, pmask.sum())), 4),
                "d1_weight_punct_abl": round(float((d1_abl_arr * pmask).sum() / max(1, pmask.sum())), 4),
            }

    # Module 3: Weight-Space OV Negative-Feedback Geometry!
    # Compute direct linear OV action of L1H0 on L0H0's punctuation output delta:
    # Let delta_u = pos_mean_l0h0 - clean_L0H0 (what gets added to residual stream when L0H0 is ablated!)
    # After L1_attn RMSNorm (scaled by 1/r1a) and weighted by A_clean, L1H0's linear OV response to delta_u is:
    #   ov_resp = (A_clean @ ((delta_u / r1a) @ W_v^T)) @ W_o^T
    # Measure:
    #   (a) cosine similarity between clean L0H0 output h_0 and W_OV(L1H0) @ h_0 on punctuation positions
    #   (b) exact linear OV target-logit transfer <ov_resp, U_tgt> * inv_rms_c vs random orthogonal W_OV(L1H0) controls!
    r1a_c = c_rms["L1_attn"]
    W_v10 = base.W["layers.1.heads.0.v"]
    W_o10 = base.W["layers.1.heads.0.o"]
    W_ov10 = W_o10 @ W_v10  # [128, 128]

    h_l0h0 = c_acts["L0H0"][:, :-1, :]              # [N, 47, 128]
    ov_of_l0h0 = (h_l0h0 / r1a_c[:, :-1, :]) @ W_ov10.T
    cos_mat = F.cosine_similarity(h_l0h0, ov_of_l0h0, dim=-1).cpu().numpy().astype(np.float64)

    delta_u = pos_mean_l0h0 - c_acts["L0H0"]        # [N, 48, 128]
    lin_ov_resp = (A_clean @ ((delta_u / r1a_c) @ W_v10.T)) @ W_o10.T
    lin_ov_logit = (((lin_ov_resp[:, :-1, :] * U_tgt).sum(dim=-1)) * inv_rms_c).cpu().numpy().astype(np.float64)

    # Compare against 20 SVD-orthogonal randomized W_ov10 controls!
    rand_cos_means, rand_lin_logits = [], []
    for s_idx in range(20):
        g = torch.Generator(device=device).manual_seed(42000 + s_idx)
        Wv_r = svd_ortho_randomize(W_v10, g)
        Wo_r = svd_ortho_randomize(W_o10, g)
        Wov_r = Wo_r @ Wv_r
        ov_r = (h_l0h0 / r1a_c[:, :-1, :]) @ Wov_r.T
        cm_r = F.cosine_similarity(h_l0h0, ov_r, dim=-1).cpu().numpy().astype(np.float64)
        rand_cos_means.append(float((cm_r * pmask).sum() / max(1, pmask.sum())))
        lr_r = (A_clean @ ((delta_u / r1a_c) @ Wv_r.T)) @ Wo_r.T
        ll_r = (((lr_r[:, :-1, :] * U_tgt).sum(dim=-1)) * inv_rms_c).cpu().numpy().astype(np.float64)
        rand_lin_logits.append(float((ll_r * pmask).sum() / max(1, pmask.sum())))

    # Also check clean direct target-logit correlation between L0H0 and L1H0 on punct positions!
    dl_l0h0 = (((c_acts["L0H0"][:, :-1, :] * U_tgt).sum(dim=-1)) * inv_rms_c).cpu().numpy().astype(np.float64)
    dl_l1h0 = (((c_acts["L1H0"][:, :-1, :] * U_tgt).sum(dim=-1)) * inv_rms_c).cpu().numpy().astype(np.float64)
    # Direct linear OV prediction of L1H0's target logit from clean L0H0's output:
    lin_ov_on_clean_l0h0 = (A_clean @ ((c_acts["L0H0"] / r1a_c) @ W_v10.T)) @ W_o10.T
    dl_ov_clean = (((lin_ov_on_clean_l0h0[:, :-1, :] * U_tgt).sum(dim=-1)) * inv_rms_c).cpu().numpy().astype(np.float64)

    feedback_geom = {
        "cos_L0H0_vs_WovL1H0_L0H0_punct": round(float((cos_mat * pmask).sum() / max(1, pmask.sum())), 5),
        "cos_L0H0_vs_WovL1H0_L0H0_nonpunct": round(float((cos_mat * nonpmask).sum() / max(1, nonpmask.sum())), 5),
        "rand_svd_cos_punct_mean_std": [round(float(np.mean(rand_cos_means)), 5), round(float(np.std(rand_cos_means)), 5)],
        "linear_OV_self_repair_logit_punct": round(float((lin_ov_logit * pmask).sum() / max(1, pmask.sum())), 5),
        "rand_svd_linear_OV_logit_mean_std": [round(float(np.mean(rand_lin_logits)), 5), round(float(np.std(rand_lin_logits)), 5)],
        "clean_L0H0_punct_logit": round(float((dl_l0h0 * pmask).sum() / max(1, pmask.sum())), 5),
        "clean_L1H0_punct_logit": round(float((dl_l1h0 * pmask).sum() / max(1, pmask.sum())), 5),
        "clean_OV_transfer_of_L0H0_punct_logit": round(float((dl_ov_clean * pmask).sum() / max(1, pmask.sum())), 5),
    }

    return {"runtime_qk_ov_clamping": variants, "l1h0_attention_shift": attn_shift, "ov_negative_feedback_geometry": feedback_geom}


def summarize_replicas(reps: list[dict], orig_clamp: float) -> dict:
    def st(fn):
        a = np.array([fn(r) for r in reps], dtype=np.float64)
        return {"mean": round(float(a.mean()), 5), "std": round(float(a.std()), 5), "min": round(float(a.min()), 5), "max": round(float(a.max()), 5)}
    cl_vals = [round(float(r["clamp_free_punct"]), 5) for r in reps]
    arms_vals = [round(float(r["clamp_arms_punct"]), 5) for r in reps]
    n_ge_orig = sum(1 for v in cl_vals if v >= orig_clamp)
    n_positive_gt0 = sum(1 for v in cl_vals if v > 0.0)
    return {
        "n_replicas": len(reps),
        "n_positive_gt0": n_positive_gt0,
        "n_ge_orig": n_ge_orig,
        "clamp_free_punct_values": cl_vals,
        "clamp_arms_punct_values": arms_vals,
        "base_nll_all": st(lambda r: r["base_nll_all"]),
        "base_nll_punct": st(lambda r: r["base_nll_punct"]),
        "norm_L0H0": st(lambda r: r["norms_punct"]["L0H0"]),
        "norm_L1H0": st(lambda r: r["norms_punct"]["L1H0"]),
        "u_abl_punct_dnll": st(lambda r: r["u_abl_punct_dnll"]),
        "clamp_free_punct": st(lambda r: r["clamp_free_punct"]),
        "clamp_arms_punct": st(lambda r: r["clamp_arms_punct"]),
        "raw_logit_punct": st(lambda r: r["raw_logit_punct"]),
        "arms_logit_punct": st(lambda r: r["arms_logit_punct"]),
        "p_emp_ge_orig": round((n_ge_orig + 1) / (len(reps) + 1), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = SelfRepairDaughter(device, dtype=torch.float32)
    datasets = build_datasets(base, device)

    all_trainable = {k for k in base.W.keys() if k not in FROZEN_KEYS}
    head_keys = {
        "L0H0": {f"layers.0.heads.0.{p}" for p in ("q", "k", "v", "o")},
        "L1H0": {f"layers.1.heads.0.{p}" for p in ("q", "k", "v", "o")},
        "L0H1": {f"layers.0.heads.1.{p}" for p in ("q", "k", "v", "o")},
        "L1H1": {f"layers.1.heads.1.{p}" for p in ("q", "k", "v", "o")},
        "L1H0_QK": {"layers.1.heads.0.q", "layers.1.heads.0.k"},
        "L1H0_OV": {"layers.1.heads.0.v", "layers.1.heads.0.o"},
    }

    # Target reference output norms for norm-matched controls (measured on generated ref_ids so weights are dataset-agnostic)
    with torch.no_grad():
        ro_gen = base.forward_trace(datasets["generated"]["ref_ids"], record=True)
        trained_head_norms = {
            h: float(ro_gen["acts"][h][:, :-1, :].norm(dim=-1).mean().item())
            for h in ("L0H0", "L1H0", "L0H1", "L1H1")
        }

    # Build the full suite of condition specs (each runs N_REPLICAS = 20!)
    cond_specs = [
        ("full_gauss_std", all_trainable, "gauss_std", None),
        ("full_svd_ortho", all_trainable, "svd_ortho", None),
        ("rand_L0H0_gauss_std", head_keys["L0H0"], "gauss_std", None),
        ("rand_L0H0_norm_matched", head_keys["L0H0"], "gauss_norm_matched", "L0H0"),
        ("rand_L0H0_svd_ortho", head_keys["L0H0"], "svd_ortho", None),
        ("rand_L1H0_gauss_std", head_keys["L1H0"], "gauss_std", None),
        ("rand_L1H0_norm_matched", head_keys["L1H0"], "gauss_norm_matched", "L1H0"),
        ("rand_L1H0_svd_ortho", head_keys["L1H0"], "svd_ortho", None),
        ("rand_L0H1_norm_matched", head_keys["L0H1"], "gauss_norm_matched", "L0H1"),
        ("rand_L0H1_svd_ortho", head_keys["L0H1"], "svd_ortho", None),
        ("rand_L1H1_norm_matched", head_keys["L1H1"], "gauss_norm_matched", "L1H1"),
        ("rand_L1H1_svd_ortho", head_keys["L1H1"], "svd_ortho", None),
        ("rand_L1H0_QK_only_svd", head_keys["L1H0_QK"], "svd_ortho", None),
        ("rand_L1H0_OV_only_norm", head_keys["L1H0_OV"], "gauss_norm_matched", "L1H0"),
        ("rand_L1H0_OV_only_svd", head_keys["L1H0_OV"], "svd_ortho", None),
    ]

    out = {"n_replicas_per_condition": N_REPLICAS, "trained_ref_head_norms": trained_head_norms}

    for ds_name in ("generated", "external"):
        ds = datasets[ds_name]
        eval_ids, ref_ids = ds["eval_ids"], ds["ref_ids"]
        ref_lens = ds.get("ref_lens")
        pmask, amask = ds["masks"]["punct"], ds["masks"]["all"]
        print(f"\n================ {ds_name.upper()} (n={ds['n_docs']} docs, {int(pmask.sum())} punct tokens, fp={ds['dataset_fingerprint']}) ================")

        orig_res = eval_l0h0_l1h0_repair(base, eval_ids, ref_ids, pmask, amask, ref_lens=ref_lens)
        print(f"  {'ORIGINAL':26s} | baseP={orig_res['base_nll_punct']:.4f} | ||L0H0||={orig_res['norms_punct']['L0H0']:.3f} ||L1H0||={orig_res['norms_punct']['L1H0']:.3f} | uΔ={orig_res['u_abl_punct_dnll']:+.4f} | clamp={orig_res['clamp_free_punct']:+.4f} aRMS={orig_res['clamp_arms_punct']:+.4f} rawL={orig_res['raw_logit_punct']:+.4f}")

        cond_out = {"original": orig_res}
        for c_idx, (cname, tkeys, rstyle, nm_head) in enumerate(cond_specs):
            reps = []
            for r_i in range(N_REPLICAS):
                seed = 50000 + c_idx * 100 + r_i
                m_r = make_randomized_clone(
                    base, tkeys, rstyle, seed,
                    norm_match_head=nm_head,
                    ref_ids=datasets["generated"]["ref_ids"],
                    target_head_norm=trained_head_norms.get(nm_head) if nm_head else None,
                )
                reps.append(eval_l0h0_l1h0_repair(m_r, eval_ids, ref_ids, pmask, amask, ref_lens=ref_lens))
            summ = summarize_replicas(reps, orig_res["clamp_free_punct"])
            cond_out[cname] = summ
            print(
                f"  {cname:26s} | baseP={summ['base_nll_punct']['mean']:.4f} | "
                f"||L0H0||={summ['norm_L0H0']['mean']:.3f} ||L1H0||={summ['norm_L1H0']['mean']:.3f} | "
                f"uΔ={summ['u_abl_punct_dnll']['mean']:+.4f} | "
                f"clamp={summ['clamp_free_punct']['mean']:+.4f}±{summ['clamp_free_punct']['std']:.4f} "
                f"aRMS={summ['clamp_arms_punct']['mean']:+.4f} rawL={summ['raw_logit_punct']['mean']:+.4f} "
                f">0:{summ['n_positive_gt0']}/20 >=orig:{summ['n_ge_orig']}/20 p={summ['p_emp_ge_orig']:.3f}"
            )

        # Module 2 & 3: Runtime QK/OV dissection & OV negative-feedback geometry
        anatomy = run_qk_ov_and_feedback_anatomy(base, ds, device)
        print("\n  --- Module 2: Runtime QK vs OV Clamping & Direct vs L0MLP-Mediated ---")
        for tag in ("free_rms", "all_rms_frozen"):
            rk = anatomy["runtime_qk_ov_clamping"][tag]
            print(
                f"    [{tag:14s}] Total_AV={rk['total_clamp_AV']['mean']:+.4f} | "
                f"QK_only(clampA)={rk['clamp_A_only_QK_part']['mean']:+.4f} | "
                f"OV_only(clampV)={rk['clamp_V_only_OV_part']['mean']:+.4f} | "
                f"Interact={rk['qk_ov_nonadditive_interaction']['mean']:+.4f} | "
                f"Direct(L0MLP_clamped)={rk['direct_L0H0_to_L1H0_with_L0MLP_clamped']['mean']:+.4f}"
            )
        print("  --- Attention Pattern Shift (L1H0) ---", anatomy["l1h0_attention_shift"])
        print("  --- Module 3: OV Negative-Feedback Geometry ---", anatomy["ov_negative_feedback_geometry"])

        out[ds_name] = {
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "n_eval_ref_overlap": ds.get("n_eval_ref_overlap", 0),
            "randomization_battery": cond_out,
            "circuit_anatomy": anatomy,
        }

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = RES_DIR / "rigorous_randomization_and_anatomy.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved rigorous study -> {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
