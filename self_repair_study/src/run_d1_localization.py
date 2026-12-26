#!/usr/bin/env python3
"""Causal Localization Experiment: Selective d=1 Attention Intervention in L1H0 under L0H0 Ablation.

Tests whether selectively preventing L1H0 from increasing attention to the immediately
preceding character (d = 1, key position j = t - 1) removes L0H0 -> L1H0 punctuation
self-repair while preserving all other attention changes as closely as possible (exact
KL-minimal projection onto {A_{t, t-1} <= A_clean_{t, t-1}}, preserving the exact
conditional distribution A_abl(j | j != t - 1)).

Includes:
  - Necessity tests: one-sided cap (A_{t,t-1} <= A_clean_{t,t-1}) & two-sided pin (A_{t,t-1} == A_clean_{t,t-1})
  - Sufficiency tests: ONLY allow d=1 increase (or exact d=1 shift) while keeping all other
    attention ratios fixed at A_clean
  - Distance specificity controls: exact same cap/pin applied to d=0, d=2, d=3, and d>=2
  - Evaluated under both Free-RMS and All-RMS-Frozen, and both V-free (total head) and V-clamped (pure QK)
  - Datasets: exact unified Generated (n=600) and deduplicated External (n=400)
  - 1,000x document-level cluster bootstrap 95% CIs
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PAPER_ROOT = Path(__file__).resolve().parent.parent.parent
STUDY_ROOT = PAPER_ROOT / "self_repair_study"
RES_DIR = STUDY_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PAPER_ROOT / "src"))
sys.path.insert(0, str(STUDY_ROOT / "src"))

from run_self_repair_study import (  # noqa: E402
    SelfRepairDaughter,
    build_datasets,
    compute_masked_pos_mean,
    doc_ratio_bootstrap,
)
from run_rigorous_randomization import forward_with_l1h0_qk_ov_control  # noqa: E402


def project_single_distance(
    A_base: torch.Tensor,
    A_ref: torch.Tensor,
    dist: int,
    mode: str,
) -> torch.Tensor:
    """Exact KL-minimal projection of attention matrix A_base [B, T, T] at relative distance `dist`.

    Modes:
      - 'cap_le_ref':  A*_{t, t-d} = min(A_base, A_ref); rescale all other j != t-d proportionally.
                       Minimizes KL(A* || A_base) s.t. A*_{t, t-d} <= A_ref_{t, t-d}.
      - 'pin_eq_ref':  A*_{t, t-d} = A_ref_{t, t-d}; rescale all other j != t-d proportionally.
      - 'only_inc_from_ref': Start from A_ref, set d weight to max(A_base, A_ref); rescale other j from A_ref.
      - 'only_eq_from_ref':  Start from A_ref, set d weight to A_base; rescale other j from A_ref.
    """
    _, T, _ = A_base.shape
    device = A_base.device
    out = A_ref.clone() if mode.startswith("only_") else A_base.clone()
    src = A_ref if mode.startswith("only_") else A_base

    t_idx = torch.arange(dist, T, device=device)
    j_idx = t_idx - dist

    # For t == 0 (only 1 causal key exists), no redistribution is possible
    valid_t = t_idx >= 1 if dist == 0 else t_idx >= dist
    t_idx = t_idx[valid_t]
    j_idx = j_idx[valid_t]

    w_base = A_base[:, t_idx, j_idx]  # [B, M]
    w_ref = A_ref[:, t_idx, j_idx]    # [B, M]

    if mode == "cap_le_ref":
        w_new = torch.minimum(w_base, w_ref)
    elif mode == "pin_eq_ref":
        w_new = w_ref
    elif mode == "only_inc_from_ref":
        w_new = torch.maximum(w_base, w_ref)
    elif mode == "only_eq_from_ref":
        w_new = w_base
    else:
        raise ValueError(mode)

    w_src = src[:, t_idx, j_idx]      # [B, M]
    rem_src = (1.0 - w_src).clamp(min=1e-12)
    rem_new = (1.0 - w_new).clamp(min=0.0)
    scale = rem_new / rem_src         # [B, M]

    rows = src[:, t_idx, :] * scale.unsqueeze(-1)
    degen = (1.0 - w_src) < 1e-8
    if degen.any():
        rows = torch.where(degen.unsqueeze(-1), A_ref[:, t_idx, :], rows)
    rows[:, torch.arange(len(t_idx), device=device), j_idx] = w_new
    rows = rows / rows.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    out[:, t_idx, :] = rows
    return out


def project_distance_ge2_cap(A_abl: torch.Tensor, A_clean: torch.Tensor) -> torch.Tensor:
    """Specificity control: cap total weight on all distances d >= 2 at <= clean sum, preserving internal ratios."""
    _, T, _ = A_abl.shape
    device = A_abl.device
    out = A_abl.clone()
    idx = torch.arange(T, device=device)
    ge2_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 2
    for t in range(2, T):
        m_ge2 = ge2_mask[t]
        m_lt2 = (~m_ge2) & (idx <= t)
        s_abl = A_abl[:, t, m_ge2].sum(dim=-1, keepdim=True)
        s_cln = A_clean[:, t, m_ge2].sum(dim=-1, keepdim=True)
        s_new = torch.minimum(s_abl, s_cln)
        sc_ge2 = s_new / s_abl.clamp(min=1e-12)
        sc_lt2 = (1.0 - s_new) / (1.0 - s_abl).clamp(min=1e-12)
        row = A_abl[:, t, :].clone()
        row[:, m_ge2] = row[:, m_ge2] * sc_ge2
        row[:, m_lt2] = row[:, m_lt2] * sc_lt2
        out[:, t, :] = row / row.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return out


def attn_diagnostics(A_int: torch.Tensor, A_clean: torch.Tensor, A_abl: torch.Tensor, pmask: np.ndarray) -> dict:
    """Measure d=1 weight, mean distance, and how closely A_abl's non-d1 conditional distribution was preserved."""
    _, T, _ = A_int.shape
    t_idx = torch.arange(1, T - 1, device=A_int.device)
    pm_t = torch.tensor(pmask, dtype=torch.bool, device=A_int.device)  # [B, 47]
    pm_ge1 = pm_t[:, 1:]  # [B, 46] -> query positions 1..46 where d=1 exists

    Ai = A_int[:, :47, :]
    Ac = A_clean[:, :47, :]
    Aa = A_abl[:, :47, :]

    d1_i = Ai[:, t_idx, t_idx - 1][pm_ge1]
    d1_c = Ac[:, t_idx, t_idx - 1][pm_ge1]
    d1_a = Aa[:, t_idx, t_idx - 1][pm_ge1]

    tv_vs_clean = (0.5 * (Ai - Ac).abs().sum(dim=-1))[pm_t].mean().item()
    tv_vs_abl = (0.5 * (Ai - Aa).abs().sum(dim=-1))[pm_t].mean().item()
    tv_abl_vs_clean = (0.5 * (Aa - Ac).abs().sum(dim=-1))[pm_t].mean().item()

    pos_grid = torch.arange(T, device=A_int.device)
    d1_mask = (pos_grid[:47].unsqueeze(1) - pos_grid.unsqueeze(0)) == 1
    not_d1 = (~d1_mask).unsqueeze(0)
    Ai_nd1 = Ai * not_d1
    Ai_nd1 = Ai_nd1 / Ai_nd1.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    Aa_nd1 = Aa * not_d1
    Aa_nd1 = Aa_nd1 / Aa_nd1.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    Ac_nd1 = Ac * not_d1
    Ac_nd1 = Ac_nd1 / Ac_nd1.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    cond_tv_int_vs_abl = (0.5 * (Ai_nd1 - Aa_nd1).abs().sum(dim=-1))[:, 1:][pm_ge1].mean().item()
    cond_tv_abl_vs_clean = (0.5 * (Aa_nd1 - Ac_nd1).abs().sum(dim=-1))[:, 1:][pm_ge1].mean().item()

    dist_mat = (pos_grid[:47].unsqueeze(1) - pos_grid.unsqueeze(0)).clamp(min=0).float()
    mean_d_i = (Ai * dist_mat).sum(dim=-1)[pm_t].mean().item()

    return {
        "d1_weight_mean": round(float(d1_i.mean().item()), 4),
        "d1_weight_clean": round(float(d1_c.mean().item()), 4),
        "d1_weight_abl": round(float(d1_a.mean().item()), 4),
        "frac_punct_d1_increased_in_abl": round(float((d1_a > d1_c).float().mean().item()), 4),
        "mean_dist": round(mean_d_i, 4),
        "tv_vs_clean": round(tv_vs_clean, 4),
        "tv_vs_abl": round(tv_vs_abl, 4),
        "tv_abl_vs_clean": round(tv_abl_vs_clean, 4),
        "non_d1_cond_tv_vs_abl": round(cond_tv_int_vs_abl, 6),
        "non_d1_cond_tv_abl_vs_clean": round(cond_tv_abl_vs_clean, 4),
    }


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = SelfRepairDaughter(device, dtype=torch.float32)
    datasets = build_datasets(m, device)

    results = {}
    for ds_name in ("generated", "external"):
        ds = datasets[ds_name]
        ids, ref_ids = ds["eval_ids"], ds["ref_ids"]
        ref_lens = ds.get("ref_lens")
        pmask = ds["masks"]["punct"]
        pcnt = pmask.sum(axis=1).astype(np.float64)
        N = ids.shape[0]
        tgt = ids[:, 1:]

        ref_out = m.forward_trace(ref_ids, record=True)
        pos_mean_l0h0 = compute_masked_pos_mean(ref_out["acts"]["L0H0"], ref_lens).expand(N, -1, -1)

        o_clean = m.forward_trace(ids, record=True)
        c_acts, c_rms = o_clean["acts"], o_clean["rms"]
        cl_hook = forward_with_l1h0_qk_ov_control(m, ids, c_acts["L0H0"])
        A_clean, V_clean = cl_hook["A10"], cl_hook["V10"]

        def get_nll(lp):
            return (-lp[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

        def pboot(diff, seed):
            return doc_ratio_bootstrap((diff * pmask).sum(axis=1), pcnt, n_boot=1000, seed=seed)

        ds_out = {
            "n_docs": N,
            "n_punct": int(pmask.sum()),
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "n_eval_ref_overlap": ds.get("n_eval_ref_overlap", 0),
        }

        for rms_tag, frms in [("free_rms", None), ("all_rms_frozen", c_rms)]:
            v_abl = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, frozen_rms=frms)
            A_abl = v_abl["A10"]

            A_specs = {
                "full_clamp_A": A_clean,
                "cap_d1_le_clean": project_single_distance(A_abl, A_clean, dist=1, mode="cap_le_ref"),
                "pin_d1_eq_clean": project_single_distance(A_abl, A_clean, dist=1, mode="pin_eq_ref"),
                "only_d1_inc_allowed": project_single_distance(A_abl, A_clean, dist=1, mode="only_inc_from_ref"),
                "only_d1_eq_allowed": project_single_distance(A_abl, A_clean, dist=1, mode="only_eq_from_ref"),
                "ctrl_cap_d0_le_clean": project_single_distance(A_abl, A_clean, dist=0, mode="cap_le_ref"),
                "ctrl_pin_d0_eq_clean": project_single_distance(A_abl, A_clean, dist=0, mode="pin_eq_ref"),
                "ctrl_cap_d2_le_clean": project_single_distance(A_abl, A_clean, dist=2, mode="cap_le_ref"),
                "ctrl_pin_d2_eq_clean": project_single_distance(A_abl, A_clean, dist=2, mode="pin_eq_ref"),
                "ctrl_cap_d3_le_clean": project_single_distance(A_abl, A_clean, dist=3, mode="cap_le_ref"),
                "ctrl_cap_dge2_le_clean": project_distance_ge2_cap(A_abl, A_clean),
            }

            n_abl_vfree = get_nll(v_abl["log_probs"])
            v_abl_vclamped = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, clean_l1h0_V=V_clean, frozen_rms=frms)
            n_abl_vclamped = get_nll(v_abl_vclamped["log_probs"])
            v_full_AV = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, clean_l1h0_A=A_clean, clean_l1h0_V=V_clean, frozen_rms=frms)
            n_full_AV = get_nll(v_full_AV["log_probs"])
            v_clA_vfree = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, clean_l1h0_A=A_clean, frozen_rms=frms)
            n_clA_vfree = get_nll(v_clA_vfree["log_probs"])

            full_AV_stat = pboot(n_full_AV - n_abl_vfree, 60000)
            full_QK_vfree_stat = pboot(n_clA_vfree - n_abl_vfree, 60001)
            full_QK_vclamped_stat = pboot(n_full_AV - n_abl_vclamped, 60002)

            rms_out = {
                "ref_total_clamp_AV": full_AV_stat,
                "ref_full_QK_vfree": full_QK_vfree_stat,
                "ref_full_QK_vclamped": full_QK_vclamped_stat,
                "interventions": {},
            }

            for idx_k, (iname, A_star) in enumerate(A_specs.items()):
                o_vf = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, clean_l1h0_A=A_star, frozen_rms=frms)
                o_vc = forward_with_l1h0_qk_ov_control(m, ids, pos_mean_l0h0, clean_l1h0_A=A_star, clean_l1h0_V=V_clean, frozen_rms=frms)
                n_vf = get_nll(o_vf["log_probs"])
                n_vc = get_nll(o_vc["log_probs"])

                loss_vf = pboot(n_vf - n_abl_vfree, 60100 + idx_k * 2)
                loss_vc = pboot(n_vc - n_abl_vclamped, 60101 + idx_k * 2)
                recov_vf = pboot(n_clA_vfree - n_vf, 60200 + idx_k * 2)
                recov_vc = pboot(n_full_AV - n_vc, 60201 + idx_k * 2)

                frac_qk_lost_vf = loss_vf["mean"] / max(1e-9, full_QK_vfree_stat["mean"])
                frac_qk_lost_vc = loss_vc["mean"] / max(1e-9, full_QK_vclamped_stat["mean"])
                frac_qk_recov_vf = recov_vf["mean"] / max(1e-9, full_QK_vfree_stat["mean"])
                frac_qk_recov_vc = recov_vc["mean"] / max(1e-9, full_QK_vclamped_stat["mean"])

                rms_out["interventions"][iname] = {
                    "loss_vs_abl_vfree": loss_vf,
                    "loss_vs_abl_vclamped": loss_vc,
                    "recov_vs_Aclean_vfree": recov_vf,
                    "recov_vs_Aclean_vclamped": recov_vc,
                    "share_of_full_QK_lost_vfree": round(frac_qk_lost_vf, 4),
                    "share_of_full_QK_lost_vclamped": round(frac_qk_lost_vc, 4),
                    "share_of_full_QK_recov_vfree": round(frac_qk_recov_vf, 4),
                    "share_of_full_QK_recov_vclamped": round(frac_qk_recov_vc, 4),
                    "diagnostics": attn_diagnostics(A_star, A_clean, A_abl, pmask),
                }

            ds_out[rms_tag] = rms_out

        results[ds_name] = ds_out

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = RES_DIR / "d1_localization_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for ds_name in ("generated", "external"):
        ds_r = results[ds_name]
        print(f"\n==================== {ds_name.upper()} (n={ds_r['n_docs']}, punct={ds_r['n_punct']}) ====================")
        for rms_tag in ("free_rms", "all_rms_frozen"):
            rr = ds_r[rms_tag]
            print(f"\n--- [{rms_tag}] Total_AV={rr['ref_total_clamp_AV']['mean']:+.4f} | Full_QK(Vfree)={rr['ref_full_QK_vfree']['mean']:+.4f} | Full_QK(Vclamp)={rr['ref_full_QK_vclamped']['mean']:+.4f} ---")
            print(f"  {'Intervention':24s} | {'Lost(Vfree)':>11s} {'%QK':>6s} | {'Lost(Vclmp)':>11s} {'%QK':>6s} | {'Recov(Vfr)':>10s} {'%Rec':>6s} | {'d1_wt':>6s} {'non_d1_TV':>9s}")
            for iname, d in rr["interventions"].items():
                lf = d["loss_vs_abl_vfree"]
                lc = d["loss_vs_abl_vclamped"]
                rf = d["recov_vs_Aclean_vfree"]
                dg = d["diagnostics"]
                print(
                    f"  {iname:24s} | {lf['mean']:+11.4f} {d['share_of_full_QK_lost_vfree']*100:5.1f}% | "
                    f"{lc['mean']:+11.4f} {d['share_of_full_QK_lost_vclamped']*100:5.1f}% | "
                    f"{rf['mean']:+10.4f} {d['share_of_full_QK_recov_vfree']*100:5.1f}% | "
                    f"{dg['d1_weight_mean']*100:5.1f}% {dg['non_d1_cond_tv_vs_abl']:9.6f}"
                )
    print(f"\nDone in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
