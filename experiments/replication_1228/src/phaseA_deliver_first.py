#!/usr/bin/env python3
"""Deliver-First Phase A Parity Package (float64):
  1. All 376 Han character start prompts (X alone, ~X clean, L0/L1/joint zero, clamps, LOO mean, RMS frozen, ~債 precision)
  2. All 42 exact probes (P01..P42) with 126 primary target probabilities CSV & full intervention table
  3. Archival passages A (Turing) and B (Laplace) with per-position JSONL, zero & fixed-ref pos-mean (both gen400 len48 w/ tail fallback & sens48 len64), clamps, RMS freeze, d=1..3 cap, AUROC, and thread cross-check log.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    CHECKPOINT_DIR,
    EXP_ROOT,
    PERIOD_ID,
    PUNCT_IDS_PRIMARY,
    PUNCT_ID_SET,
    THREAD_OBSERVATIONS,
    TILDE_ID,
    DaughterEngine,
    compute_masked_pos_mean,
    compute_punct_auroc_metrics,
    get_checkpoint_hashes,
    parse_archival_passages,
    parse_probes_42,
    project_distance_cap_with_diagnostics,
    rounding_interval,
)

DELIVER_DIR = EXP_ROOT / "deliver_first"
SPLITS_DIR = EXP_ROOT / "protocol" / "reference_splits"
DELIVER_DIR.mkdir(parents=True, exist_ok=True)


def check_rounding_match(observed_pct: float, reported_pct: float, decimals: int = 2) -> dict[str, Any]:
    lo, hi = rounding_interval(reported_pct, decimals)
    return {
        "observed_pct": round(observed_pct, 8),
        "reported_pct": reported_pct,
        "rounding_interval": [round(lo, 6), round(hi, 6)],
        "within_rounding_interval": (lo <= observed_pct <= hi),
        "abs_diff_pp": round(abs(observed_pct - reported_pct), 8),
    }


def run_han_376(eng: DaughterEngine) -> dict[str, Any]:
    """Run all 376 Han characters in model vocabulary (float64)."""
    han_ids = eng.han_ids
    N = len(han_ids)
    assert N == 376
    device = eng.device

    # 1. X alone [376, 1]
    ids_x = torch.tensor([[h] for h in han_ids], dtype=torch.long, device=device)
    o_x = eng.forward(ids_x, record=False)
    p_period_x = o_x["probs"][:, 0, PERIOD_ID].cpu().numpy()

    # 2. ~X [376, 2]
    ids_tx = torch.tensor([[TILDE_ID, h] for h in han_ids], dtype=torch.long, device=device)
    o_clean = eng.forward(ids_tx, record=True)
    c_acts = o_clean["acts"]
    c_rms = o_clean["rms"]
    A10_clean = o_clean["A10"]
    V10_clean = o_clean["V10"]

    # Audit clean replay & no-op clamps
    o_noop_av = eng.forward(ids_tx, replace_acts={"L1H0": c_acts["L1H0"]}, record=False)
    o_noop_a = eng.forward(ids_tx, l1h0_A_override=A10_clean, record=False)
    o_noop_v = eng.forward(ids_tx, l1h0_V_override=V10_clean, record=False)
    o_noop_rms = eng.forward(ids_tx, frozen_rms=c_rms, record=False)
    noop_max_err = max(
        float((o_noop_av["probs"] - o_clean["probs"]).abs().max().item()),
        float((o_noop_a["probs"] - o_clean["probs"]).abs().max().item()),
        float((o_noop_v["probs"] - o_clean["probs"]).abs().max().item()),
        float((o_noop_rms["probs"] - o_clean["probs"]).abs().max().item()),
    )
    assert noop_max_err < 1e-13, f"No-op clamp error too high: {noop_max_err}"

    # Zero ablations
    o_l0z = eng.forward(ids_tx, disable={"L0H0"}, record=True)
    o_l1z = eng.forward(ids_tx, disable={"L1H0"}, record=True)
    o_bothz = eng.forward(ids_tx, disable={"L0H0", "L1H0"}, record=True)

    # L0 zero + L1 clamps (normal RMS)
    o_l0z_clAV = eng.forward(ids_tx, disable={"L0H0"}, replace_acts={"L1H0": c_acts["L1H0"]}, record=False)
    o_l0z_clA = eng.forward(ids_tx, disable={"L0H0"}, l1h0_A_override=A10_clean, record=False)
    o_l0z_clV = eng.forward(ids_tx, disable={"L0H0"}, l1h0_V_override=V10_clean, record=False)

    # All-RMS-frozen L0 zero free & clamped
    o_l0z_frms = eng.forward(ids_tx, disable={"L0H0"}, frozen_rms=c_rms, record=True)
    o_l0z_frms_clAV = eng.forward(ids_tx, disable={"L0H0"}, replace_acts={"L1H0": c_acts["L1H0"]}, frozen_rms=c_rms, record=False)
    o_l0z_frms_clA = eng.forward(ids_tx, disable={"L0H0"}, l1h0_A_override=A10_clean, frozen_rms=c_rms, record=False)
    o_l0z_frms_clV = eng.forward(ids_tx, disable={"L0H0"}, l1h0_V_override=V10_clean, frozen_rms=c_rms, record=False)

    # Leave-one-out mean for L0H0 at position 1 from the other 375 ~X prompts
    # Verify pos 0 activations are identical across all 376 prompts (all start with '~')
    l0_act = c_acts["L0H0"]  # [376, 2, 128]
    pos0_spread = float((l0_act[:, 0, :] - l0_act[0:1, 0, :]).abs().max().item())
    assert pos0_spread < 1e-14, f"Pos 0 spread unexpected: {pos0_spread}"
    l0_sum_pos1 = l0_act[:, 1, :].sum(dim=0, keepdim=True)  # [1, 128]
    l0_loo_pos1 = (l0_sum_pos1 - l0_act[:, 1, :]) / (N - 1)  # [376, 128]
    l0_loo_full = l0_act.clone()
    l0_loo_full[:, 1, :] = l0_loo_pos1
    o_l0_loo = eng.forward(ids_tx, replace_acts={"L0H0": l0_loo_full}, record=True)
    o_l0_loo_clAV = eng.forward(ids_tx, replace_acts={"L0H0": l0_loo_full, "L1H0": c_acts["L1H0"]}, record=False)
    o_l0_loo_clA = eng.forward(ids_tx, replace_acts={"L0H0": l0_loo_full}, l1h0_A_override=A10_clean, record=False)
    o_l0_loo_clV = eng.forward(ids_tx, replace_acts={"L0H0": l0_loo_full}, l1h0_V_override=V10_clean, record=False)

    def p_per(o):
        return o["probs"][:, 1, PERIOD_ID].cpu().numpy()

    p_cln = p_per(o_clean)
    p_l0z = p_per(o_l0z)
    p_l1z = p_per(o_l1z)
    p_bothz = p_per(o_bothz)
    p_l0z_clAV = p_per(o_l0z_clAV)
    p_l0z_clA = p_per(o_l0z_clA)
    p_l0z_clV = p_per(o_l0z_clV)
    p_l0z_frms = p_per(o_l0z_frms)
    p_l0z_frms_clAV = p_per(o_l0z_frms_clAV)
    p_l0z_frms_clA = p_per(o_l0z_frms_clA)
    p_l0z_frms_clV = p_per(o_l0z_frms_clV)
    p_l0_loo = p_per(o_l0_loo)
    p_l0_loo_clAV = p_per(o_l0_loo_clAV)

    # Attention to '~' (key j=0 at query t=1, i.e., d=1) in L1H0
    attn_tilde_cln = A10_clean[:, 1, 0].cpu().numpy()
    attn_tilde_l0z = o_l0z["A10"][:, 1, 0].cpu().numpy()
    attn_tilde_loo = o_l0_loo["A10"][:, 1, 0].cpu().numpy()

    # Exact ~債 check
    zhai_idx = han_ids.index(eng.ch2id["債"])
    le_idx = han_ids.index(eng.ch2id["了"])
    yu_idx = han_ids.index(eng.ch2id["雨"])

    # Export per-character CSV
    csv_path = DELIVER_DIR / "han376_start_prompts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "token_id", "char", "P_period_X_alone", "P_period_tildeX_clean",
            "P_period_L0_zero", "P_period_L1_zero", "P_period_both_zero",
            "P_period_L0_zero_L1_clampAV", "P_period_L0_zero_L1_clampA", "P_period_L0_zero_L1_clampV",
            "P_period_L0_zero_rmsFrozen_free", "P_period_L0_zero_rmsFrozen_clampAV",
            "P_period_L0_loo_mean", "P_period_L0_loo_mean_L1_clampAV",
            "L1H0_attn_to_tilde_clean", "L1H0_attn_to_tilde_L0_zero", "L1H0_attn_to_tilde_L0_loo",
        ])
        for i, tid in enumerate(han_ids):
            w.writerow([
                tid, eng.vocab[tid],
                f"{p_period_x[i]:.12f}", f"{p_cln[i]:.12f}",
                f"{p_l0z[i]:.12f}", f"{p_l1z[i]:.12f}", f"{p_bothz[i]:.12f}",
                f"{p_l0z_clAV[i]:.12f}", f"{p_l0z_clA[i]:.12f}", f"{p_l0z_clV[i]:.12f}",
                f"{p_l0z_frms[i]:.12f}", f"{p_l0z_frms_clAV[i]:.12f}",
                f"{p_l0_loo[i]:.12f}", f"{p_l0_loo_clAV[i]:.12f}",
                f"{attn_tilde_cln[i]:.12f}", f"{attn_tilde_l0z[i]:.12f}", f"{attn_tilde_loo[i]:.12f}",
            ])

    obs = THREAD_OBSERVATIONS["han376"]
    crosscheck = {
        "X_alone_P_period": check_rounding_match(float(p_period_x.mean() * 100), obs["X_alone_P_period_pct"], 2),
        "tilde_X_clean_P_period": check_rounding_match(float(p_cln.mean() * 100), obs["tilde_X_clean_P_period_pct"], 2),
        "L0_zero_P_period": check_rounding_match(float(p_l0z.mean() * 100), obs["L0_zero_P_period_pct"], 2),
        "L1_zero_P_period": check_rounding_match(float(p_l1z.mean() * 100), obs["L1_zero_P_period_pct"], 2),
        "joint_zero_P_period": check_rounding_match(float(p_bothz.mean() * 100), obs["joint_zero_P_period_pct"], 2),
        "L0_zero_L1_clean_clamp_P_period": check_rounding_match(float(p_l0z_clAV.mean() * 100), obs["L0_zero_L1_clean_clamp_P_period_pct"], 2),
        "L0_loo_mean_P_period": check_rounding_match(float(p_l0_loo.mean() * 100), obs["L0_loo_mean_P_period_pct"], 2),
        "mean_attn_to_tilde_clean": check_rounding_match(float(attn_tilde_cln.mean() * 100), obs["mean_attn_to_tilde_clean_pct"], 2),
        "mean_attn_to_tilde_L0zero": check_rounding_match(float(attn_tilde_l0z.mean() * 100), obs["mean_attn_to_tilde_L0zero_pct"], 2),
        "rms_frozen_L0_zero_free": check_rounding_match(float(p_l0z_frms.mean() * 100), obs["rms_frozen_L0_zero_free_pct"], 2),
        "rms_frozen_L0_zero_clamped": check_rounding_match(float(p_l0z_frms_clAV.mean() * 100), obs["rms_frozen_L0_zero_clamped_pct"], 2),
        "tilde_zhai_L0_zero_exact": check_rounding_match(float(p_l0z[zhai_idx] * 100), obs["tilde_zhai_L0_zero_pct"], 6),
    }

    return {
        "n_han_chars": N,
        "noop_clamp_max_abs_prob_err": noop_max_err,
        "pos0_l0h0_max_spread": pos0_spread,
        "note": "P(。) on arbitrary ~X prompts is a diagnostic only, never accuracy or loss recovery.",
        "summary_pct": {
            "X_alone_P_period": round(float(p_period_x.mean() * 100), 6),
            "tilde_X_clean_P_period": round(float(p_cln.mean() * 100), 6),
            "L0_zero_P_period": round(float(p_l0z.mean() * 100), 6),
            "L1_zero_P_period": round(float(p_l1z.mean() * 100), 6),
            "joint_zero_P_period": round(float(p_bothz.mean() * 100), 6),
            "L0_zero_L1_clampAV_P_period": round(float(p_l0z_clAV.mean() * 100), 6),
            "L0_zero_L1_clampA_P_period": round(float(p_l0z_clA.mean() * 100), 6),
            "L0_zero_L1_clampV_P_period": round(float(p_l0z_clV.mean() * 100), 6),
            "rms_frozen_L0_zero_free_P_period": round(float(p_l0z_frms.mean() * 100), 6),
            "rms_frozen_L0_zero_clampAV_P_period": round(float(p_l0z_frms_clAV.mean() * 100), 6),
            "rms_frozen_L0_zero_clampA_P_period": round(float(p_l0z_frms_clA.mean() * 100), 6),
            "rms_frozen_L0_zero_clampV_P_period": round(float(p_l0z_frms_clV.mean() * 100), 6),
            "L0_loo_mean_P_period": round(float(p_l0_loo.mean() * 100), 6),
            "L0_loo_mean_L1_clampAV_P_period": round(float(p_l0_loo_clAV.mean() * 100), 6),
            "mean_L1H0_attn_to_tilde_clean": round(float(attn_tilde_cln.mean() * 100), 6),
            "mean_L1H0_attn_to_tilde_L0_zero": round(float(attn_tilde_l0z.mean() * 100), 6),
            "mean_L1H0_attn_to_tilde_L0_loo": round(float(attn_tilde_loo.mean() * 100), 6),
        },
        "spot_checks_pct": {
            "~債": {"clean": float(p_cln[zhai_idx] * 100), "L0_zero": float(p_l0z[zhai_idx] * 100), "L1_zero": float(p_l1z[zhai_idx] * 100)},
            "~了": {"clean": float(p_cln[le_idx] * 100), "L0_zero": float(p_l0z[le_idx] * 100), "L1_zero": float(p_l1z[le_idx] * 100)},
            "~雨": {"clean": float(p_cln[yu_idx] * 100), "L0_zero": float(p_l0z[yu_idx] * 100), "L1_zero": float(p_l1z[yu_idx] * 100)},
        },
        "thread_crosscheck": crosscheck,
        "all_crosschecks_within_rounding": all(v["within_rounding_interval"] for v in crosscheck.values()),
        "csv_path": "deliver_first/han376_start_prompts.csv",
    }


def compute_fixed_ref_means(eng: DaughterEngine, split_json: Path) -> dict[str, Any]:
    sp = json.loads(split_json.read_text(encoding="utf-8"))
    ref_ids_list = sp["ref_ids"]
    ref_lens = sp["ref_lens"]
    max_len = max(ref_lens)
    mat = np.zeros((len(ref_ids_list), max_len), dtype=np.int64)
    for i, s in enumerate(ref_ids_list):
        mat[i, : len(s)] = s
    ref_t = torch.tensor(mat, dtype=torch.long, device=eng.device)
    out_ref = eng.forward(ref_t, record=True)
    means = {}
    counts = {}
    fallbacks = {}
    for comp in ("L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP"):
        m_t, cnt, fb = compute_masked_pos_mean(out_ref["acts"][comp], ref_lens)
        means[comp] = m_t  # [1, max_len, 128]
        counts[comp] = cnt
        fallbacks[comp] = fb
    return {
        "split_name": sp["split_name"],
        "fingerprint": sp["dataset_fingerprint"],
        "n_ref": len(ref_ids_list),
        "max_len": max_len,
        "means": means,
        "counts": counts,
        "fallbacks": fallbacks,
    }


def slice_pos_mean_with_tail_fallback(
    ref_bundle: dict[str, Any], comp: str, target_len: int
) -> tuple[torch.Tensor, list[int], list[bool]]:
    """Slice [1, target_len, 128] from ref_bundle; if target_len > ref max_len, pad tail with global valid mean and log it."""
    m_full = ref_bundle["means"][comp]  # [1, R, 128]
    R = m_full.shape[1]
    cnt_full = ref_bundle["counts"][comp]
    fb_full = ref_bundle["fallbacks"][comp]
    if target_len <= R:
        return m_full[:, :target_len, :], cnt_full[:target_len], fb_full[:target_len]
    # Global weighted mean across all valid reference positions
    w = torch.tensor(cnt_full, dtype=m_full.dtype, device=m_full.device).view(1, R, 1)
    glob = (m_full * w).sum(dim=1, keepdim=True) / w.sum().clamp(min=1.0)
    tail = glob.expand(1, target_len - R, -1)
    out = torch.cat([m_full, tail], dim=1)
    cnt = cnt_full + [0] * (target_len - R)
    fb = fb_full + [True] * (target_len - R)
    return out, cnt, fb


def run_probes_42(eng: DaughterEngine, ref_gen400: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all 42 exact probes across clean, zero, fixed-ref pos-mean, clamps, RMS-frozen, and d=1..3 caps."""
    probes = parse_probes_42(eng.ch2id)
    device = eng.device

    triples_rows = []
    full_rows = []
    probe_summaries = []

    for pr in probes:
        ids = torch.tensor([pr["prompt_ids"]], dtype=torch.long, device=device)
        T = ids.shape[1]
        t_last = T - 1
        tgt = pr["target_id"]
        prev_key_char = eng.vocab[pr["prompt_ids"][t_last - 1]] if t_last >= 1 else ""

        o_cln = eng.forward(ids, record=True)
        c_acts, c_rms = o_cln["acts"], o_cln["rms"]
        A10_cln, V10_cln = o_cln["A10"], o_cln["V10"]

        # Position-matched mean from fixed gen400 reference (never pooled with LOO!)
        l0_pm, _, _ = slice_pos_mean_with_tail_fallback(ref_gen400, "L0H0", T)
        l1_pm, _, _ = slice_pos_mean_with_tail_fallback(ref_gen400, "L1H0", T)

        def eval_out(o, cond_name: str, baseline: str, rms_mode: str) -> dict[str, Any]:
            p_all = o["probs"][0, t_last]
            p_tgt = float(p_all[tgt].item())
            p_per = float(p_all[PERIOD_ID].item())
            nll = float(-math.log(max(p_tgt, 1e-300)))
            d1_w = float(o["A10"][0, t_last, t_last - 1].item()) if ("A10" in o and t_last >= 1) else None
            return {
                "probe_id": pr["probe_id"],
                "raw": pr["raw"],
                "prompt": pr["prompt"],
                "target_char": pr["target_char"],
                "target_id": tgt,
                "ctx_len_excl_tilde": pr["ctx_len_excl_tilde"],
                "position_t": t_last,
                "d1_key_char": prev_key_char,
                "target_is_punct": pr["target_is_punct"],
                "baseline": baseline,
                "rms_mode": rms_mode,
                "condition": cond_name,
                "P_target": p_tgt,
                "P_period": p_per,
                "NLL": nll,
                "L1H0_d1_weight": d1_w,
            }

        row_cln = eval_out(o_cln, "clean", "none", "normal")
        full_rows.append(row_cln)

        # Evaluate both zero and fixed_ref_gen400_pos_mean baselines
        per_probe_metrics = {"probe_id": pr["probe_id"], "raw": pr["raw"], "prompt": pr["prompt"], "target_char": pr["target_char"], "ctx_len_excl_tilde": pr["ctx_len_excl_tilde"], "target_is_punct": pr["target_is_punct"], "clean": row_cln}

        for bname, l0_rep, l1_rep in [
            ("zero", torch.zeros_like(c_acts["L0H0"]), torch.zeros_like(c_acts["L1H0"])),
            ("fixed_ref_gen400_pos_mean", l0_pm, l1_pm),
        ]:
            b_res = {}
            for rms_mode, frms in [("normal", None), ("all_rms_frozen", c_rms)]:
                o_l0 = eng.forward(ids, replace_acts={"L0H0": l0_rep}, frozen_rms=frms, record=True)
                o_l1 = eng.forward(ids, replace_acts={"L1H0": l1_rep}, frozen_rms=frms, record=True)
                o_both = eng.forward(ids, replace_acts={"L0H0": l0_rep, "L1H0": l1_rep}, frozen_rms=frms, record=True)
                o_clAV = eng.forward(ids, replace_acts={"L0H0": l0_rep, "L1H0": c_acts["L1H0"]}, frozen_rms=frms, record=True)
                o_clA = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_A_override=A10_cln, frozen_rms=frms, record=True)
                o_clV = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_V_override=V10_cln, frozen_rms=frms, record=True)

                r_l0 = eval_out(o_l0, "L0H0_off_free", bname, rms_mode)
                r_l1 = eval_out(o_l1, "L1H0_off", bname, rms_mode)
                r_both = eval_out(o_both, "both_off", bname, rms_mode)
                r_clAV = eval_out(o_clAV, "L0H0_off_L1H0_clampAV", bname, rms_mode)
                r_clA = eval_out(o_clA, "L0H0_off_L1H0_clampA", bname, rms_mode)
                r_clV = eval_out(o_clV, "L0H0_off_L1H0_clampV", bname, rms_mode)
                full_rows.extend([r_l0, r_l1, r_both, r_clAV, r_clA, r_clV])

                # Distance caps d=0,1,2,3 (where eligible at t_last)
                dcap_res = {}
                for dist in (0, 1, 2, 3):
                    A_cap, diag = project_distance_cap_with_diagnostics(o_l0["A10"], A10_cln, dist=dist)
                    o_cap = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_A_override=A_cap, frozen_rms=frms, record=True)
                    r_cap = eval_out(o_cap, f"L0H0_off_cap_d{dist}", bname, rms_mode)
                    full_rows.append(r_cap)
                    dcap_res[f"d{dist}"] = {
                        "NLL": r_cap["NLL"],
                        "C_cap": r_cap["NLL"] - r_l0["NLL"],
                        "diag": diag,
                    }

                C_AV = r_clAV["NLL"] - r_l0["NLL"]
                C_A = r_clA["NLL"] - r_l0["NLL"]
                C_V = r_clV["NLL"] - r_l0["NLL"]
                I_joint = r_both["NLL"] - r_l0["NLL"] - r_l1["NLL"] + row_cln["NLL"]

                b_res[rms_mode] = {
                    "NLL_clean": row_cln["NLL"],
                    "NLL_L0_free": r_l0["NLL"],
                    "NLL_L1_off": r_l1["NLL"],
                    "NLL_both_off": r_both["NLL"],
                    "NLL_clampAV": r_clAV["NLL"],
                    "NLL_clampA": r_clA["NLL"],
                    "NLL_clampV": r_clV["NLL"],
                    "C_AV": C_AV,
                    "C_A": C_A,
                    "C_V": C_V,
                    "loss_vs_intact_free": r_l0["NLL"] - row_cln["NLL"],
                    "loss_vs_intact_clampAV": r_clAV["NLL"] - row_cln["NLL"],
                    "joint_interaction_I": I_joint,
                    "d1_clean": row_cln["L1H0_d1_weight"],
                    "d1_L0_off": r_l0["L1H0_d1_weight"],
                    "P_target_L0_free": r_l0["P_target"],
                    "P_target_L1_off": r_l1["P_target"],
                    "P_period_L0_free": r_l0["P_period"],
                    "distance_caps": dcap_res,
                }
            per_probe_metrics[bname] = b_res

        probe_summaries.append(per_probe_metrics)
        triples_rows.append({
            "probe_id": pr["probe_id"],
            "raw": pr["raw"],
            "prompt": pr["prompt"],
            "target_char": pr["target_char"],
            "target_id": tgt,
            "ctx_len_excl_tilde": pr["ctx_len_excl_tilde"],
            "target_is_punct": pr["target_is_punct"],
            "P_target_clean": row_cln["P_target"],
            "P_target_L0_zero": per_probe_metrics["zero"]["normal"]["P_target_L0_free"],
            "P_target_L1_zero": per_probe_metrics["zero"]["normal"]["P_target_L1_off"],
            "P_target_clean_pct": row_cln["P_target"] * 100.0,
            "P_target_L0_zero_pct": per_probe_metrics["zero"]["normal"]["P_target_L0_free"] * 100.0,
            "P_target_L1_zero_pct": per_probe_metrics["zero"]["normal"]["P_target_L1_off"] * 100.0,
        })

    # Write 42x3 triples CSV (126 primary probabilities) and full intervention CSV
    triples_csv = DELIVER_DIR / "probes_42_triples.csv"
    with triples_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(triples_rows[0].keys()))
        w.writeheader()
        for r in triples_rows:
            w.writerow(r)

    full_csv = DELIVER_DIR / "probes_42_full_interventions.csv"
    with full_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(full_rows[0].keys()))
        w.writeheader()
        for r in full_rows:
            w.writerow(r)

    # Cross-check the three supplied period triples (~債, ~了, ~雨)
    by_prompt = {r["prompt"]: r for r in triples_rows}
    triple_checks = {}
    for pkey, obs_vals in THREAD_OBSERVATIONS["probe_triples_pct"].items():
        row = by_prompt[pkey]
        triple_checks[pkey] = {
            "clean": check_rounding_match(row["P_target_clean_pct"], obs_vals["clean"], 2),
            "L0_zero": check_rounding_match(row["P_target_L0_zero_pct"], obs_vals["L0_zero"], 2),
            "L1_zero": check_rounding_match(row["P_target_L1_zero_pct"], obs_vals["L1_zero"], 2),
        }

    # Aggregate summaries by context length (1, 2, 3) and target type (non_punct vs period)
    def agg_group(items: list[dict[str, Any]]) -> dict[str, Any]:
        out = {"n": len(items)}
        for bname in ("zero", "fixed_ref_gen400_pos_mean"):
            out[bname] = {}
            for rms_mode in ("normal", "all_rms_frozen"):
                vals = [it[bname][rms_mode] for it in items]
                out[bname][rms_mode] = {
                    "mean_NLL_clean": round(float(np.mean([v["NLL_clean"] for v in vals])), 6),
                    "mean_NLL_L0_free": round(float(np.mean([v["NLL_L0_free"] for v in vals])), 6),
                    "mean_C_AV": round(float(np.mean([v["C_AV"] for v in vals])), 6),
                    "mean_C_A": round(float(np.mean([v["C_A"] for v in vals])), 6),
                    "mean_C_V": round(float(np.mean([v["C_V"] for v in vals])), 6),
                    "mean_loss_vs_intact_free": round(float(np.mean([v["loss_vs_intact_free"] for v in vals])), 6),
                    "mean_joint_I": round(float(np.mean([v["joint_interaction_I"] for v in vals])), 6),
                    "mean_d1_clean_pct": round(float(np.mean([v["d1_clean"] * 100 for v in vals])), 4),
                    "mean_d1_L0_off_pct": round(float(np.mean([v["d1_L0_off"] * 100 for v in vals])), 4),
                }
        return out

    aggregates = {
        "all_42": agg_group(probe_summaries),
        "non_punct_39": agg_group([p for p in probe_summaries if not p["target_is_punct"]]),
        "period_3": agg_group([p for p in probe_summaries if p["target_is_punct"]]),
        "by_ctx_len": {
            f"len_{L}": agg_group([p for p in probe_summaries if p["ctx_len_excl_tilde"] == L])
            for L in (1, 2, 3)
        },
    }

    return {
        "n_probes": 42,
        "n_non_punct": 39,
        "n_period": 3,
        "ctx_len_counts": {"1": 31, "2": 9, "3": 2},
        "caveat": "These 42 probes (only 3 period targets, all length-1 prompts) cannot alone establish a general punctuation effect.",
        "aggregates": aggregates,
        "triple_crosscheck": triple_checks,
        "all_triples_within_rounding": all(
            c["within_rounding_interval"] for p in triple_checks.values() for c in p.values()
        ),
        "triples_csv": "deliver_first/probes_42_triples.csv",
        "full_csv": "deliver_first/probes_42_full_interventions.csv",
    }


def run_archival_passage(
    eng: DaughterEngine,
    passage: dict[str, Any],
    ref_bundles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Full teacher-forced analysis + per-position JSONL for one archival passage (A or B)."""
    pkey = passage["id"]
    ids_list = passage["ids"]
    T = len(ids_list)
    device = eng.device
    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    tgt = ids[:, 1:]  # [1, T-1]

    # Masks over positions t = 0..T-2 (predicting ids[t+1])
    Tm1 = T - 1
    tgt_np = tgt[0].cpu().numpy()
    valid_all = np.ones((1, Tm1), dtype=bool)
    valid_excl_first = np.ones((1, Tm1), dtype=bool)
    valid_excl_first[0, 0] = False  # Exclude first target (t=0) from primary punctuation analysis
    punct_mask = valid_excl_first & np.isin(tgt_np[None, :], PUNCT_IDS_PRIMARY)
    ordinary_mask = valid_excl_first & (~punct_mask)
    final_period_mask = np.zeros((1, Tm1), dtype=bool)
    if tgt_np[-1] == PERIOD_ID:
        final_period_mask[0, -1] = True

    o_cln = eng.forward(ids, record=True)
    c_acts, c_rms = o_cln["acts"], o_cln["rms"]
    A10_cln, V10_cln = o_cln["A10"], o_cln["V10"]

    def per_pos_nll(o) -> np.ndarray:
        p = o["probs"][0, :-1, :].cpu().numpy()
        p_t = np.clip(p[np.arange(Tm1), tgt_np], 1e-300, 1.0)
        return -np.log(p_t)

    def per_pos_ptgt(o) -> np.ndarray:
        p = o["probs"][0, :-1, :].cpu().numpy()
        return p[np.arange(Tm1), tgt_np]

    def per_pos_pper(o) -> np.ndarray:
        return o["probs"][0, :-1, PERIOD_ID].cpu().numpy()

    def per_pos_d1(o) -> np.ndarray:
        arr = np.full(Tm1, np.nan, dtype=np.float64)
        A = o["A10"][0].cpu().numpy()
        for t in range(1, Tm1):
            arr[t] = A[t, t - 1]
        return arr

    nll_cln = per_pos_nll(o_cln)
    ptgt_cln = per_pos_ptgt(o_cln)
    pper_cln = per_pos_pper(o_cln)
    d1_cln = per_pos_d1(o_cln)

    # Baselines: zero + each fixed reference bundle (gen400 len48 w/ tail fallback, sens48 len64 no fallback)
    baselines: list[tuple[str, torch.Tensor, torch.Tensor, dict[str, Any]]] = [
        ("zero", torch.zeros_like(c_acts["L0H0"]), torch.zeros_like(c_acts["L1H0"]), {"type": "zero"}),
    ]
    for rname, rbund in ref_bundles.items():
        l0_pm, cnt0, fb0 = slice_pos_mean_with_tail_fallback(rbund, "L0H0", T)
        l1_pm, cnt1, fb1 = slice_pos_mean_with_tail_fallback(rbund, "L1H0", T)
        baselines.append((
            rname,
            l0_pm,
            l1_pm,
            {
                "type": "fixed_disjoint_pos_mean",
                "split_name": rbund["split_name"],
                "fingerprint": rbund["fingerprint"],
                "n_ref": rbund["n_ref"],
                "n_positions_using_tail_fallback": int(sum(fb0)),
                "fallback_positions": [i for i, f in enumerate(fb0) if f],
                "min_ref_count_nonfallback": int(min(c for c in cnt0 if c > 0)),
            },
        ))

    jsonl_records = []
    # Emit clean per-position rows
    for t in range(Tm1):
        jsonl_records.append({
            "passage_id": pkey,
            "baseline": "clean",
            "rms_mode": "normal",
            "condition": "clean",
            "position_t": t,
            "input_char": eng.vocab[ids_list[t]],
            "input_id": ids_list[t],
            "d1_key_char": eng.vocab[ids_list[t - 1]] if t >= 1 else None,
            "d1_key_id": ids_list[t - 1] if t >= 1 else None,
            "target_char": eng.vocab[int(tgt_np[t])],
            "target_id": int(tgt_np[t]),
            "is_first_target": (t == 0),
            "is_eligible_primary": bool(valid_excl_first[0, t]),
            "is_punct_target": bool(punct_mask[0, t]),
            "is_final_period": bool(final_period_mask[0, t]),
            "P_target": float(ptgt_cln[t]),
            "P_period": float(pper_cln[t]),
            "NLL": float(nll_cln[t]),
            "L1H0_d1_weight": None if np.isnan(d1_cln[t]) else float(d1_cln[t]),
        })

    summary_by_baseline = {}
    for bname, l0_rep, l1_rep, bmeta in baselines:
        bres = {"meta": bmeta}
        for rms_mode, frms in [("normal", None), ("all_rms_frozen", c_rms)]:
            o_l0 = eng.forward(ids, replace_acts={"L0H0": l0_rep}, frozen_rms=frms, record=True)
            o_l1 = eng.forward(ids, replace_acts={"L1H0": l1_rep}, frozen_rms=frms, record=True)
            o_both = eng.forward(ids, replace_acts={"L0H0": l0_rep, "L1H0": l1_rep}, frozen_rms=frms, record=True)
            o_clAV = eng.forward(ids, replace_acts={"L0H0": l0_rep, "L1H0": c_acts["L1H0"]}, frozen_rms=frms, record=True)
            o_clA = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_A_override=A10_cln, frozen_rms=frms, record=True)
            o_clV = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_V_override=V10_cln, frozen_rms=frms, record=True)

            n_l0 = per_pos_nll(o_l0)
            n_l1 = per_pos_nll(o_l1)
            n_both = per_pos_nll(o_both)
            n_clAV = per_pos_nll(o_clAV)
            n_clA = per_pos_nll(o_clA)
            n_clV = per_pos_nll(o_clV)
            d1_l0 = per_pos_d1(o_l0)

            # Distance caps d=0,1,2,3
            pmask_t = torch.tensor(punct_mask, dtype=torch.bool, device=device)
            dcaps = {}
            for dist in (0, 1, 2, 3):
                A_cap, diag = project_distance_cap_with_diagnostics(o_l0["A10"], A10_cln, dist=dist, eval_mask=pmask_t)
                o_cap = eng.forward(ids, replace_acts={"L0H0": l0_rep}, l1h0_A_override=A_cap, frozen_rms=frms, record=True)
                n_cap = per_pos_nll(o_cap)
                dcaps[f"d{dist}"] = {
                    "C_cap_punct": round(float((n_cap - n_l0)[punct_mask[0]].mean()), 6),
                    "C_cap_all_excl_first": round(float((n_cap - n_l0)[valid_excl_first[0]].mean()), 6),
                    "diag_punct": diag,
                }

            def sub_summary(m_bool: np.ndarray) -> dict[str, Any]:
                idx = m_bool[0]
                if not idx.any():
                    return {"n": 0}
                return {
                    "n": int(idx.sum()),
                    "NLL_clean": round(float(nll_cln[idx].mean()), 6),
                    "NLL_L0_free": round(float(n_l0[idx].mean()), 6),
                    "NLL_L1_off": round(float(n_l1[idx].mean()), 6),
                    "NLL_both_off": round(float(n_both[idx].mean()), 6),
                    "NLL_clampAV": round(float(n_clAV[idx].mean()), 6),
                    "NLL_clampA": round(float(n_clA[idx].mean()), 6),
                    "NLL_clampV": round(float(n_clV[idx].mean()), 6),
                    "C_AV": round(float((n_clAV - n_l0)[idx].mean()), 6),
                    "C_A": round(float((n_clA - n_l0)[idx].mean()), 6),
                    "C_V": round(float((n_clV - n_l0)[idx].mean()), 6),
                    "loss_vs_intact_free": round(float((n_l0 - nll_cln)[idx].mean()), 6),
                    "loss_vs_intact_clampAV": round(float((n_clAV - nll_cln)[idx].mean()), 6),
                    "joint_interaction_I": round(float((n_both - n_l0 - n_l1 + nll_cln)[idx].mean()), 6),
                    "d1_clean_pct": round(float(np.nanmean(d1_cln[idx]) * 100.0), 4),
                    "d1_L0_off_pct": round(float(np.nanmean(d1_l0[idx]) * 100.0), 4),
                    "d1_shift_pp": round(float((np.nanmean(d1_l0[idx]) - np.nanmean(d1_cln[idx])) * 100.0), 4),
                }

            auroc_clean = compute_punct_auroc_metrics(o_cln["probs"], tgt, valid_excl_first, punct_mask)
            auroc_l0 = compute_punct_auroc_metrics(o_l0["probs"], tgt, valid_excl_first, punct_mask)
            auroc_clAV = compute_punct_auroc_metrics(o_clAV["probs"], tgt, valid_excl_first, punct_mask)
            auroc_clA = compute_punct_auroc_metrics(o_clA["probs"], tgt, valid_excl_first, punct_mask)

            bres[rms_mode] = {
                "punct_only": sub_summary(punct_mask),
                "ordinary_only": sub_summary(ordinary_mask),
                "all_eligible_excl_first": sub_summary(valid_excl_first),
                "all_incl_first": sub_summary(valid_all),
                "final_period_only": sub_summary(final_period_mask),
                "distance_caps": dcaps,
                "punct_discrimination": {
                    "clean": auroc_clean,
                    "L0_free": auroc_l0,
                    "L0_clampAV": auroc_clAV,
                    "L0_clampA": auroc_clA,
                },
            }

            # Append per-position JSONL rows for key conditions
            for cname, o_obj, n_arr, d1_arr in [
                ("L0H0_off_free", o_l0, n_l0, d1_l0),
                ("L1H0_off", o_l1, n_l1, per_pos_d1(o_l1)),
                ("both_off", o_both, n_both, per_pos_d1(o_both)),
                ("L0H0_off_L1H0_clampAV", o_clAV, n_clAV, d1_cln),
                ("L0H0_off_L1H0_clampA", o_clA, n_clA, d1_cln),
                ("L0H0_off_L1H0_clampV", o_clV, n_clV, d1_l0),
            ]:
                pt_arr = per_pos_ptgt(o_obj)
                pp_arr = per_pos_pper(o_obj)
                for t in range(Tm1):
                    jsonl_records.append({
                        "passage_id": pkey,
                        "baseline": bname,
                        "rms_mode": rms_mode,
                        "condition": cname,
                        "position_t": t,
                        "input_char": eng.vocab[ids_list[t]],
                        "input_id": ids_list[t],
                        "d1_key_char": eng.vocab[ids_list[t - 1]] if t >= 1 else None,
                        "d1_key_id": ids_list[t - 1] if t >= 1 else None,
                        "target_char": eng.vocab[int(tgt_np[t])],
                        "target_id": int(tgt_np[t]),
                        "is_first_target": (t == 0),
                        "is_eligible_primary": bool(valid_excl_first[0, t]),
                        "is_punct_target": bool(punct_mask[0, t]),
                        "is_final_period": bool(final_period_mask[0, t]),
                        "P_target": float(pt_arr[t]),
                        "P_period": float(pp_arr[t]),
                        "NLL": float(n_arr[t]),
                        "delta_NLL_vs_clean": float(n_arr[t] - nll_cln[t]),
                        "delta_NLL_vs_L0_free": float(n_arr[t] - n_l0[t]),
                        "L1H0_d1_weight": None if np.isnan(d1_arr[t]) else float(d1_arr[t]),
                    })

        summary_by_baseline[bname] = bres

    # Write per-position JSONL
    jsonl_path = DELIVER_DIR / f"passage_{pkey}_per_position.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in jsonl_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Cross-check against Jianing's reported passage numbers (noting different reference mean may change pos-mean outcomes!)
    obs = THREAD_OBSERVATIONS["archival_passages"][pkey]
    crosscheck = {}
    for bname in summary_by_baseline:
        p_norm = summary_by_baseline[bname]["normal"]["punct_only"]
        p_froz = summary_by_baseline[bname]["all_rms_frozen"]["punct_only"]
        crosscheck[bname] = {
            "d1_clean_pct": {"observed": p_norm["d1_clean_pct"], "jianing_reported": obs["d1_clean_pct"], "diff_pp": round(p_norm["d1_clean_pct"] - obs["d1_clean_pct"], 4)},
            "d1_abl_pct": {"observed": p_norm["d1_L0_off_pct"], "jianing_reported": obs["d1_abl_pct"], "diff_pp": round(p_norm["d1_L0_off_pct"] - obs["d1_abl_pct"], 4)},
            "C_AV": {"observed": p_norm["C_AV"], "jianing_reported": obs["C"], "diff": round(p_norm["C_AV"] - obs["C"], 6)},
            "C_A": {"observed": p_norm["C_A"], "jianing_reported": obs["A_clamp"], "diff": round(p_norm["C_A"] - obs["A_clamp"], 6)},
            "frozen_C_AV": {"observed": p_froz["C_AV"], "jianing_reported": obs["frozen_C"], "diff": round(p_froz["C_AV"] - obs["frozen_C"], 6)},
        }

    return {
        "passage_meta": {
            "id": pkey,
            "label": passage["label"],
            "minute": passage["minute"],
            "source_path_claim": passage["source_path_claim"],
            "provenance": passage["provenance"],
            "training_inclusion": passage["training_inclusion"],
            "n_chars_excl_tilde": passage["expected_len"],
            "n_targets": passage["n_targets"],
            "n_punct_targets": passage["n_punct_targets"],
            "n_eligible_excl_first": passage["n_eligible_excl_first"],
            "n_unk": 0,
        },
        "by_baseline": summary_by_baseline,
        "thread_crosscheck": crosscheck,
        "per_position_jsonl": f"deliver_first/passage_{pkey}_per_position.jsonl",
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Deliver-First Phase A Parity Package (device={device}, dtype=float64) ===")

    hashes_before = get_checkpoint_hashes(CHECKPOINT_DIR)
    eng = DaughterEngine(device, dtype=torch.float64)

    ref_gen400 = compute_fixed_ref_means(eng, SPLITS_DIR / "generated_600_400.json")
    ref_sens48 = compute_fixed_ref_means(eng, SPLITS_DIR / "sensitivity_48_48_64char.json")

    print("1/3 Running 376 Han character start prompts...")
    res_han = run_han_376(eng)
    print(f"    All 12 thread cross-checks within rounding interval: {res_han['all_crosschecks_within_rounding']}")
    for k, v in res_han["thread_crosscheck"].items():
        status = "PASS" if v["within_rounding_interval"] else "DIFF"
        print(f"      [{status}] {k:32s}: obs={v['observed_pct']:.6f}% vs rep={v['reported_pct']}%")

    print("2/3 Running 42 exact probes...")
    res_probes = run_probes_42(eng, ref_gen400)
    print(f"    All 9 period-triple cross-checks within rounding interval: {res_probes['all_triples_within_rounding']}")
    for pkey, tc in res_probes["triple_crosscheck"].items():
        print(
            f"      {pkey}: clean={tc['clean']['observed_pct']:.4f}% (rep {tc['clean']['reported_pct']}%), "
            f"L0z={tc['L0_zero']['observed_pct']:.4f}% (rep {tc['L0_zero']['reported_pct']}%), "
            f"L1z={tc['L1_zero']['observed_pct']:.4f}% (rep {tc['L1_zero']['reported_pct']}%)"
        )

    print("3/3 Running archival passages A (Turing) & B (Laplace)...")
    passages = parse_archival_passages(eng.ch2id)
    ref_bundles = {
        "fixed_ref_gen400_len48_tail_fallback": ref_gen400,
        "fixed_ref_sens48_len64_no_fallback": ref_sens48,
    }
    res_A = run_archival_passage(eng, passages["A"], ref_bundles)
    res_B = run_archival_passage(eng, passages["B"], ref_bundles)
    for pkey, rp in [("A", res_A), ("B", res_B)]:
        print(f"    Passage {pkey} ({rp['passage_meta']['label']}):")
        for bname, cc in rp["thread_crosscheck"].items():
            print(
                f"      [{bname:36s}] d1={cc['d1_clean_pct']['observed']:.2f}->{cc['d1_abl_pct']['observed']:.2f}% "
                f"(rep {cc['d1_clean_pct']['jianing_reported']}->{cc['d1_abl_pct']['jianing_reported']}%), "
                f"C={cc['C_AV']['observed']:+.4f} (rep {cc['C_AV']['jianing_reported']:+.3f}), "
                f"A-clamp={cc['C_A']['observed']:+.4f} (rep {cc['C_A']['jianing_reported']:+.3f}), "
                f"frozC={cc['frozen_C_AV']['observed']:+.4f} (rep {cc['frozen_C_AV']['jianing_reported']:+.3f})"
            )

    hashes_after = get_checkpoint_hashes(CHECKPOINT_DIR)
    assert hashes_before == hashes_after, "CRITICAL: Checkpoint hashes changed!"

    out = {
        "dtype": "float64",
        "device": str(device),
        "checkpoint_hashes_unchanged": True,
        "checkpoint_hashes": hashes_after,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "han_376": res_han,
        "probes_42": res_probes,
        "archival_passages": {"A": res_A, "B": res_B},
    }
    out_path = DELIVER_DIR / "deliver_first_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Deliver-First Package SAVED -> {out_path.relative_to(EXP_ROOT)} in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
