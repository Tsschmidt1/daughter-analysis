#!/usr/bin/env python3
"""Phase A Extended — Full split evaluations (Gen 600/400, Ext 400/400, Sens 48/48),
zero/pos-mean/3x-donor baselines, all-pos vs last-pos clamp check, normal & all-RMS-frozen,
d=1 vs d=0,2,3 caps + common-eligible + mass-matched controls, AUROC & pooled/equal-text NLLs,
and 2^7=128-coalition zero/mean Shapley screens (original sets + 42 probes).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    CHECKPOINT_DIR,
    COMP_NAMES,
    EXP_ROOT,
    PERIOD_ID,
    PUNCT_IDS_PRIMARY,
    UNK_ID,
    DaughterEngine,
    cluster_ratio_bootstrap,
    compute_masked_pos_mean,
    compute_punct_auroc_metrics,
    equal_text_bootstrap,
    get_checkpoint_hashes,
    parse_probes_42,
    project_distance_cap_with_diagnostics,
    project_mass_matched_control,
)

SPLITS_DIR = EXP_ROOT / "protocol" / "reference_splits"
RESULTS_DIR = EXP_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_length_matched_derangements(
    N: int, seeds: list[int], lengths: list[int]
) -> tuple[list[np.ndarray], list[int]]:
    """Length-matched deranged donor permutations (donor != self, len(donor) >= len(self))."""
    lens_arr = np.asarray(lengths, dtype=np.int64)
    perms = []
    unmatched_counts = []
    for s in seeds:
        rng = np.random.default_rng(s)
        order = rng.permutation(N)
        chosen = np.empty(N, dtype=np.int64)
        unmatched = 0
        for i in range(N):
            cands = order[(order != i) & (lens_arr[order] >= lens_arr[i])]
            if len(cands) == 0:
                unmatched += 1
                cands = order[order != i]
            chosen[i] = int(cands[int(rng.integers(0, len(cands)))])
        assert not np.any(chosen == np.arange(N)), "Self-match in derangement!"
        perms.append(chosen)
        unmatched_counts.append(unmatched)
    return perms, unmatched_counts


def pad_sequences(seqs: list[list[int]], max_len: int | None = None) -> tuple[np.ndarray, list[int]]:
    lens = [len(s) for s in seqs]
    L = max_len if max_len is not None else max(lens)
    mat = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s
    return mat, lens


def build_split_masks(ids_np: np.ndarray, lens: list[int], exclude_unk_target: bool = True) -> dict[str, np.ndarray]:
    N, T = ids_np.shape
    tgt = ids_np[:, 1:]  # [N, T-1]
    valid_incl_first = np.zeros((N, T - 1), dtype=bool)
    final_period = np.zeros((N, T - 1), dtype=bool)
    for i in range(N):
        L = lens[i]
        valid_incl_first[i, : L - 1] = True
        if exclude_unk_target:
            valid_incl_first[i, : L - 1] &= (tgt[i, : L - 1] != UNK_ID)
        if L >= 2 and tgt[i, L - 2] == PERIOD_ID:
            final_period[i, L - 2] = True

    valid_excl_first = valid_incl_first.copy()
    valid_excl_first[:, 0] = False

    punct_excl_first = valid_excl_first & np.isin(tgt, PUNCT_IDS_PRIMARY)
    punct_incl_first = valid_incl_first & np.isin(tgt, PUNCT_IDS_PRIMARY)
    ordinary_excl_first = valid_excl_first & (~punct_excl_first)

    return {
        "all_eligible_excl_first": valid_excl_first,
        "all_incl_first": valid_incl_first,
        "punct_only": punct_excl_first,
        "punct_incl_first": punct_incl_first,
        "ordinary_only": ordinary_excl_first,
        "final_period_only": final_period & valid_excl_first,
    }


def summarize_array_pooled_and_equal_text(
    arr: np.ndarray, mask: np.ndarray, seed: int
) -> dict[str, Any]:
    """Return both pooled-token cluster bootstrap (n_boot=2000) and equal-text mean bootstrap."""
    num_doc = (arr * mask).sum(axis=1)
    den_doc = mask.sum(axis=1).astype(np.float64)
    pooled = cluster_ratio_bootstrap(num_doc, den_doc, n_boot=2000, seed=seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        text_means = np.where(den_doc > 0, num_doc / den_doc, np.nan)
    eq_text = equal_text_bootstrap(text_means, n_boot=2000, seed=seed + 1)
    return {"pooled_token": pooled, "equal_text": eq_text}


@torch.no_grad()
def evaluate_split(eng: DaughterEngine, split_path: Path, run_last_pos_check: bool = True) -> dict[str, Any]:
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    eval_mat, eval_lens = pad_sequences(sp["eval_ids"])
    ref_mat, ref_lens = pad_sequences(sp["ref_ids"], max_len=eval_mat.shape[1])
    N, T = eval_mat.shape
    device = eng.device

    eval_t = torch.tensor(eval_mat, dtype=torch.long, device=device)
    ref_t = torch.tensor(ref_mat, dtype=torch.long, device=device)
    tgt = eval_t[:, 1:]  # [N, T-1]
    masks = build_split_masks(eval_mat, eval_lens, exclude_unk_target=True)

    o_clean = eng.forward(eval_t, record=True)
    c_acts, c_rms = o_clean["acts"], o_clean["rms"]
    A10_cln, V10_cln = o_clean["A10"], o_clean["V10"]

    o_ref = eng.forward(ref_t, record=True)
    pm_l0, cnt_l0, fb_l0 = compute_masked_pos_mean(o_ref["acts"]["L0H0"], ref_lens)
    pm_l1, cnt_l1, fb_l1 = compute_masked_pos_mean(o_ref["acts"]["L1H0"], ref_lens)
    pm_l0_exp = pm_l0.expand(N, -1, -1)
    pm_l1_exp = pm_l1.expand(N, -1, -1)

    donor_seeds = [30101, 30102, 30103]
    donor_perms, donor_unmatched = make_length_matched_derangements(N, donor_seeds, eval_lens)

    def nll_of(o) -> np.ndarray:
        return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

    def d1_of(o) -> np.ndarray:
        A = o["A10"][:, :-1, :].cpu().numpy().astype(np.float64)
        out = np.zeros((N, T - 1), dtype=np.float64)
        for t in range(1, T - 1):
            out[:, t] = A[:, t, t - 1]
        return out

    nll_clean = nll_of(o_clean)
    d1_clean = d1_of(o_clean)
    clean_auroc = compute_punct_auroc_metrics(
        o_clean["probs"], tgt, masks["all_eligible_excl_first"], masks["punct_only"]
    )

    baselines_spec = [
        ("zero", [(torch.zeros_like(c_acts["L0H0"]), torch.zeros_like(c_acts["L1H0"]))]),
        ("pos_mean", [(pm_l0_exp, pm_l1_exp)]),
        (
            "donor_3x",
            [
                (
                    c_acts["L0H0"][torch.tensor(p, dtype=torch.long, device=device)],
                    c_acts["L1H0"][torch.tensor(p, dtype=torch.long, device=device)],
                )
                for p in donor_perms
            ],
        ),
    ]

    split_out: dict[str, Any] = {
        "split_name": sp["split_name"],
        "dataset_fingerprint": sp["dataset_fingerprint"],
        "n_eval": N,
        "n_ref": len(sp["ref_ids"]),
        "max_len": T,
        "mask_counts": {k: int(v.sum()) for k, v in masks.items()},
        "pos_mean_ref_counts_min_max": [int(min(cnt_l0)), int(max(cnt_l0))],
        "pos_mean_n_fallback_positions": int(sum(fb_l0)),
        "donor_seeds": donor_seeds,
        "donor_unmatched_counts": donor_unmatched,
        "donor_first10_ids_seed0": [int(x) for x in donor_perms[0][:10]],
        "clean_auroc": clean_auroc,
        "baselines": {},
    }

    for b_idx, (bname, rep_list) in enumerate(baselines_spec):
        b_out = {}
        for rms_mode, frms in [("normal", None), ("all_rms_frozen", c_rms)]:
            n_l0_list, n_l1_list, n_both_list = [], [], []
            n_clAV_list, n_clA_list, n_clV_list = [], [], []
            d1_l0_list = []
            auroc_l0_list, auroc_clAV_list, auroc_clA_list = [], [], []
            dcap_accum: dict[str, list[np.ndarray]] = {f"d{d}": [] for d in (0, 1, 2, 3)}
            dcap_diags: dict[str, list[dict]] = {f"d{d}": [] for d in (0, 1, 2, 3)}
            mm_accum: dict[str, list[np.ndarray]] = {f"mm_d{d}": [] for d in (0, 2, 3)}

            pmask_t = torch.tensor(masks["punct_only"], dtype=torch.bool, device=device)

            for l0_r, l1_r in rep_list:
                o_l0 = eng.forward(eval_t, replace_acts={"L0H0": l0_r}, frozen_rms=frms, record=True)
                o_l1 = eng.forward(eval_t, replace_acts={"L1H0": l1_r}, frozen_rms=frms, record=False)
                o_both = eng.forward(eval_t, replace_acts={"L0H0": l0_r, "L1H0": l1_r}, frozen_rms=frms, record=False)
                o_clAV = eng.forward(eval_t, replace_acts={"L0H0": l0_r, "L1H0": c_acts["L1H0"]}, frozen_rms=frms, record=False)
                o_clA = eng.forward(eval_t, replace_acts={"L0H0": l0_r}, l1h0_A_override=A10_cln, frozen_rms=frms, record=False)
                o_clV = eng.forward(eval_t, replace_acts={"L0H0": l0_r}, l1h0_V_override=V10_cln, frozen_rms=frms, record=False)

                n_l0 = nll_of(o_l0)
                n_l0_list.append(n_l0)
                n_l1_list.append(nll_of(o_l1))
                n_both_list.append(nll_of(o_both))
                n_clAV_list.append(nll_of(o_clAV))
                n_clA_list.append(nll_of(o_clA))
                n_clV_list.append(nll_of(o_clV))
                d1_l0_list.append(d1_of(o_l0))

                auroc_l0_list.append(compute_punct_auroc_metrics(o_l0["probs"], tgt, masks["all_eligible_excl_first"], masks["punct_only"]))
                auroc_clAV_list.append(compute_punct_auroc_metrics(o_clAV["probs"], tgt, masks["all_eligible_excl_first"], masks["punct_only"]))
                auroc_clA_list.append(compute_punct_auroc_metrics(o_clA["probs"], tgt, masks["all_eligible_excl_first"], masks["punct_only"]))

                # Distance caps d=0,1,2,3 + mass-matched controls
                A_abl = o_l0["A10"]
                removed_d1_full = torch.zeros((N, T), dtype=A_abl.dtype, device=device)
                t_idx1 = torch.arange(1, T, device=device)
                removed_d1_full[:, t_idx1] = (A_abl[:, t_idx1, t_idx1 - 1] - A10_cln[:, t_idx1, t_idx1 - 1]).clamp(min=0.0)

                for dist in (0, 1, 2, 3):
                    A_cap, diag = project_distance_cap_with_diagnostics(A_abl, A10_cln, dist=dist, eval_mask=pmask_t)
                    o_cap = eng.forward(eval_t, replace_acts={"L0H0": l0_r}, l1h0_A_override=A_cap, frozen_rms=frms, record=False)
                    dcap_accum[f"d{dist}"].append(nll_of(o_cap) - n_l0)
                    dcap_diags[f"d{dist}"].append(diag)

                for ctrl_d in (0, 2, 3):
                    A_mm = project_mass_matched_control(A_abl, removed_d1_full, ctrl_dist=ctrl_d)
                    o_mm = eng.forward(eval_t, replace_acts={"L0H0": l0_r}, l1h0_A_override=A_mm, frozen_rms=frms, record=False)
                    mm_accum[f"mm_d{ctrl_d}"].append(nll_of(o_mm) - n_l0)

            n_l0_m = np.mean(n_l0_list, axis=0)
            n_l1_m = np.mean(n_l1_list, axis=0)
            n_both_m = np.mean(n_both_list, axis=0)
            n_clAV_m = np.mean(n_clAV_list, axis=0)
            n_clA_m = np.mean(n_clA_list, axis=0)
            n_clV_m = np.mean(n_clV_list, axis=0)
            d1_l0_m = np.mean(d1_l0_list, axis=0)

            C_AV = n_clAV_m - n_l0_m
            C_A = n_clA_m - n_l0_m
            C_V = n_clV_m - n_l0_m
            loss_free = n_l0_m - nll_clean
            loss_clAV = n_clAV_m - nll_clean
            I_joint = n_both_m - n_l0_m - n_l1_m + nll_clean
            d1_shift_pp = (d1_l0_m - d1_clean) * 100.0

            subsets_out = {}
            for s_idx, sname in enumerate(("punct_only", "punct_incl_first", "ordinary_only", "all_eligible_excl_first", "all_incl_first", "final_period_only")):
                msk = masks[sname]
                sd = 122800 + b_idx * 1000 + s_idx * 20
                subsets_out[sname] = {
                    "n_tokens": int(msk.sum()),
                    "nll_clean": summarize_array_pooled_and_equal_text(nll_clean, msk, sd + 0),
                    "loss_vs_intact_free": summarize_array_pooled_and_equal_text(loss_free, msk, sd + 2),
                    "loss_vs_intact_clampAV": summarize_array_pooled_and_equal_text(loss_clAV, msk, sd + 4),
                    "C_AV": summarize_array_pooled_and_equal_text(C_AV, msk, sd + 6),
                    "C_A": summarize_array_pooled_and_equal_text(C_A, msk, sd + 8),
                    "C_V": summarize_array_pooled_and_equal_text(C_V, msk, sd + 10),
                    "joint_interaction_I": summarize_array_pooled_and_equal_text(I_joint, msk, sd + 12),
                    "d1_clean_pct": round(float(d1_clean[msk].mean() * 100.0), 4) if msk.any() else None,
                    "d1_L0_off_pct": round(float(d1_l0_m[msk].mean() * 100.0), 4) if msk.any() else None,
                    "d1_shift_pp": summarize_array_pooled_and_equal_text(d1_shift_pp, msk, sd + 14),
                }

            # Distance caps on full punct mask and common eligible subset (t >= 3 so d=0,1,2,3 all exist!)
            common_pmask = masks["punct_only"].copy()
            common_pmask[:, :3] = False
            dcaps_out = {}
            for dist in (0, 1, 2, 3):
                arr_c = np.mean(dcap_accum[f"d{dist}"], axis=0)
                dcaps_out[f"d{dist}"] = {
                    "C_cap_punct": summarize_array_pooled_and_equal_text(arr_c, masks["punct_only"], 123500 + dist * 10),
                    "C_cap_punct_common_t_ge_3": summarize_array_pooled_and_equal_text(arr_c, common_pmask, 123600 + dist * 10),
                    "C_cap_all_excl_first": summarize_array_pooled_and_equal_text(arr_c, masks["all_eligible_excl_first"], 123700 + dist * 10),
                    "diagnostics_first_donor": dcap_diags[f"d{dist}"][0],
                }
            for ctrl_d in (0, 2, 3):
                arr_mm = np.mean(mm_accum[f"mm_d{ctrl_d}"], axis=0)
                dcaps_out[f"mass_matched_d{ctrl_d}"] = {
                    "C_cap_punct": summarize_array_pooled_and_equal_text(arr_mm, masks["punct_only"], 123800 + ctrl_d * 10),
                    "C_cap_punct_common_t_ge_3": summarize_array_pooled_and_equal_text(arr_mm, common_pmask, 123900 + ctrl_d * 10),
                }

            def avg_auroc(lst):
                keys = [k for k in lst[0] if lst[0][k] is not None]
                return {k: round(float(np.mean([d[k] for d in lst])), 6) for k in keys}

            b_out[rms_mode] = {
                "subsets": subsets_out,
                "distance_caps": dcaps_out,
                "punct_discrimination": {
                    "L0_free": avg_auroc(auroc_l0_list),
                    "L0_clampAV": avg_auroc(auroc_clAV_list),
                    "L0_clampA": avg_auroc(auroc_clA_list),
                },
            }

        # Last-position-only vs all-positions comparison (pos_mean, normal RMS)
        if run_last_pos_check and bname == "pos_mean":
            l0_last_only = c_acts["L0H0"].clone()
            for i in range(N):
                lp_pos = eval_lens[i] - 2  # last input position predicting last valid token
                if lp_pos >= 0:
                    l0_last_only[i, lp_pos, :] = pm_l0_exp[i, lp_pos, :]
            o_lp_free = eng.forward(eval_t, replace_acts={"L0H0": l0_last_only}, record=False)
            l1_last_clamp = o_lp_free["acts"] if o_lp_free["acts"] else None
            # Run with record=True to get perturbed L1H0, then clamp only last position vs all positions
            o_lp_free = eng.forward(eval_t, replace_acts={"L0H0": l0_last_only}, record=True)
            l1_cl_last = o_lp_free["acts"]["L1H0"].clone()
            for i in range(N):
                lp_pos = eval_lens[i] - 2
                if lp_pos >= 0:
                    l1_cl_last[i, lp_pos, :] = c_acts["L1H0"][i, lp_pos, :]
            o_lp_cl = eng.forward(eval_t, replace_acts={"L0H0": l0_last_only, "L1H0": l1_cl_last}, record=False)
            n_lp_f = nll_of(o_lp_free)
            n_lp_c = nll_of(o_lp_cl)
            b_out["last_position_only_check"] = {
                "description": "Ablate L0H0 and clamp L1H0 ONLY at the final valid prediction position (t = L - 2) vs all valid positions.",
                "final_period_C_AV_last_pos_only": summarize_array_pooled_and_equal_text(n_lp_c - n_lp_f, masks["final_period_only"], 124100),
                "final_period_C_AV_all_positions": b_out["normal"]["subsets"]["final_period_only"]["C_AV"],
            }

        split_out["baselines"][bname] = b_out
    return split_out


def build_shapley_operators(n_c: int = 7) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    n_masks = 1 << n_c
    fact = [math.factorial(k) for k in range(n_c + 1)]
    W_phi = np.zeros((n_c, n_masks), dtype=np.float64)
    for i in range(n_c):
        for s_mask in range(n_masks):
            if (s_mask >> i) & 1:
                continue
            s_sz = s_mask.bit_count()
            w = (fact[s_sz] * fact[n_c - s_sz - 1]) / fact[n_c]
            W_phi[i, s_mask | (1 << i)] += w
            W_phi[i, s_mask] -= w

    pairs = [(i, j) for i in range(n_c) for j in range(i + 1, n_c)]
    W_int = np.zeros((len(pairs), n_masks), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        for s_mask in range(n_masks):
            if ((s_mask >> i) & 1) or ((s_mask >> j) & 1):
                continue
            s_sz = s_mask.bit_count()
            w = (fact[s_sz] * fact[n_c - s_sz - 2]) / fact[n_c - 1]
            W_int[p_idx, s_mask | (1 << i) | (1 << j)] += w
            W_int[p_idx, s_mask | (1 << i)] -= w
            W_int[p_idx, s_mask | (1 << j)] -= w
            W_int[p_idx, s_mask] += w
    return W_phi, W_int, pairs


@torch.no_grad()
def run_128_coalition_screens(eng: DaughterEngine) -> dict[str, Any]:
    """Reproduce 2^7=128 coalition zero and mean screens on original generated split, external split, and 42 probes."""
    W_phi, W_int, pairs = build_shapley_operators(len(COMP_NAMES))
    device = eng.device

    gen_sp = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    ext_sp = json.loads((SPLITS_DIR / "external_400_400.json").read_text(encoding="utf-8"))
    probes = parse_probes_42(eng.ch2id)

    def run_lattice_on_matrix(
        name: str,
        eval_mat: np.ndarray,
        eval_lens: list[int],
        ref_mat: np.ndarray,
        ref_lens: list[int],
    ) -> dict[str, Any]:
        N, T = eval_mat.shape
        eval_t = torch.tensor(eval_mat, dtype=torch.long, device=device)
        ref_t = torch.tensor(ref_mat, dtype=torch.long, device=device)
        tgt = eval_t[:, 1:]
        masks = build_split_masks(eval_mat, eval_lens, exclude_unk_target=True)

        # Reference activations & causal Pointer score mean
        o_ref = eng.forward(ref_t, record=True)
        pos_means = {}
        for comp in COMP_NAMES:
            if comp == "Pointer":
                # Masked mean of finite lower-triangular pointer logits across valid reference lengths
                ptr_ref = o_ref["acts"]["Pointer"]  # [N_ref, T, T]
                tril = torch.ones((T, T), dtype=torch.bool, device=device).tril()
                pos_idx = torch.arange(T, device=device).unsqueeze(0)
                lens_t = torch.tensor(ref_lens, device=device, dtype=torch.long).unsqueeze(1)
                valid_q = (pos_idx < lens_t).unsqueeze(-1)  # [N_ref, T, 1]
                valid_pair = valid_q & tril.unsqueeze(0)
                p_zeroed = torch.where(valid_pair, ptr_ref, torch.zeros_like(ptr_ref))
                cnt = valid_pair.sum(dim=0).clamp(min=1)
                mean_p = p_zeroed.sum(dim=0) / cnt.to(ptr_ref.dtype)
                pos_means["Pointer"] = torch.where(tril, mean_p, torch.full_like(mean_p, float("-inf"))).unsqueeze(0).expand(N, -1, -1)
            else:
                pm, _, _ = compute_masked_pos_mean(o_ref["acts"][comp], ref_lens)
                pos_means[comp] = pm.expand(N, -1, -1)

        out_modes = {}
        for mode in ("zero", "mean_symmetric_all7", "mean_ptr_off"):
            v_all = np.zeros(128, dtype=np.float64)
            v_punct = np.zeros(128, dtype=np.float64)
            v_ord = np.zeros(128, dtype=np.float64)
            for mask_bits in range(128):
                disabled_set = {COMP_NAMES[b] for b in range(7) if ((mask_bits >> b) & 1) == 0}
                if mode == "zero":
                    dis, rep = disabled_set, {}
                elif mode == "mean_symmetric_all7":
                    dis = set()
                    rep = {c: pos_means[c] for c in disabled_set}
                else:  # mean_ptr_off
                    dis = {"Pointer"} if "Pointer" in disabled_set else set()
                    rep = {c: pos_means[c] for c in disabled_set if c != "Pointer"}
                o = eng.forward(eval_t, disable=dis, replace_acts=rep, record=False)
                nll = (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                v_all[mask_bits] = -float(nll[masks["all_eligible_excl_first"]].mean())
                v_punct[mask_bits] = -float(nll[masks["punct_only"]].mean())
                v_ord[mask_bits] = -float(nll[masks["ordinary_only"]].mean())

            mode_res = {}
            for mkey, v_vec in [("all_neg_nll", v_all), ("punct_neg_nll", v_punct), ("ordinary_neg_nll", v_ord)]:
                phi = W_phi @ v_vec
                inter = W_int @ v_vec
                eff_err = abs(float(phi.sum()) - float(v_vec[127] - v_vec[0]))
                assert eff_err < 1e-11, f"Shapley efficiency error {eff_err}"
                l0_l1_idx = pairs.index((COMP_NAMES.index("L0H0"), COMP_NAMES.index("L1H0")))
                mode_res[mkey] = {
                    "v_empty": round(float(v_vec[0]), 6),
                    "v_full": round(float(v_vec[127]), 6),
                    "efficiency_err": eff_err,
                    "shapley_phi": {COMP_NAMES[i]: round(float(phi[i]), 6) for i in range(7)},
                    "I_L0H0_L1H0": round(float(inter[l0_l1_idx]), 6),
                    "top5_interactions": sorted(
                        [(f"{COMP_NAMES[i]}<->{COMP_NAMES[j]}", round(float(inter[p]), 6)) for p, (i, j) in enumerate(pairs)],
                        key=lambda kv: abs(kv[1]),
                        reverse=True,
                    )[:5],
                }
            out_modes[mode] = mode_res
        return {"dataset": name, "n_eval": N, "modes": out_modes}

    # 1. Generated 600 eval / 400 ref
    gen_eval_m, gen_eval_l = pad_sequences(gen_sp["eval_ids"])
    gen_ref_m, gen_ref_l = pad_sequences(gen_sp["ref_ids"])
    res_gen = run_lattice_on_matrix("generated_600_400", gen_eval_m, gen_eval_l, gen_ref_m, gen_ref_l)

    # 2. External 400 eval / 400 ref
    ext_eval_m, ext_eval_l = pad_sequences(ext_sp["eval_ids"])
    ext_ref_m, ext_ref_l = pad_sequences(ext_sp["ref_ids"], max_len=ext_eval_m.shape[1])
    res_ext = run_lattice_on_matrix("external_400_400", ext_eval_m, ext_eval_l, ext_ref_m, ext_ref_l)

    # 3. 42 Probes (grouped by input length 2, 3, 4; zero & gen400 pos-mean)
    o_ref_gen = eng.forward(torch.tensor(gen_ref_m, dtype=torch.long, device=device), record=True)
    probe_ref_means = {}
    for comp in COMP_NAMES:
        if comp == "Pointer":
            ptr_ref = o_ref_gen["acts"]["Pointer"][:, :4, :4]
            tril4 = torch.ones((4, 4), dtype=torch.bool, device=device).tril()
            mp = torch.where(tril4.unsqueeze(0), ptr_ref, torch.zeros_like(ptr_ref)).mean(dim=0)
            probe_ref_means["Pointer"] = torch.where(tril4, mp, torch.full_like(mp, float("-inf")))
        else:
            pm, _, _ = compute_masked_pos_mean(o_ref_gen["acts"][comp][:, :4, :], [4] * len(gen_ref_l))
            probe_ref_means[comp] = pm[0]  # [4, 128]

    by_len: dict[int, list[dict]] = {2: [], 3: [], 4: []}
    for pr in probes:
        by_len[pr["input_len_incl_tilde"]].append(pr)

    probes_modes = {}
    for mode in ("zero", "mean_symmetric_all7", "mean_ptr_off"):
        v_all = np.zeros(128, dtype=np.float64)
        v_p3 = np.zeros(128, dtype=np.float64)
        v_np39 = np.zeros(128, dtype=np.float64)
        for mask_bits in range(128):
            disabled_set = {COMP_NAMES[b] for b in range(7) if ((mask_bits >> b) & 1) == 0}
            nlls_all, nlls_p3, nlls_np39 = [], [], []
            for L, grp in by_len.items():
                B = len(grp)
                ids_g = torch.tensor([g["prompt_ids"] for g in grp], dtype=torch.long, device=device)
                tgt_g = torch.tensor([g["target_id"] for g in grp], dtype=torch.long, device=device)
                if mode == "zero":
                    dis, rep = disabled_set, {}
                elif mode == "mean_symmetric_all7":
                    dis = set()
                    rep = {}
                    for c in disabled_set:
                        if c == "Pointer":
                            rep["Pointer"] = probe_ref_means["Pointer"][:L, :L].unsqueeze(0).expand(B, -1, -1)
                        else:
                            rep[c] = probe_ref_means[c][:L, :].unsqueeze(0).expand(B, -1, -1)
                else:
                    dis = {"Pointer"} if "Pointer" in disabled_set else set()
                    rep = {c: probe_ref_means[c][:L, :].unsqueeze(0).expand(B, -1, -1) for c in disabled_set if c != "Pointer"}
                o = eng.forward(ids_g, disable=dis, replace_acts=rep, record=False)
                nll_g = (-o["log_probs"][:, -1, :].gather(-1, tgt_g.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                for val, g in zip(nll_g, grp):
                    nlls_all.append(val)
                    if g["target_is_punct"]:
                        nlls_p3.append(val)
                    else:
                        nlls_np39.append(val)
            v_all[mask_bits] = -float(np.mean(nlls_all))
            v_p3[mask_bits] = -float(np.mean(nlls_p3))
            v_np39[mask_bits] = -float(np.mean(nlls_np39))

        mres = {}
        for mkey, v_vec in [("all42_neg_nll", v_all), ("period3_neg_nll", v_p3), ("nonpunct39_neg_nll", v_np39)]:
            phi = W_phi @ v_vec
            inter = W_int @ v_vec
            eff_err = abs(float(phi.sum()) - float(v_vec[127] - v_vec[0]))
            assert eff_err < 1e-11
            l0_l1_idx = pairs.index((COMP_NAMES.index("L0H0"), COMP_NAMES.index("L1H0")))
            mres[mkey] = {
                "v_empty": round(float(v_vec[0]), 6),
                "v_full": round(float(v_vec[127]), 6),
                "efficiency_err": eff_err,
                "shapley_phi": {COMP_NAMES[i]: round(float(phi[i]), 6) for i in range(7)},
                "I_L0H0_L1H0": round(float(inter[l0_l1_idx]), 6),
            }
        probes_modes[mode] = mres

    return {
        "definitions": {
            "components_7": COMP_NAMES,
            "value_function": "v(S) = -mean_NLL(S) in nats (higher is better; positive phi_i means component i helps prediction; negative pairwise I_ij means redundancy, positive I_ij means synergy).",
            "shapley_phi_weight": "s!(n-s-1)!/n! for n=7",
            "shapley_interaction_weight": "s!(n-s-2)!/(n-1)! for n=7 (Grabisch-Roubens pairwise Shapley interaction index)",
            "pointer_off_definition": "Set ptr_logits = -inf across all positions (zero copy probability; softmax over 384 vocab logits only).",
            "pointer_mean_definition": "Set ptr_logits to position-matched causal lower-triangular mean of clean reference ptr_logits (strict upper triangle -inf).",
        },
        "generated_600_400": res_gen,
        "external_400_400": res_ext,
        "probes_42": {"dataset": "probes_42", "n_probes": 42, "modes": probes_modes},
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase A Extended (device={device}, dtype=float64) ===")
    hashes_before = get_checkpoint_hashes(CHECKPOINT_DIR)

    eng = DaughterEngine(device, dtype=torch.float64)

    splits = [
        ("generated_600_400", SPLITS_DIR / "generated_600_400.json"),
        ("external_400_400", SPLITS_DIR / "external_400_400.json"),
        ("sensitivity_48_48", SPLITS_DIR / "sensitivity_48_48_64char.json"),
    ]
    split_results = {}
    for name, path in splits:
        ts = time.perf_counter()
        print(f"Running split {name}...")
        sr = evaluate_split(eng, path)
        split_results[name] = sr
        pm = sr["baselines"]["pos_mean"]
        p_norm = pm["normal"]["subsets"]["punct_only"]
        p_froz = pm["all_rms_frozen"]["subsets"]["punct_only"]
        a_norm = pm["normal"]["subsets"]["all_eligible_excl_first"]
        au_f = pm["normal"]["punct_discrimination"]["L0_free"]["auroc"]
        au_c = pm["normal"]["punct_discrimination"]["L0_clampAV"]["auroc"]
        d1_cap = pm["normal"]["distance_caps"]["d1"]["C_cap_punct"]["pooled_token"]["mean"]
        print(
            f"  [{name:18s}] pos_mean punct: C={p_norm['C_AV']['pooled_token']['mean']:+.4f} "
            f"(A-clamp={p_norm['C_A']['pooled_token']['mean']:+.4f}, V-clamp={p_norm['C_V']['pooled_token']['mean']:+.4f}, "
            f"frozC={p_froz['C_AV']['pooled_token']['mean']:+.4f}, I_joint={p_norm['joint_interaction_I']['pooled_token']['mean']:+.4f}, "
            f"d1={p_norm['d1_clean_pct']:.2f}->{p_norm['d1_L0_off_pct']:.2f}%, d1_cap={d1_cap:+.4f}) | "
            f"all C={a_norm['C_AV']['pooled_token']['mean']:+.4f}, dAUROC={au_f - au_c:+.4f} ({time.perf_counter()-ts:.1f}s)"
        )

    print("Running 2^7=128-coalition zero & mean screens (generated, external, 42 probes)...")
    t_coal = time.perf_counter()
    coalitions = run_128_coalition_screens(eng)
    print(f"  128-coalition screens complete in {time.perf_counter() - t_coal:.1f}s")
    for k in ("generated_600_400", "external_400_400"):
        pm_p = coalitions[k]["modes"]["mean_symmetric_all7"]["punct_neg_nll"]
        zr_p = coalitions[k]["modes"]["zero"]["punct_neg_nll"]
        print(f"    {k:18s} punct I(L0H0,L1H0): zero={zr_p['I_L0H0_L1H0']:+.4f}, mean_sym={pm_p['I_L0H0_L1H0']:+.4f}")

    hashes_after = get_checkpoint_hashes(CHECKPOINT_DIR)
    assert hashes_before == hashes_after, "CRITICAL: Checkpoint hashes changed!"

    out = {
        "dtype": "float64",
        "device": str(device),
        "checkpoint_hashes_unchanged": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "splits": split_results,
        "coalitions_128": coalitions,
    }
    out_path = RESULTS_DIR / "phaseA_extended_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Phase A Extended SAVED -> {out_path.relative_to(EXP_ROOT)} in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
