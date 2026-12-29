#!/usr/bin/env python3
"""Phase B — Identify what changes routing and what changes predictive benefit:
  B1. Descriptor matrix orientation, 384-token table at k=0,1,127, verify 像 (k=1) & ＊ (id=1)
  B2. 128 individual input-dim ablations + full {0,1,127} 8-subset factorial on input/output/both
      + all-in-desc / input.word-only / all-out-desc / keep-only-3 / fixed-ref sensitivity
      + 30 matched unrelated triplets + exploratory BH-FDR screen across the other 125 dims
      + output-only invariance audit
  B3. 72 prompts ~你XY (6 X x 12 Y) + 384-ID expansion + varied prefix/Y/natural contexts
  B4. Paired reciprocal k0 x k127 x k1 swaps at X only (particles vs comma/period) + self-swap,
      matched unrelated coords, restoration, local vs global, 3-way factorial contrasts on routing & C
  B5. Pre-softmax score gap, entropy, Q/K norms, Q/K/K@X/K@(X-1) patching (shifted-key assembly),
      prev-key vs competing-keys decomposition, and post-triple d=1 capping test.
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
from scipy import stats

from common import (
    CHECKPOINT_DIR,
    COMMA_ID,
    EXP_ROOT,
    NON_HAN_IDS,
    PERIOD_ID,
    PUNCT_IDS_PRIMARY,
    THREAD_OBSERVATIONS,
    TILDE_ID,
    UNK_ID,
    DaughterEngine,
    bh_fdr,
    cluster_ratio_bootstrap,
    compute_masked_pos_mean,
    get_checkpoint_hashes,
    project_distance_cap_with_diagnostics,
    rounding_interval,
)

SPLITS_DIR = EXP_ROOT / "protocol" / "reference_splits"
RESULTS_DIR = EXP_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_b1_descriptors_table(eng: DaughterEngine) -> dict[str, Any]:
    """Inspect descriptor orientation, export 384 tokens at k=0,1,127, verify 像 and ＊."""
    D = eng.W["descriptors"].detach().cpu().numpy()  # [128, 384]
    assert D.shape == (128, 384), f"Unexpected descriptors shape: {D.shape}"
    bias0 = eng.W["bias"][0].detach().cpu().numpy()  # [384]
    in_m = eng.W["input.meaning"].detach().cpu().numpy()  # [128, 128]
    out_m = eng.W["output.meaning"].detach().cpu().numpy()  # [128, 128]

    # Ranks (1 = highest value) for k=0, 1, 127
    ranks = {}
    pos_members = {}
    for k in (0, 1, 127):
        vals = D[k]
        order = np.argsort(-vals)
        rk = np.empty(384, dtype=np.int64)
        rk[order] = np.arange(1, 385)
        ranks[k] = rk
        pos_ids = [int(i) for i in order if vals[i] > 0.0]
        pos_members[k] = [
            {"id": i, "char": eng.vocab[i], "value": float(vals[i]), "rank": int(rk[i])}
            for i in pos_ids
        ]

    # Export full 384-token CSV
    csv_path = RESULTS_DIR / "phaseB_descriptors_384.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "token_id", "char", "is_non_han", "bias0",
            "k0_val", "k0_rank", "k0_pos",
            "k1_val", "k1_rank", "k1_pos",
            "k127_val", "k127_rank", "k127_pos",
        ])
        for tid in range(384):
            w.writerow([
                tid, eng.vocab[tid], tid in NON_HAN_IDS, f"{bias0[tid]:.8f}",
                f"{D[0, tid]:.8f}", int(ranks[0][tid]), bool(D[0, tid] > 0),
                f"{D[1, tid]:.8f}", int(ranks[1][tid]), bool(D[1, tid] > 0),
                f"{D[127, tid]:.8f}", int(ranks[127][tid]), bool(D[127, tid] > 0),
            ])

    # Specific checks: 像 at k=1, and ＊ (id=1)
    xiang_id = eng.ch2id["像"]
    xiang_info = {
        "token_id": xiang_id,
        "char": "像",
        "k0_val": float(D[0, xiang_id]),
        "k0_rank": int(ranks[0][xiang_id]),
        "k1_val": float(D[1, xiang_id]),
        "k1_rank": int(ranks[1][xiang_id]),
        "k1_is_positive": bool(D[1, xiang_id] > 0),
        "k1_reported": THREAD_OBSERVATIONS["phaseB_xiang_k1"],
        "k1_abs_diff_from_reported": abs(float(D[1, xiang_id]) - THREAD_OBSERVATIONS["phaseB_xiang_k1"]),
        "k127_val": float(D[127, xiang_id]),
        "k127_rank": int(ranks[127][xiang_id]),
    }

    unk_in_word_norm = float(eng.in_word[UNK_ID].norm().item())
    unk_in_desc_norm = float(eng.in_desc[UNK_ID].norm().item())
    unk_info = {
        "token_id": UNK_ID,
        "char": eng.vocab[UNK_ID],
        "role_in_code": "Fallback ID returned by Daughter.encode(ch) for any OOV character; masked to -inf during generation in daughter.py.",
        "bias0": float(bias0[UNK_ID]),
        "bias0_rank_desc": int(np.sum(bias0 > bias0[UNK_ID]) + 1),
        "k0_val": float(D[0, UNK_ID]),
        "k1_val": float(D[1, UNK_ID]),
        "k127_val": float(D[127, UNK_ID]),
        "in_word_norm": round(unk_in_word_norm, 6),
        "in_desc_norm": round(unk_in_desc_norm, 6),
        "n_pos_descriptors": int(np.sum(D[:, UNK_ID] > 0)),
        "top5_descriptors": [
            {"k": int(k), "val": round(float(D[k, UNK_ID]), 6)}
            for k in np.argsort(-D[:, UNK_ID])[:5]
        ],
    }

    # Verify reported positive member sets
    exp_k0 = {" ", "，", "~", "。", "\n", "？", "！", "呀", "啊"}
    exp_k1 = {"~", "。", "\n", "？", "！"}
    exp_k127 = {eng.vocab[i] for i in NON_HAN_IDS}
    got_k0 = {m["char"] for m in pos_members[0]}
    got_k1 = {m["char"] for m in pos_members[1]}
    got_k127 = {m["char"] for m in pos_members[127]}

    # Feature statistics across all 128 descriptor dimensions (for triplet matching)
    dim_stats = []
    for k in range(128):
        col_in = in_m[:, k : k + 1] @ D[k : k + 1, :]  # [128, 384]
        col_out = out_m[:, k : k + 1] @ D[k : k + 1, :]
        dim_stats.append({
            "k": k,
            "l2_norm": float(np.linalg.norm(D[k])),
            "pos_count": int(np.sum(D[k] > 0)),
            "pos_frac": float(np.mean(D[k] > 0)),
            "in_proj_frob": float(np.linalg.norm(col_in)),
            "out_proj_frob": float(np.linalg.norm(col_out)),
        })

    return {
        "matrix_shape": list(D.shape),
        "orientation": "rows = descriptor coordinate k in 0..127; cols = vocab token_id in 0..383",
        "positive_members_strict_gt0": {str(k): pos_members[k] for k in (0, 1, 127)},
        "positive_set_verification": {
            "k0_matches_reported": got_k0 == exp_k0,
            "k0_extra": sorted(got_k0 - exp_k0),
            "k0_missing": sorted(exp_k0 - got_k0),
            "k1_matches_reported": got_k1 == exp_k1,
            "k1_extra": sorted(got_k1 - exp_k1),
            "k1_missing": sorted(exp_k1 - got_k1),
            "k127_matches_all8_nonhan": got_k127 == exp_k127,
        },
        "xiang_check": xiang_info,
        "unk_star_check": unk_info,
        "dim_stats_k0_k1_k127": [dim_stats[0], dim_stats[1], dim_stats[127]],
        "all_128_dim_stats": dim_stats,
        "csv_path": "results/phaseB_descriptors_384.csv",
    }


@torch.no_grad()
def eval_descriptor_intervention(
    eng: DaughterEngine,
    eval_t: torch.Tensor,
    ref_t: torch.Tensor,
    pmask: np.ndarray,
    all_mask: np.ndarray,
    *,
    embed_ov: torch.Tensor | None = None,
    unembed_ov: torch.Tensor | None = None,
    fixed_ref_l0h0: torch.Tensor | None = None,
    base_clean_nll_punct: float | None = None,
    return_per_doc: bool = False,
) -> dict[str, Any]:
    """Evaluate clean, L0H0 pos-mean free, clampAV, clampA, clampV, and all-RMS-frozen under a descriptor edit."""
    N, T = eval_t.shape
    tgt = eval_t[:, 1:]

    # Fresh clean cache & denominators under this exact intervention!
    o_cln = eng.forward(eval_t, embed_override=embed_ov, unembed_override=unembed_ov, record=True)
    c_acts, c_rms = o_cln["acts"], o_cln["rms"]
    A10_cln, V10_cln = o_cln["A10"], o_cln["V10"]

    if fixed_ref_l0h0 is not None:
        pm_l0 = fixed_ref_l0h0
    else:
        o_ref = eng.forward(ref_t, embed_override=embed_ov, unembed_override=unembed_ov, record=True)
        pm_l0_raw, _, _ = compute_masked_pos_mean(o_ref["acts"]["L0H0"], None)
        pm_l0 = pm_l0_raw.expand(N, -1, -1)

    o_free = eng.forward(eval_t, replace_acts={"L0H0": pm_l0}, embed_override=embed_ov, unembed_override=unembed_ov, record=True)
    o_clAV = eng.forward(eval_t, replace_acts={"L0H0": pm_l0, "L1H0": c_acts["L1H0"]}, embed_override=embed_ov, unembed_override=unembed_ov, record=False)
    o_clA = eng.forward(eval_t, replace_acts={"L0H0": pm_l0}, l1h0_A_override=A10_cln, embed_override=embed_ov, unembed_override=unembed_ov, record=False)
    o_clV = eng.forward(eval_t, replace_acts={"L0H0": pm_l0}, l1h0_V_override=V10_cln, embed_override=embed_ov, unembed_override=unembed_ov, record=False)

    o_frz_free = eng.forward(eval_t, replace_acts={"L0H0": pm_l0}, frozen_rms=c_rms, embed_override=embed_ov, unembed_override=unembed_ov, record=False)
    o_frz_clAV = eng.forward(eval_t, replace_acts={"L0H0": pm_l0, "L1H0": c_acts["L1H0"]}, frozen_rms=c_rms, embed_override=embed_ov, unembed_override=unembed_ov, record=False)
    o_frz_clA = eng.forward(eval_t, replace_acts={"L0H0": pm_l0}, l1h0_A_override=A10_cln, frozen_rms=c_rms, embed_override=embed_ov, unembed_override=unembed_ov, record=False)

    def nll(o):
        return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

    nc = nll(o_cln)
    nf = nll(o_free)
    ncAV = nll(o_clAV)
    ncA = nll(o_clA)
    ncV = nll(o_clV)
    nff = nll(o_frz_free)
    nfcAV = nll(o_frz_clAV)
    nfcA = nll(o_frz_clA)

    # d=1 attention weights on punct positions (t >= 1)
    A_c_np = A10_cln[:, :-1, :].cpu().numpy().astype(np.float64)
    A_f_np = o_free["A10"][:, :-1, :].cpu().numpy().astype(np.float64)
    d1_c = np.zeros((N, T - 1), dtype=np.float64)
    d1_f = np.zeros((N, T - 1), dtype=np.float64)
    for t in range(1, T - 1):
        d1_c[:, t] = A_c_np[:, t, t - 1]
        d1_f[:, t] = A_f_np[:, t, t - 1]

    p_sum = max(1.0, float(pmask.sum()))
    a_sum = max(1.0, float(all_mask.sum()))
    def pm(arr): return float((arr * pmask).sum() / p_sum)
    def am(arr): return float((arr * all_mask).sum() / a_sum)

    nll_clean_p = pm(nc)
    res = {
        "nll_clean_punct": round(nll_clean_p, 6),
        "nll_clean_all": round(am(nc), 6),
        "baseline_damage_punct": round(nll_clean_p - base_clean_nll_punct, 6) if base_clean_nll_punct is not None else 0.0,
        "loss_vs_intact_free_punct": round(pm(nf - nc), 6),
        "C_AV": round(pm(ncAV - nf), 6),
        "C_A": round(pm(ncA - nf), 6),
        "C_V": round(pm(ncV - nf), 6),
        "frozen_C_AV": round(pm(nfcAV - nff), 6),
        "frozen_C_A": round(pm(nfcA - nff), 6),
        "C_AV_all": round(am(ncAV - nf), 6),
        "d1_clean_pct": round(pm(d1_c) * 100.0, 4),
        "d1_abl_pct": round(pm(d1_f) * 100.0, 4),
        "d1_shift_pp": round(pm(d1_f - d1_c) * 100.0, 4),
    }
    if return_per_doc:
        pcnt = pmask.sum(axis=1).astype(np.float64)
        res["_doc_C_A_num"] = ((ncA - nf) * pmask).sum(axis=1)
        res["_doc_C_AV_num"] = ((ncAV - nf) * pmask).sum(axis=1)
        res["_doc_d1_shift_num"] = (((d1_f - d1_c) * 100.0) * pmask).sum(axis=1)
        res["_doc_pcnt"] = pcnt
    return res


def select_matched_unrelated_triplets(dim_stats: list[dict[str, Any]], n_triplets: int = 30, seed: int = 1228200) -> dict[str, Any]:
    """Select 30 seeded unrelated triplets (excluding {0,1,127}) matched as closely as possible by
    feature L2 norm, positive prevalence, and input projected Frobenius norm, documenting mismatches."""
    target_ks = [0, 1, 127]
    feats = np.array([[d["l2_norm"], d["pos_frac"], d["in_proj_frob"]] for d in dim_stats], dtype=np.float64)
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-12)
    z = (feats - mu) / sd

    # Rank all other 125 dims by Euclidean distance in standardized (norm, prevalence, in_proj_frob) space to each of 0, 1, 127
    other_ks = [k for k in range(128) if k not in target_ks]
    nearest_by_target = {}
    for tk in target_ks:
        dists = [(float(np.linalg.norm(z[k] - z[tk])), k) for k in other_ks]
        dists.sort()
        nearest_by_target[tk] = dists

    rng = np.random.default_rng(seed)
    # Build 30 distinct triplets sampling from the top-25 closest unmatched pool for each target role (0, 1, 127)
    pool0 = [k for _, k in nearest_by_target[0][:25]]
    pool1 = [k for _, k in nearest_by_target[1][:25]]
    pool127 = [k for _, k in nearest_by_target[127][:25]]

    triplets = []
    seen = set()
    # First include the single greedy closest triplet
    t_best = []
    for tk in target_ks:
        for _, k in nearest_by_target[tk]:
            if k not in t_best:
                t_best.append(k)
                break
    triplets.append(tuple(sorted(t_best)))
    seen.add(tuple(sorted(t_best)))

    while len(triplets) < n_triplets:
        a = int(rng.choice(pool0))
        b = int(rng.choice(pool1))
        c = int(rng.choice(pool127))
        if len({a, b, c}) == 3:
            trip = tuple(sorted((a, b, c)))
            if trip not in seen:
                seen.add(trip)
                triplets.append(trip)

    target_sums = feats[target_ks].sum(axis=0)
    trip_sums = np.array([feats[list(t)].sum(axis=0) for t in triplets], dtype=np.float64)
    return {
        "seed": seed,
        "target_triplet": target_ks,
        "target_feature_sums": {
            "sum_l2_norm": round(float(target_sums[0]), 4),
            "sum_pos_frac": round(float(target_sums[1]), 4),
            "sum_in_proj_frob": round(float(target_sums[2]), 4),
        },
        "matched_triplets_mean_feature_sums": {
            "sum_l2_norm": round(float(trip_sums[:, 0].mean()), 4),
            "sum_pos_frac": round(float(trip_sums[:, 1].mean()), 4),
            "sum_in_proj_frob": round(float(trip_sums[:, 2].mean()), 4),
        },
        "mismatch_note": (
            "Dimensions {0, 1, 127} are extreme structural outliers in sparsity/prevalence and projected magnitude "
            "compared to the remaining 125 descriptor dimensions; exact matching is impossible, so we match as closely "
            "as possible on standardized (l2_norm, pos_frac, in_proj_frob) and report the residual gap explicitly."
        ),
        "triplets": [list(t) for t in triplets],
    }


def run_b2_descriptor_ablations(eng: DaughterEngine, dim_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Run all B2 ablations on generated_600_400 (primary) and sensitivity_48_48 (secondary)."""
    device = eng.device

    def load_split(path: Path):
        sp = json.loads(path.read_text(encoding="utf-8"))
        ev = torch.tensor(sp["eval_ids"], dtype=torch.long, device=device)
        rf = torch.tensor(sp["ref_ids"], dtype=torch.long, device=device)
        tgt_np = ev[:, 1:].cpu().numpy()
        valid = np.ones_like(tgt_np, dtype=bool)
        valid[:, 0] = False
        pmask = valid & np.isin(tgt_np, PUNCT_IDS_PRIMARY)
        return sp, ev, rf, pmask, valid

    sp_gen, ev_gen, rf_gen, pm_gen, am_gen = load_split(SPLITS_DIR / "generated_600_400.json")
    sp_s48, ev_s48, rf_s48, pm_s48, am_s48 = load_split(SPLITS_DIR / "sensitivity_48_48_64char.json")

    # Baseline on gen600 (also save unmodified reference mean for fixed-orig-ref sensitivity & per-doc C_A for BH-FDR)
    o_ref_orig_gen = eng.forward(rf_gen, record=True)
    fixed_ref_l0_gen = o_ref_orig_gen["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(ev_gen.shape[0], -1, -1)
    o_cln_orig_gen = eng.forward(ev_gen, record=True)
    base_gen = eval_descriptor_intervention(eng, ev_gen, rf_gen, pm_gen, am_gen, return_per_doc=True)
    base_p_gen = base_gen["nll_clean_punct"]
    base_doc_CA_gen = base_gen["_doc_C_A_num"] / np.maximum(1.0, base_gen["_doc_pcnt"])
    base_valid_docs = base_gen["_doc_pcnt"] > 0

    o_ref_orig_s48 = eng.forward(rf_s48, record=True)
    fixed_ref_l0_s48 = o_ref_orig_s48["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(ev_s48.shape[0], -1, -1)
    base_s48 = eval_descriptor_intervention(eng, ev_s48, rf_s48, pm_s48, am_s48)
    base_p_s48 = base_s48["nll_clean_punct"]

    # Audit output-only invariance on fixed teacher-forced inputs (ablate {0,1,127} on output only)
    emb_out3, unemb_out3 = eng.build_modified_embeddings(ablate_out_desc_dims=[0, 1, 127])
    o_out3_gen = eng.forward(ev_gen, embed_override=emb_out3, unembed_override=unemb_out3, record=True)
    out_only_max_h1_diff = float((o_out3_gen["h1"] - o_cln_orig_gen["h1"]).abs().max().item())
    out_only_max_A10_diff = float((o_out3_gen["A10"] - o_cln_orig_gen["A10"]).abs().max().item())
    assert out_only_max_h1_diff == 0.0 and out_only_max_A10_diff == 0.0, (
        f"Output-only descriptor ablation altered hidden states/attention! {out_only_max_h1_diff}, {out_only_max_A10_diff}"
    )

    # 1. 8-subset factorial of {0, 1, 127} on input, output, and both
    subsets = [
        ("none", []),
        ("k0", [0]),
        ("k1", [1]),
        ("k127", [127]),
        ("k0_k1", [0, 1]),
        ("k0_k127", [0, 127]),
        ("k1_k127", [1, 127]),
        ("k0_k1_k127", [0, 1, 127]),
    ]
    factorial_gen: dict[str, dict[str, Any]] = {"input_only": {}, "output_only": {}, "both": {}}
    factorial_s48: dict[str, dict[str, Any]] = {"input_only": {}, "output_only": {}, "both": {}}

    for sname, dims in subsets:
        for path_mode in ("input_only", "output_only", "both"):
            in_d = dims if path_mode in ("input_only", "both") else None
            out_d = dims if path_mode in ("output_only", "both") else None
            em, un = eng.build_modified_embeddings(ablate_in_desc_dims=in_d, ablate_out_desc_dims=out_d)
            factorial_gen[path_mode][sname] = eval_descriptor_intervention(
                eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em, unembed_ov=un, base_clean_nll_punct=base_p_gen
            )
            factorial_s48[path_mode][sname] = eval_descriptor_intervention(
                eng, ev_s48, rf_s48, pm_s48, am_s48, embed_ov=em, unembed_ov=un, base_clean_nll_punct=base_p_s48
            )

    # 2. Structural extremes + fixed-original-reference sensitivity for triple removal
    other_125 = [k for k in range(128) if k not in (0, 1, 127)]
    special_specs = [
        ("remove_all_in_desc", dict(disable_all_in_desc=True)),
        ("remove_in_word_only", dict(disable_in_word=True)),
        ("remove_all_out_desc", dict(disable_all_out_desc=True)),
        ("remove_other125_keep3_input", dict(ablate_in_desc_dims=other_125)),
        ("remove_other125_keep3_output", dict(ablate_out_desc_dims=other_125)),
        ("remove_other125_keep3_both", dict(ablate_in_desc_dims=other_125, ablate_out_desc_dims=other_125)),
    ]
    structural_gen, structural_s48 = {}, {}
    for sp_name, kwargs in special_specs:
        em, un = eng.build_modified_embeddings(**kwargs)
        structural_gen[sp_name] = eval_descriptor_intervention(
            eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em, unembed_ov=un, base_clean_nll_punct=base_p_gen
        )
        structural_s48[sp_name] = eval_descriptor_intervention(
            eng, ev_s48, rf_s48, pm_s48, am_s48, embed_ov=em, unembed_ov=un, base_clean_nll_punct=base_p_s48
        )

    # Fixed-original-reference sensitivity for triple {0,1,127} removal (input & both)
    em_in3, un_in3 = eng.build_modified_embeddings(ablate_in_desc_dims=[0, 1, 127])
    em_b3, un_b3 = eng.build_modified_embeddings(ablate_in_desc_dims=[0, 1, 127], ablate_out_desc_dims=[0, 1, 127])
    fixed_ref_sens = {
        "gen600_input_triple_fixed_orig_ref": eval_descriptor_intervention(
            eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em_in3, unembed_ov=un_in3, fixed_ref_l0h0=fixed_ref_l0_gen, base_clean_nll_punct=base_p_gen
        ),
        "gen600_both_triple_fixed_orig_ref": eval_descriptor_intervention(
            eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em_b3, unembed_ov=un_b3, fixed_ref_l0h0=fixed_ref_l0_gen, base_clean_nll_punct=base_p_gen
        ),
        "sens48_input_triple_fixed_orig_ref": eval_descriptor_intervention(
            eng, ev_s48, rf_s48, pm_s48, am_s48, embed_ov=em_in3, unembed_ov=un_in3, fixed_ref_l0h0=fixed_ref_l0_s48, base_clean_nll_punct=base_p_s48
        ),
        "sens48_both_triple_fixed_orig_ref": eval_descriptor_intervention(
            eng, ev_s48, rf_s48, pm_s48, am_s48, embed_ov=em_b3, unembed_ov=un_b3, fixed_ref_l0h0=fixed_ref_l0_s48, base_clean_nll_punct=base_p_s48
        ),
    }

    # 3. All 128 individual input-coordinate ablations on generated_600_400 (+ exploratory BH-FDR on other 125 dims)
    indiv_128 = []
    other125_pvals = []
    other125_indices = []
    for k in range(128):
        em_k, un_k = eng.build_modified_embeddings(ablate_in_desc_dims=[k])
        r = eval_descriptor_intervention(
            eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em_k, unembed_ov=un_k, base_clean_nll_punct=base_p_gen, return_per_doc=True
        )
        doc_CA = r["_doc_C_A_num"] / np.maximum(1.0, r["_doc_pcnt"])
        diff_CA = (doc_CA - base_doc_CA_gen)[base_valid_docs]
        if np.any(diff_CA != 0):
            _, pval = stats.wilcoxon(diff_CA)
            pval = float(pval)
        else:
            pval = 1.0
        entry = {
            "k": k,
            "is_prespecified_triple": k in (0, 1, 127),
            "C_AV": r["C_AV"],
            "C_A": r["C_A"],
            "frozen_C_AV": r["frozen_C_AV"],
            "delta_C_A_vs_base": round(r["C_A"] - base_gen["C_A"], 6),
            "delta_C_AV_vs_base": round(r["C_AV"] - base_gen["C_AV"], 6),
            "d1_shift_pp": r["d1_shift_pp"],
            "delta_d1_shift_pp": round(r["d1_shift_pp"] - base_gen["d1_shift_pp"], 4),
            "baseline_damage_punct": r["baseline_damage_punct"],
            "wilcoxon_p_delta_C_A": pval,
        }
        indiv_128.append(entry)
        if k not in (0, 1, 127):
            other125_pvals.append(pval)
            other125_indices.append(k)

    qvals_125 = bh_fdr(other125_pvals)
    for k_idx, qv in zip(other125_indices, qvals_125):
        indiv_128[k_idx]["exploratory_bh_fdr_q_125"] = qv
    for k_pre in (0, 1, 127):
        indiv_128[k_pre]["exploratory_bh_fdr_q_125"] = None

    # Save 128-dim CSV
    csv_128 = RESULTS_DIR / "phaseB_individual_128_input_ablations.csv"
    with csv_128.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(indiv_128[0].keys()))
        w.writeheader()
        for row in indiv_128:
            w.writerow(row)

    # 4. 30 seeded matched unrelated triplets (input_only on generated_600_400 & sensitivity_48_48)
    trip_meta = select_matched_unrelated_triplets(dim_stats, n_triplets=30, seed=1228200)
    trip_results_gen = []
    trip_results_s48 = []
    for trip in trip_meta["triplets"]:
        em_t, un_t = eng.build_modified_embeddings(ablate_in_desc_dims=trip)
        rg = eval_descriptor_intervention(eng, ev_gen, rf_gen, pm_gen, am_gen, embed_ov=em_t, unembed_ov=un_t, base_clean_nll_punct=base_p_gen)
        rs = eval_descriptor_intervention(eng, ev_s48, rf_s48, pm_s48, am_s48, embed_ov=em_t, unembed_ov=un_t, base_clean_nll_punct=base_p_s48)
        trip_results_gen.append({"triplet": trip, **rg})
        trip_results_s48.append({"triplet": trip, **rs})

    def summarize_trips(tlist, target_res):
        ca = np.array([x["C_A"] for x in tlist], dtype=np.float64)
        cav = np.array([x["C_AV"] for x in tlist], dtype=np.float64)
        frz = np.array([x["frozen_C_AV"] for x in tlist], dtype=np.float64)
        d1s = np.array([x["d1_shift_pp"] for x in tlist], dtype=np.float64)
        return {
            "n_triplets": len(tlist),
            "C_A_mean_std_min_max": [round(float(ca.mean()), 5), round(float(ca.std()), 5), round(float(ca.min()), 5), round(float(ca.max()), 5)],
            "C_AV_mean_std_min_max": [round(float(cav.mean()), 5), round(float(cav.std()), 5), round(float(cav.min()), 5), round(float(cav.max()), 5)],
            "frozen_C_AV_mean_std": [round(float(frz.mean()), 5), round(float(frz.std()), 5)],
            "d1_shift_pp_mean_std": [round(float(d1s.mean()), 4), round(float(d1s.std()), 4)],
            "n_triplets_C_A_le_target": int(np.sum(ca <= target_res["C_A"])),
            "target_k0_k1_k127_C_A": target_res["C_A"],
            "target_k0_k1_k127_C_AV": target_res["C_AV"],
        }

    top10_indiv = sorted(indiv_128, key=lambda r: r["delta_C_A_vs_base"])[:10]
    top10_other125 = sorted([r for r in indiv_128 if not r["is_prespecified_triple"]], key=lambda r: r["delta_C_A_vs_base"])[:10]

    return {
        "output_only_invariance_audit": {
            "max_abs_h1_diff": out_only_max_h1_diff,
            "max_abs_A10_diff": out_only_max_A10_diff,
            "exact_invariance_verified": (out_only_max_h1_diff == 0.0 and out_only_max_A10_diff == 0.0),
        },
        "generated_600_400": {
            "factorial_8subsets": factorial_gen,
            "structural_ablations": structural_gen,
            "top10_individual_by_C_A_drop": top10_indiv,
            "top10_exploratory_other125_by_C_A_drop": top10_other125,
            "matched_30_triplets_summary": summarize_trips(trip_results_gen, factorial_gen["input_only"]["k0_k1_k127"]),
        },
        "sensitivity_48_48": {
            "note": "Independent 48/48 64-char sensitivity split (NOT Jianing's 48 archived sequences).",
            "factorial_8subsets": factorial_s48,
            "structural_ablations": structural_s48,
            "matched_30_triplets_summary": summarize_trips(trip_results_s48, factorial_s48["input_only"]["k0_k1_k127"]),
        },
        "fixed_original_reference_sensitivity": fixed_ref_sens,
        "matched_triplets_selection": trip_meta,
        "individual_128_csv": "results/phaseB_individual_128_input_ablations.csv",
    }


@torch.no_grad()
def run_b3_b4_prompts_and_swaps(eng: DaughterEngine) -> dict[str, Any]:
    """B3: 72 ~你XY prompts + 384-ID expansion + varied prefixes/Y/natural contexts.
       B4: Paired reciprocal k0 x k127 x k1 input-value swaps at X only + controls + 3-way factorial contrasts."""
    device = eng.device
    sp_gen = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    rf_gen = torch.tensor(sp_gen["ref_ids"], dtype=torch.long, device=device)
    ev_gen = torch.tensor(sp_gen["eval_ids"], dtype=torch.long, device=device)
    o_ref = eng.forward(rf_gen, record=True)
    pm_l0_full = o_ref["acts"]["L0H0"].mean(dim=0, keepdim=True)  # [1, 48, 128]

    X_chars = ["呀", "啊", "，", "。", "＊", "我"]
    Y_chars = ["來", "去", "唱", "愛", "聽", "說", "月", "花", "年", "雨", "風", "聲"]
    X_ids = [eng.ch2id[c] for c in X_chars]
    Y_ids = [eng.ch2id[c] for c in Y_chars]
    ni_id = eng.ch2id["你"]

    # 1. Exact 72 prompts ~你XY predicting 。 (diagnostic only)
    prompts_72 = [[TILDE_ID, ni_id, xid, yid] for xid in X_ids for yid in Y_ids]
    ids_72 = torch.tensor(prompts_72, dtype=torch.long, device=device)
    l0_pm_4 = pm_l0_full[:, :4, :].expand(72, -1, -1)

    o_cln = eng.forward(ids_72, record=True)
    o_abl = eng.forward(ids_72, replace_acts={"L0H0": l0_pm_4}, record=True)
    o_clAV = eng.forward(ids_72, replace_acts={"L0H0": l0_pm_4, "L1H0": o_cln["acts"]["L1H0"]}, record=False)
    o_clA = eng.forward(ids_72, replace_acts={"L0H0": l0_pm_4}, l1h0_A_override=o_cln["A10"], record=False)

    d1_cln = (o_cln["A10"][:, 3, 2] * 100.0).cpu().numpy()
    d1_abl = (o_abl["A10"][:, 3, 2] * 100.0).cpu().numpy()
    nll_per_cln = (-o_cln["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
    nll_per_abl = (-o_abl["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
    nll_per_clAV = (-o_clAV["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
    nll_per_clA = (-o_clA["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
    p_per_cln = o_cln["probs"][:, 3, PERIOD_ID].cpu().numpy()
    p_per_abl = o_abl["probs"][:, 3, PERIOD_ID].cpu().numpy()

    by_X = {}
    csv_72 = RESULTS_DIR / "phaseB_prompts_72.csv"
    with csv_72.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["X", "Y", "d1_clean_pct", "d1_L0mean_pct", "d1_shift_pp", "P_period_clean", "P_period_L0mean", "C_AV_period_diag", "C_A_period_diag"])
        for xi, xc in enumerate(X_chars):
            sl = slice(xi * 12, (xi + 1) * 12)
            for yi, yc in enumerate(Y_chars):
                idx = xi * 12 + yi
                w.writerow([
                    xc, yc, f"{d1_cln[idx]:.6f}", f"{d1_abl[idx]:.6f}", f"{d1_abl[idx]-d1_cln[idx]:.6f}",
                    f"{p_per_cln[idx]:.8f}", f"{p_per_abl[idx]:.8f}",
                    f"{nll_per_clAV[idx]-nll_per_abl[idx]:.6f}", f"{nll_per_clA[idx]-nll_per_abl[idx]:.6f}",
                ])
            rep_c, rep_a = THREAD_OBSERVATIONS["phaseB_72_prompts_d1_pct"][xc]
            by_X[xc] = {
                "d1_clean_pct": round(float(d1_cln[sl].mean()), 4),
                "d1_abl_pct": round(float(d1_abl[sl].mean()), 4),
                "d1_shift_pp": round(float((d1_abl[sl] - d1_cln[sl]).mean()), 4),
                "reported_d1_pct": [rep_c, rep_a],
                "diff_clean_pp": round(float(d1_cln[sl].mean() - rep_c), 4),
                "diff_abl_pp": round(float(d1_abl[sl].mean() - rep_a), 4),
                "C_AV_period_diag": round(float((nll_per_clAV[sl] - nll_per_abl[sl]).mean()), 6),
                "C_A_period_diag": round(float((nll_per_clA[sl] - nll_per_abl[sl]).mean()), 6),
            }

    # 2. Expand X to ALL 384 vocab IDs (384 x 12 = 4,608 prompts), splitting out 8 specials from 376 Han
    all_x_rows = []
    for xid in range(384):
        ids_x = torch.tensor([[TILDE_ID, ni_id, xid, yid] for yid in Y_ids], dtype=torch.long, device=device)
        oc = eng.forward(ids_x, record=True)
        oa = eng.forward(ids_x, replace_acts={"L0H0": pm_l0_full[:, :4, :].expand(12, -1, -1)}, record=True)
        dc = float((oc["A10"][:, 3, 2] * 100.0).mean().item())
        da = float((oa["A10"][:, 3, 2] * 100.0).mean().item())
        all_x_rows.append({
            "token_id": xid,
            "char": eng.vocab[xid],
            "is_non_han": xid in NON_HAN_IDS,
            "k0_pos": bool(eng.W["descriptors"][0, xid].item() > 0),
            "k1_pos": bool(eng.W["descriptors"][1, xid].item() > 0),
            "k127_pos": bool(eng.W["descriptors"][127, xid].item() > 0),
            "d1_clean_pct": round(dc, 4),
            "d1_abl_pct": round(da, 4),
            "d1_shift_pp": round(da - dc, 4),
        })
    csv_384 = RESULTS_DIR / "phaseB_expand_384_X.csv"
    with csv_384.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_x_rows[0].keys()))
        w.writeheader()
        for r in all_x_rows:
            w.writerow(r)

    han_shifts = [r["d1_shift_pp"] for r in all_x_rows if not r["is_non_han"]]
    spec_rows = [r for r in all_x_rows if r["is_non_han"]]
    han_k0pos = [r for r in all_x_rows if (not r["is_non_han"]) and r["k0_pos"]]
    han_k0neg = [r for r in all_x_rows if (not r["is_non_han"]) and (not r["k0_pos"])]

    # 3. Varied prefixes, varied Y, and naturally occurring contexts in generated_600_400
    varied_prefixes = {
        "prefix_tilde_wo": [TILDE_ID, eng.ch2id["我"]],
        "prefix_tilde_ta": [TILDE_ID, eng.ch2id["她"]],
        "prefix_len4_jinye": [TILDE_ID, eng.ch2id["今"], eng.ch2id["夜"], eng.ch2id["的"]],
        "prefix_len6_chunfeng": [TILDE_ID, eng.ch2id["春"], eng.ch2id["風"], eng.ch2id["吹"], eng.ch2id["落"], eng.ch2id["花"]],
    }
    alt_Y_chars = ["心", "人", "天", "夜", "春", "雪", "影", "歌", "夢", "淚", "雲", "酒"]
    alt_Y_ids = [eng.ch2id[c] for c in alt_Y_chars]

    varied_ctx_res = {}
    for pname, pref in varied_prefixes.items():
        L = len(pref) + 2
        pres = {}
        for xc, xid in zip(X_chars, X_ids):
            ids_v = torch.tensor([pref + [xid, yid] for yid in Y_ids], dtype=torch.long, device=device)
            oc = eng.forward(ids_v, record=True)
            oa = eng.forward(ids_v, replace_acts={"L0H0": pm_l0_full[:, :L, :].expand(12, -1, -1)}, record=True)
            dc = float((oc["A10"][:, L - 1, L - 2] * 100.0).mean().item())
            da = float((oa["A10"][:, L - 1, L - 2] * 100.0).mean().item())
            pres[xc] = {"d1_clean_pct": round(dc, 3), "d1_abl_pct": round(da, 3), "d1_shift_pp": round(da - dc, 3)}
        varied_ctx_res[pname] = pres

    # Varied Y set on ~你XY
    alt_y_res = {}
    for xc, xid in zip(X_chars, X_ids):
        ids_v = torch.tensor([[TILDE_ID, ni_id, xid, yid] for yid in alt_Y_ids], dtype=torch.long, device=device)
        oc = eng.forward(ids_v, record=True)
        oa = eng.forward(ids_v, replace_acts={"L0H0": pm_l0_full[:, :4, :].expand(12, -1, -1)}, record=True)
        dc = float((oc["A10"][:, 3, 2] * 100.0).mean().item())
        da = float((oa["A10"][:, 3, 2] * 100.0).mean().item())
        alt_y_res[xc] = {"d1_clean_pct": round(dc, 3), "d1_abl_pct": round(da, 3), "d1_shift_pp": round(da - dc, 3)}

    # Naturally occurring contexts in generated_600_400 grouped by d=1 key token X
    o_ev_cln = eng.forward(ev_gen, record=True)
    o_ev_abl = eng.forward(ev_gen, replace_acts={"L0H0": pm_l0_full.expand(ev_gen.shape[0], -1, -1)}, record=True)
    ev_np = ev_gen.cpu().numpy()
    A_ev_c = o_ev_cln["A10"].cpu().numpy()
    A_ev_a = o_ev_abl["A10"].cpu().numpy()
    nat_by_X = {}
    for xc in ("呀", "啊", "，", "。", "我", "~"):
        xid = eng.ch2id[xc]
        vals_c, vals_a = [], []
        for b in range(ev_np.shape[0]):
            for t in range(1, ev_np.shape[1] - 1):
                if ev_np[b, t - 1] == xid:
                    vals_c.append(A_ev_c[b, t, t - 1] * 100.0)
                    vals_a.append(A_ev_a[b, t, t - 1] * 100.0)
        if vals_c:
            nat_by_X[xc] = {
                "n_occurrences": len(vals_c),
                "d1_clean_pct": round(float(np.mean(vals_c)), 4),
                "d1_abl_pct": round(float(np.mean(vals_a)), 4),
                "d1_shift_pp": round(float(np.mean(vals_a) - np.mean(vals_c)), 4),
            }
        else:
            nat_by_X[xc] = {"n_occurrences": 0}

    # 4. B4: Reciprocal input-value swaps between particles (呀, 啊) and punct (，, 。) at X ONLY (and global comparison)
    # Clean branch uses the SAME synthetic edit; reference L0H0 mean is fixed unmodified gen400 pos-mean (explicitly documented!)
    D_base = eng.W["descriptors"]  # [128, 384]
    in_m = eng.W["input.meaning"]  # [128, 128]
    in_w = eng.in_word             # [384, 128]

    def eval_swap_pair(src_ch: str, dst_ch: str, swap_dims: list[int], local_only: bool = True) -> dict[str, Any]:
        """Replace src_ch's descriptor values on `swap_dims` with dst_ch's values (at X pos=2 only if local_only else globally)."""
        src_id, dst_id = eng.ch2id[src_ch], eng.ch2id[dst_ch]
        ids_12 = torch.tensor([[TILDE_ID, ni_id, src_id, yid] for yid in Y_ids], dtype=torch.long, device=device)

        if local_only:
            x_ed = eng.embed[ids_12].clone()  # [12, 4, 128]
            d_col = D_base[:, src_id].clone()
            if swap_dims:
                d_col[swap_dims] = D_base[swap_dims, dst_id]
            x_ed[:, 2, :] = in_w[src_id] + (in_m @ d_col)
            kwargs_ed = {"x_embed_override": x_ed}
        else:
            D_mod = D_base.clone()
            if swap_dims:
                D_mod[swap_dims, src_id] = D_base[swap_dims, dst_id]
            em_mod, _ = eng.build_modified_embeddings(custom_in_descriptors=D_mod)
            kwargs_ed = {"embed_override": em_mod}

        l0_pm_12 = pm_l0_full[:, :4, :].expand(12, -1, -1)
        # Clean branch defined with the SAME edit!
        oc = eng.forward(ids_12, record=True, **kwargs_ed)
        oa = eng.forward(ids_12, replace_acts={"L0H0": l0_pm_12}, record=True, **kwargs_ed)
        ocAV = eng.forward(ids_12, replace_acts={"L0H0": l0_pm_12, "L1H0": oc["acts"]["L1H0"]}, record=False, **kwargs_ed)
        ocA = eng.forward(ids_12, replace_acts={"L0H0": l0_pm_12}, l1h0_A_override=oc["A10"], record=False, **kwargs_ed)

        d1c = (oc["A10"][:, 3, 2] * 100.0).cpu().numpy()
        d1a = (oa["A10"][:, 3, 2] * 100.0).cpu().numpy()
        n_a = (-oa["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
        n_cAV = (-ocAV["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
        n_cA = (-ocA["log_probs"][:, 3, PERIOD_ID]).cpu().numpy()
        return {
            "d1_clean_pct": float(d1c.mean()),
            "d1_abl_pct": float(d1a.mean()),
            "d1_shift_pp": float((d1a - d1c).mean()),
            "C_AV_period_diag": float((n_cAV - n_a).mean()),
            "C_A_period_diag": float((n_cA - n_a).mean()),
            "_d1_shift_vec": d1a - d1c,
            "_CA_vec": n_cA - n_a,
            "_CAV_vec": n_cAV - n_a,
        }

    # Audit self-swaps and restoration tests
    base_ya = eval_swap_pair("呀", "呀", [], local_only=True)
    self_ya = eval_swap_pair("呀", "呀", [0, 1, 127], local_only=True)
    assert abs(base_ya["d1_shift_pp"] - self_ya["d1_shift_pp"]) < 1e-12, "Self-swap not a no-op!"

    # Restoration test: swap 呀<-。 on {0,1,127} then swap back to 呀
    ids_rest = torch.tensor([[TILDE_ID, ni_id, eng.ch2id["呀"], yid] for yid in Y_ids], dtype=torch.long, device=device)
    d_col_tmp = D_base[:, eng.ch2id["呀"]].clone()
    d_col_tmp[[0, 1, 127]] = D_base[[0, 1, 127], eng.ch2id["。"]]
    d_col_tmp[[0, 1, 127]] = D_base[[0, 1, 127], eng.ch2id["呀"]]
    x_rest = eng.embed[ids_rest].clone()
    x_rest[:, 2, :] = in_w[eng.ch2id["呀"]] + (in_m @ d_col_tmp)
    rest_err = float((eng.forward(ids_rest, x_embed_override=x_rest)["probs"] - eng.forward(ids_rest)["probs"]).abs().max().item())
    assert rest_err < 1e-14, f"Restoration failed: {rest_err}"

    # Full 2x2x2 factorial over {k0, k1, k127} for all 4 directed pairs (particle <-> punct) x 2 directions = 8 pairs
    swap_subsets = [
        ("none", []),
        ("k127", [127]),
        ("k0", [0]),
        ("k1", [1]),
        ("k0_k127", [0, 127]),
        ("k0_k1", [0, 1]),
        ("k1_k127", [1, 127]),
        ("k0_k1_k127", [0, 1, 127]),
    ]
    # Matched unrelated control coordinates (pick top-3 non-{0,1,127} closest dims by norm/prevalence)
    ctrl_dims_candidates = [k for k in range(2, 127)]
    D_np = D_base.detach().cpu().numpy()
    # Pick 3 unrelated dims with largest |D[k, 。] - D[k, 呀]| among non-{0,1,127} as strong control!
    gap_scores = sorted(
        [(abs(float(D_np[k, PERIOD_ID] - D_np[k, eng.ch2id["呀"]])), k) for k in ctrl_dims_candidates],
        reverse=True,
    )
    matched_ctrl_triplet = [k for _, k in gap_scores[:3]]

    pair_groups = {
        "particle_to_punct": [("呀", "，"), ("呀", "。"), ("啊", "，"), ("啊", "。")],
        "punct_to_particle": [("，", "呀"), ("，", "啊"), ("。", "呀"), ("。", "啊")],
    }

    swap_summary: dict[str, Any] = {
        "reference_convention": "Clean branch uses the exact same synthetic edit at X; L0H0 ablation uses fixed unmodified gen400 pos-mean.",
        "self_swap_max_diff_pp": abs(base_ya["d1_shift_pp"] - self_ya["d1_shift_pp"]),
        "restoration_max_prob_err": rest_err,
        "matched_unrelated_control_dims": matched_ctrl_triplet,
        "caveat": "Synthetic feature swaps can produce out-of-distribution embeddings and cannot by themselves establish linguistic meaning.",
        "directions": {},
        "local_vs_global_comparison": {},
    }

    for gname, pairs_list in pair_groups.items():
        g_out = {"by_subset": {}, "per_pair": {}}
        # Accumulate vectors across the 4 pairs x 12 Y = 48 items for exact paired factorial contrasts
        vec_d1: dict[str, np.ndarray] = {}
        vec_CA: dict[str, np.ndarray] = {}
        vec_CAV: dict[str, np.ndarray] = {}

        for sname, sdims in swap_subsets + [("matched_ctrl_3", matched_ctrl_triplet)]:
            d1_list, ca_list, cav_list = [], [], []
            d1c_list, d1a_list = [], []
            for src_c, dst_c in pairs_list:
                r = eval_swap_pair(src_c, dst_c, sdims, local_only=True)
                d1_list.append(r["_d1_shift_vec"])
                ca_list.append(r["_CA_vec"])
                cav_list.append(r["_CAV_vec"])
                d1c_list.append(r["d1_clean_pct"])
                d1a_list.append(r["d1_abl_pct"])
                g_out["per_pair"].setdefault(f"{src_c}<-{dst_c}", {})[sname] = {
                    "d1_clean_pct": round(r["d1_clean_pct"], 3),
                    "d1_abl_pct": round(r["d1_abl_pct"], 3),
                    "d1_shift_pp": round(r["d1_shift_pp"], 3),
                    "C_A_period_diag": round(r["C_A_period_diag"], 5),
                    "C_AV_period_diag": round(r["C_AV_period_diag"], 5),
                }
            v_d1 = np.concatenate(d1_list)
            v_ca = np.concatenate(ca_list)
            v_cav = np.concatenate(cav_list)
            vec_d1[sname] = v_d1
            vec_CA[sname] = v_ca
            vec_CAV[sname] = v_cav
            g_out["by_subset"][sname] = {
                "d1_clean_pct": round(float(np.mean(d1c_list)), 4),
                "d1_abl_pct": round(float(np.mean(d1a_list)), 4),
                "d1_shift_pp": round(float(v_d1.mean()), 4),
                "delta_d1_shift_vs_none_pp": round(float((v_d1 - vec_d1["none"]).mean()), 4),
                "C_A_period_diag": round(float(v_ca.mean()), 5),
                "delta_C_A_vs_none": round(float((v_ca - vec_CA["none"]).mean()), 5),
                "C_AV_period_diag": round(float(v_cav.mean()), 5),
                "delta_C_AV_vs_none": round(float((v_cav - vec_CAV["none"]).mean()), 5),
            }

        # Exact paired 2x2x2 factorial contrasts on routing (d1_shift_pp) and on C_A / C_AV separately!
        def factorial_contrasts(vmap: dict[str, np.ndarray]) -> dict[str, float]:
            y000 = vmap["none"]
            y100 = vmap["k0"]
            y010 = vmap["k1"]
            y001 = vmap["k127"]
            y110 = vmap["k0_k1"]
            y101 = vmap["k0_k127"]
            y011 = vmap["k1_k127"]
            y111 = vmap["k0_k1_k127"]
            return {
                "main_k0": round(float(((y100 - y000) + (y110 - y010) + (y101 - y001) + (y111 - y011)).mean() / 4.0), 5),
                "main_k1": round(float(((y010 - y000) + (y110 - y100) + (y011 - y001) + (y111 - y101)).mean() / 4.0), 5),
                "main_k127": round(float(((y001 - y000) + (y101 - y100) + (y011 - y010) + (y111 - y110)).mean() / 4.0), 5),
                "interact_k0_x_k127_at_k1_0_DiD": round(float(((y101 - y100) - (y001 - y000)).mean()), 5),
                "interact_k0_x_k127_marginal": round(float((((y101 - y100) - (y001 - y000)) + ((y111 - y110) - (y011 - y010))).mean() / 2.0), 5),
                "interact_k0_x_k1_marginal": round(float((((y110 - y100) - (y010 - y000)) + ((y111 - y101) - (y011 - y001))).mean() / 2.0), 5),
                "interact_k1_x_k127_marginal": round(float((((y011 - y010) - (y001 - y000)) + ((y111 - y110) - (y101 - y100))).mean() / 2.0), 5),
                "three_way_k0_x_k1_x_k127": round(float((y111 - y110 - y101 - y011 + y100 + y010 + y001 - y000).mean()), 5),
            }

        g_out["factorial_contrasts_routing_d1_pp"] = factorial_contrasts(vec_d1)
        g_out["factorial_contrasts_C_A"] = factorial_contrasts(vec_CA)
        g_out["factorial_contrasts_C_AV"] = factorial_contrasts(vec_CAV)
        swap_summary["directions"][gname] = g_out

    # Local vs Global edit comparison on 呀<-。 and 。<-呀 for k0_k127 and k0_k1_k127
    for src_c, dst_c in [("呀", "。"), ("。", "呀")]:
        for sname, sdims in [("k0_k127", [0, 127]), ("k0_k1_k127", [0, 1, 127])]:
            r_loc = eval_swap_pair(src_c, dst_c, sdims, local_only=True)
            r_glb = eval_swap_pair(src_c, dst_c, sdims, local_only=False)
            swap_summary["local_vs_global_comparison"][f"{src_c}<-{dst_c}_{sname}"] = {
                "local_d1_shift_pp": round(r_loc["d1_shift_pp"], 4),
                "global_d1_shift_pp": round(r_glb["d1_shift_pp"], 4),
                "abs_diff_pp": round(abs(r_loc["d1_shift_pp"] - r_glb["d1_shift_pp"]), 6),
            }

    return {
        "prompts_72_by_X": by_X,
        "prompts_72_csv": "results/phaseB_prompts_72.csv",
        "expand_384_summary": {
            "specials_8": spec_rows,
            "han_376_mean_shift_pp": round(float(np.mean(han_shifts)), 4),
            "han_376_min_max_shift_pp": [round(float(np.min(han_shifts)), 4), round(float(np.max(han_shifts)), 4)],
            "han_k0_positive_chars": han_k0pos,
            "han_k0_nonpos_mean_shift_pp": round(float(np.mean([r["d1_shift_pp"] for r in han_k0neg])), 4),
            "csv_path": "results/phaseB_expand_384_X.csv",
        },
        "varied_prefixes": varied_ctx_res,
        "varied_Y_set": alt_y_res,
        "natural_contexts_gen600": nat_by_X,
        "reciprocal_swaps_B4": swap_summary,
    }


@torch.no_grad()
def run_b5_qk_mechanics_and_post_triple_d1(eng: DaughterEngine) -> dict[str, Any]:
    """B5: Pre-softmax score gap, entropy, Q/K norms, Q/K/K@X/K@(X-1) patching (shifted-key assembly),
       prev-key vs competing-keys decomposition, and post-triple d=1 capping."""
    device = eng.device
    sp_gen = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    ev_gen = torch.tensor(sp_gen["eval_ids"], dtype=torch.long, device=device)
    rf_gen = torch.tensor(sp_gen["ref_ids"], dtype=torch.long, device=device)
    N, T = ev_gen.shape
    tgt = ev_gen[:, 1:]
    tgt_np = tgt.cpu().numpy()
    valid = np.ones_like(tgt_np, dtype=bool)
    valid[:, 0] = False
    pmask = valid & np.isin(tgt_np, PUNCT_IDS_PRIMARY)
    pmask_ge2 = pmask.copy()
    pmask_ge2[:, :2] = False  # positions t >= 2 where t-1 AND t-2 both exist

    o_ref = eng.forward(rf_gen, record=True)
    pm_l0 = o_ref["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(N, -1, -1)

    o_cln = eng.forward(ev_gen, record=True)
    o_abl = eng.forward(ev_gen, replace_acts={"L0H0": pm_l0}, record=True)

    # 1. Pre-softmax score gap of d=1 key vs logsumexp of alternatives, entropy, Q/K norms, post-attn residual change
    def score_gap_and_entropy(S: torch.Tensor, A: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # S, A: [N, T, T] -> compute for t = 0..T-2
        S_sub = S[:, :-1, :]
        A_sub = A[:, :-1, :].clamp(min=1e-30)
        ent = (-(A_sub * A_sub.log()).sum(dim=-1)).cpu().numpy().astype(np.float64)
        s_prev = np.zeros((N, T - 1), dtype=np.float64)
        lse_alt = np.zeros((N, T - 1), dtype=np.float64)
        gap = np.zeros((N, T - 1), dtype=np.float64)
        for t in range(1, T - 1):
            sp = S_sub[:, t, t - 1]
            row = S_sub[:, t, : t + 1].clone()
            row[:, t - 1] = float("-inf")
            la = torch.logsumexp(row, dim=-1)
            s_prev[:, t] = sp.cpu().numpy()
            lse_alt[:, t] = la.cpu().numpy()
            gap[:, t] = (sp - la).cpu().numpy()
        return s_prev, lse_alt, gap, ent

    sp_c, la_c, gap_c, ent_c = score_gap_and_entropy(o_cln["S10_pre"], o_cln["A10"])
    sp_a, la_a, gap_a, ent_a = score_gap_and_entropy(o_abl["S10_pre"], o_abl["A10"])

    q_norm_c = o_cln["Q10"][:, :-1, :].norm(dim=-1).cpu().numpy()
    q_norm_a = o_abl["Q10"][:, :-1, :].norm(dim=-1).cpu().numpy()
    kr_norm_c = o_cln["K10_raw"][:, :-1, :].norm(dim=-1).cpu().numpy()
    kr_norm_a = o_abl["K10_raw"][:, :-1, :].norm(dim=-1).cpu().numpy()
    ks_norm_c = o_cln["K10_shifted"][:, :-1, :].norm(dim=-1).cpu().numpy()
    ks_norm_a = o_abl["K10_shifted"][:, :-1, :].norm(dim=-1).cpu().numpy()
    dho_norm = (o_abl["acts"]["L1H0"][:, :-1, :] - o_cln["acts"]["L1H0"][:, :-1, :]).norm(dim=-1).cpu().numpy()

    def pm(arr): return float(arr[pmask].mean())

    # 2. Patching clean Q only, clean K_raw only, both Q & K_raw, clean K_shifted only, and K_raw at X (t-1) only on 72 prompts (where X=pos2 is aligned!)
    # First on full generated_600_400: patch clean Q, clean K_raw, both Q&K
    o_pQ = eng.forward(ev_gen, replace_acts={"L0H0": pm_l0}, l1h0_Q_override=o_cln["Q10"], record=True)
    o_pK = eng.forward(ev_gen, replace_acts={"L0H0": pm_l0}, l1h0_K_raw_override=o_cln["K10_raw"], record=True)
    o_pQK = eng.forward(ev_gen, replace_acts={"L0H0": pm_l0}, l1h0_Q_override=o_cln["Q10"], l1h0_K_raw_override=o_cln["K10_raw"], record=True)

    def nll(o): return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
    def d1_mean_p(o):
        A = o["A10"][:, :-1, :].cpu().numpy()
        arr = np.zeros((N, T - 1), dtype=np.float64)
        for t in range(1, T - 1):
            arr[:, t] = A[:, t, t - 1]
        return float(arr[pmask].mean() * 100.0)

    n_abl = nll(o_abl)
    gen_qk_patching = {
        "clean_d1_pct": round(d1_mean_p(o_cln), 4),
        "abl_free_d1_pct": round(d1_mean_p(o_abl), 4),
        "patch_clean_Q_only": {"d1_pct": round(d1_mean_p(o_pQ), 4), "C_vs_abl": round(pm(nll(o_pQ) - n_abl), 6)},
        "patch_clean_K_only": {"d1_pct": round(d1_mean_p(o_pK), 4), "C_vs_abl": round(pm(nll(o_pK) - n_abl), 6)},
        "patch_clean_QK_both": {"d1_pct": round(d1_mean_p(o_pQK), 4), "C_vs_abl": round(pm(nll(o_pQK) - n_abl), 6)},
    }

    # Shifted-key assembly & K-at-X-only patching on the 72 ~你XY prompts (X is pos 2, Y is pos 3, pos 1 is 你)
    X_chars = ["呀", "啊", "，", "。", "＊", "我"]
    Y_chars = ["來", "去", "唱", "愛", "聽", "說", "月", "花", "年", "雨", "風", "聲"]
    ni_id = eng.ch2id["你"]
    ids_72 = torch.tensor(
        [[TILDE_ID, ni_id, eng.ch2id[xc], eng.ch2id[yc]] for xc in X_chars for yc in Y_chars],
        dtype=torch.long, device=device,
    )
    pm_l0_4 = o_ref["acts"]["L0H0"].mean(dim=0, keepdim=True)[:, :4, :].expand(72, -1, -1)
    o72_c = eng.forward(ids_72, record=True)
    o72_a = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, record=True)

    # Patch K_raw at X (pos=2) only, at pos=1 (你) only, at pos=3 (Y) only, and K_shifted at key j=2 only vs key j=3 only!
    K_raw_at_X = o72_a["K10_raw"].clone(); K_raw_at_X[:, 2, :] = o72_c["K10_raw"][:, 2, :]
    K_raw_at_prev = o72_a["K10_raw"].clone(); K_raw_at_prev[:, 1, :] = o72_c["K10_raw"][:, 1, :]
    K_raw_at_Y = o72_a["K10_raw"].clone(); K_raw_at_Y[:, 3, :] = o72_c["K10_raw"][:, 3, :]
    K_sh_at_j2 = o72_a["K10_shifted"].clone(); K_sh_at_j2[:, 2, :] = o72_c["K10_shifted"][:, 2, :]
    K_sh_at_j3 = o72_a["K10_shifted"].clone(); K_sh_at_j3[:, 3, :] = o72_c["K10_shifted"][:, 3, :]

    o72_pQ = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_Q_override=o72_c["Q10"], record=True)
    o72_pK = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_raw_override=o72_c["K10_raw"], record=True)
    o72_pQK = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_Q_override=o72_c["Q10"], l1h0_K_raw_override=o72_c["K10_raw"], record=True)
    o72_pKX = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_raw_override=K_raw_at_X, record=True)
    o72_pKprev = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_raw_override=K_raw_at_prev, record=True)
    o72_pKY = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_raw_override=K_raw_at_Y, record=True)
    o72_pKs2 = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_shifted_override=K_sh_at_j2, record=True)
    o72_pKs3 = eng.forward(ids_72, replace_acts={"L0H0": pm_l0_4}, l1h0_K_shifted_override=K_sh_at_j3, record=True)

    # Verify shifted-key assembly: key j=2 equals cat([K_raw[pos=1, :64], K_raw[pos=2, 64:]])
    assembled_j2 = torch.cat([o72_c["K10_raw"][:, 1, :64], o72_c["K10_raw"][:, 2, 64:]], dim=-1)
    sh_verify_err = float((assembled_j2 - o72_c["K10_shifted"][:, 2, :]).abs().max().item())
    assert sh_verify_err == 0.0, f"Shifted-key assembly check failed: {sh_verify_err}"

    # Summarize for comma/period prompts (indices 24..47: X in {，, 。}) vs particle prompts (0..23: X in {呀, 啊})
    def summarize_72_group(sl: slice) -> dict[str, Any]:
        def d1m(o): return round(float((o["A10"][sl, 3, 2] * 100.0).mean().item()), 4)
        def s_decomp(o_ref_c, o_ref_a):
            s_c = o_ref_c["S10_pre"][sl, 3, :4]
            s_a = o_ref_a["S10_pre"][sl, 3, :4]
            d_s = (s_a - s_c).mean(dim=0).cpu().numpy()
            lse_c = torch.logsumexp(torch.stack([s_c[:, 0], s_c[:, 1], s_c[:, 3]], dim=-1), dim=-1)
            lse_a = torch.logsumexp(torch.stack([s_a[:, 0], s_a[:, 1], s_a[:, 3]], dim=-1), dim=-1)
            return {
                "delta_S_j0_tilde": round(float(d_s[0]), 5),
                "delta_S_j1_ni": round(float(d_s[1]), 5),
                "delta_S_j2_X_prevkey": round(float(d_s[2]), 5),
                "delta_S_j3_Y_self": round(float(d_s[3]), 5),
                "delta_lse_competing_keys": round(float((lse_a - lse_c).mean().item()), 5),
                "delta_score_gap_prev_minus_alt": round(float(((s_a[:, 2] - lse_a) - (s_c[:, 2] - lse_c)).mean().item()), 5),
            }
        return {
            "d1_clean": d1m(o72_c),
            "d1_abl_free": d1m(o72_a),
            "d1_patch_Q": d1m(o72_pQ),
            "d1_patch_K_all": d1m(o72_pK),
            "d1_patch_QK": d1m(o72_pQK),
            "d1_patch_Kraw_at_X_pos2": d1m(o72_pKX),
            "d1_patch_Kraw_at_ni_pos1": d1m(o72_pKprev),
            "d1_patch_Kraw_at_Y_pos3": d1m(o72_pKY),
            "d1_patch_Kshifted_key_j2_prev": d1m(o72_pKs2),
            "d1_patch_Kshifted_key_j3_self": d1m(o72_pKs3),
            "score_decomposition": s_decomp(o72_c, o72_a),
        }

    # 3. Post-triple-removal d=1 capping test (on generated_600_400 & sensitivity_48_48)
    post_triple_d1 = {}
    for name, sp_path in [("generated_600_400", SPLITS_DIR / "generated_600_400.json"), ("sensitivity_48_48", SPLITS_DIR / "sensitivity_48_48_64char.json")]:
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        ev_t = torch.tensor(sp["eval_ids"], dtype=torch.long, device=device)
        rf_t = torch.tensor(sp["ref_ids"], dtype=torch.long, device=device)
        tg = ev_t[:, 1:]
        tg_np = tg.cpu().numpy()
        val = np.ones_like(tg_np, dtype=bool); val[:, 0] = False
        pm_m = val & np.isin(tg_np, PUNCT_IDS_PRIMARY)
        pm_t = torch.tensor(pm_m, dtype=torch.bool, device=device)

        em3, un3 = eng.build_modified_embeddings(ablate_in_desc_dims=[0, 1, 127])
        oc3 = eng.forward(ev_t, embed_override=em3, unembed_override=un3, record=True)
        or3 = eng.forward(rf_t, embed_override=em3, unembed_override=un3, record=True)
        pm3 = or3["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(ev_t.shape[0], -1, -1)
        oa3 = eng.forward(ev_t, replace_acts={"L0H0": pm3}, embed_override=em3, unembed_override=un3, record=True)
        oclA3 = eng.forward(ev_t, replace_acts={"L0H0": pm3}, l1h0_A_override=oc3["A10"], embed_override=em3, unembed_override=un3, record=False)
        A_cap3, diag3 = project_distance_cap_with_diagnostics(oa3["A10"], oc3["A10"], dist=1, eval_mask=pm_t)
        ocap3 = eng.forward(ev_t, replace_acts={"L0H0": pm3}, l1h0_A_override=A_cap3, embed_override=em3, unembed_override=un3, record=False)

        def nll_s(o): return (-o["log_probs"][:, :-1, :].gather(-1, tg.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
        na3, nclA3, ncap3 = nll_s(oa3), nll_s(oclA3), nll_s(ocap3)
        pcnt = pm_m.sum(axis=1).astype(np.float64)
        post_triple_d1[name] = {
            "C_A_after_triple_removal": cluster_ratio_bootstrap(((nclA3 - na3) * pm_m).sum(axis=1), pcnt, n_boot=2000, seed=125100),
            "C_d1_cap_after_triple_removal": cluster_ratio_bootstrap(((ncap3 - na3) * pm_m).sum(axis=1), pcnt, n_boot=2000, seed=125101),
            "d1_cap_diagnostics": diag3,
        }

    return {
        "gen600_punct_presoftmax_and_norms": {
            "S_prev_clean": round(pm(sp_c), 5),
            "S_prev_abl": round(pm(sp_a), 5),
            "delta_S_prev": round(pm(sp_a - sp_c), 5),
            "lse_alt_clean": round(pm(la_c), 5),
            "lse_alt_abl": round(pm(la_a), 5),
            "delta_lse_alt": round(pm(la_a - la_c), 5),
            "score_gap_clean": round(pm(gap_c), 5),
            "score_gap_abl": round(pm(gap_a), 5),
            "delta_score_gap": round(pm(gap_a - gap_c), 5),
            "entropy_clean": round(pm(ent_c), 5),
            "entropy_abl": round(pm(ent_a), 5),
            "delta_entropy": round(pm(ent_a - ent_c), 5),
            "Q10_norm_clean_vs_abl": [round(pm(q_norm_c), 5), round(pm(q_norm_a), 5)],
            "K10_raw_norm_clean_vs_abl": [round(pm(kr_norm_c), 5), round(pm(kr_norm_a), 5)],
            "K10_shifted_norm_clean_vs_abl": [round(pm(ks_norm_c), 5), round(pm(ks_norm_a), 5)],
            "post_attn_residual_change_L2": round(pm(dho_norm), 5),
        },
        "gen600_qk_patching": gen_qk_patching,
        "shifted_key_assembly_exact_err": sh_verify_err,
        "prompts_72_qk_and_shifted_key_patching": {
            "comma_and_period_X": summarize_72_group(slice(24, 48)),
            "particles_ya_a_X": summarize_72_group(slice(0, 24)),
            "wo_X": summarize_72_group(slice(60, 72)),
            "unk_star_X": summarize_72_group(slice(48, 60)),
        },
        "post_triple_d1_cap": post_triple_d1,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase B: Descriptors & Routing Mechanics (device={device}, dtype=float64) ===")
    hashes_before = get_checkpoint_hashes(CHECKPOINT_DIR)

    eng = DaughterEngine(device, dtype=torch.float64)

    print("1/4 B1: Inspecting descriptor matrix orientation & 384-token table...")
    b1 = run_b1_descriptors_table(eng)
    print(f"    shape={b1['matrix_shape']}, pos_verify={b1['positive_set_verification']}, 像@k1={b1['xiang_check']['k1_val']:.6f} (rank {b1['xiang_check']['k1_rank']}, pos={b1['xiang_check']['k1_is_positive']})")

    print("2/4 B2: Running 8-subset factorial (in/out/both), 128 individual input ablations, and 30 matched triplets...")
    b2 = run_b2_descriptor_ablations(eng, b1["all_128_dim_stats"])
    g_in = b2["generated_600_400"]["factorial_8subsets"]["input_only"]
    g_out = b2["generated_600_400"]["factorial_8subsets"]["output_only"]
    print(
        f"    Gen600 input-only: base C/CA/frz={g_in['none']['C_AV']:.3f}/{g_in['none']['C_A']:.3f}/{g_in['none']['frozen_C_AV']:.3f} | "
        f"rem k0={g_in['k0']['C_AV']:.3f}/{g_in['k0']['C_A']:.3f}/{g_in['k0']['frozen_C_AV']:.3f} | "
        f"rem triple={g_in['k0_k1_k127']['C_AV']:.3f}/{g_in['k0_k1_k127']['C_A']:.3f}/{g_in['k0_k1_k127']['frozen_C_AV']:.3f} | "
        f"out-only triple CA={g_out['k0_k1_k127']['C_A']:.3f} (inv={b2['output_only_invariance_audit']['exact_invariance_verified']})"
    )
    print(f"    Gen600 30 matched triplets C_A: {b2['generated_600_400']['matched_30_triplets_summary']['C_A_mean_std_min_max']}")

    print("3/4 B3 & B4: Running 72 ~你XY prompts, 384-ID expansion, varied contexts, and k0 x k127 reciprocal swaps...")
    b34 = run_b3_b4_prompts_and_swaps(eng)
    for xc, v in b34["prompts_72_by_X"].items():
        print(f"    ~你{xc}Y: d1={v['d1_clean_pct']:.2f}->{v['d1_abl_pct']:.2f}% (rep {v['reported_d1_pct'][0]}->{v['reported_d1_pct'][1]}%)")
    print("    B4 particle->punct routing contrasts:", b34["reciprocal_swaps_B4"]["directions"]["particle_to_punct"]["factorial_contrasts_routing_d1_pp"])
    print("    B4 punct->particle routing contrasts:", b34["reciprocal_swaps_B4"]["directions"]["punct_to_particle"]["factorial_contrasts_routing_d1_pp"])

    print("4/4 B5: Running pre-softmax score gap, Q/K/shifted-key patching, and post-triple d=1 cap...")
    b5 = run_b5_qk_mechanics_and_post_triple_d1(eng)
    print("    Gen600 Q/K patching:", b5["gen600_qk_patching"])
    print("    Post-triple d=1 cap (Gen600):", b5["post_triple_d1_cap"]["generated_600_400"]["C_d1_cap_after_triple_removal"])

    hashes_after = get_checkpoint_hashes(CHECKPOINT_DIR)
    assert hashes_before == hashes_after, "CRITICAL: Checkpoint hashes changed!"

    # Strip bulky 128-dim raw stats array copy if redundant, keep summary clean
    b1_save = {k: v for k, v in b1.items() if k != "all_128_dim_stats"}
    out = {
        "dtype": "float64",
        "device": str(device),
        "checkpoint_hashes_unchanged": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "B1_descriptors": b1_save,
        "B2_ablations": b2,
        "B3_B4_prompts_and_swaps": b34,
        "B5_qk_mechanics": b5,
    }
    out_path = RESULTS_DIR / "phaseB_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Phase B COMPLETE -> {out_path.relative_to(EXP_ROOT)} in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
