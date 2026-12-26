#!/usr/bin/env python3
"""All-Token, False-Positive Punctuation, and Binary Discrimination Audit for L0H0 -> L1H0.

Directly tests whether L0H0 -> L1H0 punctuation self-repair is:
  (a) a genuine discriminative backup signal (improving all-token NLL, binary punctuation
      AUROC/AP/BCE, and selectively boosting punctuation log-odds on true punctuation
      positions relative to non-punctuation positions), OR
  (b) an indiscriminate global punctuation-probability bias that improves punctuation-subset
      NLL by inflating false-positive punctuation mass on non-punctuation positions.

Also resolves the `rand_L1H0_QK_svd` paradox (where randomizing L1H0.QK lowers punctuation-only
NLL by flooding non-punctuation positions with false-positive punctuation and worsening
all-token NLL and punctuation AUROC).

Matches the exact unified Generated (n=600) and deduplicated External (n=400) datasets,
strictly padding-masked position-matched means, and 3x length-matched donor permutations
used in `run_self_repair_study.py`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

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
    make_length_matched_derangements,
)
from run_rigorous_randomization import (  # noqa: E402
    N_REPLICAS,
    forward_with_l1h0_qk_ov_control,
    make_randomized_clone,
)
from run_d1_localization import project_single_distance  # noqa: E402

PUNCT_IDS = [2, 8, 18, 90]  # '。', '，', '？', '！'


def eval_punct_metrics(
    log_probs: torch.Tensor,
    tgt: torch.Tensor,
    valid_mask: np.ndarray,
    pmask: np.ndarray,
) -> dict:
    """Compute all-token/punct/non-punct NLL, false-positive punct rates, and binary punct discrimination."""
    lp = log_probs[:, :-1, :].double()
    probs = lp.exp()
    nll = (-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()

    p_punct = probs[:, :, PUNCT_IDS].sum(dim=-1).clamp(1e-12, 1.0 - 1e-12).cpu().numpy()
    argmax_tok = lp.argmax(dim=-1).cpu().numpy()
    is_pred_punct = np.isin(argmax_tok, PUNCT_IDS)
    non_pmask = valid_mask & (~pmask)

    y_true = pmask[valid_mask].astype(np.int32)
    y_score = p_punct[valid_mask]
    bce = float(-np.mean(y_true * np.log(y_score) + (1 - y_true) * np.log(1.0 - y_score)))
    auroc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))

    p_on_true = float(p_punct[pmask].mean())
    p_on_false = float(p_punct[non_pmask].mean())
    logodds = np.log(p_punct / (1.0 - p_punct))
    lo_on_true = float(logodds[pmask].mean())
    lo_on_false = float(logodds[non_pmask].mean())

    return {
        "nll_all": round(float(nll[valid_mask].mean()), 5),
        "nll_punct": round(float(nll[pmask].mean()), 5),
        "nll_nonpunct": round(float(nll[non_pmask].mean()), 5),
        "mean_P_punct_all": round(float(p_punct[valid_mask].mean()), 5),
        "mean_P_punct_on_TRUE": round(p_on_true, 5),
        "mean_P_punct_on_NONPUNCT_FP": round(p_on_false, 5),
        "prob_gap_TP_minus_FP": round(p_on_true - p_on_false, 5),
        "logodds_on_TRUE": round(lo_on_true, 5),
        "logodds_on_NONPUNCT_FP": round(lo_on_false, 5),
        "logodds_gap_TP_minus_FP": round(lo_on_true - lo_on_false, 5),
        "hard_argmax_FP_rate": round(float(is_pred_punct[non_pmask].mean()), 5),
        "hard_argmax_TP_rate": round(float(is_pred_punct[pmask].mean()), 5),
        "punct_AUROC": round(auroc, 5),
        "punct_AP": round(ap, 5),
        "punct_BCE": round(bce, 5),
        "_nll": nll,
        "_p_punct": p_punct,
        "_logodds": logodds,
    }


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def avg_metric_dicts(dicts: list[dict]) -> dict:
    keys = [k for k in dicts[0] if not k.startswith("_")]
    out = {k: round(float(np.mean([d[k] for d in dicts])), 5) for k in keys}
    for pk in ("_nll", "_p_punct", "_logodds"):
        out[pk] = np.mean([d[pk] for d in dicts], axis=0)
    return out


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
        valid_mask = ds["masks"]["all"]
        pmask = ds["masks"]["punct"]
        non_pmask = valid_mask & (~pmask)
        tgt = ids[:, 1:]
        N = ids.shape[0]

        all_cnt = valid_mask.sum(axis=1).astype(np.float64)
        p_cnt = pmask.sum(axis=1).astype(np.float64)
        np_cnt = non_pmask.sum(axis=1).astype(np.float64)

        ref_out = m.forward_trace(ref_ids, record=True)
        pos_mean_l0h0 = compute_masked_pos_mean(ref_out["acts"]["L0H0"], ref_lens).expand(N, -1, -1)
        zero_l0h0 = torch.zeros_like(pos_mean_l0h0)

        o_clean = m.forward_trace(ids, record=True)
        c_acts = o_clean["acts"]
        cl_hook = forward_with_l1h0_qk_ov_control(m, ids, c_acts["L0H0"])
        A_clean, V_clean = cl_hook["A10"], cl_hook["V10"]

        clean_m = eval_punct_metrics(o_clean["log_probs"], tgt, valid_mask, pmask)
        donor_perms = make_length_matched_derangements(N, [30101, 30102, 30103], ds.get("eval_lens"))

        ds_res = {
            "n_docs": N,
            "n_valid": int(valid_mask.sum()),
            "n_punct": int(pmask.sum()),
            "n_nonpunct": int(non_pmask.sum()),
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "n_eval_ref_overlap": ds.get("n_eval_ref_overlap", 0),
            "clean": strip_private(clean_m),
            "modes": {},
        }

        mode_specs = [
            ("pos_mean", [pos_mean_l0h0]),
            ("zero", [zero_l0h0]),
            ("matched_replace_3x", [c_acts["L0H0"][torch.tensor(p, dtype=torch.long, device=device)] for p in donor_perms]),
        ]

        print(f"\n==================== {ds_name.upper()} (n={N}, valid={int(valid_mask.sum())}, punct={int(pmask.sum())}) ====================")
        print(f"CLEAN: All={clean_m['nll_all']:.4f} | Punct={clean_m['nll_punct']:.4f} | NonP={clean_m['nll_nonpunct']:.4f} | "
              f"HardFP={clean_m['hard_argmax_FP_rate']*100:.2f}% | AUROC={clean_m['punct_AUROC']:.4f} | BCE={clean_m['punct_BCE']:.4f}")

        for mode_idx, (mode_name, abl_list) in enumerate(mode_specs):
            per_cond: dict[str, list[dict]] = {k: [] for k in ("abl_free", "abl_clampAV", "abl_clampA", "abl_clampV", "abl_cap_d1")}
            for abl_tensor in abl_list:
                o_free = forward_with_l1h0_qk_ov_control(m, ids, abl_tensor)
                o_clAV = forward_with_l1h0_qk_ov_control(m, ids, abl_tensor, clean_l1h0_A=A_clean, clean_l1h0_V=V_clean)
                o_clA = forward_with_l1h0_qk_ov_control(m, ids, abl_tensor, clean_l1h0_A=A_clean)
                o_clV = forward_with_l1h0_qk_ov_control(m, ids, abl_tensor, clean_l1h0_V=V_clean)
                A_cap_d1 = project_single_distance(o_free["A10"], A_clean, dist=1, mode="cap_le_ref")
                o_cap_d1 = forward_with_l1h0_qk_ov_control(m, ids, abl_tensor, clean_l1h0_A=A_cap_d1)

                per_cond["abl_free"].append(eval_punct_metrics(o_free["log_probs"], tgt, valid_mask, pmask))
                per_cond["abl_clampAV"].append(eval_punct_metrics(o_clAV["log_probs"], tgt, valid_mask, pmask))
                per_cond["abl_clampA"].append(eval_punct_metrics(o_clA["log_probs"], tgt, valid_mask, pmask))
                per_cond["abl_clampV"].append(eval_punct_metrics(o_clV["log_probs"], tgt, valid_mask, pmask))
                per_cond["abl_cap_d1"].append(eval_punct_metrics(o_cap_d1["log_probs"], tgt, valid_mask, pmask))

            conds = {k: avg_metric_dicts(v) for k, v in per_cond.items()}
            mf, mc, ma, md1 = conds["abl_free"], conds["abl_clampAV"], conds["abl_clampA"], conds["abl_cap_d1"]

            base_seed = 71000 + mode_idx * 100
            d_all = doc_ratio_bootstrap(((mc["_nll"] - mf["_nll"]) * valid_mask).sum(axis=1), all_cnt, n_boot=1000, seed=base_seed + 1)
            d_p = doc_ratio_bootstrap(((mc["_nll"] - mf["_nll"]) * pmask).sum(axis=1), p_cnt, n_boot=1000, seed=base_seed + 2)
            d_np = doc_ratio_bootstrap(((mc["_nll"] - mf["_nll"]) * non_pmask).sum(axis=1), np_cnt, n_boot=1000, seed=base_seed + 3)
            d_lo_true = doc_ratio_bootstrap(((mf["_logodds"] - mc["_logodds"]) * pmask).sum(axis=1), p_cnt, n_boot=1000, seed=base_seed + 4)
            d_lo_fp = doc_ratio_bootstrap(((mf["_logodds"] - mc["_logodds"]) * non_pmask).sum(axis=1), np_cnt, n_boot=1000, seed=base_seed + 5)

            d1_all = doc_ratio_bootstrap(((md1["_nll"] - mf["_nll"]) * valid_mask).sum(axis=1), all_cnt, n_boot=1000, seed=base_seed + 6)
            d1_p = doc_ratio_bootstrap(((md1["_nll"] - mf["_nll"]) * pmask).sum(axis=1), p_cnt, n_boot=1000, seed=base_seed + 7)
            d1_np = doc_ratio_bootstrap(((md1["_nll"] - mf["_nll"]) * non_pmask).sum(axis=1), np_cnt, n_boot=1000, seed=base_seed + 8)

            sel_lo = round(d_lo_true["mean"] - d_lo_fp["mean"], 5)

            ds_res["modes"][mode_name] = {
                "conds": {k: strip_private(v) for k, v in conds.items()},
                "clampAV_deltas": {
                    "nll_all": d_all,
                    "nll_punct": d_p,
                    "nll_nonpunct": d_np,
                    "dP_punct_on_TRUE_pp": round((mf["mean_P_punct_on_TRUE"] - mc["mean_P_punct_on_TRUE"]) * 100.0, 3),
                    "dP_punct_on_NONPUNCT_FP_pp": round((mf["mean_P_punct_on_NONPUNCT_FP"] - mc["mean_P_punct_on_NONPUNCT_FP"]) * 100.0, 3),
                    "dHard_FP_pp": round((mf["hard_argmax_FP_rate"] - mc["hard_argmax_FP_rate"]) * 100.0, 3),
                    "dHard_TP_pp": round((mf["hard_argmax_TP_rate"] - mc["hard_argmax_TP_rate"]) * 100.0, 3),
                    "logodds_true": d_lo_true,
                    "logodds_fp": d_lo_fp,
                    "selective_logodds_gap": sel_lo,
                    "dAUROC": round(mf["punct_AUROC"] - mc["punct_AUROC"], 5),
                    "dAP": round(mf["punct_AP"] - mc["punct_AP"], 5),
                    "dBCE_saved": round(mc["punct_BCE"] - mf["punct_BCE"], 5),
                },
                "qk_only_deltas": {
                    "nll_all": round(ma["nll_all"] - mf["nll_all"], 5),
                    "nll_punct": round(ma["nll_punct"] - mf["nll_punct"], 5),
                    "nll_nonpunct": round(ma["nll_nonpunct"] - mf["nll_nonpunct"], 5),
                    "dP_punct_on_NONPUNCT_FP_pp": round((mf["mean_P_punct_on_NONPUNCT_FP"] - ma["mean_P_punct_on_NONPUNCT_FP"]) * 100.0, 3),
                    "dAUROC": round(mf["punct_AUROC"] - ma["punct_AUROC"], 5),
                    "dBCE_saved": round(ma["punct_BCE"] - mf["punct_BCE"], 5),
                },
                "d1_cap_deltas": {
                    "nll_all": d1_all,
                    "nll_punct": d1_p,
                    "nll_nonpunct": d1_np,
                    "dP_punct_on_NONPUNCT_FP_pp": round((mf["mean_P_punct_on_NONPUNCT_FP"] - md1["mean_P_punct_on_NONPUNCT_FP"]) * 100.0, 3),
                    "dAUROC": round(mf["punct_AUROC"] - md1["punct_AUROC"], 5),
                    "dBCE_saved": round(md1["punct_BCE"] - mf["punct_BCE"], 5),
                },
            }

            print(f"  [{mode_name:18s}] All={d_all['mean']:+.4f} [{d_all['ci95_lo']:+.4f},{d_all['ci95_hi']:+.4f}] | "
                  f"NonP={d_np['mean']:+.4f} | Punct={d_p['mean']:+.4f} | "
                  f"dP(T)={(mf['mean_P_punct_on_TRUE']-mc['mean_P_punct_on_TRUE'])*100:+.2f}pp vs dP(FP)={(mf['mean_P_punct_on_NONPUNCT_FP']-mc['mean_P_punct_on_NONPUNCT_FP'])*100:+.2f}pp | "
                  f"dAUROC={mf['punct_AUROC']-mc['punct_AUROC']:+.4f} | d1_All={d1_all['mean']:+.4f} d1_dAUROC={mf['punct_AUROC']-md1['punct_AUROC']:+.4f}")

        # 20-replica rand_L1H0_QK_svd intact check (resolving the 1.256 -> 1.113 paradox)
        qk_reps = []
        for r in range(N_REPLICAS):
            mr = make_randomized_clone(m, {"layers.1.heads.0.q", "layers.1.heads.0.k"}, "svd_ortho", seed=41000 + r)
            or_cl = mr.forward_trace(ids, record=False)
            qk_reps.append(strip_private(eval_punct_metrics(or_cl["log_probs"], tgt, valid_mask, pmask)))
        qk_mean = {k: round(float(np.mean([x[k] for x in qk_reps])), 5) for k in qk_reps[0]}
        qk_sd = {k: round(float(np.std([x[k] for x in qk_reps])), 5) for k in qk_reps[0]}

        ds_res["rand_L1H0_QK_svd_20rep"] = {
            "n_replicas": N_REPLICAS,
            "mean": qk_mean,
            "sd": qk_sd,
            "delta_vs_clean": {
                "nll_all": round(qk_mean["nll_all"] - clean_m["nll_all"], 5),
                "nll_punct": round(qk_mean["nll_punct"] - clean_m["nll_punct"], 5),
                "nll_nonpunct": round(qk_mean["nll_nonpunct"] - clean_m["nll_nonpunct"], 5),
                "hard_FP_pp": round((qk_mean["hard_argmax_FP_rate"] - clean_m["hard_argmax_FP_rate"]) * 100.0, 3),
                "dAUROC": round(qk_mean["punct_AUROC"] - clean_m["punct_AUROC"], 5),
                "dBCE": round(qk_mean["punct_BCE"] - clean_m["punct_BCE"], 5),
            },
        }
        print(f"  [rand_L1H0_QK 20rep] All={clean_m['nll_all']:.4f}->{qk_mean['nll_all']:.4f} ({qk_mean['nll_all']-clean_m['nll_all']:+.4f}) | "
              f"Punct={clean_m['nll_punct']:.4f}->{qk_mean['nll_punct']:.4f} | NonP={clean_m['nll_nonpunct']:.4f}->{qk_mean['nll_nonpunct']:.4f} | "
              f"HardFP={clean_m['hard_argmax_FP_rate']*100:.2f}%->{qk_mean['hard_argmax_FP_rate']*100:.2f}% | "
              f"AUROC={clean_m['punct_AUROC']:.4f}->{qk_mean['punct_AUROC']:.4f}")

        results[ds_name] = ds_res

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = RES_DIR / "punct_bias_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {results['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
