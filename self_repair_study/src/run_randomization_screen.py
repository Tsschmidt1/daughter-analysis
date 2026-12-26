#!/usr/bin/env python3
"""Miniature Randomization Screening Experiment for L0H0 -> L1H0 Punctuation Self-Repair.

21 configurations (1 Original + 5x4 randomized conditions):
  - Original Daughter (1)
  - Fully randomized trainable weights (5 replicas; frozen bias/descriptors/position.{0,1,2} kept intact)
  - Randomized L0H0 only (5 replicas)
  - Randomized L1H0 only (5 replicas)
  - Randomized unrelated head L0H1 only (5 replicas)

Each randomized tensor is drawn i.i.d. Gaussian matched to the original tensor's exact mean & std.
Evaluated on 100 fixed generated poems (punct targets only), position-matched mean ablation
recomputed fresh for every replica on 400 disjoint reference poems, reporting:
  - Baseline NLL (all & punct)
  - Activation magnitudes ||L0H0||, ||L1H0||, ||L0H1||
  - L0H0 ablation punct ΔNLL (free & clamped)
  - Clamping protection ΔNLL_clamp (Free, Final-RMS-Frozen, All-RMS-Frozen)
  - Direct raw computational target-logit shift of L1H0 (active comp)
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
sys.path.insert(0, str(STUDY_ROOT / "src"))
from run_self_repair_study import SelfRepairDaughter, doc_ratio_bootstrap  # noqa: E402

FROZEN_KEYS = {"bias", "descriptors", "position.0", "position.1", "position.2"}


def clone_with_randomization(
    base: SelfRepairDaughter,
    mode: str,
    seed: int,
) -> SelfRepairDaughter:
    """Return a disposable copy of Daughter with specified trainable tensors std-matched randomized."""
    m = SelfRepairDaughter.__new__(SelfRepairDaughter)
    m.c = base.c
    m.vocab = base.vocab
    m.ch2id = base.ch2id
    m.device = base.device
    m.dtype = base.dtype

    g = torch.Generator(device=base.device).manual_seed(seed)
    W = {}
    if mode == "original":
        target_keys = set()
    elif mode == "full_trainable":
        target_keys = {k for k in base.W.keys() if k not in FROZEN_KEYS}
    elif mode == "rand_L0H0":
        target_keys = {f"layers.0.heads.0.{p}" for p in ("q", "k", "v", "o")}
    elif mode == "rand_L1H0":
        target_keys = {f"layers.1.heads.0.{p}" for p in ("q", "k", "v", "o")}
    elif mode == "rand_L0H1":
        target_keys = {f"layers.0.heads.1.{p}" for p in ("q", "k", "v", "o")}
    else:
        raise ValueError(mode)

    for k, v in base.W.items():
        if k in target_keys:
            mu = v.mean()
            sd = v.std()
            W[k] = torch.randn(v.shape, generator=g, device=v.device, dtype=v.dtype) * sd + mu
        else:
            W[k] = v.clone()

    m.W = W
    m.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
    m.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
    return m


@torch.no_grad()
def eval_replica(
    m: SelfRepairDaughter,
    eval_ids: torch.Tensor,
    ref_ids: torch.Tensor,
    punct_mask: np.ndarray,
) -> dict:
    N = eval_ids.shape[0]
    tgt = eval_ids[:, 1:]
    U_tgt = m.unembed[tgt]  # [100, 47, 128]

    # Recompute position-matched mean for L0H0 fresh on disjoint 400 reference poems
    ref_out = m.forward_trace(ref_ids, record=True)
    pos_mean_l0h0 = ref_out["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(N, -1, -1)

    # Clean pass
    o_clean = m.forward_trace(eval_ids, record=True)
    c_acts, c_rms = o_clean["acts"], o_clean["rms"]
    inv_rms_c = (1.0 / c_rms["final"][:, :-1, :]).squeeze(-1)

    def get_nll(o):
        return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

    n_clean = get_nll(o_clean)

    # Position-matched mean ablation of L0H0: free vs L1H0 clamped (Free, Final-RMS-Frozen, All-RMS-Frozen)
    o_abl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0}, record=True)
    o_cl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0, "L1H0": c_acts["L1H0"]}, record=False)

    o_frms = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0}, frozen_rms={"final": c_rms["final"]}, record=False)
    o_frms_cl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0, "L1H0": c_acts["L1H0"]}, frozen_rms={"final": c_rms["final"]}, record=False)

    o_arms = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0}, frozen_rms=c_rms, record=True)
    o_arms_cl = m.forward_trace(eval_ids, replace_acts={"L0H0": pos_mean_l0h0, "L1H0": c_acts["L1H0"]}, frozen_rms=c_rms, record=False)

    n_abl, n_cl = get_nll(o_abl), get_nll(o_cl)
    n_fr, n_fr_cl = get_nll(o_frms), get_nll(o_frms_cl)
    n_ar, n_ar_cl = get_nll(o_arms), get_nll(o_arms_cl)

    # Active computational target-logit shift of L1H0
    dl_raw = (((o_abl["acts"]["L1H0"][:, :-1, :] - c_acts["L1H0"][:, :-1, :]) * U_tgt).sum(dim=-1) * inv_rms_c).cpu().numpy().astype(np.float64)
    dl_arms = (((o_arms["acts"]["L1H0"][:, :-1, :] - c_acts["L1H0"][:, :-1, :]) * U_tgt).sum(dim=-1) * inv_rms_c).cpu().numpy().astype(np.float64)

    # Activation magnitudes (mean L2 norm over punct positions)
    p_cnt = punct_mask.sum(axis=1).astype(np.float64)
    def p_mean(arr): return float((arr * punct_mask).sum() / max(1.0, p_cnt.sum()))
    def p_boot(arr, seed): return doc_ratio_bootstrap((arr * punct_mask).sum(axis=1), p_cnt, n_boot=1000, seed=seed)

    norms = {}
    for comp in ("L0H0", "L1H0", "L0H1"):
        n_mat = c_acts[comp][:, :-1, :].norm(dim=-1).cpu().numpy().astype(np.float64)
        norms[comp] = round(p_mean(n_mat), 4)

    u_dmg = p_mean(n_abl - n_clean)
    cl_dmg = p_mean(n_cl - n_clean)
    clamp_extra = p_mean(n_cl - n_abl)
    comp_ratio = round(clamp_extra / cl_dmg, 4) if abs(cl_dmg) >= 0.02 else None

    return {
        "baseline_nll_all": round(float(n_clean.mean()), 4),
        "baseline_nll_punct": round(p_mean(n_clean), 4),
        "act_norms_punct": norms,
        "L0H0_abl_punct_dnll": round(u_dmg, 5),
        "L0H0_clamped_punct_dnll": round(cl_dmg, 5),
        "clamp_extra_nll_free": p_boot(n_cl - n_abl, 31001),
        "clamp_extra_nll_final_rms_frozen": round(p_mean(n_fr_cl - n_fr), 5),
        "clamp_extra_nll_all_rms_frozen": round(p_mean(n_ar_cl - n_ar), 5),
        "L1H0_active_logit_raw": round(p_mean(dl_raw), 5),
        "L1H0_active_logit_all_rms_frozen": round(p_mean(dl_arms), 5),
        "nll_comp_ratio": comp_ratio,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = SelfRepairDaughter(device, dtype=torch.float32)

    poems = json.loads((PAPER_ROOT / "results" / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    eval_ids = torch.tensor(poems[:100], dtype=torch.long, device=device)      # 100 fixed poems
    ref_ids = torch.tensor(poems[600:1000], dtype=torch.long, device=device)   # 400 disjoint ref poems
    tgt_np = eval_ids[:, 1:].cpu().numpy()
    punct_mask = np.isin(tgt_np, [2, 8, 18, 90])

    configs = [
        ("original", [0]),
        ("full_trainable", [40001, 40002, 40003, 40004, 40005]),
        ("rand_L0H0", [40101, 40102, 40103, 40104, 40105]),
        ("rand_L1H0", [40201, 40202, 40203, 40204, 40205]),
        ("rand_L0H1", [40301, 40302, 40303, 40304, 40305]),
    ]

    results = {"n_poems": 100, "n_punct_tokens": int(punct_mask.sum()), "conditions": {}}
    print(f"Screening 21 configurations on 100 fixed poems ({int(punct_mask.sum())} punctuation targets)...\n")
    print(f"{'Condition':16s} | {'Base All':>8s} {'Base Pnc':>8s} | {'||L0H0||':>8s} {'||L1H0||':>8s} {'||L0H1||':>8s} | {'u ΔNLL':>8s} | {'Clamp Free':>10s} {'fRMS':>8s} {'aRMS':>8s} | {'Raw Logit':>9s} | {'Ratio':>6s}")
    print("-" * 124)

    for cname, seeds in configs:
        reps = []
        for s in seeds:
            m = clone_with_randomization(base, cname, s)
            r = eval_replica(m, eval_ids, ref_ids, punct_mask)
            r["seed"] = s
            reps.append(r)

        def agg(fn):
            vals = [fn(r) for r in reps]
            return float(np.mean(vals)), float(np.std(vals))

        ba_m, _ = agg(lambda r: r["baseline_nll_all"])
        bp_m, bp_s = agg(lambda r: r["baseline_nll_punct"])
        n0_m, _ = agg(lambda r: r["act_norms_punct"]["L0H0"])
        n1_m, _ = agg(lambda r: r["act_norms_punct"]["L1H0"])
        n2_m, _ = agg(lambda r: r["act_norms_punct"]["L0H1"])
        ud_m, _ = agg(lambda r: r["L0H0_abl_punct_dnll"])
        cf_m, cf_s = agg(lambda r: r["clamp_extra_nll_free"]["mean"])
        fr_m, _ = agg(lambda r: r["clamp_extra_nll_final_rms_frozen"])
        ar_m, _ = agg(lambda r: r["clamp_extra_nll_all_rms_frozen"])
        rl_m, rl_s = agg(lambda r: r["L1H0_active_logit_raw"])
        ratios = [r["nll_comp_ratio"] for r in reps if r["nll_comp_ratio"] is not None]
        rat_str = f"{np.mean(ratios)*100:+.0f}%" if len(ratios) == len(reps) else "  —  "

        results["conditions"][cname] = {
            "n_replicas": len(reps),
            "summary": {
                "baseline_nll_all_mean": round(ba_m, 4),
                "baseline_nll_punct_mean": round(bp_m, 4),
                "baseline_nll_punct_std": round(bp_s, 4),
                "act_norm_L0H0_mean": round(n0_m, 4),
                "act_norm_L1H0_mean": round(n1_m, 4),
                "act_norm_L0H1_mean": round(n2_m, 4),
                "L0H0_abl_punct_dnll_mean": round(ud_m, 5),
                "clamp_extra_nll_free_mean": round(cf_m, 5),
                "clamp_extra_nll_free_std": round(cf_s, 5),
                "clamp_extra_nll_free_min": round(min(r["clamp_extra_nll_free"]["mean"] for r in reps), 5),
                "clamp_extra_nll_free_max": round(max(r["clamp_extra_nll_free"]["mean"] for r in reps), 5),
                "clamp_extra_nll_final_rms_frozen_mean": round(fr_m, 5),
                "clamp_extra_nll_all_rms_frozen_mean": round(ar_m, 5),
                "L1H0_active_logit_raw_mean": round(rl_m, 5),
                "L1H0_active_logit_raw_std": round(rl_s, 5),
            },
            "replicas": reps,
        }
        print(f"{cname:16s} | {ba_m:8.4f} {bp_m:8.4f} | {n0_m:8.4f} {n1_m:8.4f} {n2_m:8.4f} | {ud_m:+8.4f} | {cf_m:+10.4f} {fr_m:+8.4f} {ar_m:+8.4f} | {rl_m:+9.4f} | {rat_str:>6s}")
        if len(reps) > 1:
            per_rep = [round(r["clamp_extra_nll_free"]["mean"], 4) for r in reps]
            print(f"{'':16s}   replicas clamp_free: {per_rep}  (SD={cf_s:.4f})")

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = RES_DIR / "randomization_screening.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({results['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
