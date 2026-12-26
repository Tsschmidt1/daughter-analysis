#!/usr/bin/env python3
"""Phase 6A — Peer-Review Verification & Statistical Hardening:
  - Problem 3: Benjamini-Hochberg FDR across Phase 4 idiom-divergence tests
  - Problem 4: Activation patching threshold sensitivity (0.0, 0.1, 0.3, 0.5, 1.0 nats)
               + unnormalized delta log-prob across ALL 400 pairs/category + BH-FDR
  - Problem 5: Poem/prompt-level 1,000x bootstrap 95% CIs for ALL exact Shapley values
               and pairwise Shapley interactions across all 2^7=128 coalitions (Zero & Mean),
               plus exact verification of sum_i phi_i = v(N) - v(empty) efficiency identity.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from phase5_mechanistic import COMP_NAMES, InstrumentedDaughter, bootstrap_mean_ci  # noqa: E402


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


def build_shapley_weight_matrices(n_c: int = 7) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Exact float64 linear operators:
       W_phi [n_c, 2^n_c] such that phi = W_phi @ v
       W_int [n_pairs, 2^n_c] such that I_pair = W_int @ v
    """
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


def build_exact_patching_datasets(m: InstrumentedDaughter, poems: list[list[int]], device: torch.device):
    """Exact same generator & seed (10500) as phase5_mechanistic.py."""
    rng = np.random.default_rng(10500)
    # Advance rng by 1000*31 integers to match phase5_mechanistic.py line 153!
    _ = rng.integers(0, 384, size=(1000, 31))
    ch2id = m.ch2id
    cats = {}

    # 1. Punctuation
    c_p, k_p, u_p, t_p = [], [], [], []
    for pi in range(1000):
        seq = poems[pi]
        for pos in range(4, 30):
            if seq[pos] == 2 and seq[pos - 1] != 2 and len(c_p) < 400:
                pref = seq[:pos]
                if len(pref) >= 10:
                    cl = pref[-10:]
                    cr = list(cl[:-1]) + [9 if cl[-1] != 9 else 107]
                    un = poems[(pi + 17) % 1000][:10]
                    c_p.append(cl); k_p.append(cr); u_p.append(un); t_p.append(2)
                    break
    cats["punctuation"] = (torch.tensor(c_p, device=device), torch.tensor(k_p, device=device), torch.tensor(u_p, device=device), torch.tensor(t_p, device=device))

    # 2. Reduplication
    redup_cands = list(dict.fromkeys([ch2id[c] for c in "盈輕慢微微淡淡慢慢深深遠遠長長青青白白紅紅冷冷暖暖靜靜戀戀念念" if c in ch2id]))
    c_r, k_r, u_r, t_r = [], [], [], []
    for i in range(400):
        x = redup_cands[i % len(redup_cands)]
        y = int(rng.integers(25, 300))
        while y == x:
            y = int(rng.integers(25, 300))
        z = int(rng.integers(25, 300))
        c_r.append([0, x, x, 2, x]); k_r.append([0, y, y, 2, z]); u_r.append([0, z, 9, y, 2]); t_r.append(x)
    cats["reduplication"] = (torch.tensor(c_r, device=device), torch.tensor(k_r, device=device), torch.tensor(u_r, device=device), torch.tensor(t_r, device=device))

    # 3. Idiom completion
    idioms = [
        ("女", "兒"), ("原", "來"), ("親", "愛"), ("蝶", "衣"), ("鈴", "聲"), ("情", "債"),
        ("今", "年"), ("去", "年"), ("歲", "月"), ("愛", "你"), ("喚", "你"), ("買", "花"),
    ]
    c_i, k_i, u_i, t_i = [], [], [], []
    for idx in range(400):
        a_ch, b_ch = idioms[idx % len(idioms)]
        a_id, b_id = ch2id[a_ch], ch2id[b_ch]
        lead = [0, int(rng.integers(10, 120)), 2, 0]
        corr_a = int(rng.integers(10, 350))
        while corr_a == a_id:
            corr_a = int(rng.integers(10, 350))
        c_i.append(lead + [a_id]); k_i.append(lead + [corr_a])
        u_i.append([0, int(rng.integers(10, 350)), int(rng.integers(10, 350)), 2, int(rng.integers(10, 350))])
        t_i.append(b_id)
    cats["idiom_completion"] = (torch.tensor(c_i, device=device), torch.tensor(k_i, device=device), torch.tensor(u_i, device=device), torch.tensor(t_i, device=device))

    # 4. Pronoun selection (exclude control/punctuation IDs from random filler pool)
    v_pro = [ch2id[c] for c in "愛喚問聽想念見送" if c in ch2id]
    n_non = [ch2id[c] for c in "月花風雪山樹鈴舟" if c in ch2id]
    punct_ctrl = {0, 1, 2, 6, 8, 17, 18, 90}
    pro_lead_pool = [i for i in range(5, 100) if i not in punct_ctrl]
    pro_unrel_pool = [i for i in range(10, 200) if i not in punct_ctrl]
    c_pr, k_pr, u_pr, t_pr = [], [], [], []
    for idx in range(400):
        v = v_pro[idx % len(v_pro)]
        nn = n_non[idx % len(n_non)]
        lead = [0, 3, int(pro_lead_pool[int(rng.integers(0, len(pro_lead_pool)))]), 2, 3]
        c_pr.append(lead + [v]); k_pr.append(lead + [nn])
        u_pr.append([0, nn, 9, int(pro_unrel_pool[int(rng.integers(0, len(pro_unrel_pool)))]), 2, nn]); t_pr.append(4)
    cats["pronoun_selection"] = (torch.tensor(c_pr, device=device), torch.tensor(k_pr, device=device), torch.tensor(u_pr, device=device), torch.tensor(t_pr, device=device))

    # 5. Semantic association
    sem_pairs = [
        ("買", "花", "聽"), ("情", "債", "月"), ("無", "價", "有"), ("女", "兒", "風"),
        ("春", "風", "冬"), ("明", "月", "冷"), ("白", "雪", "紅"), ("相", "思", "不"),
    ]
    c_s, k_s, u_s, t_s = [], [], [], []
    for idx in range(400):
        a, b, ca = sem_pairs[idx % len(sem_pairs)]
        lead = [0, int(rng.integers(5, 150)), 2]
        c_s.append(lead + [ch2id[a]]); k_s.append(lead + [ch2id[ca]])
        u_s.append([0, int(rng.integers(5, 300)), 8, int(rng.integers(5, 300))]); t_s.append(ch2id[b])
    cats["semantic_assoc"] = (torch.tensor(c_s, device=device), torch.tensor(k_s, device=device), torch.tensor(u_s, device=device), torch.tensor(t_s, device=device))

    # 6. Refrain continuation
    c_rf, k_rf, u_rf, t_rf = [], [], [], []
    for idx in range(400):
        a, b, c = rng.integers(15, 320, size=3).tolist()
        x, y, z = rng.integers(15, 320, size=3).tolist()
        while c == z:
            z = int(rng.integers(15, 320))
        c_rf.append([0, a, b, c, 2, 0, a, b]); k_rf.append([0, x, y, z, 2, 0, a, b])
        u_rf.append([0, z, x, y, 2, 0, z, y]); t_rf.append(c)
    cats["refrain_continuation"] = (torch.tensor(c_rf, device=device), torch.tensor(k_rf, device=device), torch.tensor(u_rf, device=device), torch.tensor(t_rf, device=device))

    # 7. Order sensitivity (deduplicated confound-free n=200 real-poem interior permutation:
    #    pos 0 ('~') and final token pos 9 held IDENTICAL; interior [1..8] permuted; real pos 10 target)
    rng_ord = np.random.default_rng(77002)
    c_o, k_o, u_o, t_o = [], [], [], []
    seen_prefixes: set[tuple[int, ...]] = set()
    for pi in range(len(poems)):
        if len(c_o) >= 200:
            break
        seq = poems[pi][:11]
        if len(seq) < 11 or seq[10] == 1:
            continue
        cl = list(seq[:10])
        key_cl = tuple(cl)
        if key_cl in seen_prefixes:
            continue
        seen_prefixes.add(key_cl)
        mid = list(cl[1:9])
        rng_ord.shuffle(mid)
        if mid == cl[1:9]:
            mid = mid[::-1]
        cr = [cl[0]] + mid + [cl[9]]
        un = list(poems[(pi + 251) % len(poems)][:10])
        c_o.append(cl); k_o.append(cr); u_o.append(un); t_o.append(seq[10])
    cats["order_sensitivity"] = (torch.tensor(c_o, device=device), torch.tensor(k_o, device=device), torch.tensor(u_o, device=device), torch.tensor(t_o, device=device))
    return cats


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = InstrumentedDaughter(device, dtype=torch.float32)
    poems = json.loads((RESULTS_DIR / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_t = torch.tensor(poems, dtype=torch.long, device=device)

    # ------------------------------------------------------------------
    # PROBLEM 3: BH-FDR across Phase 4 idiom-divergence correlations
    # ------------------------------------------------------------------
    p4 = json.loads((RESULTS_DIR / "phase4_results.json").read_text(encoding="utf-8"))
    idiom_div = p4["idiom_divergence_analysis"]
    test_keys = [
        "div_desc_to_unembed_vs_max_cond_prob",
        "div_desc_to_unembed_vs_max_pmi",
        "div_embed_to_unembed_vs_max_cond_prob",
        "div_embed_to_unembed_vs_max_pmi",
    ]
    raw_names, raw_ps = [], []
    for k in test_keys:
        raw_names.append(f"{k}__spearman")
        raw_ps.append(idiom_div[k]["spearman_p"])
        raw_names.append(f"{k}__freq_partial")
        raw_ps.append(idiom_div[k]["freq_partial_p"])
    q_vals = bh_fdr(raw_ps)
    problem3_fdr = {
        name: {"p_nominal": round(p, 5), "q_bh_fdr": round(q, 5)}
        for name, p, q in zip(raw_names, raw_ps, q_vals)
    }
    print("Problem 3 BH-FDR:", json.dumps(problem3_fdr, indent=2))

    # ------------------------------------------------------------------
    # PROBLEM 4: Multi-threshold patching (0.0, 0.1, 0.3, 0.5, 1.0)
    #            + Unnormalized delta log-prob across ALL 400 pairs
    # ------------------------------------------------------------------
    print("\nProblem 4: Running multi-threshold & unnormalized activation patching across all 400 pairs...")
    patch_sets = build_exact_patching_datasets(m, poems, device)
    thresholds = [0.0, 0.1, 0.3, 0.5, 1.0]
    p4_results = {}
    all_unnorm_pvals = []
    unnorm_p_index = []

    for cat_name, (cl_ids, cr_ids, un_ids, tgt_tok) in patch_sets.items():
        out_cl = m.forward_full(cl_ids, record_comps=True)
        out_cr = m.forward_full(cr_ids, record_comps=True)
        out_un = m.forward_full(un_ids, record_comps=True)
        lp_cl = out_cl["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
        lp_cr = out_cr["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
        gap = (lp_cl - lp_cr).cpu().numpy()

        # Precompute fwd, rev, ctrl delta log-probs across ALL 400 pairs
        deltas = {}
        for cname in COMP_NAMES:
            p_fwd = m.forward_full(cr_ids, replace_acts={cname: out_cl["comps"][cname]})
            lp_fwd = p_fwd["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
            dfwd = (lp_fwd - lp_cr).cpu().numpy()

            p_rev = m.forward_full(cl_ids, replace_acts={cname: out_cr["comps"][cname]})
            lp_rev = p_rev["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
            drev = (lp_cl - lp_rev).cpu().numpy()

            p_ctl = m.forward_full(cr_ids, replace_acts={cname: out_un["comps"][cname]})
            lp_ctl = p_ctl["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
            dctl = (lp_ctl - lp_cr).cpu().numpy()
            deltas[cname] = (dfwd, drev, dctl)

        # Unnormalized across ALL pairs (cast to float64 before Wilcoxon to avoid float32 p-value underflow)
        unnorm = {}
        for cname in COMP_NAMES:
            dfwd, drev, dctl = deltas[cname]
            diff64 = np.asarray(dfwd, dtype=np.float64) - np.asarray(dctl, dtype=np.float64)
            _, p_w = stats.wilcoxon(diff64) if np.any(diff64 != 0.0) else (0.0, 1.0)
            unnorm[cname] = {
                "fwd_delta_logp_all400": bootstrap_mean_ci(np.asarray(dfwd, dtype=np.float64), n_boot=1000, seed=10601),
                "rev_delta_logp_all400": bootstrap_mean_ci(np.asarray(drev, dtype=np.float64), n_boot=1000, seed=10602),
                "ctrl_delta_logp_all400": round(float(np.mean(np.asarray(dctl, dtype=np.float64))), 5),
                "wilcoxon_p_vs_ctrl": float(p_w),
            }
            all_unnorm_pvals.append(float(p_w))
            unnorm_p_index.append((cat_name, cname))

        # Normalized recovery across thresholds 0.0, 0.1, 0.3, 0.5, 1.0
        by_thresh = {}
        for th in thresholds:
            if th == 0.0:
                # Strictly positive gap (> 0.0) for normalized division; also record exact count >= 0
                valid = gap > 1e-6
            else:
                valid = gap > th
            nv = int(valid.sum())
            th_key = f"th_{th:.1f}"
            th_dict = {
                "threshold": th,
                "n_retained": nv,
                "retention_rate": round(nv / len(gap), 4),
                "mean_gap_retained": round(float(gap[valid].mean()), 4) if nv else 0.0,
                "components": {},
            }
            if nv >= 10:
                for cname in COMP_NAMES:
                    dfwd, drev, dctl = deltas[cname]
                    rf = dfwd[valid] / gap[valid]
                    rr = drev[valid] / gap[valid]
                    rc = dctl[valid] / gap[valid]
                    th_dict["components"][cname] = {
                        "fwd_rec_mean": round(float(np.mean(rf)), 4),
                        "fwd_rec_median": round(float(np.median(rf)), 4),
                        "rev_dis_mean": round(float(np.mean(rr)), 4),
                        "ctrl_rec_mean": round(float(np.mean(rc)), 4),
                    }
            by_thresh[th_key] = th_dict

        p4_results[cat_name] = {
            "n_total": len(gap),
            "mean_gap_all400": round(float(np.mean(gap)), 4),
            "frac_positive_gap": round(float((gap > 0).mean()), 4),
            "unnormalized_all400": unnorm,
            "normalized_by_threshold": by_thresh,
        }

    # Attach global BH-FDR across all 49 unnormalized tests
    unnorm_qs = bh_fdr(all_unnorm_pvals)
    for (cat_name, cname), qv in zip(unnorm_p_index, unnorm_qs):
        p4_results[cat_name]["unnormalized_all400"][cname]["q_bh_fdr"] = float(qv)

    # ------------------------------------------------------------------
    # PROBLEM 5: Exact Shapley + Pairwise Interactions with 1,000x
    #            Example-Level Bootstrap 95% CIs + Efficiency Check
    #            (Zero, OOS Mean [Ptr=-inf], and OOS Mean [Symmetric All-7])
    # ------------------------------------------------------------------
    print("Problem 5: Computing per-example 128-coalition tensors (Zero, OOS Mean Ptr=-inf, OOS Mean All-7) + 1,000x bootstrap 95% CIs...")
    # Precompute strictly OUT-OF-SAMPLE component means over poems[250:1000] (disjoint from p250 = poems[:250])
    comp_sums = {k: torch.zeros((48, 128), dtype=torch.float32, device=device) for k in COMP_NAMES if k != "Pointer"}
    ptr_sum = torch.zeros((48, 48), dtype=torch.float32, device=device)
    tril48 = torch.ones(48, 48, dtype=torch.bool, device=device).tril()
    for i in range(250, 1000, 250):
        out = m.forward_full(poems_t[i : i + 250], record_comps=True)
        for k in comp_sums:
            comp_sums[k] += out["comps"][k].sum(dim=0)
        ps = out["comps"]["Pointer"]
        ptr_sum += torch.where(tril48, ps, torch.zeros_like(ps)).sum(dim=0)
    global_means = {k: (v / 750.0).mean(dim=0, keepdim=True).unsqueeze(0) for k, v in comp_sums.items()}
    ptr_mean_oos = torch.where(tril48, ptr_sum / 750.0, torch.full((48, 48), float("-inf"), device=device))

    p250 = poems_t[:250]
    p250_tgt = p250[:, 1:]
    p250_pmask = (p250_tgt == 2) | (p250_tgt == 8) | (p250_tgt == 18) | (p250_tgt == 90)
    p250_cmask = torch.zeros_like(p250_tgt, dtype=torch.bool)
    for t in range(47):
        p250_cmask[:, t] = (p250[:, : t + 1] == p250_tgt[:, t : t + 1]).any(dim=1)
    p250_pmask_np = p250_pmask.cpu().numpy()
    p250_cmask_np = p250_cmask.cpu().numpy()

    idiom_eval, _, _, idiom_tgt = patch_sets["idiom_completion"]
    refrain_eval, _, _, refrain_tgt = patch_sets["refrain_continuation"]
    redup_eval, _, _, redup_tgt = patch_sets["reduplication"]
    idiom_eval, idiom_tgt = idiom_eval[:200], idiom_tgt[:200]
    refrain_eval, refrain_tgt = refrain_eval[:200], refrain_tgt[:200]
    redup_eval, redup_tgt = redup_eval[:200], redup_tgt[:200]

    W_phi, W_int, pairs = build_shapley_weight_matrices(len(COMP_NAMES))

    def eval_lattice_with_bootstrap(baseline_type: str) -> dict:
        n_c = len(COMP_NAMES)
        n_m = 1 << n_c
        # Store per-poem sums & counts for ratio-of-sums exact bootstrapping on punct & copy, and per-example arrays
        poem_neg_nll = np.zeros((n_m, 250), dtype=np.float64)
        punct_sum = np.zeros((n_m, 250), dtype=np.float64)
        punct_cnt = p250_pmask_np.sum(axis=1).astype(np.float64)  # [250]
        copy_sum = np.zeros((n_m, 250), dtype=np.float64)
        copy_cnt = p250_cmask_np.sum(axis=1).astype(np.float64)   # [250]
        idiom_arr = np.zeros((n_m, 200), dtype=np.float64)
        refrain_arr = np.zeros((n_m, 200), dtype=np.float64)
        redup_arr = np.zeros((n_m, 200), dtype=np.float64)

        for mask in range(n_m):
            disabled = {COMP_NAMES[bit] for bit in range(n_c) if ((mask >> bit) & 1) == 0}

            def make_rep(T: int, B: int):
                if baseline_type == "zero":
                    return disabled, {}
                rep, dis = {}, set()
                for c in disabled:
                    if c == "Pointer":
                        if baseline_type == "mean_symmetric_all7":
                            rep["Pointer"] = ptr_mean_oos[:T, :T].unsqueeze(0).expand(B, -1, -1)
                        else:
                            dis.add("Pointer")
                    else:
                        rep[c] = global_means[c].expand(B, T, -1)
                return dis, rep

            dis_p, rep_p = make_rep(48, 250)
            out_p = m.forward_full(p250, disable=dis_p, replace_acts=rep_p)
            nll_p = (-out_p["log_probs"][:, :-1, :].gather(-1, p250_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
            poem_neg_nll[mask] = -nll_p.mean(axis=1)
            punct_sum[mask] = -(nll_p * p250_pmask_np).sum(axis=1)
            copy_sum[mask] = -(nll_p * p250_cmask_np).sum(axis=1)

            for arr_out, x_ev, t_ev in [
                (idiom_arr, idiom_eval, idiom_tgt),
                (refrain_arr, refrain_eval, refrain_tgt),
                (redup_arr, redup_eval, redup_tgt),
            ]:
                dis_e, rep_e = make_rep(x_ev.shape[1], x_ev.shape[0])
                oe = m.forward_full(x_ev, disable=dis_e, replace_acts=rep_e)
                arr_out[mask] = oe["log_probs"][:, -1, :].gather(-1, t_ev.unsqueeze(-1)).squeeze(-1).cpu().numpy().astype(np.float64)

        seed_map = {"zero": 10700, "mean_ptr_disabled": 10701, "mean_symmetric_all7": 10702}
        rng_b = np.random.default_rng(seed_map[baseline_type])
        n_boot = 1000
        idx_250 = rng_b.integers(0, 250, size=(n_boot, 250))
        idx_200 = rng_b.integers(0, 200, size=(n_boot, 200))

        # Construct v_point [128] and v_boot [n_boot, 128] for each metric
        metrics_data = {}
        # 1. poem_neg_nll
        v_pt = poem_neg_nll.mean(axis=1)
        v_bt = poem_neg_nll[:, idx_250].mean(axis=2).T  # [n_boot, 128]
        metrics_data["poem_neg_nll"] = (v_pt, v_bt)

        # 2. punct_neg_nll (poem-level cluster bootstrap ratio-of-sums!)
        v_pt = punct_sum.sum(axis=1) / punct_cnt.sum()
        num_b = punct_sum[:, idx_250].sum(axis=2).T  # [n_boot, 128]
        den_b = punct_cnt[idx_250].sum(axis=1, keepdims=True)  # [n_boot, 1]
        metrics_data["punct_neg_nll"] = (v_pt, num_b / den_b)

        # 3. copy_neg_nll
        v_pt = copy_sum.sum(axis=1) / copy_cnt.sum()
        num_b = copy_sum[:, idx_250].sum(axis=2).T
        den_b = copy_cnt[idx_250].sum(axis=1, keepdims=True)
        metrics_data["copy_neg_nll"] = (v_pt, num_b / den_b)

        # 4-6. idiom, refrain, redup
        for mname, arr in [("idiom_logp", idiom_arr), ("refrain_logp", refrain_arr), ("redup_logp", redup_arr)]:
            metrics_data[mname] = (arr.mean(axis=1), arr[:, idx_200].mean(axis=2).T)

        out_res = {"shapley_with_ci": {}, "pairwise_interactions_with_ci": {}, "efficiency_identity_check": {}}
        max_eff_err = 0.0
        for mname, (v_pt, v_bt) in metrics_data.items():
            phi_pt = W_phi @ v_pt               # [7]
            phi_bt = v_bt @ W_phi.T             # [n_boot, 7]
            eff_lhs = float(phi_pt.sum())
            eff_rhs = float(v_pt[-1] - v_pt[0])
            eff_err = abs(eff_lhs - eff_rhs)
            max_eff_err = max(max_eff_err, eff_err)
            out_res["efficiency_identity_check"][mname] = {
                "sum_phi": eff_lhs,
                "v_full_minus_v_empty": eff_rhs,
                "abs_err": eff_err,
            }
            out_res["shapley_with_ci"][mname] = {
                COMP_NAMES[i]: {
                    "point": round(float(phi_pt[i]), 5),
                    "ci95_lo": round(float(np.percentile(phi_bt[:, i], 2.5)), 5),
                    "ci95_hi": round(float(np.percentile(phi_bt[:, i], 97.5)), 5),
                    "boot_std": round(float(np.std(phi_bt[:, i])), 5),
                }
                for i in range(n_c)
            }
            int_pt = W_int @ v_pt               # [21]
            int_bt = v_bt @ W_int.T             # [n_boot, 21]
            out_res["pairwise_interactions_with_ci"][mname] = {
                f"{COMP_NAMES[i]}+{COMP_NAMES[j]}": {
                    "point": round(float(int_pt[p_idx]), 5),
                    "ci95_lo": round(float(np.percentile(int_bt[:, p_idx], 2.5)), 5),
                    "ci95_hi": round(float(np.percentile(int_bt[:, p_idx], 97.5)), 5),
                }
                for p_idx, (i, j) in enumerate(pairs)
            }
        out_res["max_efficiency_identity_err"] = max_eff_err
        return out_res

    shapley_zero = eval_lattice_with_bootstrap("zero")
    shapley_mean = eval_lattice_with_bootstrap("mean_ptr_disabled")
    shapley_mean_sym = eval_lattice_with_bootstrap("mean_symmetric_all7")

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "problem3_phase4_bh_fdr": problem3_fdr,
        "problem4_patching_sensitivity": p4_results,
        "problem5_shapley_zero_ci": shapley_zero,
        "problem5_shapley_mean_ci": shapley_mean,
        "problem5_shapley_mean_symmetric_all7_ci": shapley_mean_sym,
        "global_max_shapley_efficiency_err": max(
            shapley_zero["max_efficiency_identity_err"],
            shapley_mean["max_efficiency_identity_err"],
            shapley_mean_sym["max_efficiency_identity_err"],
        ),
    }
    (RESULTS_DIR / "phase6a_stats_patching_shapley.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nPhase 6A complete in {out['elapsed_sec']}s")
    print("Global max Shapley efficiency identity error:", out["global_max_shapley_efficiency_err"])
    print("\n--- Problem 4: Confound-Free Order Sensitivity (n=200) across thresholds & Unnormalized All ---")
    os_d = p4_results["order_sensitivity"]
    print("Unnormalized all-pairs fwd delta logp:", {c: (os_d["unnormalized_all400"][c]["fwd_delta_logp_all400"]["mean"], round(os_d["unnormalized_all400"][c]["q_bh_fdr"], 4)) for c in COMP_NAMES})
    for tk, tv in os_d["normalized_by_threshold"].items():
        top = {c: tv["components"][c]["fwd_rec_mean"] for c in ("L0H0", "L0H1", "L1H0", "L0MLP", "Pointer")} if tv["components"] else {}
        print(f"  {tk} (n={tv['n_retained']}): {top}")

    print("\n--- Problem 5: Poem & Punct Shapley 95% CIs (Mean Ptr=-inf vs Mean All-7 vs Zero) ---")
    for mkey in ("poem_neg_nll", "punct_neg_nll", "copy_neg_nll"):
        print(f"  [{mkey}]")
        for c in COMP_NAMES:
            zm = shapley_zero["shapley_with_ci"][mkey][c]
            mm = shapley_mean["shapley_with_ci"][mkey][c]
            ms = shapley_mean_sym["shapley_with_ci"][mkey][c]
            print(f"    {c:7s}: Mean(Ptr=-inf)={mm['point']:+.3f} [{mm['ci95_lo']:+.3f},{mm['ci95_hi']:+.3f}] | Mean(All7)={ms['point']:+.3f} [{ms['ci95_lo']:+.3f},{ms['ci95_hi']:+.3f}] | Zero={zm['point']:+.3f}")


if __name__ == "__main__":
    main()
