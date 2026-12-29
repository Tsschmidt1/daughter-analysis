#!/usr/bin/env python3
"""Track E: Passive Model Forensics and Unexplained Information Audit.

Performs a strictly passive, non-executing structural, statistical, spectral
(Marchenko-Pastur), bit-level (IEEE-754 sign/exponent/mantissa/LSB), dead-neuron,
split-key half-space, and zero-count initialization-fossil audit across all 31
tensors (638,976 float32 values) of Daughter.
"""
import json
import math
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy import stats

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter  # noqa: E402


def lilliefors_norm_test(flat: np.ndarray, rng: np.random.Generator, n_sim: int = 1000) -> tuple[float, float]:
    """Monte Carlo Lilliefors test for normality with estimated mean & std (sample-size matched)."""
    n = len(flat)
    mu = float(flat.mean())
    sd = float(flat.std(ddof=1))
    if sd < 1e-12 or n < 5:
        return 0.0, 1.0
    z = np.sort((flat - mu) / sd)
    cdf = stats.norm.cdf(z)
    grid_hi = np.arange(1, n + 1, dtype=np.float64) / n
    grid_lo = np.arange(0, n, dtype=np.float64) / n
    d_obs = float(max(np.max(grid_hi - cdf), np.max(cdf - grid_lo)))
    # For large n, Lilliefors distribution scales as D * sqrt(n) quickly; simulate at exact n (capped at 4096 with sqrt(n) scaling if huge)
    n_eff = min(n, 4096)
    g_hi = np.arange(1, n_eff + 1, dtype=np.float64) / n_eff
    g_lo = np.arange(0, n_eff, dtype=np.float64) / n_eff
    scale = math.sqrt(n / n_eff)
    d_sims = np.empty(n_sim, dtype=np.float64)
    for i in range(n_sim):
        s = rng.standard_normal(n_eff)
        zs = np.sort((s - s.mean()) / s.std(ddof=1))
        cs = stats.norm.cdf(zs)
        d_sims[i] = max(float(np.max(g_hi - cs)), float(np.max(cs - g_lo))) / scale
    p_val = float((np.sum(d_sims >= d_obs) + 1) / (n_sim + 1))
    return d_obs, p_val


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return q.tolist()


def byte_shannon_entropy(b: bytes) -> float:
    if not b:
        return 0.0
    cnt = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256)
    p = cnt[cnt > 0] / len(b)
    return float(-np.sum(p * np.log2(p)))


def mp_spike_analysis(W: np.ndarray):
    """Compare singular value spectrum against Marchenko-Pastur bulk via median-matched sigma."""
    m, n = W.shape
    if m > n:
        W = W.T
        m, n = W.shape
    s = np.linalg.svd(W, compute_uv=False)
    beta = m / n  # <= 1
    # Estimate bulk noise std via median singular value of MP distribution (Gavish-Donoho 2014)
    # Numerically compute MP median for aspect ratio beta via Monte Carlo (deterministic)
    rng = np.random.default_rng(12345 + m * 1000 + n)
    mc_s = np.median([np.median(np.linalg.svd(rng.standard_normal((m, n)), compute_uv=False)) for _ in range(30)])
    sigma_bulk = float(np.median(s) / mc_s)
    mp_upper = float(sigma_bulk * (math.sqrt(m) + math.sqrt(n)))
    mp_lower = float(sigma_bulk * abs(math.sqrt(n) - math.sqrt(m)))
    n_spikes = int(np.sum(s > mp_upper))
    spike_energy_frac = float(np.sum(s[s > mp_upper] ** 2) / np.sum(s**2))
    # Compare against Gaussian random matrix of identical shape and Frobenius norm
    G = rng.standard_normal((m, n))
    G *= np.linalg.norm(W) / np.linalg.norm(G)
    sg = np.linalg.svd(G, compute_uv=False)
    return {
        "shape_ordered": [m, n],
        "s_max": round(float(s[0]), 5),
        "s_median": round(float(np.median(s)), 5),
        "s_min": round(float(s[-1]), 5),
        "est_bulk_sigma": round(sigma_bulk, 5),
        "mp_upper_edge": round(mp_upper, 5),
        "n_mp_spikes": n_spikes,
        "spike_energy_fraction": round(spike_energy_frac, 4),
        "gaussian_null_s_max": round(float(sg[0]), 5),
        "s_max_over_mp_edge": round(float(s[0] / max(mp_upper, 1e-12)), 3),
    }


@torch.no_grad()
def main():
    rng = np.random.default_rng(42)
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    counts = np.array(prov["reconstructed_counts_smoothed"], dtype=np.int64)

    # 1. Per-tensor comprehensive passive statistical, spectral & bit-level audit
    print("[Track E] Running per-tensor statistical, spectral, and IEEE-754 bit-level audit...")
    tensor_audits = []
    lsb_pvals = []
    for k in sorted(weights.keys()):
        w_f32 = weights[k].numpy().astype("<f4")
        w = w_f32.astype(np.float64)
        flat = w.ravel()
        u32 = w_f32.ravel().view(np.uint32)
        n = len(flat)

        is_frozen = (k in ("bias", "descriptors") or k.startswith("position."))
        # Basic integrity
        n_nan = int(np.isnan(w_f32).sum())
        n_inf = int(np.isinf(w_f32).sum())
        n_zero = int(np.sum(w_f32 == 0.0))
        n_neg_zero = int(np.sum(u32 == 0x80000000))
        exponents = (u32 >> 23) & 0xFF
        mantissas = u32 & 0x7FFFFF
        n_subnormal = int(np.sum((exponents == 0) & (mantissas != 0)))
        n_unique_u32 = int(len(np.unique(u32)))

        # Bit-level LSB (bit 0 of mantissa) & lower-byte entropy
        lsb = (u32 & 1).astype(np.int64)
        lsb_ones = int(lsb.sum())
        lsb_frac_ones = lsb_ones / n
        lsb_p = float(stats.binomtest(lsb_ones, n, 0.5).pvalue)
        lsb_pvals.append(lsb_p)

        # Mantissa low-8-bits byte entropy vs uniform 8.0 bits
        low_bytes = (u32 & 0xFF).astype(np.uint8).tobytes()
        low_byte_ent = byte_shannon_entropy(low_bytes)
        raw_zlib_ratio = len(zlib.compress(w_f32.tobytes(), level=9)) / (n * 4)

        # Matched Gaussian null zlib ratio
        g_null = rng.normal(float(flat.mean()), max(float(flat.std()), 1e-6), size=w_f32.shape).astype("<f4")
        null_zlib_ratio = len(zlib.compress(g_null.tobytes(), level=9)) / (n * 4)

        # Distribution moments & outliers
        mu, sd = float(flat.mean()), float(flat.std())
        skew = float(stats.skew(flat))
        kurt = float(stats.kurtosis(flat))  # excess kurtosis (0 for normal)
        z = (flat - mu) / max(sd, 1e-12)
        n_gt4 = int(np.sum(np.abs(z) > 4.0))
        n_gt5 = int(np.sum(np.abs(z) > 5.0))
        ks_stat, lill_p = lilliefors_norm_test(flat, rng, n_sim=1000)

        mp = mp_spike_analysis(w) if not is_frozen else None

        tensor_audits.append({
            "name": k,
            "shape": list(w.shape),
            "numel": n,
            "frozen": is_frozen,
            "n_nan": n_nan,
            "n_inf": n_inf,
            "n_zero": n_zero,
            "n_neg_zero": n_neg_zero,
            "n_subnormal": n_subnormal,
            "n_unique_u32": n_unique_u32,
            "unique_ratio": round(n_unique_u32 / n, 5),
            "mean": round(mu, 6),
            "std": round(sd, 6),
            "skew": round(skew, 4),
            "excess_kurtosis": round(kurt, 4),
            "n_outliers_gt4sd": n_gt4,
            "n_outliers_gt5sd": n_gt5,
            "lilliefors_vs_normal_stat": round(float(ks_stat), 5),
            "lilliefors_vs_normal_p": round(float(lill_p), 5),
            "lsb_ones_frac": round(lsb_frac_ones, 5),
            "lsb_binom_p": lsb_p,
            "low_byte_entropy_bits": round(low_byte_ent, 4),
            "zlib_ratio": round(raw_zlib_ratio, 4),
            "gaussian_null_zlib_ratio": round(null_zlib_ratio, 4),
            "mp_spectral": mp,
        })

    lsb_qs = bh_fdr(lsb_pvals)
    lill_qs = bh_fdr([row["lilliefors_vs_normal_p"] for row in tensor_audits])
    for row, q, lq in zip(tensor_audits, lsb_qs, lill_qs):
        row["lsb_bh_fdr_q"] = round(q, 5)
        row["lilliefors_bh_fdr_q"] = round(lq, 5)

    # 2. Split-key half-matrix asymmetry (:64 previous-token half vs 64: current-token half)
    print("[Track E] Checking split-key half-matrix structure (:64 vs 64:)...")
    split_key_audit = {}
    for prefix in ["layers.0.heads.0", "layers.0.heads.1", "layers.1.heads.0", "layers.1.heads.1", "pointer"]:
        Wq = weights[f"{prefix}.q"].numpy().astype(np.float64)
        Wk = weights[f"{prefix}.k"].numpy().astype(np.float64)
        q_prev, q_curr = Wq[:64], Wq[64:]
        k_prev, k_curr = Wk[:64], Wk[64:]
        # Effective paired bilinear energy: ||q_prev^T k_prev||_F vs ||q_curr^T k_curr||_F
        bi_prev = float(np.linalg.norm(q_prev.T @ k_prev))
        bi_curr = float(np.linalg.norm(q_curr.T @ k_curr))
        split_key_audit[prefix] = {
            "q_prev_frob": round(float(np.linalg.norm(q_prev)), 4),
            "q_curr_frob": round(float(np.linalg.norm(q_curr)), 4),
            "k_prev_frob": round(float(np.linalg.norm(k_prev)), 4),
            "k_curr_frob": round(float(np.linalg.norm(k_curr)), 4),
            "bilinear_prev_frob": round(bi_prev, 4),
            "bilinear_curr_frob": round(bi_curr, 4),
            "prev_bilinear_share": round(bi_prev**2 / (bi_prev**2 + bi_curr**2), 4),
        }

    # 3. Dead / saturated MLP neuron audit across 200 generated + 120 classical poems
    print("[Track E] Auditing MLP ReLU neuron utilization (dead/saturated neurons)...")
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_batch = torch.tensor([s[:48] for s in poems[:200]], dtype=torch.long)
    cache = {}
    _ = model.forward(gen_batch[:, :-1], cache=cache)
    mlp_audit = {}
    for l in [0, 1]:
        act = cache[f"layers.{l}.mlp"].numpy()  # [200, 47, 128]
        fire_rate = (act > 0).mean(axis=(0, 1))  # [128]
        mean_act = act.mean(axis=(0, 1))
        w1 = weights[f"layers.{l}.first"].numpy().astype(np.float64)
        w2 = weights[f"layers.{l}.second"].numpy().astype(np.float64)
        n_dead = int(np.sum(fire_rate == 0.0))
        n_rare = int(np.sum((fire_rate > 0.0) & (fire_rate < 0.01)))
        n_always = int(np.sum(fire_rate > 0.95))
        dead_ids = np.where(fire_rate == 0.0)[0].tolist()
        always_ids = np.where(fire_rate > 0.95)[0].tolist()
        mlp_audit[f"layer_{l}"] = {
            "n_neurons": 128,
            "n_dead_zero_fire": n_dead,
            "dead_neuron_ids": dead_ids,
            "n_rare_lt1pct": n_rare,
            "n_always_gt95pct": n_always,
            "always_neuron_ids": always_ids,
            "fire_rate_min": round(float(fire_rate.min()), 5),
            "fire_rate_median": round(float(np.median(fire_rate)), 5),
            "fire_rate_max": round(float(fire_rate.max()), 5),
            "mean_act_median": round(float(np.median(mean_act)), 5),
            "w1_row_norm_min_med_max": [round(float(x), 4) for x in [np.linalg.norm(w1, axis=1).min(), np.median(np.linalg.norm(w1, axis=1)), np.linalg.norm(w1, axis=1).max()]],
            "w2_col_norm_min_med_max": [round(float(x), 4) for x in [np.linalg.norm(w2, axis=0).min(), np.median(np.linalg.norm(w2, axis=0)), np.linalg.norm(w2, axis=0).max()]],
        }

    # 4. Fossilized Initialization Archaeology via Zero-Exposure Tokens (貓=258, 幸=376) & Low-Count Curve
    print("[Track E] Running zero-exposure initialization fossil analysis (貓, 幸, and low-count tokens)...")
    Win = weights["input.word"].numpy().astype(np.float64)    # (128, 384)
    Wout = weights["output.word"].numpy().astype(np.float64)  # (128, 384)
    in_stds = Win.std(axis=0)
    out_stds = Wout.std(axis=0)

    # Check normality & exact std of 貓 (258) and 幸 (376) vs low-count vs high-count
    fossil_rows = []
    for tid in [258, 376, 1, 383, 382, 381, 380, 3, 2]:
        col_in = Win[:, tid]
        col_out = Wout[:, tid]
        sw_in_s, sw_in_p = stats.shapiro(col_in)
        sw_out_s, sw_out_p = stats.shapiro(col_out)
        fossil_rows.append({
            "id": tid,
            "char": vocab[tid],
            "smoothed_count": int(counts[tid]),
            "raw_count_laplace1": int(counts[tid] - 1),
            "in_std": round(float(col_in.std()), 6),
            "in_norm": round(float(np.linalg.norm(col_in)), 5),
            "in_shapiro_p": round(float(sw_in_p), 5),
            "out_std": round(float(col_out.std()), 6),
            "out_norm": round(float(np.linalg.norm(col_out)), 5),
            "out_shapiro_p": round(float(sw_out_p), 5),
        })

    # Verify our hypothesis that output.word[:, 貓] and output.word[:, 幸] align with -mean(h_final)!
    # Compute mean final rms_norm(x) across 200 generated poems!
    x = model.embed[gen_batch[:, :-1]]
    for l in range(2):
        h = x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        add = 0
        for i in range(2):
            n = f"layers.{l}.heads.{i}"
            a = model._scores(h, n, i).softmax(-1)
            add = add + a @ (h @ model.W[n + ".v"].T) @ model.W[n + ".o"].T
        x = x + add
        hn = x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        x = x + (hn @ model.W[f"layers.{l}.first"].T).relu() @ model.W[f"layers.{l}.second"].T
    h_final = (x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()).numpy()  # [200, 47, 128]
    mean_h = h_final.mean(axis=(0, 1))
    mean_h_unit = mean_h / np.linalg.norm(mean_h)
    cos_cat_neg_h = float(np.dot(Wout[:, 258], -mean_h_unit) / np.linalg.norm(Wout[:, 258]))
    cos_luck_neg_h = float(np.dot(Wout[:, 376], -mean_h_unit) / np.linalg.norm(Wout[:, 376]))
    cos_all_neg_h = (Wout.T @ (-mean_h_unit)) / np.maximum(np.linalg.norm(Wout, axis=0), 1e-12)
    rho_count_neg_h, p_count_neg_h = stats.spearmanr(np.log(counts), cos_all_neg_h)

    # Check if 貓 & 幸's input.word columns are statistically indistinguishable from N(0, sigma_0^2)
    # Check ALL tokens with smoothed_count <= 8 in input.word!
    rare_ids = [i for i in range(384) if counts[i] <= 10]
    in_std_by_tier = {
        "zero_raw_c1_n2": round(float(in_stds[[258, 376]].mean()), 6),
        "very_rare_c5_10": round(float(in_stds[[i for i in range(384) if 2 <= counts[i] <= 10]].mean()), 6),
        "rare_c11_25": round(float(in_stds[[i for i in range(384) if 11 <= counts[i] <= 25]].mean()), 6),
        "mid_c26_100": round(float(in_stds[[i for i in range(384) if 26 <= counts[i] <= 100]].mean()), 6),
        "high_c101_500": round(float(in_stds[[i for i in range(384) if 101 <= counts[i] <= 500]].mean()), 6),
        "top_c501+": round(float(in_stds[[i for i in range(384) if counts[i] > 500]].mean()), 6),
    }

    # 5. Cross-tensor duplicate / repeated-value / hidden-correlation check among trainable tensors
    print("[Track E] Checking cross-tensor correlations and extreme weight outliers...")
    trainable_names = [r["name"] for r in tensor_audits if not r["frozen"]]
    # Check exact float32 value collisions across all 491,520 trainable weights
    all_tr = np.concatenate([weights[k].numpy().astype("<f4").ravel() for k in trainable_names])
    all_tr_u32 = all_tr.view(np.uint32)
    u_vals, u_cnts = np.unique(all_tr_u32, return_counts=True)
    max_collision = int(u_cnts.max())
    top_collisions = [
        {"float32": float(np.uint32(v).view("<f4")), "hex": f"0x{int(v):08x}", "count": int(c)}
        for v, c in sorted(zip(u_vals, u_cnts), key=lambda x: -x[1])[:10]
    ]
    # Check pairwise correlations between same-shape 128x128 trainable tensors
    sq_names = [k for k in trainable_names if weights[k].shape == (128, 128)]
    sq_corrs = []
    for i in range(len(sq_names)):
        for j in range(i + 1, len(sq_names)):
            a = weights[sq_names[i]].numpy().ravel().astype(np.float64)
            b = weights[sq_names[j]].numpy().ravel().astype(np.float64)
            r = float(np.corrcoef(a, b)[0, 1])
            sq_corrs.append((abs(r), r, sq_names[i], sq_names[j]))
    sq_corrs.sort(reverse=True)

    # Check if bias[1..127] (unused duplicated rows? Wait: forward indexes bias[:T], so ALL 128 rows ARE read for T=128!)
    # Check if there is ANY difference anywhere in bias rows 0..127 or position upper triangles
    bias_unused_info = float(np.max(np.abs(weights["bias"].numpy() - weights["bias"][0:1].numpy())))
    pos_upper_vals = {}
    for pk in ["position.0", "position.1", "position.2"]:
        P = weights[pk].numpy()
        up = P[~np.tril(np.ones((128, 128), dtype=bool))]
        pos_upper_vals[pk] = {"n_upper": int(len(up)), "unique_vals": np.unique(up).tolist()}

    # Summarize any trainable tensor with FDR-significant LSB bias, high kurtosis (>2.0), or strong MP spikes
    flagged_trainable_lsb = [r["name"] for r in tensor_audits if (not r["frozen"]) and r["lsb_bh_fdr_q"] < 0.05]
    flagged_high_kurt = [
        {"name": r["name"], "excess_kurtosis": r["excess_kurtosis"], "n_gt5sd": r["n_outliers_gt5sd"]}
        for r in tensor_audits if (not r["frozen"]) and abs(r["excess_kurtosis"]) > 1.0
    ]

    # 6. IEEE-754 bit-plane audit (bits 0..22) + synthetic PyTorch AdamW control for the bit-0 LSB bias!
    print("[Track E] Running mantissa bit-plane audit and synthetic AdamW control...")
    bit_planes = []
    for bit in range(23):
        frac = float(((all_tr_u32 >> bit) & 1).mean())
        z_bit = float((frac - 0.5) / (0.5 / math.sqrt(len(all_tr_u32))))
        bit_planes.append({"bit": bit, "ones_frac": round(frac, 5), "z_score": round(z_bit, 2)})

    # Synthetic AdamW control (same float count = 491,520, f32)
    rng_ctrl = np.random.default_rng(0)
    x_f32 = rng_ctrl.normal(0.0, 0.02, size=len(all_tr_u32)).astype(np.float32)
    pure_gauss_bit0 = float((x_f32.view(np.uint32) & 1).mean())
    torch.manual_seed(0)
    t_ctrl = torch.tensor(x_f32, requires_grad=True)
    opt_ctrl = torch.optim.AdamW([t_ctrl], lr=3e-3, weight_decay=0.01)
    for _ in range(20):
        opt_ctrl.zero_grad()
        t_ctrl.grad = torch.randn_like(t_ctrl) * 1e-3
        opt_ctrl.step()
    adamw_ctrl_bit0 = float((t_ctrl.detach().numpy().view(np.uint32) & 1).mean())
    adamw_ctrl_bit1 = float(((t_ctrl.detach().numpy().view(np.uint32) >> 1) & 1).mean())

    # Exponent-stratified bit-0 ones in Daughter trainable weights
    exps_tr = ((all_tr_u32 >> 23) & 0xFF).astype(np.int32)
    exp_bit0 = []
    ev, ec = np.unique(exps_tr, return_counts=True)
    for e_val, e_cnt in sorted(zip(ev, ec), key=lambda p: -p[1])[:10]:
        m = exps_tr == e_val
        exp_bit0.append({
            "ieee_exp": int(e_val),
            "power_of_2": int(e_val) - 127,
            "count": int(e_cnt),
            "bit0_ones": round(float((all_tr_u32[m] & 1).mean()), 5),
            "bit1_ones": round(float(((all_tr_u32[m] >> 1) & 1).mean()), 5),
        })

    out = {
        "integrity_summary": {
            "total_tensors": len(tensor_audits),
            "total_nans": sum(r["n_nan"] for r in tensor_audits),
            "total_infs": sum(r["n_inf"] for r in tensor_audits),
            "total_subnormals": sum(r["n_subnormal"] for r in tensor_audits),
            "total_neg_zeros": sum(r["n_neg_zero"] for r in tensor_audits),
            "trainable_total_floats": int(len(all_tr)),
            "trainable_unique_u32": int(len(u_vals)),
            "trainable_max_bit_collision": max_collision,
            "trainable_top10_bit_collisions": top_collisions,
            "flagged_trainable_lsb_fdr05": flagged_trainable_lsb,
            "flagged_trainable_high_kurtosis_gt1": flagged_high_kurt,
            "bias_row_max_diff": bias_unused_info,
            "position_upper_triangle_audit": pos_upper_vals,
        },
        "mantissa_bit_plane_and_adamw_control": {
            "daughter_trainable_bit0_ones": bit_planes[0]["ones_frac"],
            "daughter_trainable_bit0_z": bit_planes[0]["z_score"],
            "daughter_trainable_bit1_ones": bit_planes[1]["ones_frac"],
            "pure_gaussian_f32_bit0_ones": round(pure_gauss_bit0, 5),
            "synthetic_20step_adamw_f32_bit0_ones": round(adamw_ctrl_bit0, 5),
            "synthetic_20step_adamw_f32_bit1_ones": round(adamw_ctrl_bit1, 5),
            "cat_in_word_bit0_ones": round(float((weights["input.word"].numpy().astype("<f4").view(np.uint32)[:, 258] & 1).mean()), 5),
            "luck_in_word_bit0_ones": round(float((weights["input.word"].numpy().astype("<f4").view(np.uint32)[:, 376] & 1).mean()), 5),
            "exponent_stratified_bit0": exp_bit0,
            "all_23_mantissa_bits": bit_planes,
        },
        "fossil_init_and_zero_count_audit": {
            "fossil_tokens": fossil_rows,
            "in_word_std_by_frequency_tier": in_std_by_tier,
            "cat_out_word_cos_with_neg_mean_h_final": round(cos_cat_neg_h, 4),
            "luck_out_word_cos_with_neg_mean_h_final": round(cos_luck_neg_h, 4),
            "spearman_log_count_vs_cos_neg_mean_h": {"rho": round(float(rho_count_neg_h), 4), "p": float(p_count_neg_h)},
        },
        "split_key_half_space_audit": split_key_audit,
        "mlp_neuron_utilization": mlp_audit,
        "top10_square_tensor_entrywise_correlations": [
            {"tensor_a": a, "tensor_b": b, "pearson_r": round(r, 5)} for _, r, a, b in sq_corrs[:10]
        ],
        "per_tensor_audit": tensor_audits,
    }
    out_path = RES_DIR / "track_e_forensics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[Track E] DONE -> {out_path}")
    print("  Integrity summary:", {k: v for k, v in out["integrity_summary"].items() if k not in ("trainable_top10_bit_collisions", "position_upper_triangle_audit")})
    print("  Fossil init (in_word std by tier):", in_std_by_tier)
    print(f"  Zero-count negative-gradient test: cos(U_word[貓], -mean_h)={cos_cat_neg_h:+.4f}, cos(U_word[幸], -mean_h)={cos_luck_neg_h:+.4f}, spearman(log_count, cos)={rho_count_neg_h:+.4f} (p={p_count_neg_h:.2e})")
    print("  Split-key half-space prev-token bilinear share:")
    for k, v in split_key_audit.items():
        print(f"    {k:18s}: prev_share={v['prev_bilinear_share']*100:5.1f}% (q_prev={v['q_prev_frob']:.3f}, q_curr={v['q_curr_frob']:.3f}, k_prev={v['k_prev_frob']:.3f}, k_curr={v['k_curr_frob']:.3f})")
    print("  MLP utilization:", mlp_audit)
    print("\n  MP Spectral spikes (trainable tensors, sorted by n_mp_spikes):")
    for r in sorted([x for x in tensor_audits if not x["frozen"]], key=lambda x: -x["mp_spectral"]["n_mp_spikes"]):
        mp = r["mp_spectral"]
        print(f"    {r['name']:22s}: spikes={mp['n_mp_spikes']:2d}, spike_E={mp['spike_energy_fraction']*100:5.1f}%, s_max/MP={mp['s_max_over_mp_edge']:.2f}x, bulk_sig={mp['est_bulk_sigma']:.5f}, kurt={r['excess_kurtosis']:+.2f}, lsb={r['lsb_ones_frac']:.4f} (q={r['lsb_bh_fdr_q']:.3f})")


if __name__ == "__main__":
    main()
