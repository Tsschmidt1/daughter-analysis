#!/usr/bin/env python3
"""Phase 2 — Training Distribution Reconstruction & 10,000-Trial Monte Carlo Controls (RQ2)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
VOCAB_EN_PATH = Path(__file__).resolve().parent.parent / "data" / "vocab_en.json"


def integer_fit_metrics(b: np.ndarray, scale: float = 1.0) -> dict[str, float]:
    b64 = b.astype(np.float64)
    est = np.exp(b64 - b64.min()) * scale
    nearest = np.round(est)
    abs_err = np.abs(est - nearest)
    rel_err = abs_err / np.maximum(est, 1e-12)
    return {
        "median_abs_err": float(np.median(abs_err)),
        "mean_abs_err": float(np.mean(abs_err)),
        "max_abs_err": float(np.max(abs_err)),
        "p95_abs_err": float(np.percentile(abs_err, 95)),
        "median_rel_err": float(np.median(rel_err)),
        "max_rel_err": float(np.max(rel_err)),
        "sum_est": float(np.sum(est)),
    }


def vectorized_control_metrics(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (median_abs_err, max_abs_err, median_rel_err) for [N_trials, 384] float64 bias rows."""
    est = np.exp(B - B.min(axis=1, keepdims=True))
    abs_err = np.abs(est - np.round(est))
    rel_err = abs_err / np.maximum(est, 1e-12)
    return (
        np.median(abs_err, axis=1),
        np.max(abs_err, axis=1),
        np.median(rel_err, axis=1),
    )


def summarize_dist(arr: np.ndarray, obs_val: float) -> dict[str, float]:
    # One-sided empirical p-value: fraction of control trials <= observed error
    p_emp = float((np.sum(arr <= obs_val) + 1) / (arr.size + 1))
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "ci95_lo": float(np.percentile(arr, 2.5)),
        "ci95_hi": float(np.percentile(arr, 97.5)),
        "min": float(np.min(arr)),
        "p_empirical_le_obs": p_emp,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg_raw = json.loads((SEED_DIR / "config.json").read_text(encoding="utf-8"))
    vocab: list[str] = list(cfg_raw["vocab"])
    glosses = json.loads(VOCAB_EN_PATH.read_text(encoding="utf-8"))["g"]

    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        bias_mat = f.get_tensor("bias")  # [128, 384] float32

    # Check row tiling invariance across all 128 rows
    row_max_diff = float(np.max(np.abs(bias_mat - bias_mat[0:1])))
    b32 = bias_mat[0]
    b64 = b32.astype(np.float64)

    # 2.1 Normalized frequencies (scale-invariant) & integer reconstruction
    p_norm = np.exp(b64 - np.max(b64))
    p_norm = p_norm / np.sum(p_norm)
    est = np.exp(b64 - b64.min())
    rounded = np.round(est).astype(int)
    abs_err = np.abs(est - rounded)
    rel_err = abs_err / np.maximum(est, 1e-12)

    # Exact IEEE-754 float32 rounding bound on b_i - b_min:
    # Each float32 value has max rounding error <= 0.5 * ULP(val).
    # Propagating delta = 0.5 * (ULP(b_i) + ULP(b_min)) through exp gives bound est_i * (exp(delta) - 1) ~ est_i * delta.
    ulp_b = np.abs(np.nextafter(b32, np.float32(np.inf)) - b32).astype(np.float64)
    b_min_idx = int(np.argmin(b32))
    ulp_min = float(ulp_b[b_min_idx])
    # Conservative 1-ULP sum bound on difference (b_i - b_min) plus float32 log() ~ 1 ULP
    bound_rel = 1.0 * (ulp_b + ulp_min)
    bound_abs = est * bound_rel
    within_1ulp = int(np.sum(abs_err <= bound_abs))
    within_2ulp = int(np.sum(abs_err <= 2.0 * bound_abs))

    # Alternative smoothing / scaling hypotheses
    alt_scales = {}
    for label, s in [("scale_1.0", 1.0), ("scale_0.5", 0.5), ("scale_2.0", 2.0), ("scale_1.5", 1.5), ("scale_3.0", 3.0)]:
        alt_scales[label] = integer_fit_metrics(b64, scale=s)

    # Alternative smoothing (+alpha): if b = log(c + alpha) + C, then est = (c + alpha) / (c_min + alpha)
    # So (c_min + alpha) * est - alpha should be integer!
    # Check both c_min = 1 AND c_min = 0 with Laplace +1 (b = log(c + 1) + C -> c_est = est - 1)!
    smoothing_checks = {}
    for alpha in (0.0, 0.25, 0.5, 1.0):
        c_est = est * (1.0 + alpha) - alpha
        s_err = np.abs(c_est - np.round(c_est))
        smoothing_checks[f"laplace_alpha_{alpha}_cmin_1"] = {
            "c_min_assumed": 1,
            "median_abs_err": float(np.median(s_err)),
            "max_abs_err": float(np.max(s_err)),
            "min_reconstructed_count": float(np.min(c_est)),
            "total_reconstructed_count": int(np.sum(np.round(c_est))),
        }
    c_est_lap1_c0 = est - 1.0
    s_err_lap1_c0 = np.abs(c_est_lap1_c0 - np.round(c_est_lap1_c0))
    rounded_c0 = np.round(c_est_lap1_c0).astype(int)
    smoothing_checks["laplace_alpha_1.0_cmin_0"] = {
        "c_min_assumed": 0,
        "median_abs_err": float(np.median(s_err_lap1_c0)),
        "max_abs_err": float(np.max(s_err_lap1_c0)),
        "min_reconstructed_count": int(np.min(rounded_c0)),
        "lowest_10_counts": sorted(int(x) for x in rounded_c0)[:10],
        "zero_count_tokens": [vocab[i] for i in range(len(vocab)) if rounded_c0[i] == 0],
        "start_tilde_count": int(rounded_c0[0]),
        "total_reconstructed_count": int(np.sum(rounded_c0)),
        "she_he_ratio": round(float(rounded_c0[vocab.index("她")]) / max(1, int(rounded_c0[vocab.index("他")])), 4),
    }

    # Special/control/punctuation token accounting
    special_set = {"~", "＊", "。", "，", "\n", " ", "？", "！"}
    special_tokens = []
    special_count_sum = 0
    for i, ch in enumerate(vocab):
        if ch in special_set:
            special_tokens.append({
                "id": i,
                "char": repr(ch),
                "en": glosses[i][0],
                "reconstructed_count": int(rounded[i]),
                "norm_freq": round(float(p_norm[i]), 6),
                "abs_err": round(float(abs_err[i]), 7),
            })
            special_count_sum += int(rounded[i])

    # Demographic & kinship accounting (explicitly including 君/子/侯/漢 alongside female/neutral kinship & pronouns)
    kin_chars = ["我", "吾", "自", "你", "妳", "君", "汝", "她", "他", "們", "誰", "人", "女", "兒", "娘", "姊", "妹", "姐", "童", "子", "侯", "漢", "老", "親", "家", "貓"]
    ch2id = {c: i for i, c in enumerate(vocab)}
    demographics = []
    for c in kin_chars:
        if c in ch2id:
            i = ch2id[c]
            demographics.append({
                "id": i,
                "char": c,
                "en": glosses[i][0],
                "count": int(rounded[i]),
                "norm_freq": round(float(p_norm[i]), 6),
            })
    absent_male = list("父爸兄哥弟男夫叔伯公爺")
    present_male = [c for c in absent_male if c in ch2id]

    # 2.2 10,000 Monte Carlo Simulations per Negative & Positive Control (seed=10200)
    obs = integer_fit_metrics(b64, scale=1.0)
    rng = np.random.default_rng(10200)
    n_sim = 10_000
    v_len = len(vocab)

    print("Running 10,000 Monte Carlo simulations per control...")
    # C1: Uniform random biases on [b.min(), b.max()]
    c1 = rng.uniform(b64.min(), b64.max(), size=(n_sim, v_len))
    c1_med, c1_max, c1_rel = vectorized_control_metrics(c1)

    # C2: Gaussian biases matched to mean & std of b64
    c2 = rng.normal(b64.mean(), b64.std(), size=(n_sim, v_len))
    c2_med, c2_max, c2_rel = vectorized_control_metrics(c2)

    # C3: Matched continuous biases (exact sorted empirical quantiles + continuous within-bin jitter)
    b_sorted = np.sort(b64)
    gaps = np.diff(b_sorted, prepend=b_sorted[0] - 0.05)
    gaps = np.where(gaps < 1e-4, 0.02, gaps)
    jitter = rng.uniform(-0.5, 0.5, size=(n_sim, v_len)) * gaps[None, :]
    c3 = b_sorted[None, :] + jitter
    c3_med, c3_max, c3_rel = vectorized_control_metrics(c3)

    # C4: Synthetic Zipfian integer frequencies (positive control, float32 log-quantized!)
    ranks = np.arange(1, v_len + 1, dtype=np.float64)
    zipf_p = (ranks ** -1.05)
    zipf_p /= zipf_p.sum()
    c4_counts = rng.multinomial(int(rounded.sum()), zipf_p, size=n_sim)
    c4_counts = np.maximum(c4_counts, 1)
    c4_offsets = rng.uniform(-5.0, 5.0, size=(n_sim, 1))
    c4 = (np.log(c4_counts) + c4_offsets).astype(np.float32).astype(np.float64)
    c4_med, c4_max, c4_rel = vectorized_control_metrics(c4)

    # C5: Known exact integer frequencies (Daughter's rounded counts + random offset -> float32)
    c5_offsets = rng.uniform(-12.0, 12.0, size=(2000, 1))
    c5 = (np.log(rounded.astype(np.float64))[None, :] + c5_offsets).astype(np.float32).astype(np.float64)
    c5_med, c5_max, c5_rel = vectorized_control_metrics(c5)

    # C6: Perturbed log-frequency sensitivity curve
    perturb_controls = {}
    for sigma in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        cp = b64[None, :] + rng.normal(0.0, sigma, size=(2000, v_len))
        pm, px, pr = vectorized_control_metrics(cp)
        perturb_controls[f"sigma_{sigma:.0e}"] = {
            "median_abs_err": summarize_dist(pm, obs["median_abs_err"]),
            "max_abs_err": summarize_dist(px, obs["max_abs_err"]),
            "median_rel_err": summarize_dist(pr, obs["median_rel_err"]),
        }

    # Exact binomial test on she (91) vs he (14) assuming 50/50 baseline
    she_he_binom = stats.binomtest(91, 91 + 14, p=0.5, alternative="two-sided")

    results = {
        "phase": 2,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bias_tiling_max_row_diff": row_max_diff,
        "observed_reconstruction": {
            **obs,
            "lowest_15_counts": [int(x) for x in np.sort(rounded)[:15]],
            "highest_10_tokens": [
                {"id": int(i), "char": repr(vocab[int(i)]), "en": glosses[int(i)][0], "count": int(rounded[int(i)]), "norm_freq": round(float(p_norm[int(i)]), 5)}
                for i in np.argsort(rounded)[::-1][:10]
            ],
            "within_1ulp_float32_bound": within_1ulp,
            "within_2ulp_float32_bound": within_2ulp,
            "total_tokens_checked": v_len,
            "fraction_within_2ulp": round(within_2ulp / v_len, 4),
        },
        "alternative_scales": alt_scales,
        "smoothing_hypotheses": smoothing_checks,
        "special_tokens": {
            "items": special_tokens,
            "total_special_count": special_count_sum,
            "special_fraction": round(special_count_sum / int(rounded.sum()), 4),
            "content_char_count": int(rounded.sum()) - special_count_sum,
        },
        "demographics": {
            "kinship_and_pronouns": demographics,
            "absent_male_kinship_checked": absent_male,
            "present_male_kinship": present_male,
            "she_vs_he_ratio": round(91.0 / 14.0, 3),
            "she_vs_he_binomial_p": float(she_he_binom.pvalue),
        },
        "monte_carlo_controls_10000": {
            "uniform_random": {
                "median_abs_err": summarize_dist(c1_med, obs["median_abs_err"]),
                "max_abs_err": summarize_dist(c1_max, obs["max_abs_err"]),
                "median_rel_err": summarize_dist(c1_rel, obs["median_rel_err"]),
            },
            "gaussian_matched": {
                "median_abs_err": summarize_dist(c2_med, obs["median_abs_err"]),
                "max_abs_err": summarize_dist(c2_max, obs["max_abs_err"]),
                "median_rel_err": summarize_dist(c2_rel, obs["median_rel_err"]),
            },
            "continuous_quantile_matched": {
                "median_abs_err": summarize_dist(c3_med, obs["median_abs_err"]),
                "max_abs_err": summarize_dist(c3_max, obs["max_abs_err"]),
                "median_rel_err": summarize_dist(c3_rel, obs["median_rel_err"]),
            },
            "zipfian_integer_positive_control": {
                "median_abs_err": summarize_dist(c4_med, obs["median_abs_err"]),
                "max_abs_err": summarize_dist(c4_max, obs["max_abs_err"]),
                "median_rel_err": summarize_dist(c4_rel, obs["median_rel_err"]),
            },
            "known_exact_integer_positive_control": {
                "median_abs_err": summarize_dist(c5_med, obs["median_abs_err"]),
                "max_abs_err": summarize_dist(c5_max, obs["max_abs_err"]),
                "median_rel_err": summarize_dist(c5_rel, obs["median_rel_err"]),
            },
            "perturbed_log_freq_sensitivity": perturb_controls,
        },
        "per_token_table": [
            {
                "id": i,
                "char": vocab[i],
                "en": glosses[i][0],
                "bias": round(float(b64[i]), 6),
                "norm_freq": round(float(p_norm[i]), 7),
                "est": round(float(est[i]), 6),
                "count": int(rounded[i]),
                "abs_err": round(float(abs_err[i]), 7),
                "rel_err": round(float(rel_err[i]), 9),
            }
            for i in range(v_len)
        ],
    }

    (RESULTS_DIR / "phase2_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 2 complete in {results['elapsed_sec']}s")
    print(f"  Observed median_abs_err={obs['median_abs_err']:.6f} max_abs_err={obs['max_abs_err']:.6f} sum={obs['sum_est']:.2f}")
    print(f"  Within 1-ULP: {within_1ulp}/384 | Within 2-ULP: {within_2ulp}/384")
    for k in ("uniform_random", "gaussian_matched", "continuous_quantile_matched", "zipfian_integer_positive_control", "known_exact_integer_positive_control"):
        d = results["monte_carlo_controls_10000"][k]["median_abs_err"]
        print(f"  Control [{k:36s}] med_err={d['median']:.6f} (95%CI [{d['ci95_lo']:.6f}, {d['ci95_hi']:.6f}]) p={d['p_empirical_le_obs']:.5f}")


if __name__ == "__main__":
    main()
