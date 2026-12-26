#!/usr/bin/env python3
"""Phase 3 — Positional Function Recovery (5 Families, Held-Out d=65..127) & 6 Behavioral Variants (RQ3)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402


def fit_competing_families(vals: np.ndarray) -> dict:
    """Fit 5 competing families on d=1..64 and evaluate held-out on d=65..127."""
    d_tr = np.arange(1, 65, dtype=np.float64)
    y_tr = vals[1:65]
    d_te = np.arange(65, 128, dtype=np.float64)
    y_te = vals[65:128]

    families = {
        "linear": (lambda d, a, b: a + b * d, [0.0, -0.05]),
        "logarithmic": (lambda d, a, b: a - b * np.log(d), [0.0, 1.0]),
        "exponential": (lambda d, a, b, c: a + b * np.exp(-c * d), [-5.0, 5.0, 0.05]),
        "inverse": (lambda d, a, b, c: a + b / (d + c), [-5.0, 5.0, 1.0]),
        "power_law": (lambda d, a, b, c: a - b * np.power(d, c), [1.0, 1.0, 0.25]),
    }

    out = {}
    for name, (fn, p0) in families.items():
        try:
            bounds = (-np.inf, np.inf)
            if name == "exponential":
                bounds = ([-100, -100, 1e-5], [100, 100, 10.0])
            elif name == "inverse":
                bounds = ([-100, -100, -0.9], [100, 100, 100.0])
            elif name == "power_law":
                bounds = ([-100, -100, 1e-4], [100, 100, 5.0])
            popt, _ = optimize.curve_fit(fn, d_tr, y_tr, p0=p0, bounds=bounds, maxfev=20000)
            pred_tr = fn(d_tr, *popt)
            pred_te = fn(d_te, *popt)
            out[name] = {
                "params": [round(float(x), 7) for x in popt],
                "train_rmse_d1_64": float(np.sqrt(np.mean((pred_tr - y_tr) ** 2))),
                "train_max_abs_err": float(np.max(np.abs(pred_tr - y_tr))),
                "heldout_rmse_d65_127": float(np.sqrt(np.mean((pred_te - y_te) ** 2))),
                "heldout_max_abs_err": float(np.max(np.abs(pred_te - y_te))),
            }
        except Exception as exc:
            out[name] = {"error": str(exc)}

    # Check special d=0 handling (compare d=0 vs d=2)
    out["d0_value"] = float(vals[0])
    out["d1_value"] = float(vals[1])
    out["d2_value"] = float(vals[2])
    out["d0_minus_d2_abs_err"] = float(abs(vals[0] - vals[2]))
    return out


class VariantDaughter:
    """Runtime hook wrapper over read-only Daughter weights for Variants A–F (zero weight mutation)."""

    def __init__(self, base_model, device: torch.device) -> None:
        self.W = {k: v.to(device=device, dtype=torch.float32) for k, v in base_model.W.items()}
        self.c = base_model.c
        self.embed = base_model.embed.to(device=device, dtype=torch.float32)
        self.unembed = base_model.unembed.to(device=device, dtype=torch.float32)
        self.device = device

    def _scores(self, x: torch.Tensor, name: str, index: int, variant: str) -> torch.Tensor:
        T = x.shape[1]
        D = self.c["width"]
        half = D // 2
        q = x @ self.W[name + ".q"].T
        k = x @ self.W[name + ".k"].T

        # Variant B & C disable split-key shift
        if variant not in ("B_no_shift", "C_no_pos_no_shift"):
            k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)

        is_ptr = name == "pointer"
        tril = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        if is_ptr:
            if variant == "F_no_ptr_pos":
                pos = torch.full((T, T), 0.7, dtype=x.dtype, device=self.device)
            elif variant == "F0_ptr_pos_zero":
                pos = torch.zeros((T, T), dtype=x.dtype, device=self.device)
            else:
                pos = self.W["position.2"][:T, :T]
        else:
            if variant in ("A_no_pos", "C_no_pos_no_shift"):
                pos = torch.zeros((T, T), dtype=x.dtype, device=self.device)
            elif variant == "D_swap_heads":
                swapped = 1 - index
                pos = self.W[f"position.{swapped}"][:T, :T]
            elif variant == "E_equalize_heads":
                pos = 0.5 * (self.W["position.0"][:T, :T] + self.W["position.1"][:T, :T])
            else:
                pos = self.W[f"position.{index}"][:T, :T]

        s = (q @ k.transpose(1, 2)) / math.sqrt(D) + pos
        return s.masked_fill(~tril, float("-inf"))

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, variant: str = "baseline") -> dict[str, torch.Tensor]:
        T = ids.shape[1]
        x = self.embed[ids]
        attns = {}
        for l in range(self.c["layers"]):
            h = dmod.rms_norm(x)
            add = torch.zeros_like(x)
            for i in range(self.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = self._scores(h, n, i, variant).softmax(dim=-1)
                attns[f"L{l}H{i}"] = a
                add = add + (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
            x = x + add
            act = (dmod.rms_norm(x) @ self.W[f"layers.{l}.first"].T).relu()
            x = x + act @ self.W[f"layers.{l}.second"].T

        x_norm = dmod.rms_norm(x)
        logits = x_norm @ self.unembed.T + self.W["bias"][:T]
        ptr_s = self._scores(x_norm, "pointer", 2, variant)
        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        log_probs = (p_vocab + copied).clamp(min=1e-30).log()
        return {"log_probs": log_probs, "copy": p_copy, "attns": attns}


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 10301) -> dict[str, float]:
    diff64 = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff64.shape[0], size=(n_boot, diff64.shape[0]))
    means = diff64[idx].mean(axis=1)
    w_stat, p_val = stats.wilcoxon(diff64) if np.any(diff64 != 0) else (0.0, 1.0)
    return {
        "mean_diff": float(np.mean(diff64)),
        "median_diff": float(np.median(diff64)),
        "std_diff": float(np.std(diff64)),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wilcoxon_p": float(p_val),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3.1 Fit competing mathematical families on d=1..64, test held-out on d=65..127
    print("3.1 Fitting 5 mathematical families on d=1..64 and evaluating held-out d=65..127...")
    pos_fits = {}
    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        for k in ("position.0", "position.1", "position.2"):
            mat = f.get_tensor(k).astype(np.float64)
            # Extract lower-triangle diagonals d=0..127
            diags = np.array([np.diag(mat, k=-d)[0] for d in range(128)], dtype=np.float64)
            spread = float(max(np.diag(mat, k=-d).max() - np.diag(mat, k=-d).min() for d in range(128)))
            pos_fits[k] = {
                "toeplitz_max_diag_spread": spread,
                "families": fit_competing_families(diags),
                "curve_d0_to_32": [round(float(x), 5) for x in diags[:33]],
            }

    # 3.2 Run all controlled variants (Baseline + A..F) on RTX 5090
    print("3.2 Evaluating Baseline + Variants A..F across held-out poems, order-swapped, & repetitive sets...")
    base_m = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float32)
    vm = VariantDaughter(base_m, device)

    poems = json.loads((RESULTS_DIR / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_t = torch.tensor(poems, dtype=torch.long, device=device)  # [1000, 48]

    # Create paired word-order-shuffled copies (preserving pos 0 '~', shuffling positions 1..47)
    rng = np.random.default_rng(10300)
    shuf_list = []
    for seq in poems:
        body = list(seq[1:])
        rng.shuffle(body)
        shuf_list.append([seq[0]] + body)
    shuf_t = torch.tensor(shuf_list, dtype=torch.long, device=device)

    # Create 1,000 repetitive refrain prompts (length 32: ~ A B C D . A B C D . A B C D . A B C D)
    rep_list = []
    for _ in range(1000):
        # 5-char motif from frequent content tokens (id 3..180) + period (id=2)
        motif = rng.integers(3, 180, size=5).tolist() + [2]
        seq = ([0] + motif * 6)[:32]
        rep_list.append(seq)
    rep_t = torch.tensor(rep_list, dtype=torch.long, device=device)

    variants = [
        "baseline",
        "A_no_pos",
        "B_no_shift",
        "C_no_pos_no_shift",
        "D_swap_heads",
        "E_equalize_heads",
        "F_no_ptr_pos",
        "F0_ptr_pos_zero",
    ]

    # Precompute distance matrix for mean attention distance
    def eval_variant(vname: str, base_lp_poems: torch.Tensor | None = None) -> tuple[dict, np.ndarray, np.ndarray, torch.Tensor]:
        nll_per_poem = []
        shuf_nll_per_poem = []
        kl_per_poem = []
        ent_per_poem = []
        copy_per_poem = []
        attn_dist_acc = {h: [] for h in ("L0H0", "L0H1", "L1H0", "L1H1", "Pointer")}
        all_lp_list = []

        T = poems_t.shape[1]
        idx_t = torch.arange(T, device=device)
        dist_mat = (idx_t[:, None] - idx_t[None, :]).clamp(min=0).float()

        bs = 200
        for i in range(0, poems_t.shape[0], bs):
            x = poems_t[i : i + bs]
            xs = shuf_t[i : i + bs]
            out = vm.forward(x, vname)
            outs = vm.forward(xs, vname)
            lp = out["log_probs"]  # [B, T, V]
            if base_lp_poems is None:
                all_lp_list.append(lp.cpu())
            else:
                blp = base_lp_poems[i : i + bs].to(device)
                bp = blp.exp()
                kl = (bp * (blp - lp)).sum(dim=-1).clamp(min=0.0).mean(dim=-1)
                kl_per_poem.append(kl.cpu().numpy())

            # Next-token NLL (predicting t=1..T-1 from t=0..T-2)
            tgt = x[:, 1:]
            nll = -lp[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            nll_per_poem.append(nll.cpu().numpy())

            tgts = xs[:, 1:]
            nlls = -outs["log_probs"][:, :-1, :].gather(-1, tgts.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            shuf_nll_per_poem.append(nlls.cpu().numpy())

            p = lp.exp()
            ent = -(p * (lp / math.log(2.0))).sum(dim=-1).mean(dim=-1)
            ent_per_poem.append(ent.cpu().numpy())

            cm = out["copy"].sum(dim=-1).mean(dim=-1)
            copy_per_poem.append(cm.cpu().numpy())

            for hname, amat in out["attns"].items():
                md = (amat * dist_mat[None, :, :]).sum(dim=-1).mean(dim=-1)
                attn_dist_acc[hname].append(md.cpu().numpy())
            # Pointer normalized attention distance
            cp_sum = out["copy"].sum(dim=-1, keepdim=True).clamp(min=1e-9)
            cp_norm = out["copy"] / cp_sum
            ptr_md = (cp_norm * dist_mat[None, :, :]).sum(dim=-1).mean(dim=-1)
            attn_dist_acc["Pointer"].append(ptr_md.cpu().numpy())

        # Evaluate repetitive phrase completion (predicting second half t=16..31 given first half)
        rep_nlls = []
        rep_copy = []
        for i in range(0, rep_t.shape[0], bs):
            xr = rep_t[i : i + bs]
            outr = vm.forward(xr, vname)
            lpr = outr["log_probs"][:, 15:-1, :]
            tgtr = xr[:, 16:]
            rnll = -lpr.gather(-1, tgtr.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            rep_nlls.append(rnll.cpu().numpy())
            rep_copy.append(outr["copy"][:, 15:-1, :].sum(dim=-1).mean(dim=-1).cpu().numpy())

        nll_arr = np.concatenate(nll_per_poem)
        shuf_arr = np.concatenate(shuf_nll_per_poem)
        order_sens = shuf_arr - nll_arr  # higher = stronger preference for true word order
        rep_arr = np.concatenate(rep_nlls)

        summary = {
            "poem_nll_mean": float(np.mean(nll_arr)),
            "poem_nll_std": float(np.std(nll_arr)),
            "shuffled_nll_mean": float(np.mean(shuf_arr)),
            "order_sensitivity_delta_nll": float(np.mean(order_sens)),
            "order_sensitivity_std": float(np.std(order_sens)),
            "repetitive_completion_nll_mean": float(np.mean(rep_arr)),
            "repetitive_copy_mass_mean": float(np.mean(np.concatenate(rep_copy))),
            "entropy_bits_mean": float(np.mean(np.concatenate(ent_per_poem))),
            "poem_copy_mass_mean": float(np.mean(np.concatenate(copy_per_poem))),
            "mean_attention_distance": {h: round(float(np.mean(np.concatenate(v))), 3) for h, v in attn_dist_acc.items()},
        }
        if kl_per_poem:
            summary["kl_vs_baseline_mean"] = float(np.mean(np.concatenate(kl_per_poem)))
        saved_lp = torch.cat(all_lp_list, dim=0) if all_lp_list else torch.empty(0)
        return summary, nll_arr, order_sens, saved_lp

    base_summary, base_nll, base_ord, base_lp = eval_variant("baseline")
    variant_results = {"baseline": base_summary}
    paired_stats = {}

    for vname in variants[1:]:
        vs, vnll, vord, _ = eval_variant(vname, base_lp_poems=base_lp)
        variant_results[vname] = vs
        paired_stats[vname] = {
            "delta_poem_nll_vs_baseline": paired_bootstrap_ci(vnll - base_nll),
            "delta_order_sensitivity_vs_baseline": paired_bootstrap_ci(vord - base_ord),
        }

    out = {
        "phase": 3,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "position_function_fits": pos_fits,
        "behavioral_variants": variant_results,
        "paired_intervention_stats": paired_stats,
    }
    (RESULTS_DIR / "phase3_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Phase 3 complete in {out['elapsed_sec']}s")
    for k, pf in pos_fits.items():
        logf = pf["families"]["logarithmic"]
        linf = pf["families"]["linear"]
        print(f"  {k}: log heldout_max={logf['heldout_max_abs_err']:.2e} params={logf['params']} | linear heldout_rmse={linf['heldout_rmse_d65_127']:.4f}")
    for vn, vr in variant_results.items():
        print(f"  [{vn:18s}] poem_nll={vr['poem_nll_mean']:.3f} order_sens={vr['order_sensitivity_delta_nll']:+.3f} rep_nll={vr['repetitive_completion_nll_mean']:.3f} copy={vr['poem_copy_mass_mean']:.3f}")


if __name__ == "__main__":
    main()
