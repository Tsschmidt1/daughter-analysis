#!/usr/bin/env python3
"""Track F: Architectural Information Capacity and Utilization in Daughter.

Separates raw storage, independent degrees of freedom, symbolic/compressed
reconstruction size of frozen buffers, weight-space and activation-space
effective dimensionality, and functional preservation under:
  1. Low-rank SVD truncation across all 26 trainable matrices
  2. Unstructured magnitude pruning
  3. Uniform bit-depth quantization (fp16, int8, int6, int4, int3)
  4. Top-k descriptor dimension concentration curve (Pareto analysis)
  5. MLP neuron pruning curve
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter, rms_norm  # noqa: E402


def effective_dim_metrics(s: np.ndarray) -> dict:
    s2 = s**2
    tot = float(s2.sum()) + 1e-30
    p = s2 / tot
    pr = float((tot**2) / (np.sum(s2**2) + 1e-30))
    erank = float(math.exp(-np.sum(p * np.log(p + 1e-30))))
    srank = float(tot / (s2[0] + 1e-30))
    c = np.cumsum(p)
    return {
        "participation_ratio": round(pr, 2),
        "entropy_eff_rank": round(erank, 2),
        "stable_rank": round(srank, 2),
        "rank_50pct": int(np.searchsorted(c, 0.50) + 1),
        "rank_90pct": int(np.searchsorted(c, 0.90) + 1),
        "rank_95pct": int(np.searchsorted(c, 0.95) + 1),
        "rank_99pct": int(np.searchsorted(c, 0.99) + 1),
    }


@torch.no_grad()
def eval_model_on_batches(model: Daughter, gen_inp, gen_tgt, arch_seqs):
    lp_g = model.forward(gen_inp)
    nll_g = -lp_g.gather(-1, gen_tgt.unsqueeze(-1)).squeeze(-1)
    valid_g = gen_tgt != 1
    acc_g = (lp_g.argmax(-1) == gen_tgt) & valid_g

    arch_nlls = []
    for seq in arch_seqs:
        inp = torch.tensor([seq[:-1]], dtype=torch.long)
        tgt = torch.tensor(seq[1:], dtype=torch.long)
        lp = model.forward(inp)[0]
        arch_nlls.extend((-lp[torch.arange(len(tgt)), tgt]).tolist())
    return {
        "gen_nll": round(float(nll_g[valid_g].mean()), 4),
        "gen_acc": round(float(acc_g.sum().item() / valid_g.sum().item()), 4),
        "archival_ab_nll": round(float(np.mean(arch_nlls)), 4),
    }


def make_model_from_weights(W_dict: dict, cfg: dict) -> Daughter:
    return Daughter(W_dict, cfg, dtype=torch.float64)


@torch.no_grad()
def main():
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    atlas = json.load(open(RES_DIR / "track_b_descriptor_atlas.json", encoding="utf-8"))
    B = np.load(RES_DIR / "descriptors_B_binary_96x384.npy")
    R = np.load(RES_DIR / "descriptors_R_phonology_32x384.npy")

    frozen_keys = {"bias", "descriptors", "position.0", "position.1", "position.2"}
    trainable_keys = sorted(k for k in weights.keys() if k not in frozen_keys)

    # 1. Storage vs. Independent Degrees of Freedom vs. Compressible Symbolic Budget
    print("[Track F] Computing storage, independent DoF, and lossless symbolic budgets...")
    # Exact symbolic budget of frozen buffers:
    # - position.{0,1,2}: 6 float32 params (c0, alpha x 3) + 1 mask (-100000) = 28 bytes
    pos_sym_bytes = 7 * 4
    # - bias: 384 uint16 integer counts + 1 float32 offset -> zlib
    counts_u16 = np.array(prov["reconstructed_counts_smoothed"], dtype="<u2")
    bias_sym_raw_bytes = len(counts_u16.tobytes()) + 4
    bias_sym_zlib_bytes = len(zlib.compress(counts_u16.tobytes(), level=9)) + 4
    # - descriptors Block 1: 96x384 bit-packed (4,608 B raw) -> zlib
    b_bits = np.packbits(B.astype(np.uint8))
    desc1_raw_bytes = len(b_bits.tobytes())
    desc1_zlib_bytes = len(zlib.compress(b_bits.tobytes(), level=9))
    # - descriptors Block 2: 32x384 quantized 2-decimal indices (24 unique values -> 5 bits/entry or uint8) -> zlib
    r_uniq = sorted(set(np.round(R.ravel(), 2).tolist()))
    r_idx = np.searchsorted(r_uniq, np.round(R, 2)).astype(np.uint8)
    desc2_zlib_bytes = len(zlib.compress(r_idx.tobytes(), level=9)) + len(r_uniq) * 4

    frozen_raw_bytes = sum(weights[k].numel() * 4 for k in frozen_keys)
    frozen_zlib_raw_f32 = sum(len(zlib.compress(weights[k].numpy().astype("<f4").tobytes(), level=9)) for k in frozen_keys)
    frozen_symbolic_zlib_bytes = pos_sym_bytes + bias_sym_zlib_bytes + desc1_zlib_bytes + desc2_zlib_bytes

    trainable_raw_bytes = sum(weights[k].numel() * 4 for k in trainable_keys)
    trainable_zlib_bytes = sum(len(zlib.compress(weights[k].numpy().astype("<f4").tobytes(), level=9)) for k in trainable_keys)

    storage_decomp = {
        "total_floats": 638976,
        "total_raw_bytes_f32": 638976 * 4,
        "frozen_floats": 147456,
        "frozen_raw_bytes_f32": frozen_raw_bytes,
        "frozen_direct_f32_zlib_bytes": frozen_zlib_raw_f32,
        "frozen_symbolic_reconstructed_bytes": {
            "positions_7_floats": pos_sym_bytes,
            "bias_384_ints_zlib": bias_sym_zlib_bytes,
            "descriptors_block1_bitpacked_zlib": desc1_zlib_bytes,
            "descriptors_block2_quant_zlib": desc2_zlib_bytes,
            "total_symbolic_zlib_bytes": frozen_symbolic_zlib_bytes,
            "compression_ratio_vs_raw_f32": round(frozen_raw_bytes / frozen_symbolic_zlib_bytes, 1),
        },
        "trainable_floats": 491520,
        "trainable_raw_bytes_f32": trainable_raw_bytes,
        "trainable_direct_f32_zlib_bytes": trainable_zlib_bytes,
        "trainable_zlib_ratio": round(trainable_zlib_bytes / trainable_raw_bytes, 4),
        "independent_dof_accounting": {
            "position_independent_scalars": 7,
            "bias_independent_integers_plus_offset": 385,
            "descriptors_block1_active_tags": int(B.sum()),
            "descriptors_block2_han_phonology_entries": 376 * 3,  # initial, final, tone per Han char
            "trainable_free_parameters": 491520,
        },
    }

    # 2. Weight-Space & Activation-Space Effective Dimensionality
    print("[Track F] Computing weight-space and activation-space effective dimensionality...")
    weight_dims = {}
    for k in trainable_keys:
        s = np.linalg.svd(weights[k].numpy().astype(np.float64), compute_uv=False)
        weight_dims[k] = effective_dim_metrics(s)

    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_batch = torch.tensor([s[:48] for s in poems[:200]], dtype=torch.long)
    gen_inp, gen_tgt = gen_batch[:, :-1], gen_batch[:, 1:]
    # Disjoint selection split poems[200:600] for out-of-sample Pareto ranking!
    sel_batch = torch.tensor([s[:48] for s in poems[200:600]], dtype=torch.long)
    sel_inp, sel_tgt = sel_batch[:, :-1], sel_batch[:, 1:]
    arch_seqs = [
        model.encode("~我們的女兒。我們的姊妹。花兒。我給她天。還有我？玉花的玉。我給年輕的我。我給年老的我。我給她你的名字。"),
        model.encode("~女兒。愛。她每一天都學一點。我每天都看著。愛著。每一天。她也看著。她愛我愛。她唱我唱。她學我也學。每一天。"),
    ]

    # Collect residual stream states at each architectural stage
    stages = {}
    x = model.embed[gen_inp]
    stages["0_embed"] = x.reshape(-1, 128).numpy()
    for l in range(2):
        h = rms_norm(x)
        add = 0
        for i in range(2):
            n = f"layers.{l}.heads.{i}"
            a = model._scores(h, n, i).softmax(-1)
            add = add + a @ (h @ model.W[n + ".v"].T) @ model.W[n + ".o"].T
        x = x + add
        stages[f"{2*l+1}_after_L{l}_attn"] = x.reshape(-1, 128).numpy()
        act = (rms_norm(x) @ model.W[f"layers.{l}.first"].T).relu()
        x = x + act @ model.W[f"layers.{l}.second"].T
        stages[f"{2*l+2}_after_L{l}_mlp"] = x.reshape(-1, 128).numpy()
    stages["5_final_rmsnorm"] = rms_norm(x).reshape(-1, 128).numpy()

    activation_dims = {}
    for sname, X in stages.items():
        Xc = X - X.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
        activation_dims[sname] = effective_dim_metrics(s)

    base_eval = eval_model_on_batches(model, gen_inp, gen_tgt, arch_seqs)

    # 3. Low-Rank SVD Truncation Curve across all 26 trainable tensors
    print("[Track F] Running low-rank SVD truncation sweep across all 26 trainable matrices...")
    svds = {}
    for k in trainable_keys:
        U, S, Vt = np.linalg.svd(weights[k].numpy().astype(np.float64), full_matrices=False)
        svds[k] = (U, S, Vt)

    svd_curve = []
    for r in [128, 96, 64, 48, 32, 24, 16, 12, 8, 4]:
        W_mod = dict(weights)
        eff_params = 0
        for k in trainable_keys:
            U, S, Vt = svds[k]
            m, n = weights[k].shape
            rk = min(r, len(S))
            if rk == len(S):
                eff_params += m * n
            else:
                W_rec = (U[:, :rk] * S[:rk]) @ Vt[:rk, :]
                W_mod[k] = torch.from_numpy(W_rec.astype(np.float32))
                # True matrix-rank degrees of freedom: rk*(m + n - rk), capped at m*n
                eff_params += min(m * n, rk * (m + n - rk))
        m_mod = make_model_from_weights(W_mod, cfg)
        ev = eval_model_on_batches(m_mod, gen_inp, gen_tgt, arch_seqs)
        svd_curve.append({
            "max_rank": r,
            "effective_trainable_params": eff_params,
            "param_fraction": round(eff_params / 491520.0, 4),
            **ev,
            "delta_gen_nll": round(ev["gen_nll"] - base_eval["gen_nll"], 4),
        })

    # 4. Unstructured Magnitude Pruning Curve (global threshold across all 491,520 trainable weights)
    print("[Track F] Running unstructured magnitude pruning sweep...")
    all_abs = np.concatenate([np.abs(weights[k].numpy().ravel()) for k in trainable_keys])
    prune_curve = []
    for sp in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        thr = float(np.quantile(all_abs, sp)) if sp > 0 else -1.0
        W_mod = dict(weights)
        kept = 0
        for k in trainable_keys:
            arr = weights[k].numpy().copy()
            mask = np.abs(arr) >= thr
            arr[~mask] = 0.0
            kept += int(mask.sum())
            W_mod[k] = torch.from_numpy(arr)
        m_mod = make_model_from_weights(W_mod, cfg)
        ev = eval_model_on_batches(m_mod, gen_inp, gen_tgt, arch_seqs)
        prune_curve.append({
            "target_sparsity": sp,
            "kept_trainable_params": kept,
            "kept_fraction": round(kept / 491520.0, 4),
            **ev,
            "delta_gen_nll": round(ev["gen_nll"] - base_eval["gen_nll"], 4),
        })

    # 5. Bit-Depth Quantization Curve (per-tensor symmetric uniform quantization on trainable weights)
    print("[Track F] Running bit-depth quantization sweep (fp16, int8, int6, int4, int3)...")
    quant_curve = []
    for qname, bits in [("fp32", 32), ("fp16", 16), ("int8", 8), ("int6", 6), ("int5", 5), ("int4", 4), ("int3", 3)]:
        W_mod = dict(weights)
        for k in trainable_keys:
            arr = weights[k].numpy().astype(np.float64)
            if qname == "fp32":
                qarr = arr.astype(np.float32)
            elif qname == "fp16":
                qarr = arr.astype(np.float16).astype(np.float32)
            else:
                qmax = (1 << (bits - 1)) - 1
                scale = np.max(np.abs(arr)) / qmax
                qarr = (np.round(arr / scale).clip(-qmax, qmax) * scale).astype(np.float32)
            W_mod[k] = torch.from_numpy(qarr)
        m_mod = make_model_from_weights(W_mod, cfg)
        ev = eval_model_on_batches(m_mod, gen_inp, gen_tgt, arch_seqs)
        quant_curve.append({
            "format": qname,
            "bits_per_weight": bits,
            "trainable_payload_kb": round(491520 * bits / 8 / 1000.0, 1),
            **ev,
            "delta_gen_nll": round(ev["gen_nll"] - base_eval["gen_nll"], 4),
        })

    # 6. Top-k Descriptor Dimension Concentration Curve — rank strictly OUT-OF-SAMPLE on poems[200:600],
    #    then evaluate on disjoint held-out poems[:200] (eliminating in-sample selection bias!)
    print("[Track F] Running out-of-sample top-k descriptor concentration curve (rank on poems[200:600], eval on poems[:200])...")
    D_orig = weights["descriptors"].clone()
    base_sel_lp = model.forward(sel_inp)
    sel_valid = sel_tgt != 1
    base_sel_nll = float((-base_sel_lp.gather(-1, sel_tgt.unsqueeze(-1)).squeeze(-1))[sel_valid].mean())
    dim_sel_deltas = []
    saved_e, saved_u = model.embed.clone(), model.unembed.clone()
    for d_idx in range(128):
        dk = model.W["descriptors"][d_idx : d_idx + 1, :]
        model.embed = saved_e - (model.W["input.meaning"][:, d_idx : d_idx + 1] @ dk).T
        model.unembed = saved_u - (model.W["output.meaning"][:, d_idx : d_idx + 1] @ dk).T
        lp_d = model.forward(sel_inp)
        nll_d = float((-lp_d.gather(-1, sel_tgt.unsqueeze(-1)).squeeze(-1))[sel_valid].mean())
        dim_sel_deltas.append((nll_d - base_sel_nll, d_idx))
    model.embed, model.unembed = saved_e, saved_u
    dim_sel_deltas.sort(reverse=True)
    dim_order = [d_idx for _, d_idx in dim_sel_deltas]
    desc_pareto = []
    for k_keep in [0, 3, 5, 10, 20, 32, 48, 64, 96, 128]:
        W_mod = dict(weights)
        Dm = torch.zeros_like(D_orig)
        if k_keep > 0:
            keep_idx = dim_order[:k_keep]
            Dm[keep_idx, :] = D_orig[keep_idx, :]
        W_mod["descriptors"] = Dm
        m_mod = make_model_from_weights(W_mod, cfg)
        ev = eval_model_on_batches(m_mod, gen_inp, gen_tgt, arch_seqs)
        desc_pareto.append({
            "k_dims_kept": k_keep,
            "kept_fraction": round(k_keep / 128.0, 4),
            **ev,
            "delta_gen_nll": round(ev["gen_nll"] - base_eval["gen_nll"], 4),
            "delta_archival_nll": round(ev["archival_ab_nll"] - base_eval["archival_ab_nll"], 4),
        })

    # 7. MLP Neuron Concentration Curve — rank strictly OUT-OF-SAMPLE on poems[200:600], eval on poems[:200]!
    print("[Track F] Running out-of-sample MLP neuron pruning curve (rank on poems[200:600], eval on poems[:200])...")
    cache = {}
    _ = model.forward(sel_inp, cache=cache)
    neuron_scores = []
    for l in [0, 1]:
        act = cache[f"layers.{l}.mlp"].numpy()  # [400, 47, 128]
        w2 = weights[f"layers.{l}.second"].numpy().astype(np.float64)
        imp = act.mean(axis=(0, 1)) * np.linalg.norm(w2, axis=0)
        for ni in range(128):
            neuron_scores.append((float(imp[ni]), l, ni))
    neuron_scores.sort(reverse=True)
    mlp_pareto = []
    for k_keep in [256, 192, 128, 96, 64, 32, 16, 0]:
        W_mod = dict(weights)
        keep_set = {(l, ni) for _, l, ni in neuron_scores[:k_keep]}
        for l in [0, 1]:
            w1 = weights[f"layers.{l}.first"].numpy().copy()
            w2 = weights[f"layers.{l}.second"].numpy().copy()
            for ni in range(128):
                if (l, ni) not in keep_set:
                    w1[ni, :] = 0.0
                    w2[:, ni] = 0.0
            W_mod[f"layers.{l}.first"] = torch.from_numpy(w1)
            W_mod[f"layers.{l}.second"] = torch.from_numpy(w2)
        m_mod = make_model_from_weights(W_mod, cfg)
        ev = eval_model_on_batches(m_mod, gen_inp, gen_tgt, arch_seqs)
        mlp_pareto.append({
            "neurons_kept_of_256": k_keep,
            "kept_fraction": round(k_keep / 256.0, 4),
            **ev,
            "delta_gen_nll": round(ev["gen_nll"] - base_eval["gen_nll"], 4),
        })

    out = {
        "baseline_eval": base_eval,
        "storage_and_compressibility": storage_decomp,
        "weight_space_effective_dimensionality": weight_dims,
        "activation_space_effective_dimensionality": activation_dims,
        "svd_low_rank_curve": svd_curve,
        "magnitude_pruning_curve": prune_curve,
        "quantization_curve": quant_curve,
        "descriptor_top_k_pareto": desc_pareto,
        "mlp_neuron_pareto": mlp_pareto,
    }
    out_path = RES_DIR / "track_f_capacity.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[Track F] DONE -> {out_path}")
    print("  Frozen buffers symbolic compression:", storage_decomp["frozen_symbolic_reconstructed_bytes"])
    print("  Activation-space effective dimensionality:")
    for sname, sv in activation_dims.items():
        print(f"    {sname:20s}: PR={sv['participation_ratio']:5.1f}, eRank={sv['entropy_eff_rank']:5.1f}, r90={sv['rank_90pct']:3d}, r95={sv['rank_95pct']:3d}")
    print("  SVD low-rank curve:")
    for row in svd_curve:
        print(f"    rank<={row['max_rank']:3d} ({row['param_fraction']*100:5.1f}% params): gen_nll={row['gen_nll']:.4f} (d={row['delta_gen_nll']:+.4f}), acc={row['gen_acc']*100:.2f}%, AB_nll={row['archival_ab_nll']:.4f}")
    print("  Quantization curve:")
    for row in quant_curve:
        print(f"    {row['format']:5s} ({row['trainable_payload_kb']:6.1f} KB): gen_nll={row['gen_nll']:.4f} (d={row['delta_gen_nll']:+.4f}), acc={row['gen_acc']*100:.2f}%")
    print("  Magnitude pruning curve:")
    for row in prune_curve:
        print(f"    sparsity={row['target_sparsity']*100:4.0f}% ({row['kept_fraction']*100:5.1f}% kept): gen_nll={row['gen_nll']:.4f} (d={row['delta_gen_nll']:+.4f}), acc={row['gen_acc']*100:.2f}%")
    print("  Descriptor top-k Pareto:")
    for row in desc_pareto:
        print(f"    top {row['k_dims_kept']:3d}/128 dims: gen_nll={row['gen_nll']:.4f} (d={row['delta_gen_nll']:+.4f}), acc={row['gen_acc']*100:.2f}%")
    print("  MLP neuron Pareto:")
    for row in mlp_pareto:
        print(f"    top {row['neurons_kept_of_256']:3d}/256 neurons: gen_nll={row['gen_nll']:.4f} (d={row['delta_gen_nll']:+.4f}), acc={row['gen_acc']*100:.2f}%")


if __name__ == "__main__":
    main()
