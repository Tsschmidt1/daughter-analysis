#!/usr/bin/env python3
"""Untrained-Initialization & Structural-Prior Ablation Study on Daughter (EIM-1).

Tests how much of Daughter's L0H0 -> L1H0 compensation, QK routing shift,
RMSNorm-controlled compensation, {0,1,127} descriptor dependency, punctuation
AUROC, and clause-length sensitivity emerges at random initialization from
frozen structural priors (descriptors, positional curves, split-key attention,
unigram bias) versus requiring gradient training.

Variants:
  Trained weights:
    A    — Original Daughter (Trained, Orig Desc, Orig Pos, Orig Bias)           [n=1]
    A_C  — Trained, Shuffled Descriptors, Orig Pos, Orig Bias                    [n=20 perms]
    A_D  — Trained, Orig Desc, Neutral Causal Pos, Orig Bias                     [n=1]
    A_E  — Trained, Orig Desc, Orig Pos, Uniform Bias                            [n=1]
    A_F  — Trained, Shuffled Descriptors, Neutral Causal Pos, Uniform Bias       [n=20 perms]

  Untrained (reinitialized trainable weights, per-tensor std matched to A):
    B    — Untrained Daughter (Random, Orig Desc, Orig Pos, Orig Bias)           [n=100]
    C    — No linguistic structure (Random, Shuffled Desc, Orig Pos, Orig Bias)  [n=100]
    D    — No positional spec. (Random, Orig Desc, Neutral Causal, Orig Bias)    [n=100]
    E    — No frequency prior (Random, Orig Desc, Orig Pos, Uniform Bias)        [n=100]
    F    — Minimal baseline (Random, Shuffled Desc, Neutral Causal, Uniform)     [n=100]

  Init-scale sensitivity controls on Variant B:
    B_gpt002 — Uniform N(0, 0.02^2) across all 26 trainable tensors              [n=30]
    B_xavier — Uniform N(0, 1/sqrt(128)) across all 26 trainable tensors         [n=30]

Zero training is performed. Activation reference means are recalculated from
the identical disjoint 400-poem reference split separately for every variant
and every random initialization.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import stats
from sklearn.metrics import roc_auc_score

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_KEYS = {"descriptors", "bias", "position.0", "position.1", "position.2"}


def rms_norm_with_denom(x: torch.Tensor, frozen_inv_rms: torch.Tensor = None):
    if frozen_inv_rms is not None:
        return x * frozen_inv_rms, frozen_inv_rms
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return x * inv_rms, inv_rms


def split_key_scores(h: torch.Tensor, W: dict, prefix: str, pos_mat: torch.Tensor, causal_mask: torch.Tensor):
    q = h @ W[prefix + ".q"].T
    k = h @ W[prefix + ".k"].T
    half = k.shape[-1] // 2
    k_shift = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
    T = h.shape[1]
    s = (q @ k_shift.transpose(1, 2)) / math.sqrt(h.shape[-1]) + pos_mat[:T, :T]
    return s.masked_fill(~causal_mask[:T, :T], -torch.inf)


@torch.no_grad()
def forward_instrumented(
    inp: torch.Tensor,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    l0h0_replace: torch.Tensor = None,
    l1h0_clamp_out: torch.Tensor = None,
    l1h0_clamp_attn: torch.Tensor = None,
    l1h0_clamp_v: torch.Tensor = None,
    frozen_rms: dict = None,
    return_cache: bool = False,
):
    T = inp.shape[1]
    x = embed[inp]

    # Layer 0 attention
    h0, rms0_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_a"])
    a00 = split_key_scores(h0, W, "layers.0.heads.0", W["position.0"], causal_mask).softmax(-1)
    o00 = (a00 @ (h0 @ W["layers.0.heads.0.v"].T)) @ W["layers.0.heads.0.o"].T
    o00_use = o00 if l0h0_replace is None else l0h0_replace[None, :T, :].expand_as(o00)

    a01 = split_key_scores(h0, W, "layers.0.heads.1", W["position.1"], causal_mask).softmax(-1)
    o01 = (a01 @ (h0 @ W["layers.0.heads.1.v"].T)) @ W["layers.0.heads.1.o"].T
    x = x + o00_use + o01

    # Layer 0 MLP
    h0m, rms0_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_m"])
    x = x + (h0m @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T

    # Layer 1 attention
    h1, rms1_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_a"])
    a10 = split_key_scores(h1, W, "layers.1.heads.0", W["position.0"], causal_mask).softmax(-1)
    v10 = h1 @ W["layers.1.heads.0.v"].T
    a10_use = a10 if l1h0_clamp_attn is None else l1h0_clamp_attn
    v10_use = v10 if l1h0_clamp_v is None else l1h0_clamp_v
    o10 = (a10_use @ v10_use) @ W["layers.1.heads.0.o"].T
    o10_use = o10 if l1h0_clamp_out is None else l1h0_clamp_out

    a11 = split_key_scores(h1, W, "layers.1.heads.1", W["position.1"], causal_mask).softmax(-1)
    o11 = (a11 @ (h1 @ W["layers.1.heads.1.v"].T)) @ W["layers.1.heads.1.o"].T
    x = x + o10_use + o11

    # Layer 1 MLP
    h1m, rms1_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_m"])
    x = x + (h1m @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T

    # Final RMSNorm + Joint Softmax (Vocab + Pointer)
    xf, rms_f = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms_f"])
    logits = xf @ unembed.T + W["bias"][:T]
    ptr_scores = split_key_scores(xf, W, "pointer", W["position.2"], causal_mask)
    both = torch.cat([logits, ptr_scores], dim=-1).softmax(-1)
    p, copy = both[..., :384], both[..., 384:]
    copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
    lp = (p + copied).clamp_min(1e-30).log()

    if return_cache:
        cache = {
            "o00": o00,
            "o10": o10,
            "a10": a10,
            "v10": v10,
            "rms": {
                "rms0_a": rms0_a,
                "rms0_m": rms0_m,
                "rms1_a": rms1_a,
                "rms1_m": rms1_m,
                "rms_f": rms_f,
            },
        }
        return lp, cache
    return lp


def fast_auroc(y_true_bool: torch.Tensor, scores: torch.Tensor) -> float:
    """Exact AUROC via Mann-Whitney rank sum (matches sklearn roc_auc_score)."""
    y = y_true_bool.detach().cpu().numpy().astype(np.int32)
    s = scores.detach().cpu().numpy().astype(np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


@torch.no_grad()
def evaluate_core_compensation(
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    ref_inp: torch.Tensor,
    eval_inp: torch.Tensor,
    eval_tgt: torch.Tensor,
    punct_ids_t: torch.Tensor,
    compute_rms_frozen: bool = True,
    compute_ov: bool = True,
):
    # 1. Recalculate activation reference mean separately for this model/init
    _, ref_cache = forward_instrumented(ref_inp, W, embed, unembed, causal_mask, return_cache=True)
    mean_o00 = ref_cache["o00"].mean(dim=0)  # [T, 128]

    # 2. Clean pass on eval
    lp_cln, cln = forward_instrumented(eval_inp, W, embed, unembed, causal_mask, return_cache=True)

    # 3. L0H0 mean-ablated, L1H0 free
    lp_free, free_c = forward_instrumented(
        eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, return_cache=True
    )

    # 4. L0H0 mean-ablated, L1H0 clamped (full AV)
    lp_cav = forward_instrumented(
        eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, l1h0_clamp_out=cln["o10"]
    )

    # 5. L0H0 mean-ablated, L1H0 QK-clamped (attention A clamped, V free)
    lp_ca = forward_instrumented(
        eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, l1h0_clamp_attn=cln["a10"]
    )

    T = eval_tgt.shape[1]
    valid = eval_tgt != 1
    valid[:, 0] = False  # t >= 1 so d=1 always exists
    is_punct = (eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid
    is_nonp = valid & (~is_punct)

    def nll_of(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nll_cln = nll_of(lp_cln)
    nll_free = nll_of(lp_free)
    nll_cav = nll_of(lp_cav)
    nll_ca = nll_of(lp_ca)

    # Baseline predictive metrics
    pred_top1 = lp_cln.argmax(dim=-1)
    baseline_acc = float((pred_top1[valid] == eval_tgt[valid]).float().mean().item())
    baseline_nll_all = float(nll_cln[valid].mean().item())
    baseline_nll_punct = float(nll_cln[is_punct].mean().item())

    # Punctuation mass & AUROC
    pp_cln = lp_cln.exp().index_select(-1, punct_ids_t).sum(dim=-1)
    pp_free = lp_free.exp().index_select(-1, punct_ids_t).sum(dim=-1)
    pp_cav = lp_cav.exp().index_select(-1, punct_ids_t).sum(dim=-1)

    auroc_cln = fast_auroc(is_punct[valid], pp_cln[valid])
    auroc_free = fast_auroc(is_punct[valid], pp_free[valid])
    auroc_cav = fast_auroc(is_punct[valid], pp_cav[valid])

    # d=1 attention weight at t >= 1
    idx_t = torch.arange(1, T, device=eval_inp.device)
    d1_cln = float(cln["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0
    d1_free = float(free_c["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0

    out = {
        "baseline_nll_all": baseline_nll_all,
        "baseline_nll_punct": baseline_nll_punct,
        "baseline_acc_top1": baseline_acc,
        "C_AV_all": float((nll_cav[valid] - nll_free[valid]).mean().item()),
        "C_AV_punct": float((nll_cav[is_punct] - nll_free[is_punct]).mean().item()),
        "C_AV_nonpunct": float((nll_cav[is_nonp] - nll_free[is_nonp]).mean().item()),
        "C_A_all": float((nll_ca[valid] - nll_free[valid]).mean().item()),
        "C_A_punct": float((nll_ca[is_punct] - nll_free[is_punct]).mean().item()),
        "d1_clean_pct": d1_cln,
        "d1_free_pct": d1_free,
        "d1_shift_pp": d1_free - d1_cln,
        "abs_d1_shift_pp": abs(d1_free - d1_cln),
        "auroc_clean": auroc_cln,
        "auroc_free": auroc_free,
        "auroc_clamped": auroc_cav,
        "auroc_lift": auroc_free - auroc_cav,
        "tp_punct_mass_shift_pp": float((pp_free[is_punct] - pp_cav[is_punct]).mean().item()) * 100.0,
        "fp_punct_mass_shift_pp": float((pp_free[is_nonp] - pp_cav[is_nonp]).mean().item()) * 100.0,
    }

    if compute_ov:
        lp_cv = forward_instrumented(
            eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, l1h0_clamp_v=cln["v10"]
        )
        nll_cv = nll_of(lp_cv)
        out["C_V_punct"] = float((nll_cv[is_punct] - nll_free[is_punct]).mean().item())

    if compute_rms_frozen:
        lp_fr_free = forward_instrumented(
            eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, frozen_rms=cln["rms"]
        )
        lp_fr_cav = forward_instrumented(
            eval_inp, W, embed, unembed, causal_mask,
            l0h0_replace=mean_o00, l1h0_clamp_out=cln["o10"], frozen_rms=cln["rms"]
        )
        lp_fr_ca = forward_instrumented(
            eval_inp, W, embed, unembed, causal_mask,
            l0h0_replace=mean_o00, l1h0_clamp_attn=cln["a10"], frozen_rms=cln["rms"]
        )
        nll_ff, nll_fcav, nll_fca = nll_of(lp_fr_free), nll_of(lp_fr_cav), nll_of(lp_fr_ca)
        out["frozen_C_AV_all"] = float((nll_fcav[valid] - nll_ff[valid]).mean().item())
        out["frozen_C_AV_punct"] = float((nll_fcav[is_punct] - nll_ff[is_punct]).mean().item())
        out["frozen_C_A_punct"] = float((nll_fca[is_punct] - nll_ff[is_punct]).mean().item())

    return out, mean_o00


@torch.no_grad()
def evaluate_single_model(
    W: dict,
    causal_mask: torch.Tensor,
    gen_ref_inp: torch.Tensor,
    gen_eval_inp: torch.Tensor,
    gen_eval_tgt: torch.Tensor,
    metered_evals: dict,
    punct_ids_t: torch.Tensor,
):
    D = W["descriptors"]
    embed = (W["input.word"] + W["input.meaning"] @ D).T
    unembed = (W["output.word"] + W["output.meaning"] @ D).T

    # 1. Core compensation, QK/OV, d=1, RMSNorm-frozen, AUROC, Baseline performance
    res, _ = evaluate_core_compensation(
        W, embed, unembed, causal_mask,
        gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t,
        compute_rms_frozen=True, compute_ov=True,
    )

    # 2. Descriptor dependency:
    # (a) Overall descriptor reliance: baseline NLL when removing W_meaning @ D from embed & unembed
    embed_no_desc = W["input.word"].T
    unembed_no_desc = W["output.word"].T
    lp_nd = forward_instrumented(gen_eval_inp, W, embed_no_desc, unembed_no_desc, causal_mask)
    valid = gen_eval_tgt != 1
    valid[:, 0] = False
    nll_nd = -lp_nd.gather(-1, gen_eval_tgt.unsqueeze(-1)).squeeze(-1)
    res["delta_nll_no_desc"] = float(nll_nd[valid].mean().item()) - res["baseline_nll_all"]

    # (b) Jianing {0, 1, 127} input-only descriptor dependency on C_A_punct and d1_shift_pp
    D_no01127 = D.clone()
    D_no01127[[0, 1, 127], :] = 0.0
    embed_no01127 = (W["input.word"] + W["input.meaning"] @ D_no01127).T
    sub01127, _ = evaluate_core_compensation(
        W, embed_no01127, unembed, causal_mask,
        gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t,
        compute_rms_frozen=False, compute_ov=False,
    )
    res["C_A_punct_no_01127"] = sub01127["C_A_punct"]
    res["d1_shift_no_01127"] = sub01127["d1_shift_pp"]
    res["desc01127_drop_C_A_punct"] = res["C_A_punct"] - sub01127["C_A_punct"]
    res["desc01127_drop_d1_pp"] = res["d1_shift_pp"] - sub01127["d1_shift_pp"]

    # 3. Clause-length sensitivity (0% <unk> meter surgery: 2-ch, 3-ch, 5-ch, 7-ch under this init's gen_ref mean)
    for clen, (m_inp, m_tgt) in metered_evals.items():
        mres, _ = evaluate_core_compensation(
            W, embed, unembed, causal_mask,
            gen_ref_inp, m_inp, m_tgt, punct_ids_t,
            compute_rms_frozen=False, compute_ov=False,
        )
        res[f"meter_{clen}ch_auroc_lift"] = mres["auroc_lift"]
        res[f"meter_{clen}ch_C_AV_punct"] = mres["C_AV_punct"]
        res[f"meter_{clen}ch_d1_shift_pp"] = mres["d1_shift_pp"]

    res["meter_contrast_2v7_auroc"] = res["meter_2ch_auroc_lift"] - res["meter_7ch_auroc_lift"]
    res["meter_contrast_2v7_C_AV_punct"] = res["meter_2ch_C_AV_punct"] - res["meter_7ch_C_AV_punct"]
    return res


def summarize_runs(runs: list) -> dict:
    keys = list(runs[0].keys())
    summary = {"n": len(runs), "metrics": {}}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        n = len(valid)
        mean = float(np.mean(valid))
        std = float(np.std(valid, ddof=1)) if n > 1 else 0.0
        se = std / math.sqrt(n) if n > 1 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        summary["metrics"][k] = {
            "mean": round(mean, 5),
            "std": round(std, 5),
            "ci95": [round(mean - t_crit * se, 5), round(mean + t_crit * se, 5)],
            "median": round(float(np.median(valid)), 5),
            "q25": round(float(np.percentile(valid, 25)), 5),
            "q75": round(float(np.percentile(valid, 75)), 5),
            "min": round(float(np.min(valid)), 5),
            "max": round(float(np.max(valid)), 5),
            "frac_positive": round(float(np.mean(valid > 0)), 4),
        }
    return summary


def build_variant_weights(
    base_W: dict,
    trainable_stds: dict,
    neutral_pos: torch.Tensor,
    uniform_bias: torch.Tensor,
    random_weights: bool,
    shuffle_desc: bool,
    use_neutral_pos: bool,
    use_uniform_bias: bool,
    gen_torch: torch.Generator,
    init_mode: str = "empirical_std",
):
    W = {}
    for k, v in base_W.items():
        if k in FROZEN_KEYS:
            W[k] = v.clone()
        else:
            if not random_weights:
                W[k] = v.clone()
            else:
                if init_mode == "empirical_std":
                    sd = trainable_stds[k]
                elif init_mode == "gpt002":
                    sd = 0.02
                elif init_mode == "xavier":
                    sd = 1.0 / math.sqrt(128.0)
                else:
                    raise ValueError(init_mode)
                W[k] = torch.randn(v.shape, generator=gen_torch, device=v.device, dtype=v.dtype) * sd

    if shuffle_desc:
        perm = torch.randperm(384, generator=gen_torch, device=W["descriptors"].device)
        W["descriptors"] = W["descriptors"][:, perm]

    if use_neutral_pos:
        W["position.0"] = neutral_pos.clone()
        W["position.1"] = neutral_pos.clone()
        W["position.2"] = neutral_pos.clone()

    if use_uniform_bias:
        W["bias"] = uniform_bias.clone()

    return W


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    print(f"Running Untrained-Init & Structural-Prior Study on {device} ({dtype})")

    # Load original weights and vocab
    raw_W = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    base_W = {k: v.to(device=device, dtype=dtype) for k, v in raw_W.items()}
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    id_map = {c: i for i, c in enumerate(vocab)}
    punct_ids = [id_map[c] for c in ["。", "，", "？", "！"]]
    punct_ids_t = torch.tensor(punct_ids, device=device, dtype=torch.long)
    non_han = {0, 1, 2, 6, 8, 17, 18, 90}

    trainable_keys = sorted(k for k in base_W if k not in FROZEN_KEYS)
    trainable_stds = {k: float(base_W[k].std(unbiased=True).item()) for k in trainable_keys}
    print(f"Loaded {len(base_W)} tensors ({len(FROZEN_KEYS)} frozen, {len(trainable_keys)} trainable).")

    # Causal mask & neutral positional bias (0 lower-tri, -100000 upper-tri)
    causal_mask = torch.ones(128, 128, device=device, dtype=torch.bool).tril()
    neutral_pos = torch.where(
        causal_mask,
        torch.zeros(128, 128, device=device, dtype=dtype),
        torch.full((128, 128), -100000.0, device=device, dtype=dtype),
    )
    uniform_bias = torch.zeros_like(base_W["bias"])

    # Identical held-out generated evaluation & disjoint reference split (matching Phase 2 Probe 4)
    gen_poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], device=device, dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], device=device, dtype=torch.long)
    gen_ref_inp = gen_ref[:, :-1]
    gen_eval_inp = gen_eval[:, :-1]
    gen_eval_tgt = gen_eval[:, 1:]

    # Strictly disjoint 0% <unk> clause-length surgery streams from poems[:200] (ZERO overlap with gen_ref = poems[200:600]!)
    flat_eval = [tid for s in gen_poems[:200] for tid in s if tid not in non_han]
    han_streams = [flat_eval[i : i + 45] for i in range(0, len(flat_eval) - 45, 45)][:150]

    metered_evals = {}
    for clen in [2, 3, 5, 7]:
        seqs = []
        for hs in han_streams:
            out = [0]
            for idx, ch in enumerate(hs):
                out.append(ch)
                if (idx + 1) % clen == 0:
                    out.append(id_map["，"] if ((idx + 1) // clen) % 2 == 1 else id_map["。"])
                if len(out) >= 48:
                    break
            if len(out) >= 48:
                seqs.append(out[:48])
        mb = torch.tensor(seqs[:150], device=device, dtype=torch.long)
        metered_evals[clen] = (mb[:, :-1], mb[:, 1:])

    # Specification of all variants
    specs = [
        # Trained-weight baseline & prior-intervention variants
        ("A_trained_original",       False, False, False, False, 1,   "empirical_std"),
        ("A_C_trained_shuf_desc",    False, True,  False, False, 20,  "empirical_std"),
        ("A_D_trained_neutral_pos",  False, False, True,  False, 1,   "empirical_std"),
        ("A_E_trained_unif_bias",    False, False, False, True,  1,   "empirical_std"),
        ("A_F_trained_minimal",      False, True,  True,  True,  20,  "empirical_std"),
        # Untrained random-init variants (N = 100 each)
        ("B_untrained_original",     True,  False, False, False, 100, "empirical_std"),
        ("C_untrained_shuf_desc",    True,  True,  False, False, 100, "empirical_std"),
        ("D_untrained_neutral_pos",  True,  False, True,  False, 100, "empirical_std"),
        ("E_untrained_unif_bias",    True,  False, False, True,  100, "empirical_std"),
        ("F_untrained_minimal",      True,  True,  True,  True,  100, "empirical_std"),
        # Init-scale sensitivity controls on Variant B (N = 30 each)
        ("B_ctrl_gpt002",            True,  False, False, False, 30,  "gpt002"),
        ("B_ctrl_xavier",            True,  False, False, False, 30,  "xavier"),
    ]

    all_summaries = {}
    all_raw = {}

    for vname, rand_w, shuf_d, neut_p, unif_b, n_runs, init_mode in specs:
        vt0 = time.time()
        runs = []
        for r_idx in range(n_runs):
            g = torch.Generator(device=device)
            g.manual_seed(10000 + r_idx)
            W = build_variant_weights(
                base_W, trainable_stds, neutral_pos, uniform_bias,
                random_weights=rand_w,
                shuffle_desc=shuf_d,
                use_neutral_pos=neut_p,
                use_uniform_bias=unif_b,
                gen_torch=g,
                init_mode=init_mode,
            )
            res = evaluate_single_model(
                W, causal_mask, gen_ref_inp, gen_eval_inp, gen_eval_tgt, metered_evals, punct_ids_t
            )
            runs.append(res)
        summ = summarize_runs(runs)
        all_summaries[vname] = summ
        all_raw[vname] = runs
        m = summ["metrics"]
        print(
            f"[{vname:25s}] n={n_runs:3d} ({time.time()-vt0:4.1f}s) | "
            f"NLL={m['baseline_nll_all']['mean']:.3f} Acc={m['baseline_acc_top1']['mean']*100:4.1f}% | "
            f"C_AV_p={m['C_AV_punct']['mean']:+.4f}±{m['C_AV_punct']['std']:.4f} "
            f"C_A_p={m['C_A_punct']['mean']:+.4f} "
            f"frz_C_AV_p={m['frozen_C_AV_punct']['mean']:+.4f} "
            f"d1={m['d1_shift_pp']['mean']:+.2f}pp "
            f"AUROC={m['auroc_lift']['mean']:+.4f} "
            f"drop01127={m['desc01127_drop_C_A_punct']['mean']:+.4f} "
            f"m2v7={m['meter_contrast_2v7_auroc']['mean']:+.4f}"
        )

    # Paired statistical tests comparing B vs C, B vs D, B vs E, B vs F (paired seeds 10000+r_idx!)
    # with BH-FDR across all 44 tests (also retaining unpaired Mann-Whitney U for reference)
    comparisons = {}
    key_metrics = [
        "baseline_nll_all", "C_AV_all", "C_AV_punct", "C_A_punct",
        "frozen_C_AV_punct", "d1_shift_pp", "abs_d1_shift_pp",
        "auroc_clean", "auroc_lift", "desc01127_drop_C_A_punct",
        "meter_contrast_2v7_auroc",
    ]
    all_wilcox_entries = []
    for other in ["C_untrained_shuf_desc", "D_untrained_neutral_pos", "E_untrained_unif_bias", "F_untrained_minimal"]:
        comp = {}
        for km in key_metrics:
            xb = np.array([r[km] for r in all_raw["B_untrained_original"]], dtype=np.float64)
            xo = np.array([r[km] for r in all_raw[other]], dtype=np.float64)
            diff = xb - xo
            if np.allclose(diff, 0.0):
                w_p = 1.0
            else:
                _, w_p = stats.wilcoxon(diff, alternative="two-sided")
            _, mw_p = stats.mannwhitneyu(xb, xo, alternative="two-sided")
            comp[km] = {
                "diff_B_minus_other": round(float(diff.mean()), 5),
                "paired_wilcoxon_p": float(w_p),
                "mann_whitney_p_unpaired_ref": float(mw_p),
            }
            all_wilcox_entries.append((f"B_vs_{other}", km, float(w_p)))
        comparisons[f"B_vs_{other}"] = comp
    # Apply BH-FDR across all 44 paired Wilcoxon tests
    p_arr = np.array([x[2] for x in all_wilcox_entries], dtype=np.float64)
    order_p = np.argsort(p_arr)
    n_p = len(p_arr)
    q_arr = np.empty(n_p, dtype=np.float64)
    prev_q = 1.0
    for idx_i in range(n_p - 1, -1, -1):
        val_q = min(prev_q, p_arr[order_p[idx_i]] * n_p / (idx_i + 1))
        q_arr[order_p[idx_i]] = val_q
        prev_q = val_q
    for (ckey, km, _), qv in zip(all_wilcox_entries, q_arr):
        comparisons[ckey][km]["paired_wilcoxon_bh_fdr_q"] = float(qv)

    # Compare A against B's 100-seed distribution (z-score and empirical exceed count)
    a_vs_b = {}
    for km in key_metrics:
        va = all_raw["A_trained_original"][0][km]
        xb = np.array([r[km] for r in all_raw["B_untrained_original"]], dtype=np.float64)
        sd = float(xb.std(ddof=1))
        z = (va - float(xb.mean())) / sd if sd > 1e-12 else float("inf")
        n_exceed = int(np.sum(xb >= va)) if va >= xb.mean() else int(np.sum(xb <= va))
        a_vs_b[km] = {
            "A_value": round(va, 5),
            "B_mean": round(float(xb.mean()), 5),
            "B_std": round(sd, 5),
            "z_score": round(z, 2),
            "B_seeds_at_or_beyond_A": f"{n_exceed}/{len(xb)}",
        }
    comparisons["A_vs_B_distribution"] = a_vs_b

    payload = {
        "meta": {
            "device": str(device),
            "dtype": "float64",
            "eval_sequences": 200,
            "ref_sequences": 400,
            "meter_sequences_per_clause_len": 150,
            "n_untrained_seeds": 100,
            "n_trained_perm_seeds": 20,
            "n_init_ctrl_seeds": 30,
            "trainable_tensor_count": len(trainable_keys),
            "trainable_stds_empirical": {k: round(v, 6) for k, v in trainable_stds.items()},
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "summaries": all_summaries,
        "comparisons": comparisons,
    }

    out_path = OUT_DIR / "init_priors_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full summary -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
