#!/usr/bin/env python3
"""Experiment 2 — Descriptor Interactions ({0, 1, 127}), Counterfactual Transplantation & Pathway Trace.

Implements Sections 2.1 – 2.4 of the Final Mechanistic Investigation:
  2.1 Exact reproduction of Jianing's ~你XY contrast (X in {呀,啊,，,。,＊,我}, 12 Y),
      extension to all 384 vocabulary tokens as X (CSV export), and 3 alternative prefixes
      (~我XY, ~今夜XY, ~花XY), recording raw descriptor values, binary membership, and rank.
  2.2 Full 2^3 = 8 factorial ablation of {d0, d1, d127} on input-side and output-side
      separately (recomputing ref activations per condition), exact Yates main/2-way/3-way
      interaction effects, 30 matched random 3-dim controls, plus explicit baseline NLL,
      initial ablation damage D_init, recovery ratio, and pre-softmax ΔGap(Han - nonHan).
  2.3 Counterfactual descriptor transplantation between particles (呀, 啊) and punctuation
      (，, 。) across d127, d0, d1, all combinations, full D, and W_word:
      - Preceding char X only vs. Current char Y only vs. Both
      - Position-specific edits vs. vocabulary-wide edits
      - Self-transplantation, 10 unrelated 3-dim substitutions, and restoration controls.
  2.4 Stage-by-stage activation patching tracing {0, 1, 127} through initial embeddings ->
      L0H0 -> L0H1 -> L0MLP -> L1H0 Query / Key / Value -> Han-vs-nonHan pre-softmax gap ->
      final punctuation readout, explicitly separating upstream D_init from downstream response
      and recovery ratio.
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ci_ratio(seq_num: np.ndarray, seq_den: np.ndarray, n_boot: int = 1000, seed: int = 42):
    """Exact poem-cluster ratio-of-sums bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    n = len(seq_num)
    if n == 0 or float(seq_den.sum()) <= 0:
        return None
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = seq_num[idx].sum(axis=1) / np.maximum(seq_den[idx].sum(axis=1), 1e-12)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def split_key_shift(k: torch.Tensor) -> torch.Tensor:
    half = k.shape[-1] // 2
    return torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)


def split_key_scores(h: torch.Tensor, W: dict, prefix: str, pos_mat: torch.Tensor, causal_mask: torch.Tensor):
    q = h @ W[prefix + ".q"].T
    k = h @ W[prefix + ".k"].T
    ks = split_key_shift(k)
    T = h.shape[1]
    s_raw = (q @ ks.transpose(1, 2)) / math.sqrt(h.shape[-1])
    s_tot = (s_raw + pos_mat[:T, :T]).masked_fill(~causal_mask[:T, :T], -torch.inf)
    return s_tot, s_raw, q, ks


@torch.no_grad()
def forward_trace(
    inp: torch.Tensor,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    custom_x0: torch.Tensor = None,
    l0h0_replace: torch.Tensor = None,
    patch: dict = None,
    return_cache: bool = False,
):
    """Flexible forward pass supporting stage-level patching and custom position-specific embeddings."""
    patch = patch or {}
    T = inp.shape[1]
    x0 = embed[inp] if custom_x0 is None else custom_x0
    if "x0" in patch:
        x0 = patch["x0"]

    h0 = rms_norm(x0)
    s00, _, _, _ = split_key_scores(h0, W, "layers.0.heads.0", W["position.0"], causal_mask)
    o00 = (s00.softmax(-1) @ (h0 @ W["layers.0.heads.0.v"].T)) @ W["layers.0.heads.0.o"].T
    o00_base = patch.get("o00", o00)
    o00_use = o00_base if l0h0_replace is None else l0h0_replace[None, :T, :].expand_as(o00_base)

    s01, _, _, _ = split_key_scores(h0, W, "layers.0.heads.1", W["position.1"], causal_mask)
    o01 = (s01.softmax(-1) @ (h0 @ W["layers.0.heads.1.v"].T)) @ W["layers.0.heads.1.o"].T
    o01_use = patch.get("o01", o01)
    x_post_a0 = x0 + o00_use + o01_use

    mlp0 = (rms_norm(x_post_a0) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    mlp0_use = patch.get("mlp0", mlp0)
    x_in_l1 = patch.get("x_in_l1", x_post_a0 + mlp0_use)

    h1 = rms_norm(x_in_l1)
    q10 = patch.get("q10", h1 @ W["layers.1.heads.0.q"].T)
    k10 = h1 @ W["layers.1.heads.0.k"].T
    ks10 = patch.get("ks10", split_key_shift(k10))
    v10 = patch.get("v10", h1 @ W["layers.1.heads.0.v"].T)
    s10_raw = (q10 @ ks10.transpose(1, 2)) / math.sqrt(h1.shape[-1])
    s10_pre = (s10_raw + W["position.0"][:T, :T]).masked_fill(~causal_mask[:T, :T], -torch.inf)
    a10 = patch.get("a10", s10_pre.softmax(-1))
    o10 = (a10 @ v10) @ W["layers.1.heads.0.o"].T
    o10_use = patch.get("o10", o10)

    s11, _, _, _ = split_key_scores(h1, W, "layers.1.heads.1", W["position.1"], causal_mask)
    o11 = (s11.softmax(-1) @ (h1 @ W["layers.1.heads.1.v"].T)) @ W["layers.1.heads.1.o"].T
    x_post_a1 = x_in_l1 + o10_use + o11

    mlp1 = (rms_norm(x_post_a1) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T
    x_f = rms_norm(x_post_a1 + mlp1)
    logits = x_f @ unembed.T + W["bias"][:T]
    sp, _, _, _ = split_key_scores(x_f, W, "pointer", W["position.2"], causal_mask)
    both = torch.cat([logits, sp], dim=-1).softmax(-1)
    p, copy = both[..., :384], both[..., 384:]
    copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
    lp = (p + copied).clamp_min(1e-30).log()

    if return_cache:
        return lp, {
            "x0": x0, "o00": o00, "o01": o01, "mlp0": mlp0, "x_in_l1": x_in_l1,
            "q10": q10, "ks10": ks10, "v10": v10, "s10_raw": s10_raw, "a10": a10, "o10": o10,
            "p_tot": p + copied,
        }
    return lp


def eval_gen_suite(W, embed, unembed, causal_mask, ref_inp, eval_inp, eval_tgt, punct_ids_t, non_han_t):
    N, T = eval_inp.shape
    tril = causal_mask[:T, :T].unsqueeze(0).expand(N, T, T)
    src_tok = eval_inp[:, None, :].expand(N, T, T)
    m_nh = (src_tok.unsqueeze(-1) == non_han_t).any(dim=-1) & tril
    m_h = (~m_nh) & tril

    _, rc = forward_trace(ref_inp, W, embed, unembed, causal_mask, return_cache=True)
    mean_o00 = rc["o00"].mean(dim=0)

    lp_cln, cln = forward_trace(eval_inp, W, embed, unembed, causal_mask, return_cache=True)
    lp_free, free = forward_trace(eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, return_cache=True)
    lp_cav = forward_trace(eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, patch={"o10": cln["o10"]})
    lp_ca = forward_trace(eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00, patch={"a10": cln["a10"]})

    valid = eval_tgt != 1
    valid[:, 0] = False
    is_punct = (eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid

    def nll(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nc, nf, ncav, nca = nll(lp_cln), nll(lp_free), nll(lp_cav), nll(lp_ca)
    y_np = is_punct[valid].detach().cpu().numpy().astype(np.int32)
    auc_c = float(roc_auc_score(y_np, lp_cln.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))
    auc_f = float(roc_auc_score(y_np, lp_free.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))
    auc_cav = float(roc_auc_score(y_np, lp_cav.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))

    idx_t = torch.arange(1, T, device=eval_inp.device)
    d1_c = float(cln["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0
    d1_f = float(free["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0

    # Pre-softmax ΔGap(Han - nonHan) at punct targets
    c_h, c_nh = m_h.sum(-1), m_nh.sum(-1)
    ok = (c_h > 0) & (c_nh > 0) & is_punct
    gap_c = ((cln["s10_raw"] * m_h).sum(-1)[ok] / c_h[ok]) - ((cln["s10_raw"] * m_nh).sum(-1)[ok] / c_nh[ok])
    gap_f = ((free["s10_raw"] * m_h).sum(-1)[ok] / c_h[ok]) - ((free["s10_raw"] * m_nh).sum(-1)[ok] / c_nh[ok])
    d_gap = float((gap_f - gap_c).mean().item())

    D_init_p = float((ncav[is_punct] - nc[is_punct]).mean().item())
    D_init_a = float((ncav[valid] - nc[valid]).mean().item())
    C_AV_p = float((ncav[is_punct] - nf[is_punct]).mean().item())
    C_A_p = float((nca[is_punct] - nf[is_punct]).mean().item())

    # Exact poem-cluster ratio-of-sums 95% bootstrap CIs
    p_cnt = is_punct.sum(dim=1).detach().cpu().numpy().astype(np.float64)
    keep_b = p_cnt > 0
    s_dinit = ((ncav - nc) * is_punct).sum(dim=1).detach().cpu().numpy()[keep_b]
    s_cav = ((ncav - nf) * is_punct).sum(dim=1).detach().cpu().numpy()[keep_b]
    s_ca = ((nca - nf) * is_punct).sum(dim=1).detach().cpu().numpy()[keep_b]
    p_den = p_cnt[keep_b]

    ok_cnt = ok.sum(dim=1).detach().cpu().numpy().astype(np.float64)
    keep_g = ok_cnt > 0
    g_diff_full = torch.where(
        ok,
        (((free["s10_raw"] * m_h).sum(-1) / c_h.clamp_min(1)) - ((free["s10_raw"] * m_nh).sum(-1) / c_nh.clamp_min(1)))
        - (((cln["s10_raw"] * m_h).sum(-1) / c_h.clamp_min(1)) - ((cln["s10_raw"] * m_nh).sum(-1) / c_nh.clamp_min(1))),
        torch.zeros_like(nc),
    )
    s_dgap = g_diff_full.sum(dim=1).detach().cpu().numpy()[keep_g]

    return {
        "baseline_nll_all": round(float(nc[valid].mean().item()), 4),
        "baseline_nll_punct": round(float(nc[is_punct].mean().item()), 4),
        "auroc_clean": round(auc_c, 4),
        "D_init_all": round(D_init_a, 4),
        "D_init_punct": round(D_init_p, 4),
        "D_init_punct_ci95": bootstrap_ci_ratio(s_dinit, p_den),
        "D_init_auroc": round(auc_c - auc_cav, 4),
        "C_AV_all": round(float((ncav[valid] - nf[valid]).mean().item()), 4),
        "C_AV_punct": round(C_AV_p, 4),
        "C_AV_punct_ci95": bootstrap_ci_ratio(s_cav, p_den),
        "C_A_punct": round(C_A_p, 4),
        "C_A_punct_ci95": bootstrap_ci_ratio(s_ca, p_den),
        "recov_C_AV_p": round(C_AV_p / D_init_p, 4) if abs(D_init_p) > 1e-4 else None,
        "recov_C_A_p": round(C_A_p / D_init_p, 4) if abs(D_init_p) > 1e-4 else None,
        "auroc_lift": round(auc_f - auc_cav, 4),
        "d1_clean_pct": round(d1_c, 2),
        "d1_shift_pp": round(d1_f - d1_c, 2),
        "delta_Han_nonHan_gap_punct": round(d_gap, 4),
        "delta_Han_nonHan_gap_punct_ci95": bootstrap_ci_ratio(s_dgap, ok_cnt[keep_g]),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    print(f"Running Experiment 2 (Descriptor Interactions & Pathway Trace) on {device} ({dtype})")

    raw_W = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    W = {k: v.to(device=device, dtype=dtype) for k, v in raw_W.items()}
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    id_map = {c: i for i, c in enumerate(vocab)}
    punct_ids_t = torch.tensor([id_map[c] for c in ["。", "，", "？", "！"]], device=device, dtype=torch.long)
    period_id = id_map["。"]
    non_han_ids = [0, 1, 2, 6, 8, 17, 18, 90]
    non_han_t = torch.tensor(non_han_ids, device=device, dtype=torch.long)
    causal_mask = torch.ones(128, 128, device=device, dtype=torch.bool).tril()

    gen_poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], device=device, dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], device=device, dtype=torch.long)
    gen_ref_inp, gen_eval_inp, gen_eval_tgt = gen_ref[:, :-1], gen_eval[:, :-1], gen_eval[:, 1:]

    D = W["descriptors"]
    embed = (W["input.word"] + W["input.meaning"] @ D).T
    unembed = (W["output.word"] + W["output.meaning"] @ D).T

    # Reference mean o00 for synthetic prompts (400-poem gen ref)
    _, rc_orig = forward_trace(gen_ref_inp, W, embed, unembed, causal_mask, return_cache=True)
    mean_o00_orig = rc_orig["o00"].mean(dim=0)  # [47, 128]

    # ==========================================================================
    # 2.1 Reproduce Jianing's ~你XY contrast + 384-vocab expansion + 3 alt prefixes
    # ==========================================================================
    print("\n=== 2.1 Linguistic Contrasts (~你XY + 384-vocab + 3 alt contexts) ===")
    X_core = ["呀", "啊", "，", "。", "＊", "我"]
    Y_core = ["來", "去", "唱", "愛", "聽", "說", "月", "花", "年", "雨", "風", "聲"]
    jianing_reported = {
        "呀": (64.37, 61.66), "啊": (68.37, 64.66), "，": (57.09, 76.32),
        "。": (55.79, 78.40), "＊": (53.08, 50.93), "我": (66.18, 69.67),
    }

    D_np = D.detach().cpu().numpy()
    ranks = {}
    for k in (0, 1, 127):
        order = np.argsort(-D_np[k])
        rk = np.empty(384, dtype=np.int64)
        rk[order] = np.arange(1, 385)
        ranks[k] = rk

    def eval_prefix_X_Y(prefix_str: str, x_ids: list, y_chars: list, custom_embed=None, custom_mean_o00=None):
        emb_use = embed if custom_embed is None else custom_embed
        m_use = mean_o00_orig if custom_mean_o00 is None else custom_mean_o00
        pref_ids = [id_map[c] for c in prefix_str]
        y_ids = [id_map[c] for c in y_chars]
        seqs = []
        for xid in x_ids:
            for yid in y_ids:
                seqs.append(pref_ids + [xid, yid])
        batch = torch.tensor(seqs, device=device, dtype=torch.long)  # [len(X)*len(Y), L]
        L = batch.shape[1]
        lp_c, cc = forward_trace(batch, W, emb_use, unembed, causal_mask, return_cache=True)
        lp_f, cf = forward_trace(batch, W, emb_use, unembed, causal_mask, l0h0_replace=m_use, return_cache=True)
        # At last position L-1 (Y), d=1 attends to L-2 (X); also measure raw logit gap S(Y->X) vs S(Y->BOS) and P(。)
        d1_c = cc["a10"][:, L - 1, L - 2].view(len(x_ids), len(y_ids)) * 100.0
        d1_f = cf["a10"][:, L - 1, L - 2].view(len(x_ids), len(y_ids)) * 100.0
        bos_c = cc["a10"][:, L - 1, 0].view(len(x_ids), len(y_ids)) * 100.0
        bos_f = cf["a10"][:, L - 1, 0].view(len(x_ids), len(y_ids)) * 100.0
        s_x_c = cc["s10_raw"][:, L - 1, L - 2].view(len(x_ids), len(y_ids))
        s_x_f = cf["s10_raw"][:, L - 1, L - 2].view(len(x_ids), len(y_ids))
        p_per_c = lp_c[:, L - 1, period_id].exp().view(len(x_ids), len(y_ids)) * 100.0
        p_per_f = lp_f[:, L - 1, period_id].exp().view(len(x_ids), len(y_ids)) * 100.0
        out = {}
        for xi, xid in enumerate(x_ids):
            out[xid] = {
                "d1_clean_pct": round(float(d1_c[xi].mean().item()), 2),
                "d1_abl_pct": round(float(d1_f[xi].mean().item()), 2),
                "d1_shift_pp": round(float((d1_f[xi] - d1_c[xi]).mean().item()), 2),
                "bos_clean_pct": round(float(bos_c[xi].mean().item()), 2),
                "bos_abl_pct": round(float(bos_f[xi].mean().item()), 2),
                "bos_shift_pp": round(float((bos_f[xi] - bos_c[xi]).mean().item()), 2),
                "raw_s_to_X_delta": round(float((s_x_f[xi] - s_x_c[xi]).mean().item()), 4),
                "p_period_clean_pct": round(float(p_per_c[xi].mean().item()), 2),
                "p_period_abl_pct": round(float(p_per_f[xi].mean().item()), 2),
                "p_period_shift_pp": round(float((p_per_f[xi] - p_per_c[xi]).mean().item()), 2),
            }
        return out

    core_x_ids = [id_map[c] for c in X_core]
    res_core = eval_prefix_X_Y("~你", core_x_ids, Y_core)
    core_summary = {}
    for ch in X_core:
        xid = id_map[ch]
        r = res_core[xid]
        rep_c, rep_a = jianing_reported[ch]
        core_summary[ch] = {
            **r,
            "jianing_reported_clean_pct": rep_c,
            "jianing_reported_abl_pct": rep_a,
            "diff_clean_pp": round(r["d1_clean_pct"] - rep_c, 2),
            "diff_abl_pp": round(r["d1_abl_pct"] - rep_a, 2),
            "d0_val": round(float(D_np[0, xid]), 5), "d0_pos": bool(D_np[0, xid] > 0), "d0_rank": int(ranks[0][xid]),
            "d1_val": round(float(D_np[1, xid]), 5), "d1_pos": bool(D_np[1, xid] > 0), "d1_rank": int(ranks[1][xid]),
            "d127_val": round(float(D_np[127, xid]), 5), "d127_pos": bool(D_np[127, xid] > 0), "d127_rank": int(ranks[127][xid]),
        }
        print(
            f"  ~你{ch}Y | clean={r['d1_clean_pct']:5.2f}% (rep {rep_c:5.2f}%) "
            f"abl={r['d1_abl_pct']:5.2f}% (rep {rep_a:5.2f}%) Δd1={r['d1_shift_pp']:+6.2f}pp "
            f"ΔP(。)={r['p_period_shift_pp']:+5.2f}pp | d0={D_np[0,xid]:+.3f} d1={D_np[1,xid]:+.3f} d127={D_np[127,xid]:+.3f}"
        )

    # Full 384-token extension + 3 alternative prefixes (~我, ~今夜, ~花)
    all384 = list(range(384))
    res_384_ni = eval_prefix_X_Y("~你", all384, Y_core)
    alt_prefixes = {}
    for pref in ["~我", "~今夜", "~花"]:
        rp = eval_prefix_X_Y(pref, core_x_ids, Y_core)
        alt_prefixes[pref] = {ch: rp[id_map[ch]] for ch in X_core}
        print(f"  Alt prefix {pref}XY Δd1: " + ", ".join(f"{ch}:{rp[id_map[ch]]['d1_shift_pp']:+.1f}pp" for ch in X_core))

    # Export CSV of all 384 tokens as X
    csv_path = OUT_DIR / "vocab384_context_x.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "token_id", "char", "is_non_han",
            "d0_val", "d0_pos", "d0_rank",
            "d1_val", "d1_pos", "d1_rank",
            "d127_val", "d127_pos", "d127_rank",
            "d1_clean_pct", "d1_abl_pct", "d1_shift_pp",
            "bos_shift_pp", "raw_s_to_X_delta", "p_period_clean_pct", "p_period_abl_pct", "p_period_shift_pp",
        ])
        for tid in range(384):
            r = res_384_ni[tid]
            w.writerow([
                tid, vocab[tid], tid in non_han_ids,
                f"{D_np[0, tid]:.6f}", bool(D_np[0, tid] > 0), int(ranks[0][tid]),
                f"{D_np[1, tid]:.6f}", bool(D_np[1, tid] > 0), int(ranks[1][tid]),
                f"{D_np[127, tid]:.6f}", bool(D_np[127, tid] > 0), int(ranks[127][tid]),
                r["d1_clean_pct"], r["d1_abl_pct"], r["d1_shift_pp"],
                r["bos_shift_pp"], r["raw_s_to_X_delta"], r["p_period_clean_pct"], r["p_period_abl_pct"], r["p_period_shift_pp"],
            ])

    # Summarize 384-vocab subgroups by (d0_pos, d1_pos, d127_pos)
    subgroups = {}
    for tid in range(384):
        key = f"d0={int(D_np[0,tid]>0)}_d1={int(D_np[1,tid]>0)}_d127={int(D_np[127,tid]>0)}"
        subgroups.setdefault(key, []).append((vocab[tid], res_384_ni[tid]["d1_shift_pp"], res_384_ni[tid]["d1_clean_pct"]))
    subgroup_summary = {}
    for k, items in sorted(subgroups.items()):
        shifts = [x[1] for x in items]
        subgroup_summary[k] = {
            "n": len(items),
            "chars": "".join(x[0] for x in items[:12]) + ("..." if len(items) > 12 else ""),
            "mean_d1_shift_pp": round(float(np.mean(shifts)), 2),
            "std_d1_shift_pp": round(float(np.std(shifts)), 2),
            "min_d1_shift_pp": round(float(np.min(shifts)), 2),
            "max_d1_shift_pp": round(float(np.max(shifts)), 2),
        }
    print("  384-vocab subgroups by (d0, d1, d127) sign:")
    for k, v in subgroup_summary.items():
        print(f"    {k:22s} (n={v['n']:3d}, {v['chars']:15s}): Δd1 = {v['mean_d1_shift_pp']:+6.2f} ± {v['std_d1_shift_pp']:.2f} pp")

    # ==========================================================================
    # 2.2 Full 2^3 = 8 Factorial Ablation of {d0, d1, d127} (Input & Output) + 30 Controls
    # ==========================================================================
    print("\n=== 2.2 Full 2^3 Factorial Ablation (Input-side & Output-side) + 30 Matched Controls ===")
    fact_configs = [
        ("Orig_111", True,  True,  True),
        ("A_011",    False, True,  True),
        ("B_101",    True,  False, True),
        ("C_110",    True,  True,  False),
        ("D_001",    False, False, True),
        ("E_010",    False, True,  False),
        ("F_100",    True,  False, False),
        ("G_000",    False, False, False),
    ]

    def run_factorial(side: str):
        res_tbl = {}
        for cname, keep0, keep1, keep127 in fact_configs:
            D_mod = D.clone()
            if not keep0:
                D_mod[0, :] = 0.0
            if not keep1:
                D_mod[1, :] = 0.0
            if not keep127:
                D_mod[127, :] = 0.0
            emb_m = (W["input.word"] + W["input.meaning"] @ (D_mod if side == "input" else D)).T
            unemb_m = (W["output.word"] + W["output.meaning"] @ (D_mod if side == "output" else D)).T
            r = eval_gen_suite(W, emb_m, unemb_m, causal_mask, gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, non_han_t)
            res_tbl[cname] = r
            print(
                f"  [{side:6s} | {cname}] NLL={r['baseline_nll_all']:.3f} D_init_p={r['D_init_punct']:+.4f} "
                f"C_AV_p={r['C_AV_punct']:+.4f} C_A_p={r['C_A_punct']:+.4f} recov_CA={r['recov_C_A_p']} "
                f"d1={r['d1_shift_pp']:+5.2f}pp ΔAUC={r['auroc_lift']:+.4f} ΔGap={r['delta_Han_nonHan_gap_punct']:+.4f}"
            )

        # Exact 2^3 factorial main effects, pairwise interactions, and 3-way interaction!
        # Let x0, x1, x127 in {-1 (off), +1 (on)} -> average contrast when factor is ON minus OFF
        coords = {
            "Orig_111": ( 1,  1,  1), "A_011": (-1,  1,  1), "B_101": ( 1, -1,  1), "C_110": ( 1,  1, -1),
            "D_001":    (-1, -1,  1), "E_010": (-1,  1, -1), "F_100": ( 1, -1, -1), "G_000": (-1, -1, -1),
        }
        effects = {}
        for metric in ["D_init_punct", "C_AV_punct", "C_A_punct", "recov_C_A_p", "auroc_lift", "d1_shift_pp", "delta_Han_nonHan_gap_punct"]:
            y = {k: res_tbl[k][metric] for k in coords}
            if any(v is None for v in y.values()):
                continue
            effects[metric] = {
                "main_d0":       round(sum(coords[k][0] * y[k] for k in coords) / 4.0, 4),
                "main_d1":       round(sum(coords[k][1] * y[k] for k in coords) / 4.0, 4),
                "main_d127":     round(sum(coords[k][2] * y[k] for k in coords) / 4.0, 4),
                "int_d0_d1":     round(sum(coords[k][0] * coords[k][1] * y[k] for k in coords) / 4.0, 4),
                "int_d0_d127":   round(sum(coords[k][0] * coords[k][2] * y[k] for k in coords) / 4.0, 4),
                "int_d1_d127":   round(sum(coords[k][1] * coords[k][2] * y[k] for k in coords) / 4.0, 4),
                "int_d0_d1_127": round(sum(coords[k][0] * coords[k][1] * coords[k][2] * y[k] for k in coords) / 4.0, 4),
            }
        return {"configs": res_tbl, "factorial_effects": effects}

    fact_input = run_factorial("input")
    fact_output = run_factorial("output")
    print("  Input factorial effects on C_A_punct:", fact_input["factorial_effects"]["C_A_punct"])
    print("  Input factorial effects on D_init_punct:", fact_input["factorial_effects"]["D_init_punct"])
    print("  Input factorial effects on recov_C_A_p:", fact_input["factorial_effects"]["recov_C_A_p"])
    print("  Input factorial effects on ΔGap(Han-nonHan):", fact_input["factorial_effects"]["delta_Han_nonHan_gap_punct"])

    # 30 matched random 3-dim input-ablation controls (matched by input projection Frobenius norm!)
    in_m = W["input.meaning"]
    dim_frobs = np.array([float((in_m[:, k:k+1] @ D[k:k+1, :]).norm().item()) for k in range(128)])
    target_frob_sum = dim_frobs[0] + dim_frobs[1] + dim_frobs[127]
    rng = np.random.default_rng(2026)
    other_dims = [k for k in range(128) if k not in (0, 1, 127)]
    # Generate 2000 random triplets, pick 30 closest in total input Frobenius norm to {0,1,127}
    cands = [tuple(sorted(rng.choice(other_dims, size=3, replace=False).tolist())) for _ in range(2000)]
    cands = sorted(set(cands), key=lambda tr: abs(sum(dim_frobs[i] for i in tr) - target_frob_sum))[:30]
    ctrl_runs = []
    for tr in cands:
        Dm = D.clone()
        Dm[list(tr), :] = 0.0
        em = (W["input.word"] + W["input.meaning"] @ Dm).T
        ctrl_runs.append(eval_gen_suite(W, em, unembed, causal_mask, gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, non_han_t))
    ctrl_summary = {
        "n_triplets": 30,
        "target_01127_in_frob_sum": round(float(target_frob_sum), 4),
        "ctrl_mean_in_frob_sum": round(float(np.mean([sum(dim_frobs[i] for i in tr) for tr in cands])), 4),
    }
    for k in ["baseline_nll_all", "D_init_punct", "C_AV_punct", "C_A_punct", "recov_C_A_p", "auroc_lift", "d1_shift_pp", "delta_Han_nonHan_gap_punct"]:
        arr = np.array([x[k] for x in ctrl_runs], dtype=np.float64)
        ctrl_summary[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4)}
    print(f"  30 matched-norm random triplets: D_init_p={ctrl_summary['D_init_punct']['mean']:+.4f}, C_A_p={ctrl_summary['C_A_punct']['mean']:+.4f} ± {ctrl_summary['C_A_punct']['std']:.4f}, ΔGap={ctrl_summary['delta_Han_nonHan_gap_punct']['mean']:+.4f}")

    # ==========================================================================
    # 2.3 Counterfactual Descriptor Transplantation (~你XY: X vs Y vs Both, Local vs Global)
    # ==========================================================================
    print("\n=== 2.3 Counterfactual Descriptor Transplantation (Particles 呀/啊 <-> Punct ，/。) ===")
    particles = ["呀", "啊"]
    puncts = ["，", "。"]
    y_ids = [id_map[c] for c in Y_core]
    pref_ni = [id_map["~"], id_map["你"]]

    def run_transplant_local(host_chars, donor_chars, dims_to_copy, target_pos="X", swap_word=False):
        """Position-specific counterfactual transplantation at X (pos 2), Y (pos 3), or both (pos 2&3)."""
        d1_c_all, d1_f_all, pp_c_all, pp_f_all = [], [], [], []
        for hch in host_chars:
            hid = id_map[hch]
            for dch in donor_chars:
                did = id_map[dch]
                # Build batch over 12 Ys
                seqs = torch.tensor([pref_ni + [hid, yid] for yid in y_ids], device=device, dtype=torch.long)
                x0 = embed[seqs].clone()  # [12, 4, 128]
                if target_pos in ("X", "both"):
                    d_new = D[:, hid].clone()
                    if dims_to_copy == "all_D":
                        d_new = D[:, did].clone()
                    elif dims_to_copy:
                        d_new[dims_to_copy] = D[dims_to_copy, did]
                    w_vec = W["input.word"][:, did] if swap_word else W["input.word"][:, hid]
                    x0[:, 2, :] = (w_vec + W["input.meaning"] @ d_new).unsqueeze(0)
                if target_pos in ("Y", "both"):
                    for yi, yid in enumerate(y_ids):
                        d_new_y = D[:, yid].clone()
                        if dims_to_copy == "all_D":
                            d_new_y = D[:, did].clone()
                        elif dims_to_copy:
                            d_new_y[dims_to_copy] = D[dims_to_copy, did]
                        w_vec_y = W["input.word"][:, did] if swap_word else W["input.word"][:, yid]
                        x0[yi, 3, :] = w_vec_y + W["input.meaning"] @ d_new_y
                lp_c, cc = forward_trace(seqs, W, embed, unembed, causal_mask, custom_x0=x0, return_cache=True)
                lp_f, cf = forward_trace(seqs, W, embed, unembed, causal_mask, custom_x0=x0, l0h0_replace=mean_o00_orig, return_cache=True)
                d1_c_all.append(float(cc["a10"][:, 3, 2].mean().item()) * 100.0)
                d1_f_all.append(float(cf["a10"][:, 3, 2].mean().item()) * 100.0)
                pp_c_all.append(float(lp_c[:, 3, period_id].exp().mean().item()) * 100.0)
                pp_f_all.append(float(lp_f[:, 3, period_id].exp().mean().item()) * 100.0)
        mc, mf = float(np.mean(d1_c_all)), float(np.mean(d1_f_all))
        pc, pf = float(np.mean(pp_c_all)), float(np.mean(pp_f_all))
        return {
            "d1_clean_pct": round(mc, 2), "d1_abl_pct": round(mf, 2), "d1_shift_pp": round(mf - mc, 2),
            "p_period_clean_pct": round(pc, 2), "p_period_abl_pct": round(pf, 2), "p_period_shift_pp": round(pf - pc, 2),
        }

    transplant_specs = [
        ("baseline_none",       [],         False),
        ("d127_only",           [127],      False),
        ("d0_only",             [0],        False),
        ("d1_only",             [1],        False),
        ("d0_d1",               [0, 1],     False),
        ("d0_d127",             [0, 127],   False),
        ("d1_d127",             [1, 127],   False),
        ("d0_d1_d127",          [0, 1, 127],False),
        ("all_128_D_only",      "all_D",    False),
        ("W_word_only",         [],         True),
        ("all_128_D_and_Wword", "all_D",    True),
    ]

    trans_results = {"local_X_particles_from_punct": {}, "local_X_punct_from_particles": {}, "local_Y_edits": {}, "vocab_wide_edits": {}, "controls": {}}
    for tname, dims, sw in transplant_specs:
        r_p2p = run_transplant_local(particles, puncts, dims, "X", sw)
        r_q2p = run_transplant_local(puncts, particles, dims, "X", sw)
        trans_results["local_X_particles_from_punct"][tname] = r_p2p
        trans_results["local_X_punct_from_particles"][tname] = r_q2p
        print(
            f"  [Local X | {tname:20s}] 呀/啊←，/。: d1={r_p2p['d1_clean_pct']:5.2f}->{r_p2p['d1_abl_pct']:5.2f} ({r_p2p['d1_shift_pp']:+6.2f}pp) | "
            f"，/。←呀/啊: d1={r_q2p['d1_clean_pct']:5.2f}->{r_q2p['d1_abl_pct']:5.2f} ({r_q2p['d1_shift_pp']:+6.2f}pp)"
        )

    # Also test modifying Y (pos 3) vs Both (X & Y) for {0,1,127} and d127!
    for tname, dims in [("d127_only", [127]), ("d0_d1_d127", [0, 1, 127]), ("all_128_D_only", "all_D")]:
        trans_results["local_Y_edits"][f"Y_from_punct_{tname}"] = run_transplant_local(particles, puncts, dims, "Y", False)
        trans_results["local_Y_edits"][f"both_XY_from_punct_{tname}"] = run_transplant_local(particles, puncts, dims, "both", False)
        trans_results["local_Y_edits"][f"Y_from_particles_on_punctX_{tname}"] = run_transplant_local(puncts, particles, dims, "Y", False)

    # Vocabulary-wide modification (updating D globally + recomputing ref mean o00!)
    for lbl, host_list, donor_ch, dims in [
        ("global_particles_get_period_01127", particles, "。", [0, 1, 127]),
        ("global_particles_get_period_127",   particles, "。", [127]),
        ("global_punct_get_ya_01127",         puncts,    "呀", [0, 1, 127]),
        ("global_punct_get_ya_127",           puncts,    "呀", [127]),
    ]:
        Dm = D.clone()
        did = id_map[donor_ch]
        for hch in host_list:
            Dm[dims, id_map[hch]] = D[dims, did]
        em_g = (W["input.word"] + W["input.meaning"] @ Dm).T
        _, rc_g = forward_trace(gen_ref_inp, W, em_g, unembed, causal_mask, return_cache=True)
        m_g = rc_g["o00"].mean(dim=0)
        rp = eval_prefix_X_Y("~你", [id_map[c] for c in host_list], Y_core, custom_embed=em_g, custom_mean_o00=m_g)
        mc = float(np.mean([rp[id_map[c]]["d1_clean_pct"] for c in host_list]))
        mf = float(np.mean([rp[id_map[c]]["d1_abl_pct"] for c in host_list]))
        trans_results["vocab_wide_edits"][lbl] = {"d1_clean_pct": round(mc, 2), "d1_abl_pct": round(mf, 2), "d1_shift_pp": round(mf - mc, 2)}
        print(f"  [Vocab-wide | {lbl:34s}] d1={mc:5.2f}->{mf:5.2f} ({mf-mc:+6.2f}pp)")

    # Manifold-respecting re-normalized swaps: recover exact Block 1 binary matrix B (L2=2.0) and row means
    D_b1_np = D[:96].detach().cpu().numpy()
    b1_row_means = D_b1_np.min(axis=1)
    B_bin = (D_b1_np - b1_row_means[:, None] > 0.05).astype(np.int8)
    b1_row_means_t = torch.tensor(b1_row_means, device=device, dtype=dtype)

    def make_manifold_swapped_D(hid: int, did: int, b1_dims: list, swap_block2: bool):
        b_vec = B_bin[:, hid].copy()
        for k in b1_dims:
            b_vec[k] = B_bin[k, did]
        m_cnt = int(b_vec.sum())
        d_new = D[:, hid].clone()
        if m_cnt > 0:
            normed = torch.tensor(b_vec * (2.0 / math.sqrt(m_cnt)), device=device, dtype=dtype)
        else:
            normed = torch.zeros(96, device=device, dtype=dtype)
        d_new[:96] = normed + b1_row_means_t
        if swap_block2:
            d_new[96:] = D[96:, did]
        return d_new

    def run_transplant_manifold(host_chars, donor_chars, b1_dims: list, swap_block2: bool):
        d1_c_all, d1_f_all, pp_c_all, pp_f_all = [], [], [], []
        for hch in host_chars:
            hid = id_map[hch]
            for dch in donor_chars:
                did = id_map[dch]
                seqs = torch.tensor([pref_ni + [hid, yid] for yid in y_ids], device=device, dtype=torch.long)
                x0 = embed[seqs].clone()
                d_new = make_manifold_swapped_D(hid, did, b1_dims, swap_block2)
                x0[:, 2, :] = (W["input.word"][:, hid] + W["input.meaning"] @ d_new).unsqueeze(0)
                lp_c, cc = forward_trace(seqs, W, embed, unembed, causal_mask, custom_x0=x0, return_cache=True)
                lp_f, cf = forward_trace(seqs, W, embed, unembed, causal_mask, custom_x0=x0, l0h0_replace=mean_o00_orig, return_cache=True)
                d1_c_all.append(float(cc["a10"][:, 3, 2].mean().item()) * 100.0)
                d1_f_all.append(float(cf["a10"][:, 3, 2].mean().item()) * 100.0)
                pp_c_all.append(float(lp_c[:, 3, period_id].exp().mean().item()) * 100.0)
                pp_f_all.append(float(lp_f[:, 3, period_id].exp().mean().item()) * 100.0)
        mc, mf = float(np.mean(d1_c_all)), float(np.mean(d1_f_all))
        pc, pf = float(np.mean(pp_c_all)), float(np.mean(pp_f_all))
        return {
            "d1_clean_pct": round(mc, 2), "d1_abl_pct": round(mf, 2), "d1_shift_pp": round(mf - mc, 2),
            "p_period_clean_pct": round(pc, 2), "p_period_abl_pct": round(pf, 2), "p_period_shift_pp": round(pf - pc, 2),
        }

    trans_results["manifold_renormalized_local_X"] = {}
    for mname, b1d, swb2 in [
        ("renorm_d0_only", [0], False),
        ("renorm_d1_only", [1], False),
        ("renorm_d0_d1", [0, 1], False),
        ("renorm_block2_all32", [], True),
        ("renorm_d0_d1_plus_block2", [0, 1], True),
    ]:
        trans_results["manifold_renormalized_local_X"][f"particles_from_punct__{mname}"] = run_transplant_manifold(particles, puncts, b1d, swb2)
        trans_results["manifold_renormalized_local_X"][f"punct_from_particles__{mname}"] = run_transplant_manifold(puncts, particles, b1d, swb2)

    # Controls: self-transplant, restoration, and 10 unrelated 3-dim substitutions
    self_exact = run_transplant_local(["呀"], ["呀"], [0, 1, 127], "X", False)
    base_ya = run_transplant_local(["呀"], ["呀"], [], "X", False)
    unrel_shifts_p2p, unrel_shifts_q2p = [], []
    for tr in cands[:10]:
        unrel_shifts_p2p.append(run_transplant_local(particles, puncts, list(tr), "X", False)["d1_shift_pp"])
        unrel_shifts_q2p.append(run_transplant_local(puncts, particles, list(tr), "X", False)["d1_shift_pp"])
    trans_results["controls"] = {
        "self_transplant_ya_to_ya_max_diff_pp": round(abs(self_exact["d1_shift_pp"] - base_ya["d1_shift_pp"]), 6),
        "unrelated_10_triplets_particles_from_punct_mean_shift_pp": round(float(np.mean(unrel_shifts_p2p)), 2),
        "unrelated_10_triplets_particles_from_punct_std_pp": round(float(np.std(unrel_shifts_p2p, ddof=1)), 2),
        "unrelated_10_triplets_punct_from_particles_mean_shift_pp": round(float(np.mean(unrel_shifts_q2p)), 2),
        "unrelated_10_triplets_punct_from_particles_std_pp": round(float(np.std(unrel_shifts_q2p, ddof=1)), 2),
    }

    # ==========================================================================
    # 2.4 Stage-by-Stage Activation Patching Tracing {0, 1, 127} Through the Network
    # ==========================================================================
    print("\n=== 2.4 Stage-by-Stage Activation Patching Trace of {0, 1, 127} ===")
    D_no3 = D.clone()
    D_no3[[0, 1, 127], :] = 0.0
    embed_no3 = (W["input.word"] + W["input.meaning"] @ D_no3).T

    # Reference means for both M_orig and M_no3
    _, rc_no3 = forward_trace(gen_ref_inp, W, embed_no3, unembed, causal_mask, return_cache=True)
    mean_o00_no3 = rc_no3["o00"].mean(dim=0)

    # Full clean and ablated caches for M_orig and M_no3
    lp_oc, c_orig_cln = forward_trace(gen_eval_inp, W, embed, unembed, causal_mask, return_cache=True)
    lp_of, c_orig_free = forward_trace(gen_eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00_orig, return_cache=True)
    lp_nc, c_no3_cln = forward_trace(gen_eval_inp, W, embed_no3, unembed, causal_mask, return_cache=True)
    lp_nf, c_no3_free = forward_trace(gen_eval_inp, W, embed_no3, unembed, causal_mask, l0h0_replace=mean_o00_no3, return_cache=True)

    N, T = gen_eval_inp.shape
    tril = causal_mask[:T, :T].unsqueeze(0).expand(N, T, T)
    src_tok = gen_eval_inp[:, None, :].expand(N, T, T)
    m_nh = (src_tok.unsqueeze(-1) == non_han_t).any(dim=-1) & tril
    m_h = (~m_nh) & tril
    valid = gen_eval_tgt != 1
    valid[:, 0] = False
    is_punct = (gen_eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid

    def nll(lp):
        return -lp.gather(-1, gen_eval_tgt.unsqueeze(-1)).squeeze(-1)

    def gap_punct(s_mat):
        ch, cnh = m_h.sum(-1), m_nh.sum(-1)
        ok = (ch > 0) & (cnh > 0) & is_punct
        return float((((s_mat * m_h).sum(-1)[ok] / ch[ok]) - ((s_mat * m_nh).sum(-1)[ok] / cnh[ok])).mean().item())

    # L2 relative changes at each stage between M_orig and M_no3 (clean pass)
    stage_norms = {}
    for sk in ["x0", "o00", "o01", "mlp0", "x_in_l1", "q10", "ks10", "v10", "o10"]:
        diff = (c_orig_cln[sk] - c_no3_cln[sk]).norm(dim=-1)
        base = c_orig_cln[sk].norm(dim=-1).clamp_min(1e-12)
        stage_norms[sk] = {
            "rel_l2_all": round(float((diff / base)[:, 1:].mean().item()), 4),
            "rel_l2_punct_pos": round(float((diff / base)[is_punct].mean().item()), 4),
        }

    # Causal Stage Patching: Start in M_no3 (where {0,1,127} are removed from input),
    # explicitly separating:
    #   (A) Static clean baseline restore only (patch_cln=orig_cln, patch_free=no3_free)
    #   (B) Dynamic delta-only transfer (patch_cln={}, patch_free=no3_cln + (orig_free - orig_cln)) -> NO baseline teleportation!
    #   (C) Full clean+ablated restore (legacy teleportation diagnostic, reported with BOTH local and M_orig D_init denominators)
    orig_D_init_p_ref = float((nll(forward_trace(gen_eval_inp, W, embed, unembed, causal_mask, l0h0_replace=mean_o00_orig, patch={"o10": c_orig_cln["o10"]}))[is_punct] - nll(lp_oc)[is_punct]).mean().item())

    def eval_patched_pair(base_emb, base_mean_o00, patch_cln: dict, patch_free: dict):
        lpc, cc = forward_trace(gen_eval_inp, W, base_emb, unembed, causal_mask, patch=patch_cln, return_cache=True)
        lpf, cf = forward_trace(gen_eval_inp, W, base_emb, unembed, causal_mask, l0h0_replace=base_mean_o00, patch=patch_free, return_cache=True)
        p_cav = dict(patch_free)
        p_cav["o10"] = cc["o10"]
        lpcav = forward_trace(gen_eval_inp, W, base_emb, unembed, causal_mask, l0h0_replace=base_mean_o00, patch=p_cav)
        p_ca = dict(patch_free)
        p_ca["a10"] = cc["a10"]
        lpca = forward_trace(gen_eval_inp, W, base_emb, unembed, causal_mask, l0h0_replace=base_mean_o00, patch=p_ca)

        nc, nf, ncav, nca = nll(lpc), nll(lpf), nll(lpcav), nll(lpca)
        D_init_p = float((ncav[is_punct] - nc[is_punct]).mean().item())
        C_AV_p = float((ncav[is_punct] - nf[is_punct]).mean().item())
        C_A_p = float((nca[is_punct] - nf[is_punct]).mean().item())
        dgap = gap_punct(cf["s10_raw"]) - gap_punct(cc["s10_raw"])
        idx_t = torch.arange(1, T, device=device)
        d1_sh = (float(cf["a10"][:, idx_t, idx_t - 1].mean().item()) - float(cc["a10"][:, idx_t, idx_t - 1].mean().item())) * 100.0
        y_np = is_punct[valid].detach().cpu().numpy().astype(np.int32)
        auc_f = float(roc_auc_score(y_np, lpf.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))
        auc_cav = float(roc_auc_score(y_np, lpcav.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))
        auc_ca = float(roc_auc_score(y_np, lpca.exp().index_select(-1, punct_ids_t).sum(-1)[valid].detach().cpu().numpy()))

        p_cnt = is_punct.sum(dim=1).detach().cpu().numpy().astype(np.float64)
        keep_b = p_cnt > 0
        s_ca = ((nca - nf) * is_punct).sum(dim=1).detach().cpu().numpy()[keep_b]
        s_cav = ((ncav - nf) * is_punct).sum(dim=1).detach().cpu().numpy()[keep_b]
        return {
            "baseline_nll_all": round(float(nc[valid].mean().item()), 4),
            "D_init_punct": round(D_init_p, 4),
            "C_AV_punct": round(C_AV_p, 4),
            "C_AV_punct_ci95": bootstrap_ci_ratio(s_cav, p_cnt[keep_b]),
            "C_A_punct": round(C_A_p, 4),
            "C_A_punct_ci95": bootstrap_ci_ratio(s_ca, p_cnt[keep_b]),
            "recov_C_A_p": round(C_A_p / D_init_p, 4) if abs(D_init_p) > 1e-4 else None,
            "recov_C_A_vs_orig_D_init": round(C_A_p / orig_D_init_p_ref, 4) if abs(orig_D_init_p_ref) > 1e-4 else None,
            "delta_Han_nonHan_gap": round(dgap, 4),
            "d1_shift_pp": round(d1_sh, 2),
            "auroc_lift": round(auc_f - auc_cav, 4),
            "auroc_lift_vs_qk_clamped": round(auc_f - auc_ca, 4),
        }

    # Dynamic delta-only patches (adds M_orig's perturbation delta onto M_no3's clean baseline without teleporting M_orig's clean baseline!)
    delta_q10 = c_no3_cln["q10"] + (c_orig_free["q10"] - c_orig_cln["q10"])
    delta_ks10 = c_no3_cln["ks10"] + (c_orig_free["ks10"] - c_orig_cln["ks10"])
    delta_v10 = c_no3_cln["v10"] + (c_orig_free["v10"] - c_orig_cln["v10"])

    stage_patching = {
        "0_M_orig_baseline": eval_patched_pair(embed, mean_o00_orig, {}, {}),
        "0_M_no3_baseline":  eval_patched_pair(embed_no3, mean_o00_no3, {}, {}),
        # Dynamic delta-only vs static clean-only decomposition of L1H0 Q / QK / QKV
        "delta_only_into_no3__L1H0_Q":   eval_patched_pair(embed_no3, mean_o00_no3, {}, {"q10": delta_q10}),
        "delta_only_into_no3__L1H0_QK":  eval_patched_pair(embed_no3, mean_o00_no3, {}, {"q10": delta_q10, "ks10": delta_ks10}),
        "delta_only_into_no3__L1H0_QKV": eval_patched_pair(embed_no3, mean_o00_no3, {}, {"q10": delta_q10, "ks10": delta_ks10, "v10": delta_v10}),
        "clean_only_into_no3__L1H0_QKV": eval_patched_pair(embed_no3, mean_o00_no3, {"q10": c_orig_cln["q10"], "ks10": c_orig_cln["ks10"], "v10": c_orig_cln["v10"]}, {}),
        # Full clean+ablated restore into M_no3
        "restore_into_no3__L0H0_only":   eval_patched_pair(embed_no3, mean_o00_orig, {"o00": c_orig_cln["o00"]}, {}),
        "restore_into_no3__L0H1_only":   eval_patched_pair(embed_no3, mean_o00_no3,  {"o01": c_orig_cln["o01"]}, {"o01": c_orig_free["o01"]}),
        "restore_into_no3__L0MLP_only":  eval_patched_pair(embed_no3, mean_o00_no3,  {"mlp0": c_orig_cln["mlp0"]}, {"mlp0": c_orig_free["mlp0"]}),
        "restore_into_no3__x_in_l1":     eval_patched_pair(embed_no3, mean_o00_no3,  {"x_in_l1": c_orig_cln["x_in_l1"]}, {"x_in_l1": c_orig_free["x_in_l1"]}),
        "restore_into_no3__L1H0_Q_only": eval_patched_pair(embed_no3, mean_o00_no3,  {"q10": c_orig_cln["q10"]}, {"q10": c_orig_free["q10"]}),
        "restore_into_no3__L1H0_K_only": eval_patched_pair(embed_no3, mean_o00_no3,  {"ks10": c_orig_cln["ks10"]}, {"ks10": c_orig_free["ks10"]}),
        "restore_into_no3__L1H0_QK":     eval_patched_pair(embed_no3, mean_o00_no3,  {"q10": c_orig_cln["q10"], "ks10": c_orig_cln["ks10"]}, {"q10": c_orig_free["q10"], "ks10": c_orig_free["ks10"]}),
        "restore_into_no3__L1H0_V_only": eval_patched_pair(embed_no3, mean_o00_no3,  {"v10": c_orig_cln["v10"]}, {"v10": c_orig_free["v10"]}),
        "restore_into_no3__L1H0_QKV":    eval_patched_pair(embed_no3, mean_o00_no3,  {"q10": c_orig_cln["q10"], "ks10": c_orig_cln["ks10"], "v10": c_orig_cln["v10"]}, {"q10": c_orig_free["q10"], "ks10": c_orig_free["ks10"], "v10": c_orig_free["v10"]}),
        # Corrupt stages in M_orig using M_no3 (necessity of each stage!)
        "corrupt_in_orig__L0H0_only":    eval_patched_pair(embed, mean_o00_no3,  {"o00": c_no3_cln["o00"]}, {}),
        "corrupt_in_orig__L0MLP_only":   eval_patched_pair(embed, mean_o00_orig, {"mlp0": c_no3_cln["mlp0"]}, {"mlp0": c_no3_free["mlp0"]}),
        "corrupt_in_orig__L1H0_Q_only":  eval_patched_pair(embed, mean_o00_orig, {"q10": c_no3_cln["q10"]}, {"q10": c_no3_free["q10"]}),
        "corrupt_in_orig__L1H0_K_only":  eval_patched_pair(embed, mean_o00_orig, {"ks10": c_no3_cln["ks10"]}, {"ks10": c_no3_free["ks10"]}),
        "corrupt_in_orig__L1H0_V_only":  eval_patched_pair(embed, mean_o00_orig, {"v10": c_no3_cln["v10"]}, {"v10": c_no3_free["v10"]}),
    }
    for sk, sv in stage_patching.items():
        print(
            f"  {sk:32s} | NLL={sv['baseline_nll_all']:.3f} D_init_p={sv['D_init_punct']:+.4f} "
            f"C_AV_p={sv['C_AV_punct']:+.4f} C_A_p={sv['C_A_punct']:+.4f} recov_CA={sv['recov_C_A_p']} "
            f"ΔGap={sv['delta_Han_nonHan_gap']:+.4f} d1={sv['d1_shift_pp']:+5.2f}pp ΔAUC={sv['auroc_lift']:+.4f}"
        )

    payload = {
        "meta": {"device": str(device), "dtype": "float64", "elapsed_seconds": round(time.time() - t0, 2)},
        "exp2_1_linguistic_contrasts": {
            "core_6_X_ni_XY": core_summary,
            "alt_prefixes": alt_prefixes,
            "vocab384_subgroups_by_d0_d1_d127": subgroup_summary,
            "vocab384_csv": "results/vocab384_context_x.csv",
        },
        "exp2_2_factorial_ablation": {
            "input_side": fact_input,
            "output_side": fact_output,
            "matched_30_random_triplets_input": ctrl_summary,
        },
        "exp2_3_counterfactual_transplantation": trans_results,
        "exp2_4_stage_patching_trace": {
            "clean_stage_rel_l2_diffs": stage_norms,
            "stage_patching": stage_patching,
        },
    }
    out_path = OUT_DIR / "exp2_descriptors_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved Experiment 2 -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
