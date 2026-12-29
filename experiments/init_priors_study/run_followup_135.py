#!/usr/bin/env python3
"""Follow-up Extensions (Items 1, 3, and 5) to the Untrained-Init & Structural-Prior Study.

Item 1: Complete 2^3 = 8 combinations of disabling position.{0,1,2} on Trained Daughter,
        PLUS independent head-level disabling of position.0 on L0H0 vs. L1H0.
Item 3: Attention-redistribution anatomy in A_D (neutral pos) and L1H0_neutral_only vs. A:
        - Distance profile (d=0, d=1, d=2, d=3, d=4..7, d>=8, E[d], entropy H(A10))
        - Exact source-token categories (BOS '~', prev punct, most-recent punct, struct '\n'/' ',
          earlier clause openings, exact char repeats, semantically similar Han, other Han)
        - Separate breakdowns at true-punctuation targets vs. non-punctuation targets
        - Causal KL-minimal cap tests isolating which destination(s) actually carry A_D's +0.1731 C_A_punct!
Item 5: Initial Ablation Damage (D_init = NLL_clamped - NLL_clean, AUROC_clean - AUROC_clamped,
        and L0H0 perturbation norm) vs. Compensation & Recovery Ratio across all trained variants,
        all untrained variants (B..F), and a damage-matched scale sweep on untrained B.
"""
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
def forward_head_pos(
    inp: torch.Tensor,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    pos_map: dict,
    l0h0_replace: torch.Tensor = None,
    l1h0_clamp_out: torch.Tensor = None,
    l1h0_clamp_attn: torch.Tensor = None,
    frozen_rms: dict = None,
    return_cache: bool = False,
):
    T = inp.shape[1]
    x = embed[inp]

    h0, rms0_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_a"])
    a00 = split_key_scores(h0, W, "layers.0.heads.0", pos_map["L0H0"], causal_mask).softmax(-1)
    o00 = (a00 @ (h0 @ W["layers.0.heads.0.v"].T)) @ W["layers.0.heads.0.o"].T
    o00_use = o00 if l0h0_replace is None else l0h0_replace[None, :T, :].expand_as(o00)

    a01 = split_key_scores(h0, W, "layers.0.heads.1", pos_map["L0H1"], causal_mask).softmax(-1)
    o01 = (a01 @ (h0 @ W["layers.0.heads.1.v"].T)) @ W["layers.0.heads.1.o"].T
    x = x + o00_use + o01
    x_post_l0attn = x

    h0m, rms0_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms0_m"])
    x = x + (h0m @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T

    h1, rms1_a = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_a"])
    a10 = split_key_scores(h1, W, "layers.1.heads.0", pos_map["L1H0"], causal_mask).softmax(-1)
    v10 = h1 @ W["layers.1.heads.0.v"].T
    a10_use = a10 if l1h0_clamp_attn is None else l1h0_clamp_attn
    o10 = (a10_use @ v10) @ W["layers.1.heads.0.o"].T
    o10_use = o10 if l1h0_clamp_out is None else l1h0_clamp_out

    a11 = split_key_scores(h1, W, "layers.1.heads.1", pos_map["L1H1"], causal_mask).softmax(-1)
    o11 = (a11 @ (h1 @ W["layers.1.heads.1.v"].T)) @ W["layers.1.heads.1.o"].T
    x = x + o10_use + o11

    h1m, rms1_m = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms1_m"])
    x = x + (h1m @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T

    xf, rms_f = rms_norm_with_denom(x, None if frozen_rms is None else frozen_rms["rms_f"])
    logits = xf @ unembed.T + W["bias"][:T]
    ptr_scores = split_key_scores(xf, W, "pointer", pos_map["Pointer"], causal_mask)
    both = torch.cat([logits, ptr_scores], dim=-1).softmax(-1)
    p, copy = both[..., :384], both[..., 384:]
    copied = torch.zeros_like(p).scatter_add_(2, inp[:, None, :].expand(-1, T, -1), copy)
    lp = (p + copied).clamp_min(1e-30).log()

    if return_cache:
        return lp, {
            "o00": o00, "o10": o10, "a10": a10, "x_post_l0attn": x_post_l0attn,
            "rms": {"rms0_a": rms0_a, "rms0_m": rms0_m, "rms1_a": rms1_a, "rms1_m": rms1_m, "rms_f": rms_f},
        }
    return lp


def auroc_calc(y_bool: torch.Tensor, s: torch.Tensor) -> float:
    y = y_bool.detach().cpu().numpy().astype(np.int32)
    sc = s.detach().cpu().numpy().astype(np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, sc))


@torch.no_grad()
def eval_full_metrics(
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    pos_map: dict,
    ref_inp: torch.Tensor,
    eval_inp: torch.Tensor,
    eval_tgt: torch.Tensor,
    metered_evals: dict,
    punct_ids_t: torch.Tensor,
    with_extras: bool = True,
):
    _, ref_c = forward_head_pos(ref_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
    mean_o00 = ref_c["o00"].mean(dim=0)

    lp_cln, cln = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
    lp_free, free_c = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, return_cache=True)
    lp_cav = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_out=cln["o10"])
    lp_ca = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_attn=cln["a10"])

    T = eval_tgt.shape[1]
    valid = eval_tgt != 1
    valid[:, 0] = False
    is_punct = (eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid
    is_nonp = valid & (~is_punct)

    def nll_of(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nll_cln, nll_free, nll_cav, nll_ca = nll_of(lp_cln), nll_of(lp_free), nll_of(lp_cav), nll_of(lp_ca)
    pp_cln = lp_cln.exp().index_select(-1, punct_ids_t).sum(dim=-1)
    pp_free = lp_free.exp().index_select(-1, punct_ids_t).sum(dim=-1)
    pp_cav = lp_cav.exp().index_select(-1, punct_ids_t).sum(dim=-1)

    auroc_cln = auroc_calc(is_punct[valid], pp_cln[valid])
    auroc_free = auroc_calc(is_punct[valid], pp_free[valid])
    auroc_cav = auroc_calc(is_punct[valid], pp_cav[valid])

    idx_t = torch.arange(1, T, device=eval_inp.device)
    d1_cln = float(cln["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0
    d1_free = float(free_c["a10"][:, idx_t, idx_t - 1].mean().item()) * 100.0

    # Initial ablation damage (before L1H0 reacts: clamped minus clean!)
    D_init_all = float((nll_cav[valid] - nll_cln[valid]).mean().item())
    D_init_punct = float((nll_cav[is_punct] - nll_cln[is_punct]).mean().item())
    D_init_nonp = float((nll_cav[is_nonp] - nll_cln[is_nonp]).mean().item())
    D_init_auroc = auroc_cln - auroc_cav

    # Net damage (after L1H0 reacts: free minus clean)
    D_net_all = float((nll_free[valid] - nll_cln[valid]).mean().item())
    D_net_punct = float((nll_free[is_punct] - nll_cln[is_punct]).mean().item())

    # L0H0 residual perturbation norm
    delta_o00 = cln["o00"][:, 1:, :] - mean_o00[None, 1:, :]
    pert_norm = float(delta_o00.norm(dim=-1).mean().item())
    rel_pert = float((delta_o00.norm(dim=-1) / (cln["x_post_l0attn"][:, 1:, :].norm(dim=-1) + 1e-12)).mean().item())

    C_AV_all = float((nll_cav[valid] - nll_free[valid]).mean().item())
    C_AV_punct = float((nll_cav[is_punct] - nll_free[is_punct]).mean().item())
    C_A_punct = float((nll_ca[is_punct] - nll_free[is_punct]).mean().item())
    auroc_lift = auroc_free - auroc_cav

    res = {
        "baseline_nll_all": float(nll_cln[valid].mean().item()),
        "baseline_acc_top1": float((lp_cln.argmax(dim=-1)[valid] == eval_tgt[valid]).float().mean().item()),
        "auroc_clean": auroc_cln,
        "D_init_all": D_init_all,
        "D_init_punct": D_init_punct,
        "D_init_nonp": D_init_nonp,
        "D_init_auroc": D_init_auroc,
        "D_net_all": D_net_all,
        "D_net_punct": D_net_punct,
        "l0h0_pert_norm": pert_norm,
        "l0h0_rel_pert": rel_pert,
        "C_AV_all": C_AV_all,
        "C_AV_punct": C_AV_punct,
        "C_A_punct": C_A_punct,
        "auroc_lift": auroc_lift,
        "recov_ratio_punct": (C_AV_punct / D_init_punct) if abs(D_init_punct) > 1e-4 else float("nan"),
        "recov_ratio_all": (C_AV_all / D_init_all) if abs(D_init_all) > 1e-4 else float("nan"),
        "recov_ratio_auroc": (auroc_lift / D_init_auroc) if abs(D_init_auroc) > 1e-4 else float("nan"),
        "d1_clean_pct": d1_cln,
        "d1_free_pct": d1_free,
        "d1_shift_pp": d1_free - d1_cln,
    }

    if with_extras:
        # RMS-frozen
        lp_ff = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, frozen_rms=cln["rms"])
        lp_fcav = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_out=cln["o10"], frozen_rms=cln["rms"])
        res["frozen_C_AV_punct"] = float((nll_of(lp_fcav)[is_punct] - nll_of(lp_ff)[is_punct]).mean().item())

        # {0,1,127} drop
        D0 = W["descriptors"].clone()
        D0[[0, 1, 127], :] = 0.0
        emb0 = (W["input.word"] + W["input.meaning"] @ D0).T
        _, rc0 = forward_head_pos(ref_inp, W, emb0, unembed, causal_mask, pos_map, return_cache=True)
        m0 = rc0["o00"].mean(dim=0)
        _, c0 = forward_head_pos(eval_inp, W, emb0, unembed, causal_mask, pos_map, return_cache=True)
        lpf0 = forward_head_pos(eval_inp, W, emb0, unembed, causal_mask, pos_map, l0h0_replace=m0)
        lpca0 = forward_head_pos(eval_inp, W, emb0, unembed, causal_mask, pos_map, l0h0_replace=m0, l1h0_clamp_attn=c0["a10"])
        ca0_p = float((nll_of(lpca0)[is_punct] - nll_of(lpf0)[is_punct]).mean().item())
        res["desc01127_drop_C_A_punct"] = C_A_punct - ca0_p

        # Meter surgery 2-ch and 7-ch
        for clen in [2, 7]:
            m_inp, m_tgt = metered_evals[clen]
            ml_c, mc = forward_head_pos(m_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
            ml_f = forward_head_pos(m_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00)
            ml_cav = forward_head_pos(m_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_out=mc["o10"])
            mv = m_tgt != 1
            mv[:, 0] = False
            mp = (m_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & mv
            a_f = auroc_calc(mp[mv], ml_f.exp().index_select(-1, punct_ids_t).sum(-1)[mv])
            a_c = auroc_calc(mp[mv], ml_cav.exp().index_select(-1, punct_ids_t).sum(-1)[mv])
            res[f"meter_{clen}ch_auroc_lift"] = a_f - a_c
        res["meter_contrast_2v7_auroc"] = res["meter_2ch_auroc_lift"] - res["meter_7ch_auroc_lift"]

    return res, cln, free_c, mean_o00


# ==============================================================================
# ITEM 3: Deep Attention-Destination Anatomy & Causal Cap Surgery
# ==============================================================================
@torch.no_grad()
def analyze_attention_destinations(
    label: str,
    W: dict,
    embed: torch.Tensor,
    unembed: torch.Tensor,
    causal_mask: torch.Tensor,
    pos_map: dict,
    ref_inp: torch.Tensor,
    eval_inp: torch.Tensor,
    eval_tgt: torch.Tensor,
    punct_ids_t: torch.Tensor,
    id_map: dict,
):
    _, ref_c = forward_head_pos(ref_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
    mean_o00 = ref_c["o00"].mean(dim=0)
    lp_cln, cln = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, return_cache=True)
    lp_free, free_c = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, return_cache=True)
    lp_ca = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_attn=cln["a10"])

    a_cln = cln["a10"]   # [N, T, T]
    a_free = free_c["a10"]
    N, T, _ = a_cln.shape

    valid = eval_tgt != 1
    valid[:, 0] = False
    is_punct = (eval_tgt.unsqueeze(-1) == punct_ids_t).any(dim=-1) & valid
    is_nonp = valid & (~is_punct)

    # Precompute descriptor cosine matrix [384, 384]
    D = W["descriptors"]
    Dn = D / (D.norm(dim=0, keepdim=True) + 1e-12)
    desc_cos = (Dn.T @ Dn)  # [384, 384]

    # Build boolean masks [N, T, T] over causal pairs (j <= t)
    tril = causal_mask[:T, :T].unsqueeze(0).expand(N, T, T)
    t_idx = torch.arange(T, device=eval_inp.device)[None, :, None]
    j_idx = torch.arange(T, device=eval_inp.device)[None, None, :]
    dist = t_idx - j_idx  # >= 0 inside tril

    punct_set_t = punct_ids_t
    struct_ids_t = torch.tensor([id_map["\n"], id_map[" "]], device=eval_inp.device, dtype=torch.long)
    bos_id = id_map["~"]  # 0
    non_han_t = torch.tensor([0, 1, 2, 6, 8, 17, 18, 90], device=eval_inp.device, dtype=torch.long)

    src_tok = eval_inp[:, None, :].expand(N, T, T)   # token at attended source position j
    cur_tok = eval_inp[:, :, None].expand(N, T, T)   # token at query position t

    src_is_bos = (j_idx == 0) & tril
    src_is_punct = (src_tok.unsqueeze(-1) == punct_set_t).any(dim=-1) & tril & (~src_is_bos)
    src_is_struct = (src_tok.unsqueeze(-1) == struct_ids_t).any(dim=-1) & tril & (~src_is_bos)
    src_is_nonhan = (src_tok.unsqueeze(-1) == non_han_t).any(dim=-1) & tril

    # Source token j is a clause opening: j > 0, j is Han, and j-1 is BOS / punct / struct
    is_boundary_pos = (
        (eval_inp == bos_id)
        | (eval_inp.unsqueeze(-1) == punct_set_t).any(dim=-1)
        | (eval_inp.unsqueeze(-1) == struct_ids_t).any(dim=-1)
    )  # [N, T]
    prev_was_boundary = F.pad(is_boundary_pos[:, :-1], (1, 0), value=False)  # [N, T]
    src_is_clause_open = prev_was_boundary[:, None, :].expand(N, T, T) & (~src_is_nonhan) & tril

    # Most recent punctuation strictly before t (j < t)
    # Find largest j < t where src_is_punct is True
    punct_j_strict = src_is_punct & (j_idx < t_idx)
    j_vals = torch.where(punct_j_strict, j_idx.expand(N, T, T), torch.full((N, T, T), -1, device=eval_inp.device))
    max_punct_j = j_vals.max(dim=-1, keepdim=True).values  # [N, T, 1]
    src_is_most_recent_punct = punct_j_strict & (j_idx == max_punct_j) & (max_punct_j >= 0)

    # Exact repeat of current char (j < t and inp[j] == inp[t], Han only)
    src_is_exact_repeat = (src_tok == cur_tok) & (j_idx < t_idx) & (~src_is_nonhan) & tril

    # Semantically similar Han char (desc cosine > 0.5, j < t, different char)
    pair_cos = desc_cos[cur_tok, src_tok]
    src_is_sem_sim = (pair_cos > 0.5) & (src_tok != cur_tok) & (j_idx < t_idx) & (~src_is_nonhan) & tril

    # Mutually exclusive partition of all causal positions j <= t!
    # Priority: BOS -> punct -> struct (\n/space) -> self (d=0 Han) -> clause_open -> exact_repeat -> sem_sim -> other_han
    m_bos = src_is_bos
    m_punct = src_is_punct & (~m_bos)
    m_struct = src_is_struct & (~m_bos) & (~m_punct)
    m_unk = (src_tok == 1) & tril & (~m_bos) & (~m_punct) & (~m_struct)
    m_self_han = (dist == 0) & (~src_is_nonhan) & tril
    m_clause_open = src_is_clause_open & (~m_self_han)
    m_repeat = src_is_exact_repeat & (~m_clause_open) & (~m_self_han)
    m_semsim = src_is_sem_sim & (~m_clause_open) & (~m_repeat) & (~m_self_han)
    used = m_bos | m_punct | m_struct | m_unk | m_self_han | m_clause_open | m_repeat | m_semsim
    m_other_han = tril & (~used)

    # Distance buckets
    dist_masks = {
        "d=0 (self)": (dist == 0) & tril,
        "d=1 (prev)": (dist == 1) & tril,
        "d=2": (dist == 2) & tril,
        "d=3": (dist == 3) & tril,
        "d=4..7": (dist >= 4) & (dist <= 7) & tril,
        "d>=8": (dist >= 8) & tril,
    }

    # Source-type masks (mutually exclusive partition + standalone overlapping checks)
    src_partition = {
        "BOS (~, j=0)": m_bos,
        "Prev punct (。，？！)": m_punct,
        "Struct (\\n, space)": m_struct,
        "Self Han (d=0)": m_self_han,
        "Clause opening Han": m_clause_open,
        "Exact Han repeat": m_repeat,
        "Sem-similar Han (cos>0.5)": m_semsim,
        "Other Han": m_other_han,
    }
    src_standalone = {
        "Most recent punct (j<t)": src_is_most_recent_punct,
        "Any punct (incl d=0)": src_is_punct,
        "Any clause opening (incl d=0)": src_is_clause_open,
        "Any exact Han repeat (j<t)": src_is_exact_repeat,
        "Any sem-sim Han (cos>0.5)": src_is_sem_sim,
        "Any non-Han (BOS+punct+struct)": m_bos | m_punct | m_struct | m_unk,
        "Any Han": ~src_is_nonhan & tril,
    }

    def summarize_masks(mask_dict, q_mask):
        out = {}
        for name, m in mask_dict.items():
            c_mass = (a_cln * m).sum(dim=-1)[q_mask].mean().item() * 100.0
            f_mass = (a_free * m).sum(dim=-1)[q_mask].mean().item() * 100.0
            out[name] = {
                "clean_pct": round(c_mass, 2),
                "free_pct": round(f_mass, 2),
                "shift_pp": round(f_mass - c_mass, 2),
            }
        return out

    # Entropy & expected distance & top-1 weight (measures sharp focus vs diffuse spread)
    def shape_stats(q_mask):
        eps = 1e-12
        h_cln = -(a_cln * (a_cln + eps).log()).sum(dim=-1)[q_mask].mean().item()
        h_free = -(a_free * (a_free + eps).log()).sum(dim=-1)[q_mask].mean().item()
        ed_cln = (a_cln * dist.clamp_min(0)).sum(dim=-1)[q_mask].mean().item()
        ed_free = (a_free * dist.clamp_min(0)).sum(dim=-1)[q_mask].mean().item()
        top1_cln = a_cln.max(dim=-1).values[q_mask].mean().item() * 100.0
        top1_free = a_free.max(dim=-1).values[q_mask].mean().item() * 100.0
        l1_tv = 0.5 * (a_free - a_cln).abs().sum(dim=-1)[q_mask].mean().item() * 100.0
        return {
            "entropy_clean_nats": round(h_cln, 3),
            "entropy_free_nats": round(h_free, 3),
            "entropy_shift_nats": round(h_free - h_cln, 3),
            "mean_dist_clean": round(ed_cln, 2),
            "mean_dist_free": round(ed_free, 2),
            "mean_dist_shift": round(ed_free - ed_cln, 2),
            "top1_weight_clean_pct": round(top1_cln, 2),
            "top1_weight_free_pct": round(top1_free, 2),
            "top1_weight_shift_pp": round(top1_free - top1_cln, 2),
            "total_variation_pp": round(l1_tv, 2),
        }

    # CAUSAL SURGERY: For each candidate destination mask M, build a hybrid attention pattern where:
    # - Necessity (clamp_M_only): freeze A10's total mass on M to clean (scaling M proportionally to match clean mass on M,
    #   and rescaling ~M proportionally to fill 1 - clean_mass_M), leaving all redistribution *outside* M free!
    # - Sufficiency (only_allow_M_shift): keep relative weights within M and within ~M at clean, ONLY changing the total mass
    #   on M from clean_mass_M to free_mass_M!
    def nll_of(lp):
        return -lp.gather(-1, eval_tgt.unsqueeze(-1)).squeeze(-1)

    nll_free = nll_of(lp_free)
    nll_ca = nll_of(lp_ca)
    full_CA_p = float((nll_ca[is_punct] - nll_free[is_punct]).mean().item())
    full_CA_all = float((nll_ca[valid] - nll_free[valid]).mean().item())

    def eval_mask_causality(m: torch.Tensor):
        # Necessity: keep a_free's internal structure, but force total mass on M back to clean_mass_M
        c_m = (a_cln * m).sum(dim=-1, keepdim=True)
        f_m = (a_free * m).sum(dim=-1, keepdim=True)
        # Only intervene where both M and ~M have non-trivial support
        ok = (f_m > 1e-9) & ((1.0 - f_m) > 1e-9) & (c_m > 1e-9) & ((1.0 - c_m) > 1e-9)
        a_nec = torch.where(
            ok,
            torch.where(m, a_free * (c_m / (f_m + 1e-12)), a_free * ((1.0 - c_m) / (1.0 - f_m + 1e-12))),
            a_free,
        )
        lp_nec = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_attn=a_nec)
        nec_drop_p = float((nll_of(lp_nec)[is_punct] - nll_free[is_punct]).mean().item())
        nec_drop_all = float((nll_of(lp_nec)[valid] - nll_free[valid]).mean().item())

        # Sufficiency: start from a_cln, ONLY change total mass on M to free_mass_M!
        a_suf = torch.where(
            ok,
            torch.where(m, a_cln * (f_m / (c_m + 1e-12)), a_cln * ((1.0 - f_m) / (1.0 - c_m + 1e-12))),
            a_cln,
        )
        lp_suf = forward_head_pos(eval_inp, W, embed, unembed, causal_mask, pos_map, l0h0_replace=mean_o00, l1h0_clamp_attn=a_suf)
        suf_recov_p = float((nll_ca[is_punct] - nll_of(lp_suf)[is_punct]).mean().item())
        suf_recov_all = float((nll_ca[valid] - nll_of(lp_suf)[valid]).mean().item())
        return {
            "necessity_drop_C_A_punct": round(nec_drop_p, 4),
            "necessity_pct_of_C_A_punct": round(100.0 * nec_drop_p / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            "sufficiency_recov_C_A_punct": round(suf_recov_p, 4),
            "sufficiency_pct_of_C_A_punct": round(100.0 * suf_recov_p / full_CA_p, 1) if abs(full_CA_p) > 1e-4 else None,
            "necessity_drop_C_A_all": round(nec_drop_all, 4),
            "sufficiency_recov_C_A_all": round(suf_recov_all, 4),
        }

    # Also test: "clamping ONLY d=1" vs "clamping ALL non-Han (BOS+punct+struct)" vs "clamping ONLY BOS" vs "clamping ONLY punct" vs "clamping ONLY Han"
    causal_targets = {
        "d=1 (prev char)": dist_masks["d=1 (prev)"],
        "d=0 (self)": dist_masks["d=0 (self)"],
        "BOS (~, j=0)": m_bos,
        "Prev punct (。，？！)": m_punct,
        "Struct (\\n, space)": m_struct,
        "All non-Han (BOS+punct+struct)": m_bos | m_punct | m_struct | m_unk,
        "Clause opening Han": m_clause_open,
        "Exact Han repeat (j<t)": src_is_exact_repeat,
        "Sem-similar Han (cos>0.5)": src_is_sem_sim,
    }
    causal_res = {name: eval_mask_causality(m) for name, m in causal_targets.items()}

    return {
        "label": label,
        "full_C_A_punct": round(full_CA_p, 4),
        "full_C_A_all": round(full_CA_all, 4),
        "shape_all": shape_stats(valid),
        "shape_punct": shape_stats(is_punct),
        "shape_nonpunct": shape_stats(is_nonp),
        "dist_all": summarize_masks(dist_masks, valid),
        "dist_punct": summarize_masks(dist_masks, is_punct),
        "dist_nonpunct": summarize_masks(dist_masks, is_nonp),
        "src_partition_all": summarize_masks(src_partition, valid),
        "src_partition_punct": summarize_masks(src_partition, is_punct),
        "src_partition_nonpunct": summarize_masks(src_partition, is_nonp),
        "src_standalone_punct": summarize_masks(src_standalone, is_punct),
        "causal_destination_surgery": causal_res,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    print(f"Running Follow-ups 1, 3, and 5 on {device} ({dtype})")

    raw_W = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    base_W = {k: v.to(device=device, dtype=dtype) for k, v in raw_W.items()}
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    id_map = {c: i for i, c in enumerate(vocab)}
    punct_ids_t = torch.tensor([id_map[c] for c in ["。", "，", "？", "！"]], device=device, dtype=torch.long)
    non_han = {0, 1, 2, 6, 8, 17, 18, 90}

    causal_mask = torch.ones(128, 128, device=device, dtype=torch.bool).tril()
    neutral_pos = torch.where(
        causal_mask,
        torch.zeros(128, 128, device=device, dtype=dtype),
        torch.full((128, 128), -100000.0, device=device, dtype=dtype),
    )

    gen_poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_eval = torch.tensor([s[:48] for s in gen_poems[:200]], device=device, dtype=torch.long)
    gen_ref = torch.tensor([s[:48] for s in gen_poems[200:600]], device=device, dtype=torch.long)
    gen_ref_inp, gen_eval_inp, gen_eval_tgt = gen_ref[:, :-1], gen_eval[:, :-1], gen_eval[:, 1:]

    # Strictly disjoint 2-ch and 7-ch metered batches from poems[:200] (ZERO overlap with gen_ref = poems[200:600]!)
    flat_eval = [tid for s in gen_poems[:200] for tid in s if tid not in non_han]
    han_streams = [flat_eval[i : i + 45] for i in range(0, len(flat_eval) - 45, 45)][:150]
    metered_evals = {}
    for clen in [2, 7]:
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

    embed = (base_W["input.word"] + base_W["input.meaning"] @ base_W["descriptors"]).T
    unembed = (base_W["output.word"] + base_W["output.meaning"] @ base_W["descriptors"]).T

    # ==========================================================================
    # ITEM 1: All 8 combinations of position.{0,1,2} + L0H0 vs L1H0 split
    # ==========================================================================
    print("\n=== ITEM 1: Positional-Bias Decomposition (8 combos + L0H0/L1H0 split) ===")
    p0, p1, p2, pn = base_W["position.0"], base_W["position.1"], base_W["position.2"], neutral_pos
    item1_configs = [
        ("pos_111_original",         {"L0H0": p0, "L1H0": p0, "L0H1": p1, "L1H1": p1, "Pointer": p2}),
        ("pos_011_no_pos0",          {"L0H0": pn, "L1H0": pn, "L0H1": p1, "L1H1": p1, "Pointer": p2}),
        ("pos_101_no_pos1",          {"L0H0": p0, "L1H0": p0, "L0H1": pn, "L1H1": pn, "Pointer": p2}),
        ("pos_110_no_pos2",          {"L0H0": p0, "L1H0": p0, "L0H1": p1, "L1H1": p1, "Pointer": pn}),
        ("pos_001_only_pos2",        {"L0H0": pn, "L1H0": pn, "L0H1": pn, "L1H1": pn, "Pointer": p2}),
        ("pos_010_only_pos1",        {"L0H0": pn, "L1H0": pn, "L0H1": p1, "L1H1": p1, "Pointer": pn}),
        ("pos_100_only_pos0",        {"L0H0": p0, "L1H0": p0, "L0H1": pn, "L1H1": pn, "Pointer": pn}),
        ("pos_000_all_neutral_AD",   {"L0H0": pn, "L1H0": pn, "L0H1": pn, "L1H1": pn, "Pointer": pn}),
        # Head-level split of position.0 (keeping pos1, pos2 intact)
        ("split_L0H0_neutral_only",  {"L0H0": pn, "L1H0": p0, "L0H1": p1, "L1H1": p1, "Pointer": p2}),
        ("split_L1H0_neutral_only",  {"L0H0": p0, "L1H0": pn, "L0H1": p1, "L1H1": p1, "Pointer": p2}),
    ]
    item1_results = {}
    for name, pm in item1_configs:
        r, _, _, _ = eval_full_metrics(
            base_W, embed, unembed, causal_mask, pm,
            gen_ref_inp, gen_eval_inp, gen_eval_tgt, metered_evals, punct_ids_t, with_extras=True
        )
        item1_results[name] = {k: (round(v, 5) if isinstance(v, float) and not math.isnan(v) else v) for k, v in r.items()}
        print(
            f"  {name:24s} | NLL={r['baseline_nll_all']:.3f} D_init_p={r['D_init_punct']:+.4f} "
            f"C_AV_p={r['C_AV_punct']:+.4f} ({r['recov_ratio_punct']*100:5.1f}%) "
            f"C_A_p={r['C_A_punct']:+.4f} frz={r['frozen_C_AV_punct']:+.4f} "
            f"d1={r['d1_clean_pct']:4.1f}% ({r['d1_shift_pp']:+5.2f}pp) "
            f"ΔAUC={r['auroc_lift']:+.4f} Δ01127={r['desc01127_drop_C_A_punct']:+.4f} "
            f"m2v7={r['meter_contrast_2v7_auroc']:+.4f}"
        )

    # ==========================================================================
    # ITEM 3: Where does L1H0's attention go in A vs A_D vs L1H0_neutral_only?
    # ==========================================================================
    print("\n=== ITEM 3: Where Does L1H0 Attention Go? (A vs A_D vs L1H0_neutral_only) ===")
    item3_results = {}
    for lbl, pm in [
        ("A_original", item1_configs[0][1]),
        ("split_L1H0_neutral_only", item1_configs[9][1]),
        ("A_D_all_neutral", item1_configs[7][1]),
    ]:
        ar = analyze_attention_destinations(
            lbl, base_W, embed, unembed, causal_mask, pm,
            gen_ref_inp, gen_eval_inp, gen_eval_tgt, punct_ids_t, id_map
        )
        item3_results[lbl] = ar
        print(f"\n  [{lbl}] full C_A_punct = {ar['full_C_A_punct']:+.4f} | shape(punct): {ar['shape_punct']}")
        print("    Distance shift at punct targets:")
        for dn, dv in ar["dist_punct"].items():
            print(f"      {dn:14s}: {dv['clean_pct']:5.2f}% -> {dv['free_pct']:5.2f}% ({dv['shift_pp']:+6.2f} pp)")
        print("    Mutually exclusive source partition at punct targets:")
        for sn, sv in ar["src_partition_punct"].items():
            print(f"      {sn:26s}: {sv['clean_pct']:5.2f}% -> {sv['free_pct']:5.2f}% ({sv['shift_pp']:+6.2f} pp)")
        print("    Causal destination surgery (Necessity / Sufficiency % of C_A_punct):")
        for cn, cv in ar["causal_destination_surgery"].items():
            print(f"      {cn:30s}: nec={cv['necessity_drop_C_A_punct']:+.4f} ({cv['necessity_pct_of_C_A_punct']}%) | suf={cv['sufficiency_recov_C_A_punct']:+.4f} ({cv['sufficiency_pct_of_C_A_punct']}%)")

    # ==========================================================================
    # ITEM 5: Initial Ablation Damage vs. Compensation Confound Across Variants
    # ==========================================================================
    print("\n=== ITEM 5: Initial Ablation Damage (D_init) vs. Compensation & Recovery ===")
    trainable_keys = sorted(k for k in base_W if k not in FROZEN_KEYS)
    trainable_stds = {k: float(base_W[k].std(unbiased=True).item()) for k in trainable_keys}
    uniform_bias = torch.zeros_like(base_W["bias"])
    orig_pm = item1_configs[0][1]
    neut_pm = item1_configs[7][1]

    def run_damage_suite(label, rand_w, shuf_d, use_neut, use_unif_b, n_seeds, init_scale_mult=1.0, init_mode="empirical_std"):
        rows = []
        for s_i in range(n_seeds):
            g = torch.Generator(device=device)
            g.manual_seed(20000 + s_i)
            W = {}
            for k, v in base_W.items():
                if k in FROZEN_KEYS:
                    W[k] = v.clone()
                elif not rand_w:
                    W[k] = v.clone()
                else:
                    if init_mode == "empirical_std":
                        sd = trainable_stds[k] * init_scale_mult
                    elif init_mode == "uniform_sd":
                        sd = init_scale_mult
                    W[k] = torch.randn(v.shape, generator=g, device=device, dtype=dtype) * sd
            if shuf_d:
                perm = torch.randperm(384, generator=g, device=device)
                W["descriptors"] = W["descriptors"][:, perm]
            if use_unif_b:
                W["bias"] = uniform_bias.clone()
            emb = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
            unemb = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
            pm = neut_pm if use_neut else orig_pm
            r, _, _, _ = eval_full_metrics(
                W, emb, unemb, causal_mask, pm,
                gen_ref_inp, gen_eval_inp, gen_eval_tgt, metered_evals, punct_ids_t, with_extras=False
            )
            rows.append(r)

        def agg(key):
            arr = np.array([x[key] for x in rows], dtype=np.float64)
            v = arr[~np.isnan(arr)]
            return round(float(np.mean(v)), 5) if len(v) else None, round(float(np.std(v, ddof=1)), 5) if len(v) > 1 else 0.0

        out = {"n": n_seeds}
        for k in ["baseline_nll_all", "D_init_all", "D_init_punct", "D_init_auroc", "l0h0_pert_norm", "l0h0_rel_pert",
                  "C_AV_all", "C_AV_punct", "C_A_punct", "auroc_lift", "d1_shift_pp"]:
            mu, sd = agg(k)
            out[k] = {"mean": mu, "std": sd}
        # Ratio of means (stable even when individual seeds cross 0)
        dip = out["D_init_punct"]["mean"]
        dia = out["D_init_all"]["mean"]
        diau = out["D_init_auroc"]["mean"]
        out["ratio_C_AV_p_over_D_init_p"] = round(out["C_AV_punct"]["mean"] / dip, 4) if abs(dip) > 1e-4 else None
        out["ratio_C_A_p_over_D_init_p"] = round(out["C_A_punct"]["mean"] / dip, 4) if abs(dip) > 1e-4 else None
        out["ratio_C_AV_a_over_D_init_a"] = round(out["C_AV_all"]["mean"] / dia, 4) if abs(dia) > 1e-4 else None
        out["ratio_auroc_over_D_init_auroc"] = round(out["auroc_lift"]["mean"] / diau, 4) if abs(diau) > 1e-4 else None
        print(
            f"  {label:28s} (n={n_seeds:2d}) | NLL={out['baseline_nll_all']['mean']:.3f} | "
            f"D_init_p={dip:+.4f} D_init_a={dia:+.4f} D_auc={diau:+.4f} relPert={out['l0h0_rel_pert']['mean']:.3f} | "
            f"C_AV_p={out['C_AV_punct']['mean']:+.4f} C_A_p={out['C_A_punct']['mean']:+.4f} "
            f"recov_p={out['ratio_C_AV_p_over_D_init_p']}"
        )
        return out

    item5_results = {
        # Trained variants
        "A_trained_original":      run_damage_suite("A_trained_original",      False, False, False, False, 1),
        "A_E_trained_unif_bias":   run_damage_suite("A_E_trained_unif_bias",   False, False, False, True,  1),
        "A_D_trained_neutral_pos": run_damage_suite("A_D_trained_neutral_pos", False, False, True,  False, 1),
        "A_C_trained_shuf_desc":   run_damage_suite("A_C_trained_shuf_desc",   False, True,  False, False, 20),
        "A_F_trained_minimal":     run_damage_suite("A_F_trained_minimal",     False, True,  True,  True,  20),
        # Untrained variants (N = 50 seeds for fast exact check alongside existing N=100)
        "B_untrained_1x_emp":      run_damage_suite("B_untrained_1x_emp",      True,  False, False, False, 50, 1.0, "empirical_std"),
        "C_untrained_shuf_desc":   run_damage_suite("C_untrained_shuf_desc",   True,  True,  False, False, 50, 1.0, "empirical_std"),
        "D_untrained_neutral_pos": run_damage_suite("D_untrained_neutral_pos", True,  False, True,  False, 50, 1.0, "empirical_std"),
        "E_untrained_unif_bias":   run_damage_suite("E_untrained_unif_bias",   True,  False, False, True,  50, 1.0, "empirical_std"),
        "F_untrained_minimal":     run_damage_suite("F_untrained_minimal",     True,  True,  True,  True,  50, 1.0, "empirical_std"),
        # Scale sweep on Untrained B to match/exceed Trained A's perturbation norm & test positive D_init!
        "B_untrained_2x_emp":      run_damage_suite("B_untrained_2x_emp",      True,  False, False, False, 30, 2.0, "empirical_std"),
        "B_untrained_4x_emp":      run_damage_suite("B_untrained_4x_emp",      True,  False, False, False, 30, 4.0, "empirical_std"),
        "B_untrained_xavier":      run_damage_suite("B_untrained_xavier",      True,  False, False, False, 30, 1.0/math.sqrt(128.0), "uniform_sd"),
        # Hybrid control: Trained weights EXCEPT L0H0 & L1H0 reinitialized (trained model with random short heads!)
    }

    # Bonus surgical control for Item 5:
    # Take Trained A, keep everything trained (so the model ACTUALLY performs the task well and has real D_init if L0H0 works!),
    # Test TWO hybrid controls (N = 30 seeds each):
    #   (H1) Trained A with ONLY L1H0 randomly reinitialized (real L0H0 damage D_init_punct ~ +0.40, can random L1H0 compensate?)
    #   (H2) Trained A with ONLY L0H0 randomly reinitialized (does trained L1H0 react to random L0H0 ablation?)
    print("\n  [Bonus Surgical Damage-Matched Controls on Trained A (N=30 each)]")
    l1h0_keys = {"layers.1.heads.0.q", "layers.1.heads.0.k", "layers.1.heads.0.v", "layers.1.heads.0.o"}
    l0h0_keys = {"layers.0.heads.0.q", "layers.0.heads.0.k", "layers.0.heads.0.v", "layers.0.heads.0.o"}
    for h_lbl, target_keys in [("H1_trained_random_L1H0", l1h0_keys), ("H2_trained_random_L0H0", l0h0_keys)]:
        rows = []
        for s_i in range(30):
            g = torch.Generator(device=device)
            g.manual_seed(30000 + s_i)
            W = {k: v.clone() for k, v in base_W.items()}
            for tk in target_keys:
                W[tk] = torch.randn(W[tk].shape, generator=g, device=device, dtype=dtype) * trainable_stds[tk]
            r, _, _, _ = eval_full_metrics(
                W, embed, unembed, causal_mask, orig_pm,
                gen_ref_inp, gen_eval_inp, gen_eval_tgt, metered_evals, punct_ids_t, with_extras=False
            )
            rows.append(r)
        out = {"n": 30}
        for k in ["baseline_nll_all", "D_init_all", "D_init_punct", "D_init_auroc", "l0h0_rel_pert",
                  "C_AV_all", "C_AV_punct", "C_A_punct", "auroc_lift", "d1_shift_pp"]:
            arr = np.array([x[k] for x in rows], dtype=np.float64)
            out[k] = {"mean": round(float(arr.mean()), 5), "std": round(float(arr.std(ddof=1)), 5)}
        dip = out["D_init_punct"]["mean"]
        out["ratio_C_AV_p_over_D_init_p"] = round(out["C_AV_punct"]["mean"] / dip, 4) if abs(dip) > 1e-4 else None
        out["ratio_C_A_p_over_D_init_p"] = round(out["C_A_punct"]["mean"] / dip, 4) if abs(dip) > 1e-4 else None
        item5_results[h_lbl] = out
        print(
            f"  {h_lbl:28s} (n=30) | NLL={out['baseline_nll_all']['mean']:.3f} | "
            f"D_init_p={dip:+.4f} D_init_a={out['D_init_all']['mean']:+.4f} D_auc={out['D_init_auroc']['mean']:+.4f} | "
            f"C_AV_p={out['C_AV_punct']['mean']:+.4f} C_A_p={out['C_A_punct']['mean']:+.4f} "
            f"d1={out['d1_shift_pp']['mean']:+.2f}pp ΔAUC={out['auroc_lift']['mean']:+.4f} recov_p={out['ratio_C_AV_p_over_D_init_p']}"
        )

    payload = {
        "meta": {"device": str(device), "dtype": "float64", "elapsed_seconds": round(time.time() - t0, 2)},
        "item1_positional_decomposition": item1_results,
        "item3_attention_destinations": item3_results,
        "item5_damage_vs_compensation": item5_results,
    }
    out_path = OUT_DIR / "followup_135_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved follow-up 1/3/5 results -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
