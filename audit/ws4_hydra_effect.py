#!/usr/bin/env python3
"""Workstream 4: Hydra Effect & Adaptive Compensation Analysis (McGrath et al., 2023, arXiv:2307.15771).

Strictly read-only on checkpoint and all existing files in
.

Writes ONLY:
  - audit/ws4_hydra_results.json
  - audit/figures/fig_hydra_*.svg

Scientific Goal:
Decompose observed ablation redundancy / super-additivity (especially L0H0 -> L1H0 on
punctuation, and across all 19 architecturally valid upstream -> downstream pairs) into:
  1. Genuine Adaptive Compensation (True Hydra Effect): D actively changes its computation
     (D_abl != D_clean), and that change causally reduces ablation damage (proven by
     freezing D = D_clean while U is ablated).
  2. Static Redundancy (Non-Adaptive Backup / Softmax Saturation): D keeps the exact same
     output vector, yet removing both U and D hurts super-additively via softmax curvature.
  3. RMSNorm Rescaling Artifact (Passive Normalization Amplification): Ablating U reduces
     ||x||, increasing gamma = 1 / rms(x) and passively scaling up surviving components.
  4. Anti-Repair / Cascading Disruption: D's adaptation to U's ablation actually worsens loss.
"""

from __future__ import annotations

import html
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data" / "external_poetry"
AUDIT_DIR = ROOT / "audit"
FIG_DIR = AUDIT_DIR / "figures"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(ROOT / "src"))
import daughter as dmod  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_DAUGHTER  # noqa: E402

# Topological stages of Daughter's 7 primary computational components
STAGES = [
    ["L0H0", "L0H1"],  # Stage 0
    ["L0MLP"],         # Stage 1
    ["L1H0", "L1H1"],  # Stage 2
    ["L1MLP"],         # Stage 3
    ["Pointer"],       # Stage 4
]
COMP_STAGE = {c: s for s, group in enumerate(STAGES) for c in group}
ALL_COMPS = [c for group in STAGES for c in group]
RESIDUAL_COMPS = [c for c in ALL_COMPS if c != "Pointer"]
UPSTREAM_COMPS = [c for c in ALL_COMPS if COMP_STAGE[c] < 4]  # all 6 except Pointer
RMSNORM_SITES = ["L0attn", "L0mlp", "L1attn", "L1mlp", "final"]
# Which RMSNorm sites are strictly downstream of each component U
DOWNSTREAM_NORMS = {
    "L0H0": ["L0mlp", "L1attn", "L1mlp", "final"],
    "L0H1": ["L0mlp", "L1attn", "L1mlp", "final"],
    "L0MLP": ["L1attn", "L1mlp", "final"],
    "L1H0": ["L1mlp", "final"],
    "L1H1": ["L1mlp", "final"],
    "L1MLP": ["final"],
}
DOWNSTREAM_COMPS = {
    u: [d for d in ALL_COMPS if COMP_STAGE[d] > COMP_STAGE[u]]
    for u in UPSTREAM_COMPS
}
ALL_19_PAIRS: list[tuple[str, str]] = [
    (u, d) for u in UPSTREAM_COMPS for d in DOWNSTREAM_COMPS[u]
]
assert len(ALL_19_PAIRS) == 19, f"Expected 19 pairs, got {len(ALL_19_PAIRS)}"

PUNCT_IDS = (2, 8, 18, 90)  # 。 ， ？ ！


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    arr = np.array([1.0 if (np.isnan(p) or p < 0) else float(p) for p in pvals], dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


class HydraDaughter:
    """Read-only GPU Daughter supporting exact component replacement & per-site RMSNorm freezing."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float64) -> None:
        base = dmod.Daughter.load(str(SEED_DIR), dtype=dtype)
        self.W = {k: v.to(device=device, dtype=dtype) for k, v in base.W.items()}
        self.c = base.c
        self.vocab = base.vocab
        self.ch2id = base.id
        self.device = device
        self.dtype = dtype
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T
        # Centered unembed for exact direct centered logit attribution (DLA)
        self.unembed_centered = self.unembed - self.unembed.mean(dim=0, keepdim=True)

    @staticmethod
    def _rms_scale(x: torch.Tensor) -> torch.Tensor:
        return torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def _scores(self, x: torch.Tensor, name: str, index: int) -> torch.Tensor:
        T = x.shape[1]
        D = self.c["width"]
        half = D // 2
        q = x @ self.W[name + ".q"].T
        k = x @ self.W[name + ".k"].T
        k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
        s = (q @ k.transpose(1, 2)) / math.sqrt(D) + self.W[f"position.{index}"][:T, :T]
        tril = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        return s.masked_fill(~tril, float("-inf"))

    @torch.no_grad()
    def forward(
        self,
        ids: torch.Tensor,
        *,
        replace_acts: dict[str, torch.Tensor] | None = None,
        freeze_gammas: dict[str, torch.Tensor] | None = None,
        record_all: bool = False,
    ) -> dict[str, Any]:
        replace_acts = replace_acts or {}
        freeze_gammas = freeze_gammas or {}
        T = ids.shape[1]
        x = self.embed[ids]

        comps: dict[str, torch.Tensor] = {}
        attns: dict[str, torch.Tensor] = {}
        gammas: dict[str, torch.Tensor] = {}

        for l in range(2):
            site_attn = f"L{l}attn"
            g_attn = freeze_gammas[site_attn] if site_attn in freeze_gammas else self._rms_scale(x)
            if record_all:
                gammas[site_attn] = g_attn
            h = x * g_attn

            add = torch.zeros_like(x)
            for i in range(2):
                cname = f"L{l}H{i}"
                n = f"layers.{l}.heads.{i}"
                if cname in replace_acts:
                    ho = replace_acts[cname]
                    if record_all:
                        a = self._scores(h, n, i).softmax(dim=-1)
                        attns[cname] = a
                else:
                    a = self._scores(h, n, i).softmax(dim=-1)
                    ho = (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
                    if record_all:
                        attns[cname] = a
                if record_all:
                    comps[cname] = ho
                add = add + ho
            x = x + add

            site_mlp = f"L{l}mlp"
            g_mlp = freeze_gammas[site_mlp] if site_mlp in freeze_gammas else self._rms_scale(x)
            if record_all:
                gammas[site_mlp] = g_mlp
            mname = f"L{l}MLP"
            if mname in replace_acts:
                mo = replace_acts[mname]
            else:
                act = ((x * g_mlp) @ self.W[f"layers.{l}.first"].T).relu()
                mo = act @ self.W[f"layers.{l}.second"].T
            if record_all:
                comps[mname] = mo
            x = x + mo

        g_final = freeze_gammas["final"] if "final" in freeze_gammas else self._rms_scale(x)
        if record_all:
            gammas["final"] = g_final
        x_norm_unembed = x * (freeze_gammas["final_unembed_only"] if "final_unembed_only" in freeze_gammas else g_final)
        x_norm_ptr = x * (self._rms_scale(x) if "final_unembed_only" in freeze_gammas else g_final)

        logits = x_norm_unembed @ self.unembed.T + self.W["bias"][:T]
        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        else:
            ptr_s = self._scores(x_norm_ptr, "pointer", 2)
        if record_all:
            comps["Pointer"] = ptr_s
            attns["Pointer"] = ptr_s.softmax(dim=-1)

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-300 if self.dtype == torch.float64 else 1e-30)
        log_probs = probs.log()
        return {
            "log_probs": log_probs,
            "logits": logits,
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "copied": copied,
            "comps": comps,
            "attns": attns,
            "gammas": gammas,
        }


# ------------------------------------------------------------------------------
# Dataset Builders (3 Datasets: Generated, Controlled Behavioral, External Human)
# ------------------------------------------------------------------------------
def load_all_datasets(m: HydraDaughter) -> dict[str, dict[str, Any]]:
    device = m.device
    ch2id = m.ch2id
    vocab_set = set(m.vocab)
    datasets: dict[str, dict[str, Any]] = {}

    # 1. Generated Held-Out Poetry (n = 1,000, T = 48)
    poems = json.loads((RESULTS_DIR / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_np = np.array(poems, dtype=np.int64)  # [1000, 48]
    N_gen, T_gen = poems_np.shape
    tgt_gen = poems_np[:, 1:]  # [1000, 47]
    valid_gen = np.ones((N_gen, T_gen - 1), dtype=bool)
    punct_gen = np.isin(tgt_gen, PUNCT_IDS)
    repeat_gen = np.zeros((N_gen, T_gen - 1), dtype=bool)
    for i in range(N_gen):
        seen = {int(poems_np[i, 0])}
        for t in range(T_gen - 1):
            y = int(poems_np[i, t + 1])
            if y in seen:
                repeat_gen[i, t] = True
            seen.add(y)
    datasets["gen_poems"] = {
        "name": "Generated Held-Out Poetry (n=1,000)",
        "ids": torch.tensor(poems_np, dtype=torch.long, device=device),
        "targets": torch.tensor(tgt_gen, dtype=torch.long, device=device),  # aligned to pred pos 0..T-2
        "pred_slice": slice(0, T_gen - 1),
        "valid_pos_mask": torch.ones((N_gen, T_gen), dtype=torch.bool, device=device),
        "slices": {
            "overall": valid_gen,
            "punct": punct_gen,
            "repeat": repeat_gen,
        },
        "lengths": np.full(N_gen, T_gen, dtype=np.int64),
    }

    # 2. Controlled Behavioral Prompts (exact same generators & seed as phase6a!)
    rng = np.random.default_rng(10500)
    _ = rng.integers(0, 384, size=(1000, 31))

    # 2a. Controlled Punctuation (n=400, T=10, target at final pos = '。')
    c_p, t_p = [], []
    for pi in range(1000):
        seq = poems[pi]
        for pos in range(4, 30):
            if seq[pos] == 2 and seq[pos - 1] != 2 and len(c_p) < 400:
                pref = seq[:pos]
                if len(pref) >= 10:
                    c_p.append(pref[-10:])
                    t_p.append(2)
                    break
    # Advance rng for reduplication (400) so idiom/refrain match phase6a identically
    redup_cands = list(dict.fromkeys([ch2id[c] for c in "盈輕慢微微淡淡慢慢深深遠遠長長青青白白紅紅冷冷暖暖靜靜戀戀念念" if c in ch2id]))
    for i in range(400):
        x = redup_cands[i % len(redup_cands)]
        y = int(rng.integers(25, 300))
        while y == x:
            y = int(rng.integers(25, 300))
        _ = int(rng.integers(25, 300))

    # 2b. Controlled Idiom Completion (n=400, T=5, target at final pos)
    idioms = [
        ("女", "兒"), ("原", "來"), ("親", "愛"), ("蝶", "衣"), ("鈴", "聲"), ("情", "債"),
        ("今", "年"), ("去", "年"), ("歲", "月"), ("愛", "你"), ("喚", "你"), ("買", "花"),
    ]
    c_i, t_i = [], []
    for idx in range(400):
        a_ch, b_ch = idioms[idx % len(idioms)]
        a_id, b_id = ch2id[a_ch], ch2id[b_ch]
        lead = [0, int(rng.integers(10, 120)), 2, 0]
        corr_a = int(rng.integers(10, 350))
        while corr_a == a_id:
            corr_a = int(rng.integers(10, 350))
        _ = [int(rng.integers(10, 350)), int(rng.integers(10, 350)), int(rng.integers(10, 350))]
        c_i.append(lead + [a_id])
        t_i.append(b_id)

    # Advance rng for pronoun (400) & semantic (400)
    for _ in range(400):
        _ = int(rng.integers(5, 100)); _ = int(rng.integers(10, 200))
    for _ in range(400):
        _ = int(rng.integers(5, 150)); _ = int(rng.integers(5, 300)); _ = int(rng.integers(5, 300))

    # 2c. Controlled Refrain Continuation (n=400, T=8, target at final pos)
    c_rf, t_rf = [], []
    for idx in range(400):
        a, b, c = rng.integers(15, 320, size=3).tolist()
        x, y, z = rng.integers(15, 320, size=3).tolist()
        while c == z:
            z = int(rng.integers(15, 320))
        c_rf.append([0, a, b, c, 2, 0, a, b])
        t_rf.append(c)

    for key, label, seqs, tgts in [
        ("ctrl_punct", "Controlled Punctuation Prompts (n=400)", c_p, t_p),
        ("ctrl_idiom", "Controlled Idiom Prompts (n=400)", c_i, t_i),
        ("ctrl_refrain", "Controlled Refrain/Copy Prompts (n=400)", c_rf, t_rf),
    ]:
        arr = np.array(seqs, dtype=np.int64)
        N_c, T_c = arr.shape
        tgt_arr = np.array(tgts, dtype=np.int64)[:, None]  # [N, 1] at last position
        datasets[key] = {
            "name": label,
            "ids": torch.tensor(arr, dtype=torch.long, device=device),
            "targets": torch.tensor(tgt_arr, dtype=torch.long, device=device),
            "pred_slice": slice(T_c - 1, T_c),
            "valid_pos_mask": torch.ones((N_c, T_c), dtype=torch.bool, device=device),
            "slices": {"target": np.ones((N_c, 1), dtype=bool)},
            "lengths": np.full(N_c, T_c, dtype=np.int64),
        }

    # 3. External Human Chinese Poetry (Full n=400 matching phase6c + Zero-<unk> Clean n=244)
    def load_ext(fname: str) -> list[dict]:
        return json.loads((DATA_DIR / fname).read_text(encoding="utf-8"))

    tang300 = load_ext("tang300.json")
    tang0 = load_ext("poet_tang_0.json")
    tang1 = load_ext("poet_tang_1000.json")
    song300 = load_ext("song300.json")
    song0 = load_ext("ci_song_0.json")
    huajian = []
    for j in range(1, 6):
        huajian.extend(load_ext(f"huajianji_{j}.json"))
    yuanqu = load_ext("yuanqu.json")

    def to_trad(text: str, conv: bool) -> str:
        return "".join(SIMP_TO_TRAD_DAUGHTER.get(ch, ch) for ch in text) if conv else text

    raw_corpora = [
        ("classical_tang_native_trad", tang300 + tang0 + tang1, False),
        ("romantic_song_ci_trad_mapped", song300 + song0, True),
        ("romantic_huajianji_trad_mapped", huajian, True),
        ("vernacular_yuanqu_trad_mapped", yuanqu[:1500], True),
    ]

    eligible_seqs = []
    seen_zero_unk = set()
    zero_unk_seqs = []

    for cname, items, do_conv in raw_corpora:
        for it in items:
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = to_trad("\n".join(paras).strip(), do_conv)
            if len(txt) >= 16:
                txt_clip = txt[:120]
                ids = [0] + [ch2id.get(ch, 1) for ch in txt_clip]
                cov = sum(1 for tid in ids[1:] if tid != 1) / len(txt_clip)
                if cov >= 0.50:
                    eligible_seqs.append((cname, ids))
            # Also collect unique zero-<unk> authentic couplets/lines (len >= 6)
            for line in paras:
                ltxt = to_trad(line.strip(), do_conv)
                if len(ltxt) >= 6 and all(ch in vocab_set for ch in ltxt) and ltxt not in seen_zero_unk:
                    seen_zero_unk.add(ltxt)
                    zero_unk_seqs.append([0] + [ch2id[ch] for ch in ltxt])

    # Also scan remainder of yuanqu for zero-unk lines so we have exact match to earlier count (244)
    for it in yuanqu[1500:]:
        for line in it.get("paragraphs", []):
            ltxt = to_trad(line.strip(), True)
            if len(ltxt) >= 6 and all(ch in vocab_set for ch in ltxt) and ltxt not in seen_zero_unk:
                seen_zero_unk.add(ltxt)
                zero_unk_seqs.append([0] + [ch2id[ch] for ch in ltxt])

    # 3a. External Full n=400 (exact same seed 10950 & filtering as phase6c!)
    rng_ext = np.random.default_rng(10950)
    sel_all = [(g, s[:48]) for g, s in eligible_seqs if len(s) >= 24]
    rng_ext.shuffle(sel_all)
    sel_eval = sel_all[: min(400, len(sel_all))]
    N_ext = len(sel_eval)
    T_ext = 48
    ext_ids = np.zeros((N_ext, T_ext), dtype=np.int64)
    ext_valid_pos = np.zeros((N_ext, T_ext), dtype=bool)
    ext_valid_tgt = np.zeros((N_ext, T_ext - 1), dtype=bool)
    ext_punct_tgt = np.zeros((N_ext, T_ext - 1), dtype=bool)
    ext_repeat_tgt = np.zeros((N_ext, T_ext - 1), dtype=bool)
    ext_lens = np.zeros(N_ext, dtype=np.int64)
    for i, (_, s) in enumerate(sel_eval):
        L = len(s)
        ext_lens[i] = L
        ext_ids[i, :L] = s
        ext_valid_pos[i, :L] = True
        for t in range(L - 1):
            tgt = s[t + 1]
            if tgt != 1:
                ext_valid_tgt[i, t] = True
                if tgt in PUNCT_IDS:
                    ext_punct_tgt[i, t] = True
                if tgt in s[: t + 1]:
                    ext_repeat_tgt[i, t] = True
    datasets["ext_full"] = {
        "name": f"External Human Chinese Poetry (n={N_ext}, in-vocab targets)",
        "ids": torch.tensor(ext_ids, dtype=torch.long, device=device),
        "targets": torch.tensor(ext_ids[:, 1:], dtype=torch.long, device=device),
        "pred_slice": slice(0, T_ext - 1),
        "valid_pos_mask": torch.tensor(ext_valid_pos, dtype=torch.bool, device=device),
        "slices": {
            "overall": ext_valid_tgt,
            "punct": ext_punct_tgt,
            "repeat": ext_repeat_tgt,
        },
        "lengths": ext_lens,
    }

    # 3b. External Zero-<unk> Clean Couplets (ZERO <unk> anywhere in context or targets!)
    N_zu = len(zero_unk_seqs)
    T_zu = max(len(s) for s in zero_unk_seqs)
    zu_ids = np.zeros((N_zu, T_zu), dtype=np.int64)
    zu_valid_pos = np.zeros((N_zu, T_zu), dtype=bool)
    zu_valid_tgt = np.zeros((N_zu, T_zu - 1), dtype=bool)
    zu_punct_tgt = np.zeros((N_zu, T_zu - 1), dtype=bool)
    zu_lens = np.zeros(N_zu, dtype=np.int64)
    for i, s in enumerate(zero_unk_seqs):
        L = len(s)
        zu_lens[i] = L
        zu_ids[i, :L] = s
        zu_valid_pos[i, :L] = True
        for t in range(L - 1):
            tgt = s[t + 1]
            assert tgt != 1, "Zero-unk subset must contain no <unk>!"
            zu_valid_tgt[i, t] = True
            if tgt in PUNCT_IDS:
                zu_punct_tgt[i, t] = True
    datasets["ext_zero_unk"] = {
        "name": f"External Zero-<unk> Clean Couplets (n={N_zu}, 0% OOV)",
        "ids": torch.tensor(zu_ids, dtype=torch.long, device=device),
        "targets": torch.tensor(zu_ids[:, 1:], dtype=torch.long, device=device),
        "pred_slice": slice(0, T_zu - 1),
        "valid_pos_mask": torch.tensor(zu_valid_pos, dtype=torch.bool, device=device),
        "slices": {
            "overall": zu_valid_tgt,
            "punct": zu_punct_tgt,
        },
        "lengths": zu_lens,
    }
    return datasets


# ------------------------------------------------------------------------------
# Baseline Builders (Zero, Leave-One-Out Mean, Matched-Replacement)
# ------------------------------------------------------------------------------
def build_baselines(
    clean_comps: dict[str, torch.Tensor],
    valid_pos_mask: torch.Tensor,
    lengths: np.ndarray,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build exact Zero, Leave-One-Out Mean, and Matched-Replacement tensors for all 6 upstream comps.
    Also builds Pointer baseline (only needed if Pointer is ablated in Both-Off checks).
    """
    N, T = valid_pos_mask.shape
    device = valid_pos_mask.device
    dtype = clean_comps["L0H0"].dtype

    # Matched-replacement permutation: for each sequence i with length L_i, pick a donor j != i
    # that has length >= L_i so valid positions never receive padding activations!
    # Sort indices by length ascending; for each i, pick next index in sorted order (wrapping around
    # within the longest group if needed).
    order = np.argsort(lengths, kind="stable")
    donor_idx = np.empty(N, dtype=np.int64)
    for rank, i in enumerate(order):
        # Find next item with length >= lengths[i]; if i is the longest, pair with second-longest
        if rank + 1 < N:
            donor_idx[i] = order[rank + 1]
        else:
            # Find another index with max length, or fallback to rank-1
            donor_idx[i] = order[rank - 1]
    # For fixed-length datasets (all lengths equal), this is an exact cyclic shift-by-1 derangement!
    donor_t = torch.tensor(donor_idx, dtype=torch.long, device=device)

    baselines: dict[str, dict[str, torch.Tensor]] = {"zero": {}, "mean": {}, "replace": {}}
    v_f = valid_pos_mask.to(dtype=dtype)  # [N, T]
    pos_counts = v_f.sum(dim=0)           # [T]
    total_valid = v_f.sum().clamp(min=1.0)

    for c in RESIDUAL_COMPS:
        act = clean_comps[c]  # [N, T, D]
        baselines["zero"][c] = torch.zeros_like(act)

        # Leave-one-out position-wise mean when pos_counts[t] >= 20, else leave-one-out global mean
        masked_act = act * v_f.unsqueeze(-1)
        pos_sum = masked_act.sum(dim=0, keepdim=True)  # [1, T, D]
        glob_sum = masked_act.sum(dim=(0, 1), keepdim=True)  # [1, 1, D]

        loo_pos_denom = (pos_counts.unsqueeze(0) - v_f).clamp(min=1.0).unsqueeze(-1)  # [N, T, 1]
        loo_pos_mean = (pos_sum - masked_act) / loo_pos_denom

        loo_glob_denom = (total_valid - v_f).clamp(min=1.0).unsqueeze(-1)
        loo_glob_mean = (glob_sum - masked_act) / loo_glob_denom

        use_pos = (pos_counts >= 20).view(1, T, 1)
        baselines["mean"][c] = torch.where(use_pos, loo_pos_mean, loo_glob_mean)

        # Matched-replacement from donor sequence (valid positions guaranteed non-padded)
        rep = act[donor_t]
        # For the single longest sequence if strictly longer than second-longest, copy valid prefix
        # and use mean for any extra tail positions
        if lengths.max() > np.sort(lengths)[-2]:
            longest_i = int(order[-1])
            donor_len = int(lengths[donor_idx[longest_i]])
            if donor_len < int(lengths[longest_i]):
                rep = rep.clone()
                rep[longest_i, donor_len:] = baselines["mean"][c][longest_i, donor_len:]
        baselines["replace"][c] = rep

    # Pointer baseline (for Both-Off when D == "Pointer")
    ptr_clean = clean_comps["Pointer"]  # [N, T, T]
    baselines["zero"]["Pointer"] = torch.full_like(ptr_clean, float("-inf"))
    # Mean pointer scores over valid causal triangle
    tril = torch.ones((T, T), dtype=torch.bool, device=device).tril()
    ptr_finite = torch.where(tril.unsqueeze(0), ptr_clean, torch.zeros_like(ptr_clean))
    ptr_mean = ptr_finite.mean(dim=0, keepdim=True).expand(N, -1, -1)
    baselines["mean"]["Pointer"] = torch.where(tril.unsqueeze(0), ptr_mean, torch.full_like(ptr_clean, float("-inf")))
    baselines["replace"]["Pointer"] = ptr_clean[donor_t]

    return baselines


# ------------------------------------------------------------------------------
# Metric Extraction & Paired Cluster Bootstrap / Wilcoxon Statistics
# ------------------------------------------------------------------------------
def extract_token_metrics(
    out: dict[str, Any],
    targets: torch.Tensor,
    pred_slice: slice,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (nll [N, L], eff_margin [N, L], vocab_margin [N, L]) as float64 numpy arrays."""
    lp = out["log_probs"][:, pred_slice, :]  # [N, L, V]
    logits = out["logits"][:, pred_slice, :]  # [N, L, V]
    tgt_idx = targets.unsqueeze(-1)  # [N, L, 1]

    tgt_lp = lp.gather(-1, tgt_idx).squeeze(-1)  # [N, L]
    nll = -tgt_lp

    # Effective target-relative logit margin = log P(y) - max_{v != y} log P(v)
    lp_other = lp.scatter(-1, tgt_idx, float("-inf"))
    max_other_lp = lp_other.max(dim=-1).values
    eff_margin = tgt_lp - max_other_lp

    # Vocab-only target-relative logit margin = Z_y - max_{v != y} Z_v
    tgt_z = logits.gather(-1, tgt_idx).squeeze(-1)
    z_other = logits.scatter(-1, tgt_idx, float("-inf"))
    max_other_z = z_other.max(dim=-1).values
    vocab_margin = tgt_z - max_other_z

    return (
        nll.cpu().numpy().astype(np.float64),
        eff_margin.cpu().numpy().astype(np.float64),
        vocab_margin.cpu().numpy().astype(np.float64),
    )


def summarize_per_item(mat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (item_sums [N], item_counts [N]) over boolean mask [N, L]."""
    return (mat * mask).sum(axis=1), mask.sum(axis=1).astype(np.float64)


def paired_cluster_stats(
    sums_a: np.ndarray,
    sums_b: np.ndarray,
    counts: np.ndarray,
    boot_idx: np.ndarray,
) -> dict[str, float]:
    """Exact token-weighted difference (A - B), 1,000x cluster bootstrap 95% CI, and paired Wilcoxon p."""
    tot_c = float(counts.sum())
    if tot_c <= 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "wilcoxon_p": 1.0}
    diff_s = sums_a - sums_b
    pt = float(diff_s.sum() / tot_c)
    b_vals = diff_s[boot_idx].sum(axis=1) / counts[boot_idx].sum(axis=1)
    ci_lo = float(np.percentile(b_vals, 2.5))
    ci_hi = float(np.percentile(b_vals, 97.5))

    valid = counts > 0
    item_diff = diff_s[valid] / counts[valid]
    if np.allclose(item_diff, 0.0, atol=1e-14):
        wp = 1.0
    else:
        try:
            _, wp = stats.wilcoxon(item_diff, zero_method="wilcox")
            wp = float(wp)
        except Exception:
            wp = 1.0
    return {
        "mean": round(pt, 6),
        "ci95_lo": round(ci_lo, 6),
        "ci95_hi": round(ci_hi, 6),
        "wilcoxon_p": wp,
    }


def compute_mechanistic_shifts(
    m: HydraDaughter,
    clean_out: dict[str, Any],
    abl_out: dict[str, Any],
    u_name: str,
    d_name: str,
    ids: torch.Tensor,
    targets: torch.Tensor,
    pred_slice: slice,
    slice_masks: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute exact pre-RMSNorm L2 shift, cosine sim, JSD/TV attn shift, and pre/post-RMSNorm DLA shift."""
    # Evaluate all shifts at prediction positions (pred_slice)
    g_clean = clean_out["gammas"]["final"][:, pred_slice, 0]  # [N, L]
    g_abl = abl_out["gammas"]["final"][:, pred_slice, 0]      # [N, L]
    g_ratio = (g_abl / g_clean).cpu().numpy().astype(np.float64)

    g_l1_ratio = None
    if "L1attn" in clean_out["gammas"]:
        g_l1_clean = clean_out["gammas"]["L1attn"][:, pred_slice, 0]
        g_l1_abl = abl_out["gammas"]["L1attn"][:, pred_slice, 0]
        g_l1_ratio = (g_l1_abl / g_l1_clean).cpu().numpy().astype(np.float64)

    # Upstream clean DLA (post-RMSNorm) for fractional self-repair denominator
    u_vec_c = clean_out["comps"][u_name][:, pred_slice, :]  # [N, L, D]
    u_target_dir = m.unembed_centered[targets]              # [N, L, D]
    dla_u_pre_clean = (u_vec_c * u_target_dir).sum(dim=-1)  # [N, L]
    dla_u_post_clean = (g_clean * dla_u_pre_clean).cpu().numpy().astype(np.float64)

    if d_name != "Pointer":
        dc = clean_out["comps"][d_name][:, pred_slice, :]  # [N, L, D]
        da = abl_out["comps"][d_name][:, pred_slice, :]    # [N, L, D]
        diff = da - dc
        norm_c = dc.norm(dim=-1).clamp(min=1e-12)
        norm_a = da.norm(dim=-1)
        rel_l2 = (diff.norm(dim=-1) / norm_c).cpu().numpy().astype(np.float64)
        norm_ratio = (norm_a / norm_c).cpu().numpy().astype(np.float64)
        cos_sim = F.cosine_similarity(da, dc, dim=-1).cpu().numpy().astype(np.float64)

        # Pre-RMSNorm and Post-RMSNorm direct centered target logit contribution of D
        dla_d_pre_clean = (dc * u_target_dir).sum(dim=-1)  # [N, L]
        dla_d_pre_abl = (da * u_target_dir).sum(dim=-1)    # [N, L]
        dla_d_post_clean = g_clean * dla_d_pre_clean
        dla_d_post_abl = g_abl * dla_d_pre_abl

        # Exact 3-way decomposition of delta_DLA_post_D:
        # delta_vec  = g_clean * (dla_pre_abl - dla_pre_clean)   [true vector adaptation in logit units]
        # delta_norm = (g_abl - g_clean) * dla_pre_clean         [pure passive RMSNorm rescaling of clean D]
        # delta_int  = (g_abl - g_clean) * (dla_pre_abl - dla_pre_clean)
        delta_dla_vec = (g_clean * (dla_d_pre_abl - dla_d_pre_clean)).cpu().numpy().astype(np.float64)
        delta_dla_norm = ((g_abl - g_clean) * dla_d_pre_clean).cpu().numpy().astype(np.float64)
        delta_dla_int = ((g_abl - g_clean) * (dla_d_pre_abl - dla_d_pre_clean)).cpu().numpy().astype(np.float64)
        delta_dla_post = (dla_d_post_abl - dla_d_post_clean).cpu().numpy().astype(np.float64)
        dla_d_post_clean_np = dla_d_post_clean.cpu().numpy().astype(np.float64)
        delta_dla_pre_raw = (dla_d_pre_abl - dla_d_pre_clean).cpu().numpy().astype(np.float64)
    else:
        # Pointer: causal score shift & target copy probability shift
        sc = clean_out["comps"]["Pointer"][:, pred_slice, :]  # [N, L, T]
        sa = abl_out["comps"]["Pointer"][:, pred_slice, :]    # [N, L, T]
        finite_m = torch.isfinite(sc)
        sc_f = torch.where(finite_m, sc, torch.zeros_like(sc))
        sa_f = torch.where(finite_m, sa, torch.zeros_like(sa))
        diff = sa_f - sc_f
        norm_c = sc_f.norm(dim=-1).clamp(min=1e-12)
        norm_a = sa_f.norm(dim=-1)
        rel_l2 = (diff.norm(dim=-1) / norm_c).cpu().numpy().astype(np.float64)
        norm_ratio = (norm_a / norm_c).cpu().numpy().astype(np.float64)
        cos_sim = F.cosine_similarity(sa_f, sc_f, dim=-1).cpu().numpy().astype(np.float64)

        # Target copy probability shift
        tgt_idx = targets.unsqueeze(-1)
        copy_c = clean_out["copied"][:, pred_slice, :].gather(-1, tgt_idx).squeeze(-1)
        copy_a = abl_out["copied"][:, pred_slice, :].gather(-1, tgt_idx).squeeze(-1)
        delta_copy_tgt = (copy_a - copy_c).cpu().numpy().astype(np.float64)
        copy_tgt_clean = copy_c.cpu().numpy().astype(np.float64)

    # Attention distribution shift (for L1H0, L1H1, Pointer)
    jsd_np = None
    tv_np = None
    if d_name in ("L1H0", "L1H1", "Pointer"):
        ac = clean_out["attns"][d_name][:, pred_slice, :].clamp(min=1e-30)
        aa = abl_out["attns"][d_name][:, pred_slice, :].clamp(min=1e-30)
        mid = 0.5 * (ac + aa)
        kl_c = (ac * (ac.log() - mid.log())).sum(dim=-1)
        kl_a = (aa * (aa.log() - mid.log())).sum(dim=-1)
        jsd_np = (0.5 * (kl_c + kl_a)).clamp(min=0.0).cpu().numpy().astype(np.float64)
        tv_np = (0.5 * (aa - ac).abs().sum(dim=-1)).cpu().numpy().astype(np.float64)

    out_dict: dict[str, dict[str, float]] = {}
    for sname, smask in slice_masks.items():
        cnt = int(smask.sum())
        if cnt == 0:
            out_dict[sname] = {}
            continue
        rec: dict[str, float] = {
            "rel_l2_shift": round(float(rel_l2[smask].mean()), 6),
            "norm_ratio": round(float(norm_ratio[smask].mean()), 6),
            "cosine_sim": round(float(cos_sim[smask].mean()), 6),
            "gamma_final_ratio": round(float(g_ratio[smask].mean()), 6),
            "dla_u_post_clean": round(float(dla_u_post_clean[smask].mean()), 6),
        }
        if g_l1_ratio is not None:
            rec["gamma_l1attn_ratio"] = round(float(g_l1_ratio[smask].mean()), 6)
        if jsd_np is not None:
            rec["attn_jsd_nats"] = round(float(jsd_np[smask].mean()), 6)
            rec["attn_tv"] = round(float(tv_np[smask].mean()), 6)
        if d_name != "Pointer":
            rec["dla_d_post_clean"] = round(float(dla_d_post_clean_np[smask].mean()), 6)
            rec["delta_dla_d_pre_raw"] = round(float(delta_dla_pre_raw[smask].mean()), 6)
            rec["delta_dla_d_vec_at_clean_gamma"] = round(float(delta_dla_vec[smask].mean()), 6)
            rec["delta_dla_d_norm_passive"] = round(float(delta_dla_norm[smask].mean()), 6)
            rec["delta_dla_d_interaction"] = round(float(delta_dla_int[smask].mean()), 6)
            rec["delta_dla_d_post_total"] = round(float(delta_dla_post[smask].mean()), 6)
        else:
            rec["copy_tgt_prob_clean"] = round(float(copy_tgt_clean[smask].mean()), 6)
            rec["delta_copy_tgt_prob"] = round(float(delta_copy_tgt[smask].mean()), 6)
        out_dict[sname] = rec
    return out_dict


# ------------------------------------------------------------------------------
# Classification Logic (Principled, Transparent Verdict per Pair)
# ------------------------------------------------------------------------------
def classify_pair(
    b_entries: dict[str, dict[str, Any]],
    *,
    effect_thresh: float = 0.005,
) -> dict[str, Any]:
    """Classify a directed (U -> D) pair across the 3 baselines (zero, mean, replace) into:
      - GENUINE_ADAPTIVE_COMPENSATION (Hydra Effect)
      - STATIC_REDUNDANCY (Non-adaptive backup / softmax saturation)
      - NORMALIZATION_ARTIFACT (Passive RMSNorm rescaling)
      - ANTI_REPAIR_CASCADING_DISRUPTION
      - NEGLIGIBLE_OR_INDEPENDENT
      - INCONCLUSIVE_BASELINE_DEPENDENT
    """
    rep_pure_vals = {}
    rep_raw_vals = {}
    q_pure_vals = {}
    q_raw_vals = {}
    sup_vals = {}
    static_sup_vals = {}
    norm_sup_vals = {}
    norm_eff_vals = {}

    for b in ("zero", "mean", "replace"):
        e = b_entries[b]
        rep_raw_vals[b] = e["repair_nll"]["mean"]
        rep_pure_vals[b] = e["repair_nll_norm_ctrl"]["mean"]
        q_raw_vals[b] = e["repair_nll"].get("q_bh_fdr", 1.0)
        q_pure_vals[b] = e["repair_nll_norm_ctrl"].get("q_bh_fdr", 1.0)
        sup_vals[b] = e["superadd_total"]["mean"]
        static_sup_vals[b] = e["superadd_static"]["mean"]
        norm_sup_vals[b] = e["superadd_norm"]["mean"]
        norm_eff_vals[b] = e["norm_effect_final"]["mean"]

    sig_pos_pure = [b for b in ("zero", "mean", "replace") if rep_pure_vals[b] >= effect_thresh and q_pure_vals[b] < 0.05]
    sig_neg_pure = [b for b in ("zero", "mean", "replace") if rep_pure_vals[b] <= -effect_thresh and q_pure_vals[b] < 0.05]
    sig_pos_raw = [b for b in ("zero", "mean", "replace") if rep_raw_vals[b] >= effect_thresh and q_raw_vals[b] < 0.05]
    sig_neg_raw = [b for b in ("zero", "mean", "replace") if rep_raw_vals[b] <= -effect_thresh and q_raw_vals[b] < 0.05]

    mean_rep_pure = float(np.mean(list(rep_pure_vals.values())))
    mean_rep_raw = float(np.mean(list(rep_raw_vals.values())))
    mean_sup = float(np.mean(list(sup_vals.values())))
    mean_static = float(np.mean(list(static_sup_vals.values())))
    mean_norm_sup = float(np.mean(list(norm_sup_vals.values())))
    mean_norm_eff = float(np.mean(list(norm_eff_vals.values())))

    # Decision tree
    if len(sig_pos_pure) >= 2 and len(sig_neg_pure) == 0:
        # Genuine adaptive repair survives controlling for final RMSNorm across >=2 baselines!
        if mean_sup >= 0.02 and mean_static > max(abs(mean_rep_raw), 0.02):
            verdict = "MIXED_STATIC_AND_ADAPTIVE_HYDRA"
            note = (
                f"Statistically significant norm-controlled adaptive repair across {len(sig_pos_pure)}/3 baselines "
                f"(mean pure repair={mean_rep_pure:+.4f} nats), co-occurring with larger static redundancy "
                f"(mean static={mean_static:+.4f} nats)."
            )
        else:
            verdict = "GENUINE_ADAPTIVE_COMPENSATION"
            note = (
                f"Consistent norm-controlled adaptive repair across {len(sig_pos_pure)}/3 baselines "
                f"(mean pure repair={mean_rep_pure:+.4f} nats, raw={mean_rep_raw:+.4f} nats)."
            )
    elif len(sig_neg_pure) >= 2 and len(sig_pos_pure) == 0:
        verdict = "ANTI_REPAIR_CASCADING_DISRUPTION"
        note = (
            f"Freezing D improves loss across {len(sig_neg_pure)}/3 baselines "
            f"(mean pure repair={mean_rep_pure:+.4f} nats): D's adaptation amplifies upstream damage."
        )
    elif len(sig_pos_raw) >= 2 and len(sig_pos_pure) == 0:
        verdict = "NORMALIZATION_ARTIFACT"
        note = (
            f"Raw repair ({mean_rep_raw:+.4f} nats) disappears once final RMSNorm is frozen "
            f"(pure repair={mean_rep_pure:+.4f} nats; final norm effect={mean_norm_eff:+.4f} nats)."
        )
    elif mean_sup >= 0.02 and mean_static >= 0.5 * mean_sup and len(sig_pos_pure) == 0:
        verdict = "STATIC_REDUNDANCY"
        note = (
            f"Large super-additivity ({mean_sup:+.4f} nats) is dominated by static redundancy "
            f"({mean_static:+.4f} nats) with no consistent adaptive repair ({mean_rep_pure:+.4f} nats)."
        )
    elif mean_sup >= 0.02 and mean_norm_sup >= 0.5 * mean_sup and len(sig_pos_pure) == 0:
        verdict = "NORMALIZATION_ARTIFACT"
        note = (
            f"Observed super-additivity ({mean_sup:+.4f} nats) is dominated by passive RMSNorm rescaling "
            f"({mean_norm_sup:+.4f} nats)."
        )
    elif mean_sup >= 0.02:
        verdict = "INCONCLUSIVE_BASELINE_DEPENDENT"
        note = (
            f"Substantial super-additivity ({mean_sup:+.4f} nats) split across Adaptive ({mean_rep_raw:+.4f}), "
            f"Static ({mean_static:+.4f}), and Norm ({mean_norm_sup:+.4f}); pure repair Z/M/R="
            f"{rep_pure_vals['zero']:+.4f}/{rep_pure_vals['mean']:+.4f}/{rep_pure_vals['replace']:+.4f} "
            f"(FDR-sig pos={sig_pos_pure}, neg={sig_neg_pure})."
        )
    elif (len(sig_pos_pure) >= 1 and len(sig_neg_pure) >= 1) or (len(sig_pos_pure) == 1) or (len(sig_neg_pure) == 1):
        verdict = "INCONCLUSIVE_BASELINE_DEPENDENT"
        note = (
            f"Baseline-dependent adaptation (pos={sig_pos_pure}, neg={sig_neg_pure}; "
            f"pure repair Z/M/R={rep_pure_vals['zero']:+.4f}/{rep_pure_vals['mean']:+.4f}/{rep_pure_vals['replace']:+.4f})."
        )
    else:
        verdict = "NEGLIGIBLE_OR_INDEPENDENT"
        note = (
            f"Negligible adaptive repair (mean pure={mean_rep_pure:+.4f} nats) and negligible super-additivity ({mean_sup:+.4f} nats)."
        )

    return {
        "verdict": verdict,
        "note": note,
        "sig_pos_pure_baselines": sig_pos_pure,
        "sig_neg_pure_baselines": sig_neg_pure,
        "mean_repair_raw": round(mean_rep_raw, 6),
        "mean_repair_pure": round(mean_rep_pure, 6),
        "mean_superadd_total": round(mean_sup, 6),
        "mean_superadd_static": round(mean_static, 6),
        "mean_superadd_norm": round(mean_norm_sup, 6),
        "mean_norm_effect_final": round(mean_norm_eff, 6),
    }


# ------------------------------------------------------------------------------
# Main Experimental Runner
# ------------------------------------------------------------------------------
def run_dataset_analysis(
    m: HydraDaughter,
    ds_key: str,
    ds: dict[str, Any],
    seed_offset: int,
) -> dict[str, Any]:
    ids = ds["ids"]
    targets = ds["targets"]
    pred_slice = ds["pred_slice"]
    valid_pos_mask = ds["valid_pos_mask"]
    slice_masks = ds["slices"]
    lengths = ds["lengths"]
    N = ids.shape[0]

    # Pre-generate 1,000x poem/prompt-level bootstrap indices
    rng = np.random.default_rng(40000 + seed_offset)
    boot_idx = rng.integers(0, N, size=(1000, N))

    # C0: Clean forward pass
    clean_out = m.forward(ids, record_all=True)
    clean_nll, clean_em, clean_vm = extract_token_metrics(clean_out, targets, pred_slice)
    clean_comps = clean_out["comps"]
    clean_gammas = clean_out["gammas"]
    baselines = build_baselines(clean_comps, valid_pos_mask, lengths)

    # Pre-summarize C0 per slice
    c0_stats: dict[str, dict[str, Any]] = {}
    slice_counts: dict[str, np.ndarray] = {}
    c0_sums: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sname, smask in slice_masks.items():
        s_nll, cnt = summarize_per_item(clean_nll, smask)
        s_em, _ = summarize_per_item(clean_em, smask)
        s_vm, _ = summarize_per_item(clean_vm, smask)
        slice_counts[sname] = cnt
        c0_sums[sname] = (s_nll, s_em, s_vm)
        tot = float(cnt.sum())
        c0_stats[sname] = {
            "n_items": int((cnt > 0).sum()),
            "n_tokens": int(tot),
            "clean_nll": round(float(s_nll.sum() / tot), 6),
            "clean_eff_margin": round(float(s_em.sum() / tot), 6),
            "clean_vocab_margin": round(float(s_vm.sum() / tot), 6),
        }

    # Precompute single-component ablations for ALL 7 components (free & freeze_final_norm)
    # Needed both as C1 (for upstream U) and C_D_off / C_D_off_fnorm (for downstream D)!
    single_abl: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in ("zero", "mean", "replace")}
    for b in ("zero", "mean", "replace"):
        for c in ALL_COMPS:
            o_free = m.forward(ids, replace_acts={c: baselines[b][c]}, record_all=(c in UPSTREAM_COMPS))
            o_fn = m.forward(ids, replace_acts={c: baselines[b][c]}, freeze_gammas={"final": clean_gammas["final"]})
            m_free = extract_token_metrics(o_free, targets, pred_slice)
            m_fn = extract_token_metrics(o_fn, targets, pred_slice)
            slim_out = None
            if c in UPSTREAM_COMPS:
                slim_out = {
                    "comps": o_free["comps"],
                    "attns": o_free["attns"],
                    "gammas": o_free["gammas"],
                    "copied": o_free["copied"],
                }
            del o_free, o_fn
            rec = {
                "out_free": slim_out,
                "free_sums": {sn: tuple(summarize_per_item(mat, sm)[0] for mat in m_free) for sn, sm in slice_masks.items()},
                "fn_sums": {sn: tuple(summarize_per_item(mat, sm)[0] for mat in m_fn) for sn, sm in slice_masks.items()},
            }
            if c in UPSTREAM_COMPS:
                # Also compute C3_final_unembed_only (isolating linear unembed scaling from quadratic Pointer scaling!),
                # C3_allnorm, C3_l1attn (if L1attn is downstream of c), and Joint All-Downstream Freeze!
                o_fn_u = m.forward(ids, replace_acts={c: baselines[b][c]}, freeze_gammas={"final_unembed_only": clean_gammas["final"]})
                m_fn_u = extract_token_metrics(o_fn_u, targets, pred_slice)
                rec["fn_unembed_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in m_fn_u) for sn, sm in slice_masks.items()}

                dn_norms = {k: clean_gammas[k] for k in DOWNSTREAM_NORMS[c]}
                o_alln = m.forward(ids, replace_acts={c: baselines[b][c]}, freeze_gammas=dn_norms)
                m_alln = extract_token_metrics(o_alln, targets, pred_slice)
                rec["alln_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in m_alln) for sn, sm in slice_masks.items()}

                if "L1attn" in DOWNSTREAM_NORMS[c]:
                    o_l1n = m.forward(ids, replace_acts={c: baselines[b][c]}, freeze_gammas={"L1attn": clean_gammas["L1attn"]})
                    m_l1n = extract_token_metrics(o_l1n, targets, pred_slice)
                    rec["l1attn_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in m_l1n) for sn, sm in slice_masks.items()}

                # Joint freeze ALL downstream components of U (RMSNorm free, final norm frozen, all norms frozen)
                rep_all_dn = {c: baselines[b][c]}
                for d in DOWNSTREAM_COMPS[c]:
                    rep_all_dn[d] = clean_comps[d]
                o_fad = m.forward(ids, replace_acts=rep_all_dn)
                o_fad_fn = m.forward(ids, replace_acts=rep_all_dn, freeze_gammas={"final": clean_gammas["final"]})
                o_fad_alln = m.forward(ids, replace_acts=rep_all_dn, freeze_gammas=dn_norms)
                rec["fad_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in extract_token_metrics(o_fad, targets, pred_slice)) for sn, sm in slice_masks.items()}
                rec["fad_fn_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in extract_token_metrics(o_fad_fn, targets, pred_slice)) for sn, sm in slice_masks.items()}
                rec["fad_alln_sums"] = {sn: tuple(summarize_per_item(mat, sm)[0] for mat in extract_token_metrics(o_fad_alln, targets, pred_slice)) for sn, sm in slice_masks.items()}
            single_abl[b][c] = rec

    # Summarize Joint All-Downstream Self-Repair for each of the 6 upstream components
    joint_downstream: dict[str, dict[str, dict[str, Any]]] = {u: {sn: {} for sn in slice_masks} for u in UPSTREAM_COMPS}
    for u in UPSTREAM_COMPS:
        for b in ("zero", "mean", "replace"):
            su = single_abl[b][u]
            for sn in slice_masks:
                cnt = slice_counts[sn]
                c0_n, c0_em, _ = c0_sums[sn]
                c1_n, c1_em, _ = su["free_sums"][sn]
                c3_n, c3_em, _ = su["fn_sums"][sn]
                c3u_n, _, _ = su["fn_unembed_sums"][sn]
                c3a_n, _, _ = su["alln_sums"][sn]
                fad_n, fad_em, _ = su["fad_sums"][sn]
                fad_fn_n, fad_fn_em, _ = su["fad_fn_sums"][sn]
                fad_alln_n, _, _ = su["fad_alln_sums"][sn]
                entry = {
                    "u_damage_c1": paired_cluster_stats(c1_n, c0_n, cnt, boot_idx),
                    "u_direct_damage_frozen_all_and_norm": paired_cluster_stats(fad_fn_n, c0_n, cnt, boot_idx),
                    "total_network_repair_nll": paired_cluster_stats(fad_n, c1_n, cnt, boot_idx),
                    "total_network_repair_norm_ctrl_nll": paired_cluster_stats(fad_fn_n, c3u_n, cnt, boot_idx),
                    "total_network_repair_allnorm_ctrl_nll": paired_cluster_stats(fad_alln_n, c3a_n, cnt, boot_idx),
                    "total_network_repair_eff_margin": paired_cluster_stats(c1_em, fad_em, cnt, boot_idx),
                    "norm_effect_final_all_free": paired_cluster_stats(c3_n, c1_n, cnt, boot_idx),
                    "norm_effect_final_unembed_only": paired_cluster_stats(c3u_n, c1_n, cnt, boot_idx),
                    "norm_effect_final_down_frozen": paired_cluster_stats(fad_fn_n, fad_n, cnt, boot_idx),
                    "norm_effect_all_norms": paired_cluster_stats(c3a_n, c1_n, cnt, boot_idx),
                }
                if "l1attn_sums" in su:
                    l1n_n, _, _ = su["l1attn_sums"][sn]
                    entry["norm_effect_l1attn_only"] = paired_cluster_stats(l1n_n, c1_n, cnt, boot_idx)
                joint_downstream[u][sn][b] = entry

    # Evaluate ALL 19 directed (U -> D) pairs across all 3 baselines
    pairs_out: dict[str, dict[str, dict[str, Any]]] = {
        f"{u}->{d}": {sn: {} for sn in slice_masks} for u, d in ALL_19_PAIRS
    }
    max_identity_err = 0.0

    for u, d in ALL_19_PAIRS:
        pkey = f"{u}->{d}"
        dn_norms = {k: clean_gammas[k] for k in DOWNSTREAM_NORMS[u]}
        for b in ("zero", "mean", "replace"):
            su = single_abl[b][u]
            sd = single_abl[b][d]

            # C2: Ablate U + Freeze D = D_clean
            o_c2 = m.forward(ids, replace_acts={u: baselines[b][u], d: clean_comps[d]})
            m_c2 = extract_token_metrics(o_c2, targets, pred_slice)

            # C4_final: Ablate U + Freeze D = D_clean + Freeze gamma_final
            o_c4 = m.forward(
                ids,
                replace_acts={u: baselines[b][u], d: clean_comps[d]},
                freeze_gammas={"final": clean_gammas["final"]},
            )
            m_c4 = extract_token_metrics(o_c4, targets, pred_slice)

            # C_both_off: Ablate BOTH U and D (free)
            o_bo = m.forward(ids, replace_acts={u: baselines[b][u], d: baselines[b][d]})
            m_bo = extract_token_metrics(o_bo, targets, pred_slice)

            # C_both_off_fnorm: Ablate BOTH U and D + Freeze gamma_final
            o_bo_fn = m.forward(
                ids,
                replace_acts={u: baselines[b][u], d: baselines[b][d]},
                freeze_gammas={"final": clean_gammas["final"]},
            )
            m_bo_fn = extract_token_metrics(o_bo_fn, targets, pred_slice)

            # Extra deep conditions for L0H0 -> L1H0 (C4_allnorm + Pure Static Softmax Saturation check!)
            deep_extra = {}
            if pkey == "L0H0->L1H0":
                o_c4_alln = m.forward(
                    ids,
                    replace_acts={u: baselines[b][u], d: clean_comps[d]},
                    freeze_gammas=dn_norms,
                )
                m_c4_alln = extract_token_metrics(o_c4_alln, targets, pred_slice)

                # Pure static softmax saturation: freeze ALL OTHER downstream comps (L0MLP, L1H1, L1MLP, Pointer)
                # AND ALL downstream RMSNorms, and evaluate 2x2 grid of (L0H0, L1H0) as pure static vectors!
                other_dn = {c: clean_comps[c] for c in DOWNSTREAM_COMPS[u] if c != d}
                o_s_uoff = m.forward(ids, replace_acts={**other_dn, u: baselines[b][u], d: clean_comps[d]}, freeze_gammas=dn_norms)
                o_s_doff = m.forward(ids, replace_acts={**other_dn, d: baselines[b][d]}, freeze_gammas=dn_norms)
                o_s_boff = m.forward(ids, replace_acts={**other_dn, u: baselines[b][u], d: baselines[b][d]}, freeze_gammas=dn_norms)
                deep_extra = {
                    "c4_alln": m_c4_alln,
                    "pure_static_uoff": extract_token_metrics(o_s_uoff, targets, pred_slice),
                    "pure_static_doff": extract_token_metrics(o_s_doff, targets, pred_slice),
                    "pure_static_boff": extract_token_metrics(o_s_boff, targets, pred_slice),
                }

            # Downstream mechanistic shifts when U is ablated
            mech_shifts = compute_mechanistic_shifts(
                m, clean_out, su["out_free"], u, d, ids, targets, pred_slice, slice_masks
            )

            for sn, smask in slice_masks.items():
                cnt = slice_counts[sn]
                tot = float(cnt.sum())
                c0_n, c0_em, c0_vm = c0_sums[sn]
                c1_n, c1_em, c1_vm = su["free_sums"][sn]
                c3_n, c3_em, c3_vm = su["fn_sums"][sn]
                c3a_n, _, _ = su["alln_sums"][sn]
                doff_n, doff_em, _ = sd["free_sums"][sn]
                doff_fn_n, _, _ = sd["fn_sums"][sn]

                c2_n, c2_em, c2_vm = tuple(summarize_per_item(mat, smask)[0] for mat in m_c2)
                c4_n, c4_em, c4_vm = tuple(summarize_per_item(mat, smask)[0] for mat in m_c4)
                bo_n, bo_em, _ = tuple(summarize_per_item(mat, smask)[0] for mat in m_bo)
                bo_fn_n, _, _ = tuple(summarize_per_item(mat, smask)[0] for mat in m_bo_fn)

                # Exact 3-way Super-Additivity Identity:
                # Total SuperAdd  = (bo - c1) - (doff - c0)
                # Term 1 (Adapt)  = c2 - c1
                # Term 2 (Static) = (bo_fn - c4) - (doff_fn - c0)
                # Term 3 (Norm)   = (bo - bo_fn) - (c2 - c4) - (doff - doff_fn)
                sup_tot_s = (bo_n - c1_n) - (doff_n - c0_n)
                sup_adapt_s = c2_n - c1_n
                sup_static_s = (bo_fn_n - c4_n) - (doff_fn_n - c0_n)
                sup_norm_s = (bo_n - bo_fn_n) - (c2_n - c4_n) - (doff_n - doff_fn_n)
                id_err = float(np.max(np.abs(sup_tot_s - (sup_adapt_s + sup_static_s + sup_norm_s))))
                max_identity_err = max(max_identity_err, id_err)

                zeros = np.zeros_like(cnt)
                repair_nll = paired_cluster_stats(c2_n, c1_n, cnt, boot_idx)
                repair_em = paired_cluster_stats(c1_em, c2_em, cnt, boot_idx)
                repair_vm = paired_cluster_stats(c1_vm, c2_vm, cnt, boot_idx)
                if d == "Pointer":
                    # Pointer sits strictly AFTER final RMSNorm: freezing Pointer leaves gamma_final
                    # bit-for-bit identical between C1 and C2, while Pointer always receives unit-RMS input.
                    # Freezing gamma_final into Pointer (C4 - C3) would distort Pointer QK quadratically!
                    repair_pure = dict(repair_nll)
                    repair_em_pure = dict(repair_em)
                    repair_vm_pure = dict(repair_vm)
                else:
                    repair_pure = paired_cluster_stats(c4_n, c3_n, cnt, boot_idx)
                    repair_em_pure = paired_cluster_stats(c3_em, c4_em, cnt, boot_idx)
                    repair_vm_pure = paired_cluster_stats(c3_vm, c4_vm, cnt, boot_idx)

                # Fractional NLL repair = (NLL(C2) - NLL(C1)) / (NLL(C2) - NLL(C0))
                denom_c2 = float((c2_n - c0_n).sum() / tot)
                repair_frac = float(repair_nll["mean"] / denom_c2) if abs(denom_c2) > 1e-6 else 0.0

                rec_entry: dict[str, Any] = {
                    "nll_levels": {
                        "C0_clean": round(float(c0_n.sum() / tot), 6),
                        "C1_ablate_U": round(float(c1_n.sum() / tot), 6),
                        "C2_ablate_U_freeze_D": round(float(c2_n.sum() / tot), 6),
                        "C3_ablate_U_freeze_final_norm": round(float(c3_n.sum() / tot), 6),
                        "C3_ablate_U_freeze_all_norms": round(float(c3a_n.sum() / tot), 6),
                        "C4_ablate_U_freeze_D_and_final_norm": round(float(c4_n.sum() / tot), 6),
                        "C_D_off": round(float(doff_n.sum() / tot), 6),
                        "C_D_off_freeze_final_norm": round(float(doff_fn_n.sum() / tot), 6),
                        "C_both_off": round(float(bo_n.sum() / tot), 6),
                        "C_both_off_freeze_final_norm": round(float(bo_fn_n.sum() / tot), 6),
                    },
                    "u_damage_nll": paired_cluster_stats(c1_n, c0_n, cnt, boot_idx),
                    "d_damage_u_on_nll": paired_cluster_stats(doff_n, c0_n, cnt, boot_idx),
                    "d_damage_u_off_nll": paired_cluster_stats(bo_n, c1_n, cnt, boot_idx),
                    "repair_nll": repair_nll,
                    "repair_nll_norm_ctrl": repair_pure,
                    "repair_frac_of_c2_damage": round(repair_frac, 4),
                    "repair_eff_margin": repair_em,
                    "repair_eff_margin_norm_ctrl": repair_em_pure,
                    "repair_vocab_margin": repair_vm,
                    "repair_vocab_margin_norm_ctrl": repair_vm_pure,
                    "norm_effect_final": paired_cluster_stats(c3_n, c1_n, cnt, boot_idx),
                    "norm_effect_all": paired_cluster_stats(c3a_n, c1_n, cnt, boot_idx),
                    "superadd_total": paired_cluster_stats(sup_tot_s, zeros, cnt, boot_idx),
                    "superadd_adaptive": repair_nll,
                    "superadd_static": paired_cluster_stats(sup_static_s, zeros, cnt, boot_idx),
                    "superadd_norm": paired_cluster_stats(sup_norm_s, zeros, cnt, boot_idx),
                    "mechanistic_shifts": mech_shifts[sn],
                }

                if pkey == "L0H0->L1H0":
                    c4a_n, _, _ = tuple(summarize_per_item(mat, smask)[0] for mat in deep_extra["c4_alln"])
                    suo_n, _, _ = tuple(summarize_per_item(mat, smask)[0] for mat in deep_extra["pure_static_uoff"])
                    sdo_n, _, _ = tuple(summarize_per_item(mat, smask)[0] for mat in deep_extra["pure_static_doff"])
                    sbo_n, _, _ = tuple(summarize_per_item(mat, smask)[0] for mat in deep_extra["pure_static_boff"])
                    pure_static_sup_s = (sbo_n - suo_n) - (sdo_n - c0_n)
                    rec_entry["repair_nll_allnorm_ctrl"] = paired_cluster_stats(c4a_n, c3a_n, cnt, boot_idx)
                    rec_entry["pure_softmax_static_superadd"] = paired_cluster_stats(pure_static_sup_s, zeros, cnt, boot_idx)
                    rec_entry["nll_levels"]["C4_allnorm"] = round(float(c4a_n.sum() / tot), 6)
                    if "l1attn_sums" in su:
                        l1n_n, _, _ = su["l1attn_sums"][sn]
                        rec_entry["norm_effect_l1attn_only"] = paired_cluster_stats(l1n_n, c1_n, cnt, boot_idx)
                        rec_entry["nll_levels"]["C3_l1attn_only"] = round(float(l1n_n.sum() / tot), 6)

                pairs_out[pkey][sn][b] = rec_entry

    # Apply Benjamini-Hochberg FDR across all 19 pairs for each (slice, baseline, metric)
    for sn in slice_masks:
        for b in ("zero", "mean", "replace"):
            for metric_key in ("repair_nll", "repair_nll_norm_ctrl", "repair_eff_margin", "repair_eff_margin_norm_ctrl"):
                pvals = [pairs_out[f"{u}->{d}"][sn][b][metric_key]["wilcoxon_p"] for u, d in ALL_19_PAIRS]
                qvals = bh_fdr(pvals)
                for (u, d), q in zip(ALL_19_PAIRS, qvals):
                    pairs_out[f"{u}->{d}"][sn][b][metric_key]["q_bh_fdr"] = round(q, 6)

    # Classify every pair per slice across the 3 baselines
    classifications: dict[str, dict[str, Any]] = {sn: {} for sn in slice_masks}
    for sn in slice_masks:
        for u, d in ALL_19_PAIRS:
            pkey = f"{u}->{d}"
            classifications[sn][pkey] = classify_pair(pairs_out[pkey][sn])

    return {
        "name": ds["name"],
        "c0_baseline": c0_stats,
        "max_superadd_identity_error": max_identity_err,
        "joint_downstream_repair": joint_downstream,
        "pairs": pairs_out,
        "classifications": classifications,
    }


def verify_fp32_vs_fp64(device: torch.device, poems_t: torch.Tensor) -> dict[str, float]:
    """Quick precision check: compare float64 vs float32 on C0, C1, C2, C3 for L0H0->L1H0."""
    m64 = HydraDaughter(device, dtype=torch.float64)
    m32 = HydraDaughter(device, dtype=torch.float32)
    x = poems_t[:200]
    tgt = x[:, 1:]
    o64_0 = m64.forward(x, record_all=True)
    o32_0 = m32.forward(x, record_all=True)
    z64 = torch.zeros_like(o64_0["comps"]["L0H0"])
    z32 = torch.zeros_like(o32_0["comps"]["L0H0"])
    o64_1 = m64.forward(x, replace_acts={"L0H0": z64})
    o32_1 = m32.forward(x, replace_acts={"L0H0": z32})
    o64_2 = m64.forward(x, replace_acts={"L0H0": z64, "L1H0": o64_0["comps"]["L1H0"]})
    o32_2 = m32.forward(x, replace_acts={"L0H0": z32, "L1H0": o32_0["comps"]["L1H0"]})
    o64_3 = m64.forward(x, replace_acts={"L0H0": z64}, freeze_gammas={"final": o64_0["gammas"]["final"]})
    o32_3 = m32.forward(x, replace_acts={"L0H0": z32}, freeze_gammas={"final": o32_0["gammas"]["final"]})

    diffs = []
    for a, b in [(o64_0, o32_0), (o64_1, o32_1), (o64_2, o32_2), (o64_3, o32_3)]:
        n64 = -a["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        n32 = -b["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).to(torch.float64)
        diffs.append(float((n64 - n32).abs().max().item()))
    return {
        "max_abs_nll_diff_fp32_vs_fp64_C0": diffs[0],
        "max_abs_nll_diff_fp32_vs_fp64_C1": diffs[1],
        "max_abs_nll_diff_fp32_vs_fp64_C2": diffs[2],
        "max_abs_nll_diff_fp32_vs_fp64_C3": diffs[3],
        "max_overall_diff": max(diffs),
    }


# ------------------------------------------------------------------------------
# SVG Publication-Grade Figure Generators
# ------------------------------------------------------------------------------
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
BLUE = "#1d4ed8"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT = "#e2e8f0"
BG = "#ffffff"
PANEL = "#f8fafc"


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def svg_wrap(w: int, h: int, body: str, title: str = "") -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        f'<title>{esc(title)}</title>\n'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n'
        f'{body}\n</svg>\n'
    )


def svg_header(w: int, tag: str, title: str, subtitle: str) -> str:
    return (
        f'<text x="28" y="28" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.8">{esc(tag)}</text>\n'
        f'<text x="28" y="50" font-size="17.5" font-weight="700" fill="#0f172a">{esc(title)}</text>\n'
        f'<text x="28" y="68" font-size="11.2" fill="{MUTED}">{esc(subtitle)}</text>\n'
        f'<line x1="28" y1="78" x2="{w - 28}" y2="78" stroke="{LIGHT}" stroke-width="1"/>\n'
    )


def div_color(val: float, vmin: float, vmax: float) -> str:
    if val >= 0:
        t = min(1.0, val / max(vmax, 1e-9))
        # White -> Deep Teal/Green (positive = genuine adaptive repair)
        r = int(255 - t * (255 - 15))
        g = int(255 - t * (255 - 118))
        b = int(255 - t * (255 - 110))
    else:
        t = min(1.0, abs(val) / max(abs(vmin), 1e-9))
        # White -> Crimson (negative = anti-repair / cascading disruption)
        r = int(255 - t * (255 - 220))
        g = int(255 - t * (255 - 38))
        b = int(255 - t * (255 - 38))
    return f"rgb({r},{g},{b})"


def text_on_rgb(rgb_str: str) -> str:
    nums = [int(x) for x in rgb_str[4:-1].split(",")]
    lum = 0.299 * nums[0] + 0.587 * nums[1] + 0.114 * nums[2]
    return "#ffffff" if lum < 145 else "#0f172a"


def generate_fig_l0h0_l1h0(results: dict[str, Any]) -> None:
    """Figure 1: Exact 3-way Super-Additivity & DLA Decomposition of L0H0 -> L1H0 on Punctuation."""
    w, h = 1220, 640
    b = [svg_header(
        w,
        "WORKSTREAM 4 · FIGURE H1",
        "Exact McGrath Decomposition of L0H0 → L1H0 Punctuation Backup",
        "Separating True Adaptive Hydra Repair vs. Static Redundancy vs. Passive RMSNorm Rescaling across 3 Baselines × 3 Corpora (float64)",
    )]

    # Left panel: Grouped 3-way exact super-additivity decomposition across 3 datasets × 3 baselines
    px, py, pw, ph = 36, 118, 622, 434
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}" rx="4"/>')
    b.append(f'<text x="{px + pw / 2}" y="{py - 12}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">A. Exact 3-Way Decomposition of Observed Super-Additivity (nats)</text>')

    rows = [
        ("Gen Punct (n=1,000)", "gen_poems", "punct", "zero", "Zero"),
        ("Gen Punct (n=1,000)", "gen_poems", "punct", "mean", "Mean"),
        ("Gen Punct (n=1,000)", "gen_poems", "punct", "replace", "Repl"),
        ("Ext Full Punct (n=400)", "ext_full", "punct", "zero", "Zero"),
        ("Ext Full Punct (n=400)", "ext_full", "punct", "mean", "Mean"),
        ("Ext Full Punct (n=400)", "ext_full", "punct", "replace", "Repl"),
        ("Ext 0-<unk> Punct (n=244)", "ext_zero_unk", "punct", "zero", "Zero"),
        ("Ext 0-<unk> Punct (n=244)", "ext_zero_unk", "punct", "mean", "Mean"),
        ("Ext 0-<unk> Punct (n=244)", "ext_zero_unk", "punct", "replace", "Repl"),
    ]

    vals_all = []
    data_rows = []
    for ds_lbl, ds_k, sl_k, bl_k, bl_lbl in rows:
        e = results["datasets"][ds_k]["pairs"]["L0H0->L1H0"][sl_k][bl_k]
        tot = e["superadd_total"]["mean"]
        adp = e["superadd_adaptive"]["mean"]
        sta = e["superadd_static"]["mean"]
        nrm = e["superadd_norm"]["mean"]
        vals_all.extend([tot, adp, sta, nrm, 0.0])
        data_rows.append((ds_lbl, bl_lbl, tot, adp, sta, nrm, e["repair_nll"]["q_bh_fdr"], e["repair_nll_norm_ctrl"]["mean"]))

    vmin = min(-0.06, min(vals_all) - 0.02)
    vmax = max(0.38, max(vals_all) + 0.03)

    gx0, gx1 = px + 148, px + pw - 142
    def sx(v: float) -> float:
        return gx0 + (v - vmin) / (vmax - vmin) * (gx1 - gx0)

    step = 0.1
    tval = math.ceil(vmin / step) * step
    while tval <= vmax + 1e-9:
        xx = sx(tval)
        col = "#94a3b8" if abs(tval) < 1e-9 else LIGHT
        sw = "1.3" if abs(tval) < 1e-9 else "0.8"
        b.append(f'<line x1="{xx:.1f}" y1="{py + 12}" x2="{xx:.1f}" y2="{py + ph - 28}" stroke="{col}" stroke-width="{sw}"/>')
        b.append(f'<text x="{xx:.1f}" y="{py + ph - 12}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tval:+.1f}</text>')
        tval += step
    b.append(f'<text x="{gx1 + 8}" y="{py + 22}" font-size="8.6" font-weight="700" fill="{SLATE}">Tot (Adp / Pure)</text>')

    x0 = sx(0.0)
    bar_h = 8.4
    row_step = 41
    for idx, (ds_lbl, bl_lbl, tot, adp, sta, nrm, q_adp, pure_adp) in enumerate(data_rows):
        cy = py + 32 + idx * row_step + (idx // 3) * 10
        if idx % 3 == 0:
            if idx > 0:
                b.append(f'<line x1="{px + 8}" y1="{cy - 9}" x2="{px + pw - 8}" y2="{cy - 9}" stroke="{LIGHT}" stroke-dasharray="3,3"/>')
            b.append(f'<text x="{px + 10}" y="{cy + 4}" font-size="9.2" font-weight="700" fill="#0f172a">{esc(ds_lbl)}</text>')
        b.append(f'<text x="{gx0 - 8}" y="{cy + 14}" text-anchor="end" font-size="9.5" font-weight="600" fill="{SLATE}">{bl_lbl}</text>')

        comps_bar = [
            (adp, TEAL, cy + 1),
            (sta, BLUE, cy + 10.5),
            (nrm, ORANGE, cy + 20),
        ]
        for val, col, yy in comps_bar:
            xa = min(x0, sx(val))
            xb = max(x0, sx(val))
            bw = max(1.2, xb - xa)
            b.append(f'<rect x="{xa:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bar_h}" rx="1.5" fill="{col}" opacity="0.88"/>')

        xt = sx(tot)
        yc = cy + 14.5
        b.append(f'<polygon points="{xt:.1f},{yc-5:.1f} {xt+5:.1f},{yc:.1f} {xt:.1f},{yc+5:.1f} {xt-5:.1f},{yc:.1f}" fill="#0f172a" stroke="#fff" stroke-width="1"/>')
        sig_s = "*" if q_adp < 0.05 else ""
        b.append(
            f'<text x="{gx1 + 8:.1f}" y="{yc + 3:.1f}" font-size="8.4" fill="{SLATE}">'
            f'{tot:+.3f} ({adp:+.3f}{sig_s}/{pure_adp:+.3f})</text>'
        )

    ly = py + ph + 18
    leg_items = [
        (TEAL, "Adaptive Hydra Repair (NLL[C2]−NLL[C1])"),
        (BLUE, "Static Redundancy (Frozen L1H0 & γ_final)"),
        (ORANGE, "RMSNorm Rescaling Artifact"),
    ]
    lx = px
    for col, txt in leg_items:
        b.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" rx="2" fill="{col}"/>')
        b.append(f'<text x="{lx + 15}" y="{ly + 9.5}" font-size="9.5" fill="{SLATE}">{esc(txt)}</text>')
        lx += len(txt) * 5.6 + 22
    b.append(f'<polygon points="{px+5},{ly+21} {px+10},{ly+26} {px+5},{ly+31} {px},{ly+26}" fill="#0f172a"/>')
    b.append(f'<text x="{px + 15}" y="{ly + 29.5}" font-size="9.5" fill="{SLATE}">Exact Total Super-Additivity = Adaptive + Static + Norm (identity error &lt; 2.5×10⁻¹⁴) · * BH-FDR q &lt; 0.05</text>')

    # Right Panel B: Direct Logit Attribution (DLA) Split
    rx, ry, rw, rh = 682, 118, 504, 240
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PANEL}" stroke="{LIGHT}" rx="4"/>')
    b.append(f'<text x="{rx + rw / 2}" y="{ry - 12}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">B. L1H0 Direct Logit Shift (ΔDLA): Vector Change vs. RMSNorm</text>')

    dla_rows = [
        ("Gen Punct · Zero", "gen_poems", "punct", "zero"),
        ("Gen Punct · Mean", "gen_poems", "punct", "mean"),
        ("Gen Punct · Repl", "gen_poems", "punct", "replace"),
        ("Ext Full · Zero", "ext_full", "punct", "zero"),
        ("Ext Full · Mean", "ext_full", "punct", "mean"),
        ("Ext 0-<unk> · Mean", "ext_zero_unk", "punct", "mean"),
    ]
    dla_vals = []
    dla_data = []
    for lbl, dk, sk, bk in dla_rows:
        ms = results["datasets"][dk]["pairs"]["L0H0->L1H0"][sk][bk]["mechanistic_shifts"]
        dv = ms["delta_dla_d_vec_at_clean_gamma"]
        dn = ms["delta_dla_d_norm_passive"]
        dp = ms["delta_dla_d_post_total"]
        dla_vals.extend([dv, dn, dp, 0.0])
        dla_data.append((lbl, dv, dn, dp, ms["gamma_final_ratio"], ms["rel_l2_shift"], ms["attn_jsd_nats"]))

    dmin = min(-0.15, min(dla_vals) - 0.04)
    dmax = max(0.36, max(dla_vals) + 0.04)
    dx0, dx1 = rx + 114, rx + rw - 118
    def sdx(v: float) -> float:
        return dx0 + (v - dmin) / (dmax - dmin) * (dx1 - dx0)
    dx_zero = sdx(0.0)
    b.append(f'<line x1="{dx_zero:.1f}" y1="{ry + 10}" x2="{dx_zero:.1f}" y2="{ry + rh - 26}" stroke="#94a3b8" stroke-width="1.2"/>')
    for tv in np.linspace(round(dmin, 1), round(dmax, 1), 6):
        xx = sdx(float(tv))
        if dx0 - 2 <= xx <= dx1 + 2:
            b.append(f'<line x1="{xx:.1f}" y1="{ry + 10}" x2="{xx:.1f}" y2="{ry + rh - 26}" stroke="{LIGHT}" stroke-width="0.7"/>')
            b.append(f'<text x="{xx:.1f}" y="{ry + rh - 11}" text-anchor="middle" font-size="9" fill="{MUTED}">{tv:+.2f}</text>')
    b.append(f'<text x="{dx1 + 6}" y="{ry + 18}" font-size="8.4" font-weight="700" fill="{SLATE}">vec | norm</text>')

    for idx, (lbl, dv, dn, dp, gr, rl2, jsd) in enumerate(dla_data):
        cy = ry + 24 + idx * 31
        b.append(f'<text x="{dx0 - 6}" y="{cy + 11}" text-anchor="end" font-size="9.2" font-weight="600" fill="{SLATE}">{esc(lbl)}</text>')
        for val, col, dy_off in [(dv, TEAL, 0), (dn, ORANGE, 9), (dp, PURPLE, 18)]:
            xa, xb = min(dx_zero, sdx(val)), max(dx_zero, sdx(val))
            b.append(f'<rect x="{xa:.1f}" y="{cy + dy_off:.1f}" width="{max(1.2, xb - xa):.1f}" height="7.2" rx="1.5" fill="{col}" opacity="0.9"/>')
        b.append(f'<text x="{dx1 + 6:.1f}" y="{cy + 13}" font-size="8.4" fill="{SLATE}">{dv:+.2f} | {dn:+.2f}</text>')

    b.append(f'<rect x="{rx + 10}" y="{ry + rh + 8}" width="9" height="9" fill="{TEAL}"/><text x="{rx + 23}" y="{ry + rh + 16}" font-size="9" fill="{SLATE}">Pre-Norm Vector ΔDLA</text>')
    b.append(f'<rect x="{rx + 158}" y="{ry + rh + 8}" width="9" height="9" fill="{ORANGE}"/><text x="{rx + 171}" y="{ry + rh + 16}" font-size="9" fill="{SLATE}">Passive RMSNorm ΔDLA</text>')
    b.append(f'<rect x="{rx + 314}" y="{ry + rh + 8}" width="9" height="9" fill="{PURPLE}"/><text x="{rx + 327}" y="{ry + rh + 16}" font-size="9" fill="{SLATE}">Total Post-Norm ΔDLA</text>')

    # Panel C: Summary Table of Mechanistic Shifts & Norm-Controlled Repair for L0H0 -> L1H0
    cx, cy_top, cw, ch = 682, 398, 504, 178
    b.append(f'<rect x="{cx}" y="{cy_top}" width="{cw}" height="{ch}" fill="{PANEL}" stroke="{LIGHT}" rx="4"/>')
    b.append(f'<text x="{cx + cw / 2}" y="{cy_top - 10}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">C. L1H0 Internal Mechanistic Shifts When L0H0 Is Ablated</text>')

    cols = [
        ("Condition", 10, "start"),
        ("Rel L2", 162, "end"),
        ("Attn JSD", 222, "end"),
        ("γ_fin / γ₀", 288, "end"),
        ("Pure Rep", 358, "end"),
        ("Static SA", 426, "end"),
        ("PureSA*", 492, "end"),
    ]
    for cname, xoff, anc in cols:
        b.append(f'<text x="{cx + xoff}" y="{cy_top + 20}" text-anchor="{anc}" font-size="8.8" font-weight="700" fill="{SLATE}">{esc(cname)}</text>')
    b.append(f'<line x1="{cx + 8}" y1="{cy_top + 26}" x2="{cx + cw - 8}" y2="{cy_top + 26}" stroke="{LIGHT}" stroke-width="1"/>')

    tbl_rows = [
        ("Gen Punct · Zero", "gen_poems", "punct", "zero"),
        ("Gen Punct · Mean", "gen_poems", "punct", "mean"),
        ("Gen Punct · Repl", "gen_poems", "punct", "replace"),
        ("Ext Full · Zero", "ext_full", "punct", "zero"),
        ("Ext Full · Mean", "ext_full", "punct", "mean"),
        ("Ext 0-<unk> · Mean", "ext_zero_unk", "punct", "mean"),
        ("Ctrl Punct · Mean", "ctrl_punct", "target", "mean"),
    ]
    for i, (lbl, dk, sk, bk) in enumerate(tbl_rows):
        yy = cy_top + 42 + i * 19
        e = results["datasets"][dk]["pairs"]["L0H0->L1H0"][sk][bk]
        ms = e["mechanistic_shifts"]
        pure_r = e["repair_nll_norm_ctrl"]["mean"]
        sta_sa = e["superadd_static"]["mean"]
        ps_sa = e["pure_softmax_static_superadd"]["mean"]
        rcol = TEAL if pure_r > 0.005 else (RED if pure_r < -0.005 else MUTED)
        b.append(f'<text x="{cx + 10}" y="{yy}" font-size="8.8" fill="#0f172a">{esc(lbl)}</text>')
        b.append(f'<text x="{cx + 162}" y="{yy}" text-anchor="end" font-size="8.8" fill="{SLATE}">{ms["rel_l2_shift"]:.3f}</text>')
        b.append(f'<text x="{cx + 222}" y="{yy}" text-anchor="end" font-size="8.8" fill="{SLATE}">{ms["attn_jsd_nats"]:.3f}</text>')
        b.append(f'<text x="{cx + 288}" y="{yy}" text-anchor="end" font-size="8.8" fill="{ORANGE if ms["gamma_final_ratio"] > 1.03 else SLATE}">{ms["gamma_final_ratio"]:.3f}×</text>')
        b.append(f'<text x="{cx + 358}" y="{yy}" text-anchor="end" font-size="8.8" font-weight="700" fill="{rcol}">{pure_r:+.3f}</text>')
        b.append(f'<text x="{cx + 426}" y="{yy}" text-anchor="end" font-size="8.8" fill="{BLUE}">{sta_sa:+.3f}</text>')
        b.append(f'<text x="{cx + 492}" y="{yy}" text-anchor="end" font-size="8.8" fill="{SLATE}">{ps_sa:+.3f}</text>')
    b.append(f'<text x="{cx + 8}" y="{cy_top + ch + 14}" font-size="8.4" fill="{MUTED}">*PureSA = 2×2 super-additivity with ALL other downstream comps &amp; ALL RMSNorms frozen (pure softmax saturation).</text>')

    (FIG_DIR / "fig_hydra_l0h0_l1h0_decomposition.svg").write_text(
        svg_wrap(w, h, "\n".join(b), "L0H0 to L1H0 Hydra Decomposition"), encoding="utf-8"
    )


def generate_fig_all_19_pairs(results: dict[str, Any]) -> None:
    """Figure 2: Heatmap + Ranked Forest Plot of Norm-Controlled Adaptive Repair Across ALL 19 Pairs."""
    w, h = 1200, 740
    b = [svg_header(
        w,
        "WORKSTREAM 4 · FIGURE H2",
        "Complete 19-Pair Directed Upstream → Downstream Hydra Repair Map",
        "Norm-controlled adaptive NLL repair (NLL[C4] − NLL[C3], positive = genuine repair, negative = anti-repair) with 95% CIs & BH-FDR q < 0.05",
    )]

    # Left panel: 19 rows × 9 columns heatmap (3 datasets/slices × 3 baselines)
    cols = [
        ("Gen All", "gen_poems", "overall"),
        ("Gen Punct", "gen_poems", "punct"),
        ("Ext Punct", "ext_full", "punct"),
    ]
    baselines = [("zero", "Z"), ("mean", "M"), ("replace", "R")]

    # Sort the 19 pairs by mean norm-controlled repair on Gen Punct (descending)
    pair_keys = [f"{u}->{d}" for u, d in ALL_19_PAIRS]
    pair_keys.sort(
        key=lambda pk: float(np.mean([
            results["datasets"]["gen_poems"]["pairs"][pk]["punct"][bl]["repair_nll_norm_ctrl"]["mean"]
            for bl in ("zero", "mean", "replace")
        ])),
        reverse=True,
    )

    hx, hy = 132, 134
    cw, ch = 50, 27
    # Collect values for symmetric color scale
    all_v = []
    for pk in pair_keys:
        for _, dk, sk in cols:
            for bl, _ in baselines:
                all_v.append(results["datasets"][dk]["pairs"][pk][sk][bl]["repair_nll_norm_ctrl"]["mean"])
    vmax = max(0.06, float(np.percentile(np.abs(all_v), 97)))

    b.append(f'<text x="{hx + 4.5 * cw}" y="102" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">A. Norm-Controlled Adaptive Repair Heatmap (ΔNLL, nats)</text>')
    for gi, (clbl, _, _) in enumerate(cols):
        gx = hx + gi * 3 * cw
        b.append(f'<text x="{gx + 1.5 * cw}" y="118" text-anchor="middle" font-size="10" font-weight="700" fill="{SLATE}">{esc(clbl)}</text>')
        for bi, (_, bl_s) in enumerate(baselines):
            bx = gx + bi * cw
            b.append(f'<text x="{bx + cw / 2}" y="130" text-anchor="middle" font-size="9" fill="{MUTED}">{bl_s}</text>')

    for ri, pk in enumerate(pair_keys):
        yy = hy + ri * ch
        b.append(f'<text x="{hx - 8}" y="{yy + 17}" text-anchor="end" font-size="9.8" font-weight="600" fill="#0f172a">{esc(pk.replace("->", " → "))}</text>')
        for gi, (_, dk, sk) in enumerate(cols):
            for bi, (bl, _) in enumerate(baselines):
                e = results["datasets"][dk]["pairs"][pk][sk][bl]["repair_nll_norm_ctrl"]
                val = e["mean"]
                sig = e["q_bh_fdr"] < 0.05 and abs(val) >= 0.005
                xx = hx + (gi * 3 + bi) * cw
                col = div_color(val, -vmax, vmax)
                tc = text_on_rgb(col)
                b.append(f'<rect x="{xx}" y="{yy}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{col}" stroke="#fff" stroke-width="0.6"/>')
                star = "*" if sig else ""
                b.append(f'<text x="{xx + (cw - 2) / 2}" y="{yy + 16.5}" text-anchor="middle" font-size="8.4" font-weight="{"700" if sig else "400"}" fill="{tc}">{val:+.3f}{star}</text>')

    # Group separators
    for gi in (1, 2):
        gx = hx + gi * 3 * cw - 1
        b.append(f'<line x1="{gx}" y1="{hy - 18}" x2="{gx}" y2="{hy + 19 * ch}" stroke="#475569" stroke-width="1.2"/>')

    # Right panel B: Forest plot of Gen Punct norm-controlled repair (Mean & Zero & Replacement with 95% CIs) + Verdicts
    fx, fy, fw, fh = 612, 134, 345, 19 * ch
    b.append(f'<text x="{fx + fw / 2}" y="102" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">B. Generated Punctuation Adaptive Repair (95% CI)</text>')
    b.append(f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" fill="{PANEL}" stroke="{LIGHT}" rx="3"/>')

    f_vals = []
    for pk in pair_keys:
        for bl in ("zero", "mean", "replace"):
            e = results["datasets"]["gen_poems"]["pairs"][pk]["punct"][bl]["repair_nll_norm_ctrl"]
            f_vals.extend([e["ci95_lo"], e["ci95_hi"], 0.0])
    fmin = min(-0.08, min(f_vals) - 0.015)
    fmax = max(0.08, max(f_vals) + 0.015)
    def sfx(v: float) -> float:
        return fx + 12 + (v - fmin) / (fmax - fmin) * (fw - 24)

    fx0 = sfx(0.0)
    b.append(f'<line x1="{fx0:.1f}" y1="{fy}" x2="{fx0:.1f}" y2="{fy + fh}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,2"/>')
    for tv in np.linspace(round(fmin, 2), round(fmax, 2), 5):
        xx = sfx(float(tv))
        b.append(f'<line x1="{xx:.1f}" y1="{fy}" x2="{xx:.1f}" y2="{fy + fh}" stroke="{LIGHT}" stroke-width="0.6"/>')
        b.append(f'<text x="{xx:.1f}" y="{fy + fh + 14}" text-anchor="middle" font-size="9" fill="{MUTED}">{tv:+.2f}</text>')
    b.append(f'<text x="{fx + fw / 2}" y="{fy + fh + 30}" text-anchor="middle" font-size="9.8" fill="{SLATE}">Pure Adaptive Repair ΔNLL (nats; &gt;0 = Hydra Repair, &lt;0 = Anti-Repair)</text>')

    bl_style = [("zero", ORANGE, -5.5), ("mean", TEAL, 0.0), ("replace", PURPLE, 5.5)]
    verdict_short = {
        "GENUINE_ADAPTIVE_COMPENSATION": ("HYDRA REPAIR", TEAL),
        "MIXED_STATIC_AND_ADAPTIVE_HYDRA": ("MIXED HYDRA+STATIC", BLUE),
        "STATIC_REDUNDANCY": ("STATIC REDUND.", BLUE),
        "NORMALIZATION_ARTIFACT": ("NORM ARTIFACT", ORANGE),
        "ANTI_REPAIR_CASCADING_DISRUPTION": ("ANTI-REPAIR", RED),
        "INCONCLUSIVE_BASELINE_DEPENDENT": ("BASELINE-DEP.", PURPLE),
        "NEGLIGIBLE_OR_INDEPENDENT": ("NEGLIGIBLE", MUTED),
    }

    b.append(f'<text x="{fx + fw + 16}" y="118" font-size="10" font-weight="700" fill="{SLATE}">Punct Verdict</text>')
    for ri, pk in enumerate(pair_keys):
        cy = fy + ri * ch + ch / 2
        if ri % 2 == 1:
            b.append(f'<rect x="{fx + 1}" y="{fy + ri * ch}" width="{fw - 2}" height="{ch}" fill="#f1f5f9" opacity="0.55"/>')
        for bl, col, dy in bl_style:
            e = results["datasets"]["gen_poems"]["pairs"][pk]["punct"][bl]["repair_nll_norm_ctrl"]
            xlo, xhi, xm = sfx(e["ci95_lo"]), sfx(e["ci95_hi"]), sfx(e["mean"])
            b.append(f'<line x1="{xlo:.1f}" y1="{cy + dy:.1f}" x2="{xhi:.1f}" y2="{cy + dy:.1f}" stroke="{col}" stroke-width="1.6"/>')
            b.append(f'<circle cx="{xm:.1f}" cy="{cy + dy:.1f}" r="2.7" fill="{col}"/>')
        vcode = results["datasets"]["gen_poems"]["classifications"]["punct"][pk]["verdict"]
        vlbl, vcol = verdict_short.get(vcode, (vcode[:14], SLATE))
        b.append(f'<rect x="{fx + fw + 12}" y="{cy - 8.5:.1f}" width="188" height="17" rx="3" fill="{vcol}" opacity="0.14"/>')
        b.append(f'<text x="{fx + fw + 106}" y="{cy + 3.5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{vcol}">{esc(vlbl)}</text>')

    # Legend at bottom
    ly = fy + fh + 48
    b.append(f'<circle cx="140" cy="{ly}" r="3.5" fill="{ORANGE}"/><text x="148" y="{ly + 3.5}" font-size="9.5" fill="{SLATE}">Zero ablation (Z)</text>')
    b.append(f'<circle cx="275" cy="{ly}" r="3.5" fill="{TEAL}"/><text x="283" y="{ly + 3.5}" font-size="9.5" fill="{SLATE}">Leave-One-Out Mean (M)</text>')
    b.append(f'<circle cx="445" cy="{ly}" r="3.5" fill="{PURPLE}"/><text x="453" y="{ly + 3.5}" font-size="9.5" fill="{SLATE}">Matched-Replacement (R)</text>')
    b.append(f'<text x="630" y="{ly + 3.5}" font-size="9.5" fill="{MUTED}">* indicates |ΔNLL| ≥ 0.005 nats and BH-FDR q &lt; 0.05 across all 19 pairs.</text>')

    (FIG_DIR / "fig_hydra_all_19_pairs.svg").write_text(
        svg_wrap(w, h, "\n".join(b), "All 19 Pairs Hydra Repair Map"), encoding="utf-8"
    )


def generate_fig_network_vs_norm(results: dict[str, Any]) -> None:
    """Figure 3: Total Network Self-Repair (Joint Downstream Freeze) vs. Passive RMSNorm Rescaling across all 6 Upstream U."""
    w, h = 1120, 510
    b = [svg_header(
        w,
        "WORKSTREAM 4 · FIGURE H3",
        "Total Network Self-Repair vs. Passive RMSNorm Amplification Across All Upstream Components",
        "Comparing Joint All-Downstream Freeze (pure adaptive network compensation) against Final-RMSNorm Freeze (unembed-only) across Mean & Zero",
    )]

    panels = [
        ("A. Generated Poems — Overall (n=1,000)", "gen_poems", "overall", 42),
        ("B. Generated Poems — Punctuation (n=1,000)", "gen_poems", "punct", 397),
        ("C. External Human Poetry — Punctuation (n=400)", "ext_full", "punct", 752),
    ]
    pw, ph = 326, 320
    py = 116

    for ptitle, dk, sk, px in panels:
        b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}" rx="4"/>')
        b.append(f'<text x="{px + pw / 2}" y="{py - 10}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{esc(ptitle)}</text>')

        vals = [0.0]
        rows_p = []
        for u in UPSTREAM_COMPS:
            jd_m = results["datasets"][dk]["joint_downstream_repair"][u][sk]["mean"]
            jd_z = results["datasets"][dk]["joint_downstream_repair"][u][sk]["zero"]
            net_m = jd_m["total_network_repair_norm_ctrl_nll"]["mean"]
            net_z = jd_z["total_network_repair_norm_ctrl_nll"]["mean"]
            nrm_m = jd_m["norm_effect_final_unembed_only"]["mean"]
            nrm_z = jd_z["norm_effect_final_unembed_only"]["mean"]
            vals.extend([net_m, net_z, nrm_m, nrm_z])
            rows_p.append((u, net_m, net_z, nrm_m, nrm_z))

        vmin = min(-0.06, min(vals) - 0.02)
        vmax = max(0.12, max(vals) + 0.03)
        x_lo, x_hi = px + 56, px + pw - 16
        def sx(v: float) -> float:
            return x_lo + (v - vmin) / (vmax - vmin) * (x_hi - x_lo)

        x0 = sx(0.0)
        b.append(f'<line x1="{x0:.1f}" y1="{py + 8}" x2="{x0:.1f}" y2="{py + ph - 24}" stroke="#64748b" stroke-width="1.2"/>')
        for tv in np.linspace(round(vmin, 2), round(vmax, 2), 4):
            xx = sx(float(tv))
            b.append(f'<line x1="{xx:.1f}" y1="{py + 8}" x2="{xx:.1f}" y2="{py + ph - 24}" stroke="{LIGHT}" stroke-width="0.7"/>')
            b.append(f'<text x="{xx:.1f}" y="{py + ph - 9}" text-anchor="middle" font-size="8.6" fill="{MUTED}">{tv:+.2f}</text>')

        for i, (u, net_m, net_z, nrm_m, nrm_z) in enumerate(rows_p):
            cy = py + 22 + i * 47
            b.append(f'<text x="{x_lo - 6}" y="{cy + 16}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0f172a">{u}</text>')
            bars = [
                (net_m, TEAL, cy + 0),
                (net_z, BLUE, cy + 8.5),
                (nrm_m, ORANGE, cy + 17),
                (nrm_z, RED, cy + 25.5),
            ]
            for v, col, yy in bars:
                xa, xb = min(x0, sx(v)), max(x0, sx(v))
                b.append(f'<rect x="{xa:.1f}" y="{yy:.1f}" width="{max(1.2, xb - xa):.1f}" height="7" rx="1.2" fill="{col}" opacity="0.88"/>')

    ly = py + ph + 28
    leg = [
        (TEAL, "Joint Network Adaptive Repair (Mean, γ_final unembed frozen)"),
        (BLUE, "Joint Network Adaptive Repair (Zero, γ_final unembed frozen)"),
        (ORANGE, "Final-RMSNorm Unembed Rescaling Effect (Mean)"),
        (RED, "Final-RMSNorm Unembed Rescaling Effect (Zero)"),
    ]
    lx = 52
    for idx, (col, lbl) in enumerate(leg):
        yy = ly + (idx // 2) * 20
        xx = 52 if idx % 2 == 0 else 520
        b.append(f'<rect x="{xx}" y="{yy}" width="11" height="11" rx="2" fill="{col}"/>')
        b.append(f'<text x="{xx + 16}" y="{yy + 9.5}" font-size="10" fill="{SLATE}">{esc(lbl)}</text>')

    (FIG_DIR / "fig_hydra_network_vs_norm.svg").write_text(
        svg_wrap(w, h, "\n".join(b), "Total Network Self-Repair vs RMSNorm Amplification"), encoding="utf-8"
    )


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Workstream 4: Hydra Effect Analysis on {device} (torch.float64)")

    m = HydraDaughter(device, dtype=torch.float64)
    datasets = load_all_datasets(m)

    print("1. Verifying float32 vs float64 precision on C0–C3...")
    prec_check = verify_fp32_vs_fp64(device, datasets["gen_poems"]["ids"])
    print(f"   Max |NLL_fp64 - NLL_fp32| across C0–C3: {prec_check['max_overall_diff']:.2e}")

    ds_results: dict[str, Any] = {}
    for idx, (ds_key, ds) in enumerate(datasets.items()):
        t_ds = time.perf_counter()
        print(f"2.{idx + 1}. Running full 19-pair + joint-freeze Hydra suite on {ds_key} ({ds['name']})...")
        ds_results[ds_key] = run_dataset_analysis(m, ds_key, ds, seed_offset=idx * 100)
        print(
            f"     Done in {time.perf_counter() - t_ds:.2f}s | "
            f"max super-add identity err = {ds_results[ds_key]['max_superadd_identity_error']:.2e}"
        )

    results = {
        "meta": {
            "workstream": "WS4_HYDRA_EFFECT",
            "reference": "McGrath et al. (2023), The Hydra Effect: Emergent Self-repair in Language Model Computations, arXiv:2307.15771",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "float64",
            "n_bootstrap": 1000,
            "all_19_pairs": [f"{u}->{d}" for u, d in ALL_19_PAIRS],
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "precision_verification_fp32_vs_fp64": prec_check,
        "datasets": ds_results,
    }

    out_path = AUDIT_DIR / "ws4_hydra_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"3. Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    print("4. Generating publication-grade SVG figures...")
    generate_fig_l0h0_l1h0(results)
    generate_fig_all_19_pairs(results)
    generate_fig_network_vs_norm(results)
    print(f"All done in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
