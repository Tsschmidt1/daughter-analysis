#!/usr/bin/env python3
"""Phase 6B — Targeted Peer-Review Experiments A, B, and C:
  - Experiment A: Isolate Split-Key Induction (2x2 Transformer vs Pointer shift + individual per-head shift disabling)
  - Experiment B: Direct Conditional Punctuation Redundancy Test for L0H0 & L1H0 under Zero, Mean, Matched-Replacement
  - Experiment C: Validate L1H1 Diversity / Anti-Idiom Mechanism via 1,000 Matched Generated Poems (Zero & Mean ablation)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(ROOT / "src"))
import daughter as dmod  # noqa: E402
from phase5_mechanistic import COMP_NAMES, bootstrap_mean_ci  # noqa: E402


class ShiftControllableDaughter:
    """Read-only GPU Daughter with fine-grained per-head split-key shift toggling & component interventions."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        base = dmod.Daughter.load(str(SEED_DIR), dtype=dtype)
        self.W = {k: v.to(device=device, dtype=dtype) for k, v in base.W.items()}
        self.c = base.c
        self.vocab = base.vocab
        self.ch2id = base.id
        self.device = device
        self.dtype = dtype
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T

    def _scores(self, x: torch.Tensor, name: str, index: int, use_shift: bool = True) -> torch.Tensor:
        T = x.shape[1]
        D = self.c["width"]
        half = D // 2
        q = x @ self.W[name + ".q"].T
        k = x @ self.W[name + ".k"].T
        if use_shift:
            k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
        s = (q @ k.transpose(1, 2)) / math.sqrt(D) + self.W[f"position.{index}"][:T, :T]
        tril = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
        return s.masked_fill(~tril, float("-inf"))

    @torch.no_grad()
    def forward_full(
        self,
        ids: torch.Tensor,
        *,
        no_shift_heads: set[str] | None = None,
        disable: set[str] | None = None,
        replace_acts: dict[str, torch.Tensor] | None = None,
        record_comps: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        no_shift_heads = no_shift_heads or set()
        disable = disable or set()
        replace_acts = replace_acts or {}
        T = ids.shape[1]
        x = self.embed[ids]
        comps: dict[str, torch.Tensor] = {}

        for l in range(2):
            h = dmod.rms_norm(x)
            add = torch.zeros_like(x)
            for i in range(2):
                cname = f"L{l}H{i}"
                if cname in replace_acts:
                    ho = replace_acts[cname]
                elif cname in disable:
                    ho = torch.zeros_like(x)
                else:
                    n = f"layers.{l}.heads.{i}"
                    a = self._scores(h, n, i, use_shift=(cname not in no_shift_heads)).softmax(dim=-1)
                    ho = (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
                if record_comps:
                    comps[cname] = ho
                add = add + ho
            x = x + add

            mname = f"L{l}MLP"
            if mname in replace_acts:
                mo = replace_acts[mname]
            elif mname in disable:
                mo = torch.zeros_like(x)
            else:
                act = (dmod.rms_norm(x) @ self.W[f"layers.{l}.first"].T).relu()
                mo = act @ self.W[f"layers.{l}.second"].T
            if record_comps:
                comps[mname] = mo
            x = x + mo

        x_norm = dmod.rms_norm(x)
        logits = x_norm @ self.unembed.T + self.W["bias"][:T]
        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        elif "Pointer" in disable:
            ptr_s = torch.full((ids.shape[0], T, T), float("-inf"), dtype=self.dtype, device=self.device)
        else:
            ptr_s = self._scores(x_norm, "pointer", 2, use_shift=("Pointer" not in no_shift_heads))
        if record_comps:
            comps["Pointer"] = ptr_s

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-30)
        return {
            "probs": probs,
            "log_probs": probs.log(),
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "comps": comps,
        }

    @torch.no_grad()
    def generate_batch(
        self,
        n_poems: int,
        length: int = 48,
        temperature: float = 0.85,
        seed: int = 20000,
        disable: set[str] | None = None,
        replace_vec: dict[str, torch.Tensor] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate n_poems in parallel on GPU; returns (ids [n_poems, length], step_entropies [n_poems, length-1])."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        ids = torch.zeros((n_poems, 1), dtype=torch.long, device=self.device)  # start with '~'=0
        entropies = []
        for step in range(length - 1):
            rep = None
            if replace_vec:
                rep = {k: v.expand(n_poems, ids.shape[1], -1) for k, v in replace_vec.items()}
            out = self.forward_full(ids, disable=disable, replace_acts=rep)
            lp = out["log_probs"][:, -1, :].clone()
            # Conditional entropy of unmodified distribution (in bits)
            p_raw = lp.exp()
            ent = -(p_raw * (lp / math.log(2.0))).sum(dim=-1)
            entropies.append(ent.cpu().numpy())
            lp[:, 1] = float("-inf")  # never generate <unk>
            probs_t = (lp / temperature).softmax(dim=-1)
            nxt = torch.multinomial(probs_t, 1, generator=g)
            ids = torch.cat([ids, nxt], dim=1)
        return ids.cpu().numpy(), np.stack(entropies, axis=1)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = ShiftControllableDaughter(device, dtype=torch.float32)
    ch2id = m.ch2id
    poems = json.loads((RESULTS_DIR / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_t = torch.tensor(poems, dtype=torch.long, device=device)  # [1000, 48]
    tgt_all = poems_t[:, 1:]
    punct_mask = (tgt_all == 2) | (tgt_all == 8) | (tgt_all == 18) | (tgt_all == 90)
    punct_mask_np = punct_mask.cpu().numpy()

    # Precompute baseline component activations & means over all 1,000 poems
    comp_sums = {k: torch.zeros((48, 128), dtype=torch.float32, device=device) for k in COMP_NAMES if k != "Pointer"}
    saved_chunks = []
    for i in range(0, 1000, 250):
        o = m.forward_full(poems_t[i : i + 250], record_comps=True)
        saved_chunks.append(o["comps"])
        for k in comp_sums:
            comp_sums[k] += o["comps"][k].sum(dim=0)
    pos_means = {k: v / 1000.0 for k, v in comp_sums.items()}  # [48, 128]
    # 2-fold out-of-sample (OOS) positional means for Experiment B (chunks 0-1 use 2-3; chunks 2-3 use 0-1)
    pos_means_oos_f0 = {k: (saved_chunks[2][k].sum(dim=0) + saved_chunks[3][k].sum(dim=0)) / 500.0 for k in comp_sums}
    pos_means_oos_f1 = {k: (saved_chunks[0][k].sum(dim=0) + saved_chunks[1][k].sum(dim=0)) / 500.0 for k in comp_sums}
    global_means = {k: pos_means[k].mean(dim=0, keepdim=True).unsqueeze(0) for k in comp_sums}  # [1, 1, 128]

    # ==================================================================
    # EXPERIMENT A: ISOLATE SPLIT-KEY INDUCTION
    # ==================================================================
    print("Experiment A: Isolating Split-Key Induction (2x2 + per-head shift ablations)...")
    rng = np.random.default_rng(10800)

    # Synthetic repetitive sequences (500 prompts: [0, phrase(6), 2, phrase(6), 2, phrase(6)] -> evaluate NLL on 2nd & 3rd repeats)
    rep_seqs = []
    for _ in range(500):
        ph = rng.integers(10, 320, size=6).tolist()
        rep_seqs.append([0] + ph + [2] + ph + [2] + ph + [2])
    rep_t = torch.tensor(rep_seqs, dtype=torch.long, device=device)  # [500, 22]

    # Refrain completion (400 prompts: [0, a, b, c, 2, 0, a, b] -> c)
    ref_seqs, ref_tgts = [], []
    for _ in range(400):
        a, b, c = rng.integers(15, 320, size=3).tolist()
        ref_seqs.append([0, a, b, c, 2, 0, a, b])
        ref_tgts.append(c)
    ref_t = torch.tensor(ref_seqs, dtype=torch.long, device=device)
    ref_tgt_t = torch.tensor(ref_tgts, dtype=torch.long, device=device)

    # Distance-dependent bigram match vs mismatch prompts (80 target chars)
    fillers = [ch2id[c] for c in "風雲山水的了也在來去春秋冬夏夜天" if c in ch2id]
    targets_80 = [int(i) for i in rng.choice(np.arange(15, 340), size=80, replace=False)]
    a_trig, b_mis = ch2id["的"], ch2id["不"]
    dist_list = (0, 1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 118)
    dist_batches = {}
    for dist in dist_list:
        sm, su = [], []
        for ti, tgt in enumerate(targets_80):
            fl = [f for f in fillers if f not in (tgt, a_trig, b_mis)]
            if dist == 0:
                sm.append([0, a_trig, tgt])
                su.append([0, b_mis, tgt])
            else:
                pad = [fl[(ti + k) % len(fl)] for k in range(dist - 1)]
                sm.append([0, a_trig, tgt] + pad + [a_trig])
                su.append([0, b_mis, tgt] + pad + [a_trig])
        dist_batches[dist] = (torch.tensor(sm, device=device), torch.tensor(su, device=device))

    shift_configs = {
        "baseline": set(),
        "A_no_tfm_shift": {"L0H0", "L0H1", "L1H0", "L1H1"},
        "B_no_ptr_shift": {"Pointer"},
        "C_no_both_shift": {"L0H0", "L0H1", "L1H0", "L1H1", "Pointer"},
        "head_no_L0H0": {"L0H0"},
        "head_no_L0H1": {"L0H1"},
        "head_no_L1H0": {"L1H0"},
        "head_no_L1H1": {"L1H1"},
    }

    exp_a = {}
    base_poem_nll_arr = None
    for cname, no_sh in shift_configs.items():
        # 1. Held-out poems (1,000)
        pn_list = []
        cm_list = []
        for i in range(0, 1000, 250):
            o = m.forward_full(poems_t[i : i + 250], no_shift_heads=no_sh)
            nll = -o["log_probs"][:, :-1, :].gather(-1, tgt_all[i : i + 250].unsqueeze(-1)).squeeze(-1)
            pn_list.append(nll.mean(dim=-1).cpu().numpy())
            cm_list.append(o["p_copy"][:, :-1, :].sum(dim=-1).mean(dim=-1).cpu().numpy())
        pn_arr = np.concatenate(pn_list)
        if base_poem_nll_arr is None:
            base_poem_nll_arr = pn_arr
        dnll = pn_arr - base_poem_nll_arr

        # 2. Repetitive completion NLL (on 2nd & 3rd repeats: targets indices 8..21)
        o_rep = m.forward_full(rep_t, no_shift_heads=no_sh)
        rep_nll = -o_rep["log_probs"][:, 7:-1, :].gather(-1, rep_t[:, 8:].unsqueeze(-1)).squeeze(-1).mean(dim=-1).cpu().numpy()

        # 3. Refrain completion log-prob
        o_ref = m.forward_full(ref_t, no_shift_heads=no_sh)
        ref_lp = o_ref["log_probs"][:, -1, :].gather(-1, ref_tgt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        ref_copy_tgt = o_ref["p_copy"][:, -1, 3].cpu().numpy()

        # 4. Distance-dependent copy curves & bigram-match copy lift
        d_curve = []
        lifts = {}
        for dist in dist_list:
            xm, xu = dist_batches[dist]
            om = m.forward_full(xm, no_shift_heads=no_sh)
            ou = m.forward_full(xu, no_shift_heads=no_sh)
            cm_t = float(om["p_copy"][:, -1, 2].mean().item())
            cu_t = float(ou["p_copy"][:, -1, 2].mean().item())
            ratio = cm_t / max(cu_t, 1e-9)
            d_curve.append({"d": dist, "copy_match": round(cm_t, 5), "copy_mismatch": round(cu_t, 5), "lift": round(ratio, 2)})
            if dist in (1, 2, 5, 16, 64):
                lifts[f"d{dist}"] = round(ratio, 2)

        exp_a[cname] = {
            "poem_nll_mean": round(float(pn_arr.mean()), 4),
            "delta_poem_nll": bootstrap_mean_ci(dnll, n_boot=1000, seed=10801),
            "poem_copy_mass": round(float(np.concatenate(cm_list).mean()), 4),
            "rep_nll_mean": round(float(rep_nll.mean()), 4),
            "rep_nll_ci": bootstrap_mean_ci(rep_nll, n_boot=1000, seed=10802),
            "refrain_logp_mean": round(float(ref_lp.mean()), 4),
            "refrain_copy_prob": round(float(ref_copy_tgt.mean()), 4),
            "bigram_copy_lifts": lifts,
            "distance_curve": d_curve,
        }

    # ==================================================================
    # EXPERIMENT B: DIRECT CONDITIONAL PUNCTUATION REDUNDANCY (L0H0, L1H0)
    # ==================================================================
    print("Experiment B: Direct 2x2 conditional punctuation redundancy (Zero, Mean, Matched-Replacement)...")
    exp_b = {}
    for mode in ("zero", "mean", "matched_replace"):
        grid = {}
        per_poem_punct = {}
        per_poem_all = {}
        for cfg_name, off_set in [("on_on", set()), ("off_on", {"L0H0"}), ("on_off", {"L1H0"}), ("off_off", {"L0H0", "L1H0"})]:
            p_sum_arr, p_cnt_arr, all_arr = [], [], []
            for bi, i in enumerate(range(0, 1000, 250)):
                x = poems_t[i : i + 250]
                dis, rep = set(), {}
                if mode == "zero":
                    dis = off_set
                elif mode == "mean":
                    mu_fold = pos_means_oos_f0 if bi < 2 else pos_means_oos_f1
                    for c in off_set:
                        rep[c] = mu_fold[c].unsqueeze(0).expand(x.shape[0], -1, -1)
                elif mode == "matched_replace":
                    for c in off_set:
                        rep[c] = torch.roll(saved_chunks[bi][c], shifts=1, dims=0)
                o = m.forward_full(x, disable=dis, replace_acts=rep)
                nll = (-o["log_probs"][:, :-1, :].gather(-1, tgt_all[i : i + 250].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
                pm = punct_mask_np[i : i + 250]
                p_sum_arr.append((nll * pm).sum(axis=1))
                p_cnt_arr.append(pm.sum(axis=1))
                all_arr.append(nll.mean(axis=1))
            ps = np.concatenate(p_sum_arr)
            pc = np.concatenate(p_cnt_arr)
            aa = np.concatenate(all_arr)
            # Poem-level punctuation NLL (valid for poems with >=1 punct token)
            per_poem_punct[cfg_name] = (ps, pc)
            per_poem_all[cfg_name] = aa
            grid[cfg_name] = {
                "punct_nll": round(float(ps.sum() / pc.sum()), 4),
                "poem_nll": round(float(aa.mean()), 4),
            }

        # Poem-level cluster bootstrap + exact sign-flip permutation p on token-weighted ratio-of-sums estimand
        rng_b = np.random.default_rng(10900)
        idx = rng_b.integers(0, 1000, size=(2000, 1000))
        signs_perm = rng_b.choice([-1.0, 1.0], size=(4000, 1000))
        def boot_punct_diff(k1: str, k2: str) -> dict:
            """Effect of moving from k2 -> k1 (k1 - k2, i.e., damage in nats)."""
            s1, c1 = per_poem_punct[k1]
            s2, c2 = per_poem_punct[k2]
            diff_sum = s1 - s2
            pt = float(diff_sum.sum() / c1.sum())
            b_vals = (s1[idx].sum(axis=1) / c1[idx].sum(axis=1)) - (s2[idx].sum(axis=1) / c2[idx].sum(axis=1))
            perm_vals = (signs_perm * diff_sum[None, :]).sum(axis=1) / c1.sum()
            perm_p = float((np.sum(np.abs(perm_vals) >= abs(pt)) + 1) / (len(perm_vals) + 1))
            # Per-poem unweighted difference on poems with >=1 punct for Wilcoxon
            valid = c1 > 0
            _, wp = stats.wilcoxon(s1[valid] / c1[valid] - s2[valid] / c2[valid])
            return {
                "mean_nats": round(pt, 4),
                "ci95_lo": round(float(np.percentile(b_vals, 2.5)), 4),
                "ci95_hi": round(float(np.percentile(b_vals, 97.5)), 4),
                "ratio_of_sums_perm_p": round(perm_p, 6),
                "wilcoxon_p": float(wp),
            }

        # Super-additivity = (off_off - on_on) - [(off_on - on_on) + (on_off - on_on)]
        #                  = (off_off - off_on) - (on_off - on_on)  (exact backup gain of L1H0 when L0H0 is OFF vs ON!)
        s_oo, c_oo = per_poem_punct["off_off"]
        s_fo, c_fo = per_poem_punct["off_on"]
        s_of, c_of = per_poem_punct["on_off"]
        s_nn, c_nn = per_poem_punct["on_on"]
        sup_sum = s_oo - s_fo - s_of + s_nn
        pt_sup = float(sup_sum.sum() / c_nn.sum())
        b_sup = ((s_oo[idx].sum(axis=1) - s_fo[idx].sum(axis=1) - s_of[idx].sum(axis=1) + s_nn[idx].sum(axis=1)) / c_nn[idx].sum(axis=1))
        perm_sup = (signs_perm * sup_sum[None, :]).sum(axis=1) / c_nn.sum()
        perm_p_sup = float((np.sum(np.abs(perm_sup) >= abs(pt_sup)) + 1) / (len(perm_sup) + 1))
        valid = c_nn > 0
        _, wp_sup = stats.wilcoxon(sup_sum[valid] / c_nn[valid])

        exp_b[mode] = {
            "grid": grid,
            "L1H0_damage_when_L0H0_ON": boot_punct_diff("on_off", "on_on"),
            "L1H0_damage_when_L0H0_OFF": boot_punct_diff("off_off", "off_on"),
            "L0H0_damage_when_L1H0_ON": boot_punct_diff("off_on", "on_on"),
            "L0H0_damage_when_L1H0_OFF": boot_punct_diff("off_off", "on_off"),
            "backup_superadditivity_nats": {
                "mean_nats": round(pt_sup, 4),
                "ci95_lo": round(float(np.percentile(b_sup, 2.5)), 4),
                "ci95_hi": round(float(np.percentile(b_sup, 97.5)), 4),
                "ratio_of_sums_perm_p": round(perm_p_sup, 6),
                "wilcoxon_p": float(wp_sup),
            },
        }

    # ==================================================================
    # EXPERIMENT C: VALIDATE L1H1 DIVERSITY / ANTI-IDIOM MECHANISM
    # ==================================================================
    print("Experiment C: Generating 1,000 matched poems (L1H1 ON vs Zero-Off vs Mean-Off)...")
    idiom_pairs = [
        ("女", "兒"), ("原", "來"), ("親", "愛"), ("蝶", "衣"), ("鈴", "聲"), ("情", "債"),
        ("今", "年"), ("去", "年"), ("歲", "月"), ("愛", "你"), ("喚", "你"), ("買", "花"),
        ("記", "得"), ("真", "的"), ("沒", "有"), ("名", "字"), ("第", "一"), ("歸", "來"),
        ("昨", "日"), ("梨", "花"),
    ]
    idiom_id_pairs = [(ch2id[a], ch2id[b]) for a, b in idiom_pairs if a in ch2id and b in ch2id]
    idiom_set = set(idiom_id_pairs)
    idiom_first_set = {a for a, _ in idiom_id_pairs}

    def eval_generation_diversity(label: str, disable: set[str] | None = None, replace_vec: dict[str, torch.Tensor] | None = None):
        gen_ids, gen_ents = m.generate_batch(n_poems=1000, length=48, temperature=0.85, seed=20000, disable=disable, replace_vec=replace_vec)
        d1_list, d2_list, d3_list = [], [], []
        rep1_list, rep2_list, rep3_list = [], [], []
        uniq_chars_list, clause_len_list = [], []
        idiom_hits_per_poem = []
        idiom_cond_hits, idiom_cond_opps = 0, 0
        corpus_vocab = set()
        for row in gen_ids:
            toks = row[1:].tolist()  # exclude leading '~'
            corpus_vocab.update(toks)
            u1 = set(toks)
            b2 = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
            t3 = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)]
            d1 = len(u1) / len(toks)
            d2 = len(set(b2)) / len(b2)
            d3 = len(set(t3)) / len(t3)
            d1_list.append(d1); d2_list.append(d2); d3_list.append(d3)
            rep1_list.append(1.0 - d1); rep2_list.append(1.0 - d2); rep3_list.append(1.0 - d3)
            uniq_chars_list.append(len(u1))

            # Idiom occurrences & conditional completion rate given first char
            hits = sum(1 for bg in b2 if bg in idiom_set)
            opps = sum(1 for ch in toks[:-1] if ch in idiom_first_set)
            idiom_hits_per_poem.append(hits)
            idiom_cond_hits += hits
            idiom_cond_opps += opps

            # Mean clause length between periods (2) or newlines (6)
            cur = 0
            clens = []
            for ch in toks:
                if ch in (2, 6):
                    if cur > 0:
                        clens.append(cur)
                        cur = 0
                else:
                    cur += 1
            if cur > 0:
                clens.append(cur)
            clause_len_list.append(float(np.mean(clens)) if clens else float(len(toks)))

        # Also evaluate held-out poem NLL & conditional idiom log-prob on the 20 idioms
        ho_nll = []
        for i in range(0, 1000, 250):
            x = poems_t[i : i + 250]
            rep = {k: v.expand(x.shape[0], 48, -1) for k, v in replace_vec.items()} if replace_vec else None
            o = m.forward_full(x, disable=disable, replace_acts=rep)
            nll = -o["log_probs"][:, :-1, :].gather(-1, tgt_all[i : i + 250].unsqueeze(-1)).squeeze(-1)
            ho_nll.append(nll.mean(dim=-1).cpu().numpy())
        ho_nll_arr = np.concatenate(ho_nll)

        # Evaluate 20-idiom test prompts [0, a] -> b
        id_x = torch.tensor([[0, a] for a, _ in idiom_id_pairs], dtype=torch.long, device=device)
        id_y = torch.tensor([b for _, b in idiom_id_pairs], dtype=torch.long, device=device)
        rep_id = {k: v.expand(len(idiom_id_pairs), 2, -1) for k, v in replace_vec.items()} if replace_vec else None
        o_id = m.forward_full(id_x, disable=disable, replace_acts=rep_id)
        id_lp = o_id["log_probs"][:, -1, :].gather(-1, id_y.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        id_p = np.exp(id_lp)

        return {
            "arrays": {
                "d1": np.array(d1_list), "d2": np.array(d2_list), "d3": np.array(d3_list),
                "ent": gen_ents.mean(axis=1), "idiom_hits": np.array(idiom_hits_per_poem, dtype=np.float64),
                "clause_len": np.array(clause_len_list), "ho_nll": ho_nll_arr,
            },
            "summary": {
                "distinct_1": bootstrap_mean_ci(np.array(d1_list), seed=20101),
                "distinct_2": bootstrap_mean_ci(np.array(d2_list), seed=20102),
                "distinct_3": bootstrap_mean_ci(np.array(d3_list), seed=20103),
                "repeat_rate_1": round(float(np.mean(rep1_list)), 4),
                "repeat_rate_2": round(float(np.mean(rep2_list)), 4),
                "repeat_rate_3": round(float(np.mean(rep3_list)), 4),
                "cond_entropy_bits": bootstrap_mean_ci(gen_ents.mean(axis=1), seed=20104),
                "unique_chars_per_poem": round(float(np.mean(uniq_chars_list)), 3),
                "corpus_active_vocab_size": len(corpus_vocab),
                "idiom_hits_per_poem": bootstrap_mean_ci(np.array(idiom_hits_per_poem, dtype=np.float64), seed=20105),
                "idiom_cond_completion_rate_in_gen": round(idiom_cond_hits / max(1, idiom_cond_opps), 4),
                "idiom_20_mean_prob": round(float(id_p.mean()), 4),
                "idiom_20_mean_logp": round(float(id_lp.mean()), 4),
                "mean_clause_len": bootstrap_mean_ci(np.array(clause_len_list), seed=20106),
                "heldout_poem_nll": bootstrap_mean_ci(ho_nll_arr, seed=20107),
            },
        }

    c_base = eval_generation_diversity("baseline")
    c_zero = eval_generation_diversity("L1H1_zero", disable={"L1H1"})
    c_mean = eval_generation_diversity("L1H1_mean", replace_vec={"L1H1": global_means["L1H1"]})

    def compare_c(var_d, base_d):
        out_cmp = {}
        for k in ("d1", "d2", "d3", "ent", "idiom_hits", "clause_len", "ho_nll"):
            diff = var_d["arrays"][k] - base_d["arrays"][k]
            _, wp = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            ci = bootstrap_mean_ci(diff, seed=20200)
            ci["wilcoxon_p"] = float(wp)
            out_cmp[f"delta_{k}"] = ci
        return out_cmp

    exp_c = {
        "baseline": c_base["summary"],
        "L1H1_zero_ablated": c_zero["summary"],
        "L1H1_mean_ablated": c_mean["summary"],
        "paired_diff_zero_minus_base": compare_c(c_zero, c_base),
        "paired_diff_mean_minus_base": compare_c(c_mean, c_base),
    }

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "experiment_A_split_key_isolation": exp_a,
        "experiment_B_conditional_punct_redundancy": exp_b,
        "experiment_C_L1H1_generation_diversity": exp_c,
    }
    (RESULTS_DIR / "phase6b_experiments_abc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nPhase 6B complete in {out['elapsed_sec']}s")
    print("\n--- EXPERIMENT A SUMMARY (Split-Key Isolation) ---")
    for k, v in exp_a.items():
        print(f"  {k:18s}: poem_nll={v['poem_nll_mean']:.4f} (d={v['delta_poem_nll']['mean']:+.4f}) | rep_nll={v['rep_nll_mean']:.4f} | refrain_lp={v['refrain_logp_mean']:.3f} | lifts={v['bigram_copy_lifts']}")

    print("\n--- EXPERIMENT B SUMMARY (Conditional Punct Redundancy L0H0 <-> L1H0) ---")
    for mode, v in exp_b.items():
        print(f"  [{mode:15s}] grid={v['grid']}")
        print(f"     L1H0 dmg (L0H0 ON) = {v['L1H0_damage_when_L0H0_ON']['mean_nats']:+.4f} {v['L1H0_damage_when_L0H0_ON']['ci95_lo']:+.4f}..{v['L1H0_damage_when_L0H0_ON']['ci95_hi']:+.4f}  |  (L0H0 OFF) = {v['L1H0_damage_when_L0H0_OFF']['mean_nats']:+.4f}  |  superadd = {v['backup_superadditivity_nats']['mean_nats']:+.4f} (p={v['backup_superadditivity_nats']['wilcoxon_p']:.2e})")

    print("\n--- EXPERIMENT C SUMMARY (L1H1 Generation Diversity, n=1,000 matched poems) ---")
    for mode_k in ("baseline", "L1H1_zero_ablated", "L1H1_mean_ablated"):
        s = exp_c[mode_k]
        print(f"  {mode_k:18s}: D1={s['distinct_1']['mean']:.4f} D2={s['distinct_2']['mean']:.4f} D3={s['distinct_3']['mean']:.4f} ent={s['cond_entropy_bits']['mean']:.3f} vocab={s['corpus_active_vocab_size']} idiom_hits={s['idiom_hits_per_poem']['mean']:.3f} idiom_cond={s['idiom_cond_completion_rate_in_gen']:.4f} id20_p={s['idiom_20_mean_prob']:.4f} ho_nll={s['heldout_poem_nll']['mean']:.4f}")
    print("  Paired Zero-Base:", {k: (v["mean"], round(v["wilcoxon_p"], 4)) for k, v in exp_c["paired_diff_zero_minus_base"].items()})
    print("  Paired Mean-Base:", {k: (v["mean"], round(v["wilcoxon_p"], 4)) for k, v in exp_c["paired_diff_mean_minus_base"].items()})


if __name__ == "__main__":
    main()
