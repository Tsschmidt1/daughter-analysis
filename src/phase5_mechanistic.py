#!/usr/bin/env python3
"""Phase 5 — Mechanistic Interpretability Centerpiece (RQ5):
  5.1 Exact RMSNorm-Scaled Logit Attribution & Pointer-Copy Reconstruction Validation
  5.2 Systematic Component Ablations (Zero, Mean, Matched-Replacement + All Pairwise)
  5.3 Controlled Activation Patching (7 Behavioral Categories, Forward + Reverse + Unrelated Control)
  5.4 Exhaustive 2^7 = 128 Circuit Lattice + Exact Shapley Values & Pairwise Synergy/Redundancy Interactions
  5.5 Factorial Pointer-Copy Investigation (Distance, Multiplicity, Preceding-Bigram Match, Frequency, Punctuation)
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
VOCAB_EN_PATH = Path(__file__).resolve().parent.parent / "data" / "vocab_en.json"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402

COMP_NAMES = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]


class InstrumentedDaughter:
    """Read-only runtime-hookable GPU Daughter engine supporting attribution, ablations, patching, and 2^7 masks."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        base = dmod.Daughter.load(str(SEED_DIR), dtype=dtype)
        self.W = {k: v.to(device=device, dtype=dtype) for k, v in base.W.items()}
        self.c = base.c
        self.vocab = base.vocab
        self.ch2id = base.id
        self.device = device
        self.dtype = dtype

        self.in_word = self.W["input.word"].T  # [384, 128]
        self.in_desc = (self.W["input.meaning"] @ self.W["descriptors"]).T
        self.out_word = self.W["output.word"].T
        self.out_desc = (self.W["output.meaning"] @ self.W["descriptors"]).T
        self.embed = self.in_word + self.in_desc
        self.unembed = self.out_word + self.out_desc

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
    def forward_full(
        self,
        ids: torch.Tensor,
        *,
        disable: set[str] | None = None,
        replace_acts: dict[str, torch.Tensor] | None = None,
        disable_in_desc: bool = False,
        disable_out_desc: bool = False,
        record_comps: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        disable = disable or set()
        replace_acts = replace_acts or {}
        T = ids.shape[1]
        emb_mat = self.in_word if disable_in_desc else self.embed
        unemb_mat = self.out_word if disable_out_desc else self.unembed

        x = emb_mat[ids]
        comps: dict[str, torch.Tensor] = {}
        if record_comps:
            comps["embed"] = x.clone()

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
                    a = self._scores(h, n, i).softmax(dim=-1)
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

        rms = (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        x_norm = x / rms
        logits = x_norm @ unemb_mat.T + self.W["bias"][:T]

        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        elif "Pointer" in disable:
            ptr_s = torch.full((ids.shape[0], T, T), float("-inf"), dtype=self.dtype, device=self.device)
        else:
            ptr_s = self._scores(x_norm, "pointer", 2)

        if record_comps:
            comps["Pointer"] = ptr_s
            comps["rms"] = rms

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.c["vocab"]]
        p_copy = both[..., self.c["vocab"] :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-30)
        log_probs = probs.log()
        return {
            "logits": logits,
            "probs": probs,
            "log_probs": log_probs,
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "comps": comps,
        }


def bootstrap_mean_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 10500) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.shape[0], size=(n_boot, arr.shape[0]))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m = InstrumentedDaughter(device, dtype=torch.float32)
    m64 = InstrumentedDaughter(device, dtype=torch.float64)
    glosses = json.loads(VOCAB_EN_PATH.read_text(encoding="utf-8"))["g"]
    poems = json.loads((RESULTS_DIR / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_t = torch.tensor(poems, dtype=torch.long, device=device)  # [1000, 48]

    rng = np.random.default_rng(10500)

    # ==================================================================
    # 5.1 ATTRIBUTION FRAMEWORK RECONSTRUCTION VALIDATION
    # ==================================================================
    print("5.1 Validating exact RMSNorm-scaled logit & pointer-copy attribution...")
    s_1char = torch.arange(384, dtype=torch.long, device=device).unsqueeze(1)
    s_2char = torch.tensor([[i, j] for i in range(384) for j in range(384)], dtype=torch.long, device=device)
    s_rand = torch.tensor([[0] + rng.integers(0, 384, size=31).tolist() for _ in range(1000)], dtype=torch.long, device=device)

    def check_attribution(mod: InstrumentedDaughter, ids_all: torch.Tensor, bs: int = 512) -> dict:
        max_z_err = 0.0
        sum_z_err = 0.0
        max_p_err = 0.0
        comp_abs_sums = {k: 0.0 for k in ("bias", "embed", "L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP")}
        n_tok = 0
        for i in range(0, ids_all.shape[0], bs):
            chunk = ids_all[i : i + bs]
            T = chunk.shape[1]
            out = mod.forward_full(chunk, record_comps=True)
            comps = out["comps"]
            inv_rms = 1.0 / comps["rms"]  # [B, T, 1]
            # Exact additive decomposition of logits z_t
            z_rec = mod.W["bias"][:T].unsqueeze(0).expand(chunk.shape[0], -1, -1).clone()
            comp_abs_sums["bias"] += float(z_rec.abs().mean().item()) * chunk.shape[0]
            for cname in ("embed", "L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP"):
                c_logit = (comps[cname] * inv_rms) @ mod.unembed.T
                z_rec = z_rec + c_logit
                comp_abs_sums[cname] += float(c_logit.abs().mean().item()) * chunk.shape[0]

            z_err = (z_rec - out["logits"]).abs()
            max_z_err = max(max_z_err, float(z_err.max().item()))
            sum_z_err += float(z_err.mean().item()) * chunk.shape[0]

            # Reconstruct final probabilities from z_rec + pointer scores
            both_rec = torch.cat([z_rec, comps["Pointer"]], dim=-1).softmax(dim=-1)
            pv_rec = both_rec[..., :384]
            pc_rec = both_rec[..., 384:]
            cp_rec = torch.zeros_like(pv_rec).scatter_add_(2, chunk[:, None, :].expand(-1, T, -1), pc_rec)
            p_rec = pv_rec + cp_rec
            p_err = (p_rec - out["probs"]).abs()
            max_p_err = max(max_p_err, float(p_err.max().item()))
            n_tok += chunk.shape[0]

        return {
            "n_sequences": n_tok,
            "max_abs_logit_err": max_z_err,
            "mean_abs_logit_err": sum_z_err / max(1, n_tok),
            "max_abs_prob_err": max_p_err,
            "mean_abs_component_logit": {k: round(v / max(1, n_tok), 4) for k, v in comp_abs_sums.items()},
        }

    attrib_validation = {
        "single_char_384_fp64": check_attribution(m64, s_1char, bs=384),
        "two_char_147456_fp32": check_attribution(m, s_2char, bs=4096),
        "random_len32_1000_fp64": check_attribution(m64, s_rand, bs=256),
        "poems_1000_fp64": check_attribution(m64, poems_t, bs=128),
    }

    # ==================================================================
    # 5.2 SYSTEMATIC COMPONENT ABLATIONS (ZERO, MEAN, REPLACEMENT + PAIRWISE)
    # ==================================================================
    print("5.2 Computing mean activations & running Zero / Mean / Replacement + Pairwise ablations...")
    # Precompute baseline outputs & component means over the 1,000 held-out poems (batch=250)
    base_lp_chunks = []
    comp_sums = {k: torch.zeros((48, 128), dtype=torch.float32, device=device) for k in COMP_NAMES if k != "Pointer"}
    ptr_sum = torch.zeros((48, 48), dtype=torch.float32, device=device)
    saved_comps_chunks = []
    for i in range(0, 1000, 250):
        out = m.forward_full(poems_t[i : i + 250], record_comps=True)
        base_lp_chunks.append(out["log_probs"])
        saved_comps_chunks.append(out["comps"])
        for k in comp_sums:
            comp_sums[k] += out["comps"][k].sum(dim=0)
        # Clamp -inf upper triangle to 0 before averaging pointer scores
        ps = out["comps"]["Pointer"]
        tril = torch.ones(48, 48, dtype=torch.bool, device=device).tril()
        ptr_sum += torch.where(tril, ps, torch.zeros_like(ps)).sum(dim=0)

    base_lp = torch.cat(base_lp_chunks, dim=0)  # [1000, 48, 384]
    mean_acts = {k: (v / 1000.0) for k, v in comp_sums.items()}  # [48, 128]
    tril48 = torch.ones(48, 48, dtype=torch.bool, device=device).tril()
    mean_acts["Pointer"] = torch.where(tril48, ptr_sum / 1000.0, torch.full((48, 48), float("-inf"), device=device))

    # 2-fold out-of-sample (OOS) positional means for single ablations (chunks 0-1 use 2-3; chunks 2-3 use 0-1)
    mean_acts_oos_f0 = {k: (saved_comps_chunks[2][k].sum(dim=0) + saved_comps_chunks[3][k].sum(dim=0)) / 500.0 for k in COMP_NAMES if k != "Pointer"}
    mean_acts_oos_f1 = {k: (saved_comps_chunks[0][k].sum(dim=0) + saved_comps_chunks[1][k].sum(dim=0)) / 500.0 for k in COMP_NAMES if k != "Pointer"}
    ptr_f0 = (torch.where(tril48, saved_comps_chunks[2]["Pointer"], torch.zeros_like(saved_comps_chunks[2]["Pointer"])).sum(dim=0) +
              torch.where(tril48, saved_comps_chunks[3]["Pointer"], torch.zeros_like(saved_comps_chunks[3]["Pointer"])).sum(dim=0)) / 500.0
    ptr_f1 = (torch.where(tril48, saved_comps_chunks[0]["Pointer"], torch.zeros_like(saved_comps_chunks[0]["Pointer"])).sum(dim=0) +
              torch.where(tril48, saved_comps_chunks[1]["Pointer"], torch.zeros_like(saved_comps_chunks[1]["Pointer"])).sum(dim=0)) / 500.0
    mean_acts_oos_f0["Pointer"] = torch.where(tril48, ptr_f0, torch.full((48, 48), float("-inf"), device=device))
    mean_acts_oos_f1["Pointer"] = torch.where(tril48, ptr_f1, torch.full((48, 48), float("-inf"), device=device))

    # Disjoint OOS means from poems[250:1000] (chunks 1,2,3 = 750 poems) for 5.4 lattice evaluated on poems[:250]
    global_means_oos = {
        k: ((saved_comps_chunks[1][k].sum(dim=0) + saved_comps_chunks[2][k].sum(dim=0) + saved_comps_chunks[3][k].sum(dim=0)) / 750.0)
        .mean(dim=0, keepdim=True)
        .unsqueeze(0)
        for k in COMP_NAMES
        if k != "Pointer"
    }
    ptr_sum_750 = sum(
        torch.where(tril48, saved_comps_chunks[ci]["Pointer"], torch.zeros_like(saved_comps_chunks[ci]["Pointer"])).sum(dim=0)
        for ci in (1, 2, 3)
    ) / 750.0
    ptr_mean_oos = torch.where(tril48, ptr_sum_750, torch.full((48, 48), float("-inf"), device=device))

    # Masks on held-out poems: punctuation targets (。=2, ，=8, ？=18, ！=90) and exact-in-context copy targets
    tgt_all = poems_t[:, 1:]  # [1000, 47]
    punct_mask = (tgt_all == 2) | (tgt_all == 8) | (tgt_all == 18) | (tgt_all == 90)
    # Position t predicts tgt_all[:, t]; check if tgt_all[:, t] already appeared in poems_t[:, :t+1]
    copy_mask = torch.zeros_like(tgt_all, dtype=torch.bool)
    for t in range(47):
        prev_ctx = poems_t[:, : t + 1]  # [1000, t+1]
        copy_mask[:, t] = (prev_ctx == tgt_all[:, t : t + 1]).any(dim=1)

    base_nll_tok = -base_lp[:, :-1, :].gather(-1, tgt_all.unsqueeze(-1)).squeeze(-1)  # [1000, 47]
    base_nll_poem = base_nll_tok.mean(dim=-1).cpu().numpy()
    base_punct_nll = float(base_nll_tok[punct_mask].mean().item())
    base_copy_nll = float(base_nll_tok[copy_mask].mean().item())

    def eval_ablation(
        disable: set[str] | None = None,
        mode: str = "zero",
        target_comp: str | None = None,
        disable_in_desc: bool = False,
        disable_out_desc: bool = False,
    ) -> dict:
        nll_list = []
        kl_list = []
        punct_sum = 0.0
        copy_sum = 0.0
        top1_eq = 0
        for bi, i in enumerate(range(0, 1000, 250)):
            x = poems_t[i : i + 250]
            rep = {}
            if mode == "mean" and target_comp is not None:
                mu_fold = mean_acts_oos_f0 if bi < 2 else mean_acts_oos_f1
                rep[target_comp] = mu_fold[target_comp].unsqueeze(0).expand(x.shape[0], -1, -1)
            elif mode == "matched_replace" and target_comp is not None:
                # Roll batch index by 1 to replace with another real poem's activation at the same positions
                src_act = saved_comps_chunks[bi][target_comp]
                rep[target_comp] = torch.roll(src_act, shifts=1, dims=0)
            out = m.forward_full(
                x,
                disable=(disable if mode == "zero" else set()),
                replace_acts=rep,
                disable_in_desc=disable_in_desc,
                disable_out_desc=disable_out_desc,
            )
            lp = out["log_probs"]
            blp = base_lp[i : i + 250]
            bp = blp.exp()
            kl = (bp * (blp - lp)).sum(dim=-1).clamp(min=0.0).mean(dim=-1)
            kl_list.append(kl.cpu().numpy())

            tgt = x[:, 1:]
            nll_tok = -lp[:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            nll_list.append(nll_tok.mean(dim=-1).cpu().numpy())
            punct_sum += float(nll_tok[punct_mask[i : i + 250]].sum().item())
            copy_sum += float(nll_tok[copy_mask[i : i + 250]].sum().item())
            top1_eq += int((lp[:, :-1, :].argmax(-1) == blp[:, :-1, :].argmax(-1)).sum().item())

        nll_arr = np.concatenate(nll_list)
        dnll = nll_arr - base_nll_poem
        kl_arr = np.concatenate(kl_list)
        return {
            "poem_nll_mean": round(float(nll_arr.mean()), 4),
            "delta_nll": bootstrap_mean_ci(dnll),
            "kl_vs_baseline": round(float(kl_arr.mean()), 4),
            "delta_punct_nll": round(punct_sum / int(punct_mask.sum().item()) - base_punct_nll, 4),
            "delta_copy_nll": round(copy_sum / int(copy_mask.sum().item()) - base_copy_nll, 4),
            "top1_agreement": round(top1_eq / (1000 * 47), 4),
        }

    single_ablations = {}
    for cname in COMP_NAMES:
        single_ablations[cname] = {
            "zero": eval_ablation(disable={cname}, mode="zero"),
            "mean": eval_ablation(mode="mean", target_comp=cname),
            "matched_replace": eval_ablation(mode="matched_replace", target_comp=cname),
        }
    single_ablations["Input_Descriptors"] = {"zero": eval_ablation(disable_in_desc=True)}
    single_ablations["Output_Descriptors"] = {"zero": eval_ablation(disable_out_desc=True)}

    # Pairwise zero-ablations (all 21 pairs of the 7 primary components)
    pairwise_ablations = {}
    for i in range(len(COMP_NAMES)):
        for j in range(i + 1, len(COMP_NAMES)):
            a, b = COMP_NAMES[i], COMP_NAMES[j]
            res_ab = eval_ablation(disable={a, b}, mode="zero")
            # Synergy/redundancy estimate vs sum of singles
            dn_a = single_ablations[a]["zero"]["delta_nll"]["mean"]
            dn_b = single_ablations[b]["zero"]["delta_nll"]["mean"]
            dn_ab = res_ab["delta_nll"]["mean"]
            pairwise_ablations[f"{a}+{b}"] = {
                "delta_nll": round(dn_ab, 4),
                "excess_over_additive": round(dn_ab - (dn_a + dn_b), 4),
                "delta_punct_nll": res_ab["delta_punct_nll"],
                "delta_copy_nll": res_ab["delta_copy_nll"],
            }

    # ==================================================================
    # 5.3 CONTROLLED ACTIVATION PATCHING (7 BEHAVIORAL CATEGORIES)
    # ==================================================================
    print("5.3 Running controlled forward/reverse activation patching + unrelated controls across 7 categories...")
    ch2id = m.ch2id

    def build_patching_datasets() -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Returns {cat: (clean_ids [N, T], corrupt_ids [N, T], unrelated_ids [N, T], target_tok [N])}."""
        cats = {}
        # 1. Punctuation prediction (400 clean poem prefixes where next token is '。'=2 vs corrupted last token)
        c_p, k_p, u_p, t_p = [], [], [], []
        for pi in range(1000):
            seq = poems[pi]
            for pos in range(4, 30):
                if seq[pos] == 2 and seq[pos - 1] != 2 and len(c_p) < 400:
                    pref = seq[:pos]
                    # Pad/slice to exact length 12
                    if len(pref) >= 10:
                        cl = pref[-10:]
                        # Corrupt: replace last noun with a particle '的'=9 or verb '喚'=107 that rarely ends a sentence
                        cr = list(cl[:-1]) + [9 if cl[-1] != 9 else 107]
                        un = poems[(pi + 17) % 1000][:10]
                        c_p.append(cl)
                        k_p.append(cr)
                        u_p.append(un)
                        t_p.append(2)
                        break
        cats["punctuation"] = (torch.tensor(c_p, device=device), torch.tensor(k_p, device=device), torch.tensor(u_p, device=device), torch.tensor(t_p, device=device))

        # 2. Character reduplication (400 controlled pairs: [0, X, X, 2, X] -> X vs [0, Y, Y, 2, X] -> X)
        redup_cands = [ch2id[c] for c in "盈輕慢微微淡淡慢慢深深遠遠長長青青白白紅紅冷冷暖暖靜靜戀戀念念" if c in ch2id]
        redup_cands = list(dict.fromkeys(redup_cands))
        c_r, k_r, u_r, t_r = [], [], [], []
        for i in range(400):
            x = redup_cands[i % len(redup_cands)]
            y = int(rng.integers(25, 300))
            while y == x:
                y = int(rng.integers(25, 300))
            z = int(rng.integers(25, 300))
            c_r.append([0, x, x, 2, x])
            k_r.append([0, y, y, 2, z])
            u_r.append([0, z, 9, y, 2])
            t_r.append(x)
        cats["reduplication"] = (torch.tensor(c_r, device=device), torch.tensor(k_r, device=device), torch.tensor(u_r, device=device), torch.tensor(t_r, device=device))

        # 3. Idiom / phrase completion (400 pairs over 12 strong idioms with varied clean/corrupt prefixes)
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
            c_i.append(lead + [a_id])
            k_i.append(lead + [corr_a])
            u_i.append([0, int(rng.integers(10, 350)), int(rng.integers(10, 350)), 2, int(rng.integers(10, 350))])
            t_i.append(b_id)
        cats["idiom_completion"] = (torch.tensor(c_i, device=device), torch.tensor(k_i, device=device), torch.tensor(u_i, device=device), torch.tensor(t_i, device=device))

        # 4. Pronoun selection (400 pairs: [0, ctx, '愛'/'喚'/'問'/'聽'] -> '你'=4 vs corrupted non-pronoun-taking noun)
        # Exclude control/punctuation IDs {0, 1, 2, 6, 8, 17, 18, 90} from random filler pool
        v_pro = [ch2id[c] for c in "愛喚問聽想念見送" if c in ch2id]
        n_non = [ch2id[c] for c in "月花風雪山樹鈴舟" if c in ch2id]
        punct_ctrl = {0, 1, 2, 6, 8, 17, 18, 90}
        pro_lead_pool = [i for i in range(5, 100) if i not in punct_ctrl]
        pro_unrel_pool = [i for i in range(10, 200) if i not in punct_ctrl]
        c_pr, k_pr, u_pr, t_pr = [], [], [], []
        for idx in range(400):
            v = v_pro[idx % len(v_pro)]
            nn = n_non[idx % len(n_non)]
            lead = [0, 3, int(pro_lead_pool[int(rng.integers(0, len(pro_lead_pool)))]), 2, 3]  # ~ I X . I <verb> -> you
            c_pr.append(lead + [v])
            k_pr.append(lead + [nn])
            u_pr.append([0, nn, 9, int(pro_unrel_pool[int(rng.integers(0, len(pro_unrel_pool)))]), 2, nn])
            t_pr.append(4)  # 你
        cats["pronoun_selection"] = (torch.tensor(c_pr, device=device), torch.tensor(k_pr, device=device), torch.tensor(u_pr, device=device), torch.tensor(t_pr, device=device))

        # 5. Semantic association (400 pairs: '買' -> '花'/'酒' vs '看' -> '月'; '情' -> '債' vs '風' -> '月')
        sem_pairs = [
            ("買", "花", "聽"), ("情", "債", "月"), ("無", "價", "有"), ("女", "兒", "風"),
            ("春", "風", "冬"), ("明", "月", "冷"), ("白", "雪", "紅"), ("相", "思", "不"),
        ]
        c_s, k_s, u_s, t_s = [], [], [], []
        for idx in range(400):
            a, b, ca = sem_pairs[idx % len(sem_pairs)]
            lead = [0, int(rng.integers(5, 150)), 2]
            c_s.append(lead + [ch2id[a]])
            k_s.append(lead + [ch2id[ca]])
            u_s.append([0, int(rng.integers(5, 300)), 8, int(rng.integers(5, 300))])
            t_s.append(ch2id[b])
        cats["semantic_assoc"] = (torch.tensor(c_s, device=device), torch.tensor(k_s, device=device), torch.tensor(u_s, device=device), torch.tensor(t_s, device=device))

        # 6. Refrain continuation (400 pairs: [0, A, B, C, 2, 0, A, B] -> C vs corrupted first stanza [0, X, Y, Z, 2, 0, A, B] -> C)
        c_rf, k_rf, u_rf, t_rf = [], [], [], []
        for idx in range(400):
            a, b, c = rng.integers(15, 320, size=3).tolist()
            x, y, z = rng.integers(15, 320, size=3).tolist()
            while c == z:
                z = int(rng.integers(15, 320))
            c_rf.append([0, a, b, c, 2, 0, a, b])
            k_rf.append([0, x, y, z, 2, 0, a, b])
            u_rf.append([0, z, x, y, 2, 0, z, y])
            t_rf.append(c)
        cats["refrain_continuation"] = (torch.tensor(c_rf, device=device), torch.tensor(k_rf, device=device), torch.tensor(u_rf, device=device), torch.tensor(t_rf, device=device))

        # 7. Word-order sensitivity (deduplicated confound-free n=200 real-poem interior permutation:
        #    pos 0 ('~') and final token pos 9 are held IDENTICAL; only interior tokens [1..8] are permuted;
        #    target is the poem's real non-<unk> token at pos 10.)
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
            cr = [cl[0]] + mid + [cl[9]]  # pos 0 and final token pos 9 held IDENTICAL!
            un = list(poems[(pi + 251) % len(poems)][:10])
            c_o.append(cl)
            k_o.append(cr)
            u_o.append(un)
            t_o.append(seq[10])
        cats["order_sensitivity"] = (torch.tensor(c_o, device=device), torch.tensor(k_o, device=device), torch.tensor(u_o, device=device), torch.tensor(t_o, device=device))
        return cats

    patch_sets = build_patching_datasets()
    patching_results = {}

    for cat_name, (cl_ids, cr_ids, un_ids, tgt_tok) in patch_sets.items():
        out_cl = m.forward_full(cl_ids, record_comps=True)
        out_cr = m.forward_full(cr_ids, record_comps=True)
        out_un = m.forward_full(un_ids, record_comps=True)

        lp_cl = out_cl["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
        lp_cr = out_cr["log_probs"][:, -1, :].gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1)
        gap = lp_cl - lp_cr
        valid = gap > 0.5  # strict validity filter: clean must prefer target by >0.5 nats
        n_valid = int(valid.sum().item())
        n_total = int(cl_ids.shape[0])

        cat_res = {"n_total": n_total, "n_valid": n_valid, "exclusion_rate": round(1.0 - n_valid / n_total, 4), "mean_clean_corrupt_gap": round(float(gap[valid].mean().item()), 4) if n_valid else 0.0, "components": {}}
        if n_valid >= 10:
            v_cl, v_cr, v_un, v_tgt = cl_ids[valid], cr_ids[valid], un_ids[valid], tgt_tok[valid]
            v_lp_cl, v_lp_cr, v_gap = lp_cl[valid], lp_cr[valid], gap[valid]
            for cname in COMP_NAMES:
                # Forward patch: clean component -> corrupt run
                p_fwd = m.forward_full(v_cr, replace_acts={cname: out_cl["comps"][cname][valid]})
                lp_fwd = p_fwd["log_probs"][:, -1, :].gather(-1, v_tgt.unsqueeze(-1)).squeeze(-1)
                rec_fwd = ((lp_fwd - v_lp_cr) / v_gap).cpu().numpy()

                # Reverse patch: corrupt component -> clean run (disruption fraction)
                p_rev = m.forward_full(v_cl, replace_acts={cname: out_cr["comps"][cname][valid]})
                lp_rev = p_rev["log_probs"][:, -1, :].gather(-1, v_tgt.unsqueeze(-1)).squeeze(-1)
                dis_rev = ((v_lp_cl - lp_rev) / v_gap).cpu().numpy()

                # Unrelated activation negative control: unrelated component -> corrupt run
                p_ctl = m.forward_full(v_cr, replace_acts={cname: out_un["comps"][cname][valid]})
                lp_ctl = p_ctl["log_probs"][:, -1, :].gather(-1, v_tgt.unsqueeze(-1)).squeeze(-1)
                rec_ctl = ((lp_ctl - v_lp_cr) / v_gap).cpu().numpy()

                _, p_vs_ctl = stats.wilcoxon(rec_fwd - rec_ctl) if np.any(rec_fwd != rec_ctl) else (0.0, 1.0)
                cat_res["components"][cname] = {
                    "fwd_recovery": bootstrap_mean_ci(rec_fwd),
                    "rev_disruption": bootstrap_mean_ci(dis_rev),
                    "unrelated_ctrl_recovery": round(float(np.mean(rec_ctl)), 5),
                    "wilcoxon_p_vs_ctrl": float(p_vs_ctl),
                }
        patching_results[cat_name] = cat_res

    # ==================================================================
    # 5.4 EXHAUSTIVE 2^7 = 128 CIRCUIT LATTICE + EXACT SHAPLEY VALUES
    # ==================================================================
    print("5.4 Evaluating ALL 2^7 = 128 circuit configurations (Zero & Mean baselines) + Exact Shapley values...")
    # Standardized 250-poem evaluation slice + 200 each from Punctuation, Reduplication, Idiom, Refrain
    p250 = poems_t[:250]
    p250_tgt = p250[:, 1:]
    p250_pmask = punct_mask[:250]
    p250_cmask = copy_mask[:250]

    idiom_eval, _, _, idiom_tgt = patch_sets["idiom_completion"]
    refrain_eval, _, _, refrain_tgt = patch_sets["refrain_continuation"]
    redup_eval, _, _, redup_tgt = patch_sets["reduplication"]
    idiom_eval, idiom_tgt = idiom_eval[:200], idiom_tgt[:200]
    refrain_eval, refrain_tgt = refrain_eval[:200], refrain_tgt[:200]
    redup_eval, redup_tgt = redup_eval[:200], redup_tgt[:200]

    # Use strictly out-of-sample global means & causal Pointer score mean from poems[250:1000]
    def eval_128_lattice(baseline_type: str) -> dict:
        n_c = len(COMP_NAMES)
        metrics_by_mask: dict[str, list[float]] = {
            "poem_neg_nll": [],
            "punct_neg_nll": [],
            "copy_neg_nll": [],
            "idiom_logp": [],
            "refrain_logp": [],
            "redup_logp": [],
        }

        for mask in range(1 << n_c):
            disabled = {COMP_NAMES[bit] for bit in range(n_c) if ((mask >> bit) & 1) == 0}

            def make_rep(T: int, B: int) -> tuple[set[str], dict[str, torch.Tensor]]:
                if baseline_type == "zero":
                    return disabled, {}
                rep = {}
                dis = set()
                for c in disabled:
                    if c == "Pointer":
                        if baseline_type == "mean_symmetric_all7":
                            rep["Pointer"] = ptr_mean_oos[:T, :T].unsqueeze(0).expand(B, -1, -1)
                        else:
                            dis.add("Pointer")
                    else:
                        rep[c] = global_means_oos[c].expand(B, T, -1)
                return dis, rep

            # 1. Held-out poems (overall, punct, copy)
            dis_p, rep_p = make_rep(48, 250)
            out_p = m.forward_full(p250, disable=dis_p, replace_acts=rep_p)
            nll_p = -out_p["log_probs"][:, :-1, :].gather(-1, p250_tgt.unsqueeze(-1)).squeeze(-1)
            metrics_by_mask["poem_neg_nll"].append(float(-nll_p.mean().item()))
            metrics_by_mask["punct_neg_nll"].append(float(-nll_p[p250_pmask].mean().item()))
            metrics_by_mask["copy_neg_nll"].append(float(-nll_p[p250_cmask].mean().item()))

            # 2. Idiom, Refrain, Redup
            for key, x_ev, t_ev in [
                ("idiom_logp", idiom_eval, idiom_tgt),
                ("refrain_logp", refrain_eval, refrain_tgt),
                ("redup_logp", redup_eval, redup_tgt),
            ]:
                dis_e, rep_e = make_rep(x_ev.shape[1], x_ev.shape[0])
                oe = m.forward_full(x_ev, disable=dis_e, replace_acts=rep_e)
                lp_e = oe["log_probs"][:, -1, :].gather(-1, t_ev.unsqueeze(-1)).squeeze(-1)
                metrics_by_mask[key].append(float(lp_e.mean().item()))

        # Compute EXACT Shapley values & EXACT pairwise Shapley interaction indices for every metric!
        fact = [math.factorial(k) for k in range(n_c + 1)]
        shapley: dict[str, dict[str, float]] = {}
        interactions: dict[str, dict[str, dict[str, float]]] = {}
        minimal_circuits: dict[str, dict[str, object]] = {}

        for mname, vals in metrics_by_mask.items():
            # Exact Shapley value phi_i
            phi = {}
            for i in range(n_c):
                acc = 0.0
                for s_mask in range(1 << n_c):
                    if (s_mask >> i) & 1:
                        continue
                    s_sz = s_mask.bit_count()
                    w = (fact[s_sz] * fact[n_c - s_sz - 1]) / fact[n_c]
                    acc += w * (vals[s_mask | (1 << i)] - vals[s_mask])
                phi[COMP_NAMES[i]] = round(acc, 5)
            shapley[mname] = phi

            # Exact pairwise Shapley interaction I_{ij} (positive = synergy, negative = redundancy)
            imat: dict[str, dict[str, float]] = {c: {} for c in COMP_NAMES}
            for i in range(n_c):
                imat[COMP_NAMES[i]][COMP_NAMES[i]] = 0.0
                for j in range(i + 1, n_c):
                    acc = 0.0
                    for s_mask in range(1 << n_c):
                        if ((s_mask >> i) & 1) or ((s_mask >> j) & 1):
                            continue
                        s_sz = s_mask.bit_count()
                        w = (fact[s_sz] * fact[n_c - s_sz - 2]) / fact[n_c - 1]
                        delta_ij = (
                            vals[s_mask | (1 << i) | (1 << j)]
                            - vals[s_mask | (1 << i)]
                            - vals[s_mask | (1 << j)]
                            + vals[s_mask]
                        )
                        acc += w * delta_ij
                    imat[COMP_NAMES[i]][COMP_NAMES[j]] = round(acc, 5)
                    imat[COMP_NAMES[j]][COMP_NAMES[i]] = round(acc, 5)
            interactions[mname] = imat

            # Minimal sufficient circuit achieving >= 90% of (full - empty) gain
            v_empty, v_full = vals[0], vals[(1 << n_c) - 1]
            gain = max(1e-6, v_full - v_empty)
            best_90 = None
            for k_sz in range(1, n_c + 1):
                cands = [
                    (vals[msk], msk)
                    for msk in range(1 << n_c)
                    if msk.bit_count() == k_sz and (vals[msk] - v_empty) / gain >= 0.90
                ]
                if cands:
                    cands.sort(reverse=True)
                    bv, bmsk = cands[0]
                    best_90 = {
                        "size": k_sz,
                        "components": [COMP_NAMES[b] for b in range(n_c) if (bmsk >> b) & 1],
                        "value": round(bv, 4),
                        "fraction_of_full_gain": round((bv - v_empty) / gain, 4),
                    }
                    break
            minimal_circuits[mname] = {
                "empty_value": round(v_empty, 4),
                "full_value": round(v_full, 4),
                "min_circuit_90pct": best_90,
            }

        # Summary by number of disabled components (0..7)
        by_disabled_count = {}
        for nd in range(n_c + 1):
            idxs = [msk for msk in range(1 << n_c) if (n_c - msk.bit_count()) == nd]
            arr = np.array([metrics_by_mask["poem_neg_nll"][msk] for msk in idxs])
            by_disabled_count[str(nd)] = {
                "n_configs": len(idxs),
                "mean_poem_nll": round(float(-arr.mean()), 4),
                "best_poem_nll": round(float(-arr.max()), 4),
                "worst_poem_nll": round(float(-arr.min()), 4),
            }

        return {
            "exact_shapley": shapley,
            "exact_pairwise_interactions": interactions,
            "minimal_sufficient_circuits": minimal_circuits,
            "by_disabled_count": by_disabled_count,
            "all_128_poem_nll": [round(-v, 4) for v in metrics_by_mask["poem_neg_nll"]],
        }

    lattice_zero = eval_128_lattice("zero")
    lattice_mean = eval_128_lattice("mean_ptr_disabled")
    lattice_mean_sym = eval_128_lattice("mean_symmetric_all7")

    # ==================================================================
    # 5.5 SYSTEMATIC FACTORIAL POINTER-COPY INVESTIGATION
    # ==================================================================
    print("5.5 Running controlled factorial Pointer-Copy experiments...")
    # Factor 1: Distance sweep d in {0 (self-copy), 1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 118}
    # For d >= 1: [0, A, TARGET] + filler(d-1) + [A] -> query at idx (2 + d), TARGET at idx 2 => exact distance = d!
    # For d == 0: explicit self-copy [0, A, TARGET] -> query at idx 2 (TARGET), TARGET at idx 2 => distance = 0.
    fillers = [ch2id[c] for c in "風雲山水的了也在來去春秋冬夏夜天" if c in ch2id]
    targets_sample = [int(i) for i in rng.choice(np.arange(15, 340), size=80, replace=False)]
    a_trigger = ch2id["的"]
    b_mismatch = ch2id["不"]

    dist_curve = []
    for dist in (0, 1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 118):
        seqs_match = []
        seqs_unmatch = []
        for ti, tgt in enumerate(targets_sample):
            # Ensure filler never contains tgt or trigger
            fl = [f for f in fillers if f not in (tgt, a_trigger, b_mismatch)]
            if dist == 0:
                seqs_match.append([0, a_trigger, tgt])
                seqs_unmatch.append([0, b_mismatch, tgt])
            else:
                pad_d = [fl[(ti + k) % len(fl)] for k in range(dist - 1)]
                seqs_match.append([0, a_trigger, tgt] + pad_d + [a_trigger])
                seqs_unmatch.append([0, b_mismatch, tgt] + pad_d + [a_trigger])

        xm = torch.tensor(seqs_match, dtype=torch.long, device=device)
        xu = torch.tensor(seqs_unmatch, dtype=torch.long, device=device)
        tg = torch.tensor(targets_sample, dtype=torch.long, device=device)
        om = m.forward_full(xm)
        ou = m.forward_full(xu)
        om_noptr = m.forward_full(xm, disable={"Pointer"})

        # Exact copy probability placed on index 2 (where tgt sits)
        cp_m_tgt = float(om["p_copy"][:, -1, 2].mean().item())
        cp_u_tgt = float(ou["p_copy"][:, -1, 2].mean().item())
        tot_p_m = float(om["probs"][:, -1, :].gather(-1, tg.unsqueeze(-1)).mean().item())
        tot_p_noptr = float(om_noptr["probs"][:, -1, :].gather(-1, tg.unsqueeze(-1)).mean().item())
        tot_cm_m = float(om["p_copy"][:, -1, :].sum(dim=-1).mean().item())

        dist_curve.append({
            "distance": dist,
            "mode": "self_copy_d0" if dist == 0 else "bigram_match",
            "actual_distance": int(xm.shape[1] - 1 - 2),
            "copy_prob_bigram_match": round(cp_m_tgt, 5),
            "copy_prob_bigram_mismatch": round(cp_u_tgt, 5),
            "bigram_lift": round(cp_m_tgt / max(cp_u_tgt, 1e-9), 2),
            "total_prob_with_pointer": round(tot_p_m, 5),
            "total_prob_without_pointer": round(tot_p_noptr, 5),
            "total_copy_mass_all_pos": round(tot_cm_m, 5),
        })

    # Factor 2: Occurrence multiplicity m in {1, 2, 3, 4, 5} (fixed total length 36)
    mult_curve = []
    for mult in (1, 2, 3, 4, 5):
        seqs = []
        for ti, tgt in enumerate(targets_sample):
            fl = [f for f in fillers if f not in (tgt, a_trigger)]
            # Build 5 slots of 6 chars each; last `mult` slots contain [A, tgt], earlier slots contain fillers
            seq = [0]
            for s in range(5):
                if s >= 5 - mult:
                    seq.extend([a_trigger, tgt, 2, fl[0], fl[1], fl[2]])
                else:
                    seq.extend([fl[3], fl[4], 2, fl[0], fl[1], fl[2]])
            seq.append(a_trigger)
            seqs.append(seq)
        xm = torch.tensor(seqs, dtype=torch.long, device=device)
        tg = torch.tensor(targets_sample, dtype=torch.long, device=device)
        om = m.forward_full(xm)
        om_np = m.forward_full(xm, disable={"Pointer"})
        # Sum copy prob over all positions holding tgt
        is_tgt = (xm == tg.unsqueeze(1)).float()
        cp_tgt = float((om["p_copy"][:, -1, :] * is_tgt).sum(dim=-1).mean().item())
        tp_on = float(om["probs"][:, -1, :].gather(-1, tg.unsqueeze(-1)).mean().item())
        tp_off = float(om_np["probs"][:, -1, :].gather(-1, tg.unsqueeze(-1)).mean().item())
        mult_curve.append({
            "multiplicity": mult,
            "target_copy_prob": round(cp_tgt, 5),
            "total_prob_pointer_on": round(tp_on, 5),
            "total_prob_pointer_off": round(tp_off, 5),
        })

    # Factor 3: Frequency tier (high top-20 vs mid vs rare bottom-50) at TRUE collision-free d = 5
    b0 = m.W["bias"][0].cpu().numpy()
    order_freq = np.argsort(b0)[::-1]
    tiers = {
        "high_top20": [int(i) for i in order_freq[:20] if int(i) not in (0, 1, 2, 6, 8, 17, a_trigger)],
        "mid_rank150_190": [int(i) for i in order_freq[150:190] if int(i) != a_trigger],
        "rare_bottom50": [int(i) for i in order_freq[-50:] if int(i) != a_trigger],
    }
    freq_tier_copy = {}
    for tname, t_ids in tiers.items():
        seqs = []
        for tid in t_ids:
            fl_safe = [f for f in fillers if f not in (tid, a_trigger)]
            # len = 8: query at idx 7, tid at idx 2 => exact distance 7 - 2 = 5, zero collisions!
            seqs.append([0, a_trigger, tid, 2, fl_safe[0], fl_safe[1], fl_safe[2], a_trigger])
        xt = torch.tensor(seqs, dtype=torch.long, device=device)
        ot = m.forward_full(xt)
        cp_d5 = float(ot["p_copy"][:, -1, 2].mean().item())
        vp_d5 = float(ot["p_vocab"][:, -1, :].gather(-1, torch.tensor(t_ids, device=device).unsqueeze(-1)).mean().item())
        freq_tier_copy[tname] = {
            "n_chars": len(t_ids),
            "actual_distance": 5,
            "mean_copy_prob_at_d5": round(cp_d5, 5),
            "mean_vocab_prob_at_d5": round(vp_d5, 5),
            "copy_to_vocab_ratio": round(cp_d5 / max(vp_d5, 1e-9), 2),
        }

    # Natural held-out poem copy breakdown: punctuation vs content targets
    out_p250 = m.forward_full(p250)
    pc_250 = out_p250["p_copy"][:, :-1, :]  # [250, 47, 48]
    # Copy prob specifically assigned to the ground-truth next token
    gt_copy_250 = torch.zeros((250, 47), device=device)
    for t in range(47):
        match_t = (p250[:, : t + 1] == p250_tgt[:, t : t + 1]).float()
        gt_copy_250[:, t] = (pc_250[:, t, : t + 1] * match_t).sum(dim=-1)
    natural_copy_stats = {
        "overall_mean_total_copy_mass": round(float(pc_250.sum(dim=-1).mean().item()), 4),
        "gt_token_copy_prob_all": round(float(gt_copy_250.mean().item()), 4),
        "gt_token_copy_prob_when_in_context": round(float(gt_copy_250[p250_cmask].mean().item()), 4),
        "gt_token_copy_prob_punctuation": round(float(gt_copy_250[p250_pmask].mean().item()), 4),
        "gt_token_copy_prob_content": round(float(gt_copy_250[~p250_pmask].mean().item()), 4),
    }

    results = {
        "phase": 5,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "5_1_attribution_validation": attrib_validation,
        "5_2_baseline_poem_metrics": {
            "poem_nll": round(float(base_nll_poem.mean()), 4),
            "punct_nll": round(base_punct_nll, 4),
            "copy_in_ctx_nll": round(base_copy_nll, 4),
        },
        "5_2_single_ablations": single_ablations,
        "5_2_pairwise_ablations": pairwise_ablations,
        "5_3_activation_patching": patching_results,
        "5_4_exhaustive_128_zero_baseline": lattice_zero,
        "5_4_exhaustive_128_mean_baseline": lattice_mean,
        "5_4_exhaustive_128_mean_symmetric_all7_baseline": lattice_mean_sym,
        "5_5_pointer_copy_factorial": {
            "distance_and_bigram_match": dist_curve,
            "multiplicity": mult_curve,
            "frequency_tiers": freq_tier_copy,
            "natural_poem_copy_breakdown": natural_copy_stats,
        },
    }
    (RESULTS_DIR / "phase5_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Phase 5 complete in {results['elapsed_sec']}s")
    print("  5.1 Attribution max logit err (poems fp64):", attrib_validation["poems_1000_fp64"]["max_abs_logit_err"])
    print("  5.4 Exact Shapley (poem_neg_nll, zero-base):", lattice_zero["exact_shapley"]["poem_neg_nll"])
    print("  5.4 Exact Shapley (punct_neg_nll, zero-base):", lattice_zero["exact_shapley"]["punct_neg_nll"])
    print("  5.4 Exact Shapley (refrain_logp, zero-base):", lattice_zero["exact_shapley"]["refrain_logp"])
    print("  5.4 Exact Shapley (idiom_logp, zero-base):", lattice_zero["exact_shapley"]["idiom_logp"])


if __name__ == "__main__":
    main()
