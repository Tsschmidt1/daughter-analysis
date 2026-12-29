"""Shared read-only experimental engine, fixtures, metrics, and safety checks for Replication Pass 1228.

Invariants:
  - Strictly read-only on checkpoint weights; never mutates model files or shared weight tensors.
  - All paths resolved relative to repository root or environment variables (zero hardcoded local paths).
  - Distinguishes descriptor coordinate `k` (e.g., k=0, 1, 127 in descriptors [128, 384])
    from relative attention distance `d = t - j` (e.g., d=1 meaning key j = t - 1).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import average_precision_score, roc_auc_score

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR_REPO = REPO_ROOT / "results"
DATA_DIR_REPO = REPO_ROOT / "data"
ARCHIVE_DIR_REPO = REPO_ROOT / "archive"
CHECKPOINT_DIR = Path(os.environ.get("DAUGHTER_CHECKPOINT_DIR", str(REPO_ROOT / "checkpoint")))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import daughter as dmod  # noqa: E402

# Canonical Step 400 hashes
EXPECTED_CDN_SHA256 = "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982"
EXPECTED_FIXTURE_1000_SHA256 = "0c8e79a884a3129e6b4f6a1844b7c4c5f18c82c92bb17cf29a22b9bac11d2f1e"

# Token sets
NON_HAN_IDS = {0, 1, 2, 6, 8, 17, 18, 90}  # ~, ＊, 。, \n, ，, ' ', ？, ！
PUNCT_IDS_PRIMARY = [2, 8, 18, 90]  # 。 ， ？ ！ (without spaces)
PUNCT_ID_SET = set(PUNCT_IDS_PRIMARY)
PERIOD_ID = 2  # 。
COMMA_ID = 8   # ，
TILDE_ID = 0   # ~
UNK_ID = 1     # ＊

COMP_NAMES = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]

# Exact 42 probes (P01..P42) parsed verbatim from researchpass1228.md
PROBES_42_RAW = (
    "年年 年年年 早晚 晚早 早早早 晚晚晚 早晚晚 "
    "愛你 我愛你 疼你 娘啊 女兒 女兒紅 "
    "餘聲 餘生 學你 我學你 忘了 忘記 記得 "
    "債。 價債 還你 歌還她 月影 明月影 影月 "
    "聲音 歌聲 聽你 知音 名字 你的名字 我的名字 "
    "的的 花開 風聲 一年 我是 你是 了。 雨。"
)
PROBES_42_STRINGS: list[str] = PROBES_42_RAW.split()

# Two archival passages supplied by Jianing from OpenAI's EIM-1 report
ARCHIVAL_PASSAGES: dict[str, dict[str, Any]] = {
    "A": {
        "id": "A",
        "label": "Turing",
        "minute": 973.179,
        "source_path_claim": "reasons.rows[2].times[1][2].quote",
        "provenance": "supplied_in_issue_unverified_independently",
        "training_inclusion": "unknown",
        "text": "我們的女兒。我們的姊妹。花兒。我給她天。還有我？玉花的玉。我給年輕的我。我給年老的我。我給她你的名字。",
        "expected_len": 51,
        "expected_punct_targets": 9,
    },
    "B": {
        "id": "B",
        "label": "Laplace",
        "minute": 934.262,
        "source_path_claim": "reasons.rows[5].times[2][0].quote",
        "provenance": "supplied_in_issue_unverified_independently",
        "training_inclusion": "unknown",
        "text": "女兒。愛。她每一天都學一點。我每天都看著。愛著。每一天。她也看著。她愛我愛。她唱我唱。她學我也學。每一天。",
        "expected_len": 53,
        "expected_punct_targets": 11,
    },
}

# Reported cross-check numbers from the thread (OBSERVATIONS ONLY — never tune against them)
THREAD_OBSERVATIONS: dict[str, Any] = {
    "han376": {
        "X_alone_P_period_pct": 20.44,
        "tilde_X_clean_P_period_pct": 6.87,
        "L0_zero_P_period_pct": 8.24,
        "L1_zero_P_period_pct": 9.93,
        "joint_zero_P_period_pct": 22.99,
        "L0_zero_L1_clean_clamp_P_period_pct": 15.01,
        "L0_loo_mean_P_period_pct": 6.68,
        "mean_attn_to_tilde_clean_pct": 70.48,
        "mean_attn_to_tilde_L0zero_pct": 93.20,
        "rms_frozen_L0_zero_free_pct": 10.69,
        "rms_frozen_L0_zero_clamped_pct": 13.81,
        "tilde_zhai_L0_zero_pct": 25.994759,
    },
    "probe_triples_pct": {
        "~債": {"clean": 13.22, "L0_zero": 25.99, "L1_zero": 26.46},
        "~了": {"clean": 28.12, "L0_zero": 48.99, "L1_zero": 49.12},
        "~雨": {"clean": 18.12, "L0_zero": 22.07, "L1_zero": 31.49},
    },
    "archival_passages": {
        "A": {"d1_clean_pct": 57.74, "d1_abl_pct": 64.64, "C": 0.119, "A_clamp": 0.246, "frozen_C": -0.016},
        "B": {"d1_clean_pct": 54.38, "d1_abl_pct": 61.01, "C": 0.267, "A_clamp": 0.228, "frozen_C": 0.091},
    },
    "phaseB_72_prompts_d1_pct": {
        "呀": (64.37, 61.66),
        "啊": (68.37, 64.66),
        "，": (57.09, 76.32),
        "。": (55.79, 78.40),
        "＊": (53.08, 50.93),
        "我": (66.18, 69.67),
    },
    "phaseB_jianing_48_heldout": {
        "baseline": (0.244, 0.278, 0.168),
        "remove_k0": (0.095, 0.103, 0.031),
        "remove_k1": (0.194, 0.214, 0.121),
        "remove_k127": (0.232, 0.259, 0.149),
        "remove_0_1_127": (0.069, 0.033, -0.012),
        "output_only_triple_A_clamp": 0.157,
        "output_only_routing_pct": (49.25, 62.24),
    },
    "phaseB_historical_our_600": {
        "baseline": (0.208, 0.237, 0.136),
        "triple_A_clamp": 0.017,
    },
    "phaseB_xiang_k1": -0.018414,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor_dict(weights: dict[str, torch.Tensor]) -> str:
    """Order-independent canonical SHA-256 over all float32 tensor bytes (sorted by key)."""
    h = hashlib.sha256()
    for k in sorted(weights.keys()):
        arr = weights[k].detach().cpu().to(torch.float32).numpy().astype("<f4")
        h.update(k.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def get_checkpoint_hashes(ckpt_dir: Path = CHECKPOINT_DIR) -> dict[str, str]:
    st_path = ckpt_dir / "model.safetensors"
    cfg_path = ckpt_dir / "config.json"
    weights = load_file(str(st_path))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vocab_sha = hashlib.sha256("".join(cfg["vocab"]).encode("utf-8")).hexdigest()
    return {
        "safetensors_file_sha256": sha256_file(st_path),
        "config_file_sha256": sha256_file(cfg_path),
        "canonical_weights_f32_sha256": sha256_tensor_dict(weights),
        "vocab_sha256": vocab_sha,
    }


def git_info(repo_dir: Path = REPO_ROOT) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=str(repo_dir), stderr=subprocess.DEVNULL).decode("utf-8").strip()
        except Exception:
            return ""
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
        "diff_stat_tracked": _run(["git", "diff", "--stat"]),
    }


def parse_probes_42(ch2id: dict[str, int]) -> list[dict[str, Any]]:
    """Parse the 42 probes verbatim and enforce every structural assertion from researchpass1228.md."""
    assert len(PROBES_42_STRINGS) == 42, f"Expected 42 probes, got {len(PROBES_42_STRINGS)}"
    parsed = []
    n_punct = 0
    n_period = 0
    ctx_counts = {1: 0, 2: 0, 3: 0}
    for idx, raw in enumerate(PROBES_42_STRINGS, 1):
        assert len(raw) >= 2, f"Probe {raw} too short"
        prefix_no_tilde = raw[:-1]
        target_char = raw[-1]
        prompt = "~" + prefix_no_tilde
        prompt_ids = [ch2id[c] for c in prompt]  # KeyError if any unknown!
        target_id = ch2id[target_char]
        assert UNK_ID not in prompt_ids and target_id != UNK_ID, f"Unknown token in probe {raw}"
        ctx_len = len(prefix_no_tilde)
        assert ctx_len in ctx_counts, f"Unexpected context length {ctx_len} for {raw}"
        ctx_counts[ctx_len] += 1
        is_p = target_id in PUNCT_ID_SET
        if is_p:
            n_punct += 1
        if target_id == PERIOD_ID:
            n_period += 1
        parsed.append({
            "probe_id": f"P{idx:02d}",
            "raw": raw,
            "prompt": prompt,
            "prefix_no_tilde": prefix_no_tilde,
            "target_char": target_char,
            "prompt_ids": prompt_ids,
            "target_id": target_id,
            "ctx_len_excl_tilde": ctx_len,
            "input_len_incl_tilde": len(prompt_ids),
            "target_is_punct": is_p,
            "target_is_period": target_id == PERIOD_ID,
        })
    assert n_punct == 3 and n_period == 3, f"Expected 3 period / 39 non-punct targets, got punct={n_punct}, period={n_period}"
    assert ctx_counts == {1: 31, 2: 9, 3: 2}, f"Unexpected context length counts: {ctx_counts}"
    return parsed


def parse_archival_passages(ch2id: dict[str, int]) -> dict[str, dict[str, Any]]:
    """Encode archival passages A and B with leading tilde and verify zero unknowns and exact counts."""
    out = {}
    for key, spec in ARCHIVAL_PASSAGES.items():
        text = spec["text"]
        assert len(text) == spec["expected_len"], f"Passage {key} length {len(text)} != {spec['expected_len']}"
        full_text = "~" + text
        ids = []
        for ch in full_text:
            assert ch in ch2id, f"Unknown char {ch!r} in passage {key}"
            tok = ch2id[ch]
            assert tok != UNK_ID, f"Explicit UNK in passage {key}"
            ids.append(tok)
        # Teacher-forced targets are ids[1:] (length = len(text)).
        # Position t (0..len(text)-1) is last input index predicting ids[t+1].
        # Primary punctuation analysis excludes the first target (t=0, predicting text[0] from '~').
        targets = ids[1:]
        n_punct_all = sum(1 for tid in targets if tid in PUNCT_ID_SET)
        n_punct_excl_first = sum(1 for tid in targets[1:] if tid in PUNCT_ID_SET)
        assert n_punct_all == spec["expected_punct_targets"], (
            f"Passage {key} punct targets {n_punct_all} != {spec['expected_punct_targets']}"
        )
        assert n_punct_excl_first == spec["expected_punct_targets"], (
            f"Passage {key} first char unexpectedly punctuation"
        )
        out[key] = {
            **spec,
            "full_text_with_tilde": full_text,
            "ids": ids,
            "targets": targets,
            "n_targets": len(targets),
            "n_punct_targets": n_punct_all,
            "n_eligible_excl_first": len(targets) - 1,
        }
    return out


class DaughterEngine:
    """Read-only Daughter engine supporting exact causal interventions, descriptor ablations, and Q/K/V/A patching.

    Never mutates underlying weight tensors `self.W`.
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
        ckpt_dir: Path = CHECKPOINT_DIR,
    ) -> None:
        base = dmod.Daughter.load(str(ckpt_dir), dtype=dtype)
        self.W: dict[str, torch.Tensor] = {k: v.to(device=device, dtype=dtype).clone() for k, v in base.W.items()}
        for t in self.W.values():
            t.requires_grad_(False)
        self.c: dict[str, Any] = dict(base.c)
        self.vocab: list[str] = list(base.vocab)
        self.ch2id: dict[str, int] = dict(base.id)
        self.device = device
        self.dtype = dtype
        self.ckpt_dir = Path(ckpt_dir)

        self.in_word = self.W["input.word"].T       # [384, 128]
        self.in_desc = (self.W["input.meaning"] @ self.W["descriptors"]).T
        self.out_word = self.W["output.word"].T     # [384, 128]
        self.out_desc = (self.W["output.meaning"] @ self.W["descriptors"]).T
        self.embed = self.in_word + self.in_desc    # [384, 128]
        self.unembed = self.out_word + self.out_desc  # [384, 128]

        self.han_ids: list[int] = [i for i in range(self.c["vocab"]) if i not in NON_HAN_IDS]
        assert len(self.han_ids) == 376, f"Expected 376 Han characters, got {len(self.han_ids)}"

    def build_modified_embeddings(
        self,
        *,
        ablate_in_desc_dims: list[int] | set[int] | None = None,
        ablate_out_desc_dims: list[int] | set[int] | None = None,
        disable_in_word: bool = False,
        disable_out_word: bool = False,
        disable_all_in_desc: bool = False,
        disable_all_out_desc: bool = False,
        custom_in_descriptors: torch.Tensor | None = None,
        custom_out_descriptors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fresh (embed, unembed) matrices without mutating self.W."""
        D_base = self.W["descriptors"]  # [128, 384]

        if disable_all_in_desc:
            in_desc = torch.zeros_like(self.in_desc)
        else:
            D_in = custom_in_descriptors.clone() if custom_in_descriptors is not None else D_base.clone()
            if ablate_in_desc_dims:
                D_in[list(ablate_in_desc_dims), :] = 0
            in_desc = (self.W["input.meaning"] @ D_in).T

        if disable_all_out_desc:
            out_desc = torch.zeros_like(self.out_desc)
        else:
            D_out = custom_out_descriptors.clone() if custom_out_descriptors is not None else D_base.clone()
            if ablate_out_desc_dims:
                D_out[list(ablate_out_desc_dims), :] = 0
            out_desc = (self.W["output.meaning"] @ D_out).T

        in_w = torch.zeros_like(self.in_word) if disable_in_word else self.in_word
        out_w = torch.zeros_like(self.out_word) if disable_out_word else self.out_word
        return in_w + in_desc, out_w + out_desc

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return (x.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()

    def _split_key_parts(
        self,
        h: torch.Tensor,
        name: str,
        index: int,
        *,
        q_override: torch.Tensor | None = None,
        k_raw_override: torch.Tensor | None = None,
        k_shifted_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (scores, q, k_raw, k_shifted) with exact split-key shifting."""
        T = h.shape[1]
        D = int(self.c["width"])
        half = D // 2
        q = q_override if q_override is not None else (h @ self.W[name + ".q"].T)
        k_raw = k_raw_override if k_raw_override is not None else (h @ self.W[name + ".k"].T)
        if k_shifted_override is not None:
            k_shifted = k_shifted_override
        else:
            k_prev = F.pad(k_raw[:, :-1, :half], (0, 0, 1, 0))
            k_shifted = torch.cat([k_prev, k_raw[:, :, half:]], dim=-1)
        scores = (q @ k_shifted.transpose(1, 2)) / math.sqrt(D) + self.W[f"position.{index}"][:T, :T]
        tril = torch.ones((T, T), dtype=torch.bool, device=h.device).tril()
        scores = scores.masked_fill(~tril, float("-inf"))
        return scores, q, k_raw, k_shifted

    @torch.no_grad()
    def forward(
        self,
        ids: torch.Tensor,
        *,
        disable: set[str] | None = None,
        replace_acts: dict[str, torch.Tensor] | None = None,
        frozen_rms: dict[str, torch.Tensor] | None = None,
        embed_override: torch.Tensor | None = None,
        unembed_override: torch.Tensor | None = None,
        x_embed_override: torch.Tensor | None = None,
        l1h0_A_override: torch.Tensor | None = None,
        l1h0_V_override: torch.Tensor | None = None,
        l1h0_Q_override: torch.Tensor | None = None,
        l1h0_K_raw_override: torch.Tensor | None = None,
        l1h0_K_shifted_override: torch.Tensor | None = None,
        record: bool = False,
    ) -> dict[str, Any]:
        disable = disable or set()
        replace_acts = replace_acts or {}
        frozen_rms = frozen_rms or {}
        B, T = ids.shape
        if T > int(self.c["period"]):
            raise ValueError(f"T={T} > period={self.c['period']}")

        emb_mat = self.embed if embed_override is None else embed_override
        unemb_mat = self.unembed if unembed_override is None else unembed_override

        x = x_embed_override.clone() if x_embed_override is not None else emb_mat[ids]
        acts: dict[str, torch.Tensor] = {}
        rms_rec: dict[str, torch.Tensor] = {}
        extras: dict[str, torch.Tensor] = {}
        if record:
            acts["embed"] = x.clone()

        for l in range(int(self.c["layers"])):
            r_attn = frozen_rms.get(f"L{l}_attn", self._rms(x))
            if record:
                rms_rec[f"L{l}_attn"] = r_attn
            h = x / r_attn
            if record and l == 1:
                extras["h1"] = h

            add = torch.zeros_like(x)
            for i in range(int(self.c["heads"])):
                cname = f"L{l}H{i}"
                n = f"layers.{l}.heads.{i}"
                if cname in replace_acts:
                    ho = replace_acts[cname]
                    if record and cname == "L1H0":
                        s10, q10, k10r, k10s = self._split_key_parts(h, n, i)
                        extras["S10_pre"] = s10
                        extras["A10"] = s10.softmax(dim=-1)
                        extras["V10"] = h @ self.W[n + ".v"].T
                        extras["Q10"] = q10
                        extras["K10_raw"] = k10r
                        extras["K10_shifted"] = k10s
                elif cname in disable:
                    ho = torch.zeros_like(x)
                    if record and cname == "L1H0":
                        s10, q10, k10r, k10s = self._split_key_parts(h, n, i)
                        extras["S10_pre"] = s10
                        extras["A10"] = s10.softmax(dim=-1)
                        extras["V10"] = h @ self.W[n + ".v"].T
                        extras["Q10"] = q10
                        extras["K10_raw"] = k10r
                        extras["K10_shifted"] = k10s
                elif cname == "L1H0":
                    s10, q10, k10r, k10s = self._split_key_parts(
                        h, n, i,
                        q_override=l1h0_Q_override,
                        k_raw_override=l1h0_K_raw_override,
                        k_shifted_override=l1h0_K_shifted_override,
                    )
                    A10 = l1h0_A_override if l1h0_A_override is not None else s10.softmax(dim=-1)
                    V10 = l1h0_V_override if l1h0_V_override is not None else (h @ self.W[n + ".v"].T)
                    ho = (A10 @ V10) @ self.W[n + ".o"].T
                    if record:
                        extras["S10_pre"] = s10
                        extras["A10"] = A10
                        extras["V10"] = V10
                        extras["Q10"] = q10
                        extras["K10_raw"] = k10r
                        extras["K10_shifted"] = k10s
                else:
                    s, _, _, _ = self._split_key_parts(h, n, i)
                    a = s.softmax(dim=-1)
                    ho = (a @ (h @ self.W[n + ".v"].T)) @ self.W[n + ".o"].T
                    if record:
                        extras[f"A{l}{i}"] = a
                if record:
                    acts[cname] = ho
                add = add + ho
            x = x + add

            r_mlp = frozen_rms.get(f"L{l}_mlp", self._rms(x))
            if record:
                rms_rec[f"L{l}_mlp"] = r_mlp
            mname = f"L{l}MLP"
            if mname in replace_acts:
                mo = replace_acts[mname]
            elif mname in disable:
                mo = torch.zeros_like(x)
            else:
                hm = x / r_mlp
                mo = (hm @ self.W[f"layers.{l}.first"].T).relu() @ self.W[f"layers.{l}.second"].T
            if record:
                acts[mname] = mo
            x = x + mo

        r_final = frozen_rms.get("final", self._rms(x))
        if record:
            rms_rec["final"] = r_final
        x_norm = x / r_final
        logits = x_norm @ unemb_mat.T + self.W["bias"][:T]

        if "Pointer" in replace_acts:
            ptr_s = replace_acts["Pointer"]
        elif "Pointer" in disable:
            ptr_s = torch.full((B, T, T), float("-inf"), dtype=self.dtype, device=self.device)
        else:
            ptr_s, _, _, _ = self._split_key_parts(x_norm, "pointer", int(self.c["heads"]))
        if record:
            acts["Pointer"] = ptr_s

        both = torch.cat([logits, ptr_s], dim=-1).softmax(dim=-1)
        V = int(self.c["vocab"])
        p_vocab = both[..., :V]
        p_copy = both[..., V:]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = p_vocab + copied
        log_probs = probs.clamp(min=1e-300 if self.dtype == torch.float64 else 1e-30).log()

        return {
            "logits": logits,
            "probs": probs,
            "log_probs": log_probs,
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "p_copy_scattered": copied,
            "acts": acts,
            "rms": rms_rec,
            **extras,
        }


def compute_masked_pos_mean(ref_act: torch.Tensor, ref_lens: list[int] | None) -> tuple[torch.Tensor, list[int], list[bool]]:
    """Compute padding-masked position-matched mean [1, T, D], returning (mean_tensor, valid_counts, used_fallback)."""
    N_ref, T, _ = ref_act.shape
    if ref_lens is None:
        return ref_act.mean(dim=0, keepdim=True), [N_ref] * T, [False] * T
    pos_idx = torch.arange(T, device=ref_act.device).unsqueeze(0)
    lens_t = torch.tensor(ref_lens, device=ref_act.device, dtype=torch.long).unsqueeze(1)
    valid = (pos_idx < lens_t).unsqueeze(-1).to(ref_act.dtype)  # [N_ref, T, 1]
    cnt = valid.sum(dim=0, keepdim=True)  # [1, T, 1]
    glob = (ref_act * valid).sum(dim=(0, 1), keepdim=True) / valid.sum().clamp(min=1.0)
    pos_m = (ref_act * valid).sum(dim=0, keepdim=True) / cnt.clamp(min=1.0)
    out = torch.where(cnt > 0, pos_m, glob)
    counts = [int(c) for c in cnt.squeeze(0).squeeze(-1).cpu().tolist()]
    fallbacks = [c == 0 for c in counts]
    return out, counts, fallbacks


def project_distance_cap_with_diagnostics(
    A_abl: torch.Tensor,
    A_clean: torch.Tensor,
    dist: int,
    *,
    mode: str = "cap_le_ref",
    eval_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Cap increases in A[t, t-d] to clean weight and redistribute excess proportionally among other valid keys.

    Explicitly handles degenerate rows (where 1 - w_src < 1e-10) by falling back to clean row (logged).
    Returns (A_projected, diagnostics).
    """
    B, T, _ = A_abl.shape
    device = A_abl.device
    out = A_abl.clone()

    # Valid query positions where key j = t - d exists AND there is at least one alternative causal key (t >= 1)
    t_start = max(1, dist)
    if t_start >= T:
        return out, {
            "dist": dist,
            "eligible_rows": 0,
            "modified_rows": 0,
            "degenerate_rows": 0,
            "mean_removed_mass_eligible": 0.0,
            "mean_removed_mass_modified": 0.0,
            "max_row_sum_err": 0.0,
            "max_non_target_cond_tv": 0.0,
        }

    t_idx = torch.arange(t_start, T, device=device)
    j_idx = t_idx - dist

    w_abl = A_abl[:, t_idx, j_idx]      # [B, M]
    w_cln = A_clean[:, t_idx, j_idx]    # [B, M]

    if mode == "cap_le_ref":
        w_new = torch.minimum(w_abl, w_cln)
        modified = w_abl > (w_cln + 1e-12)
    elif mode == "pin_eq_ref":
        w_new = w_cln
        modified = (w_abl - w_cln).abs() > 1e-12
    else:
        raise ValueError(mode)

    removed_mass = (w_abl - w_new).clamp(min=0.0)
    rem_abl = (1.0 - w_abl)
    degen = rem_abl < 1e-10
    rem_new = (1.0 - w_new).clamp(min=0.0)
    scale = rem_new / rem_abl.clamp(min=1e-12)

    rows = A_abl[:, t_idx, :] * scale.unsqueeze(-1)
    if degen.any():
        rows = torch.where(degen.unsqueeze(-1), A_clean[:, t_idx, :], rows)
    rows[:, torch.arange(len(t_idx), device=device), j_idx] = w_new
    # Zero any strictly upper-triangular entries (preserve exact causal mask)
    tril = torch.ones((T, T), dtype=torch.bool, device=device).tril()
    rows = rows.masked_fill(~tril[t_idx].unsqueeze(0), 0.0)
    rows = rows / rows.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    out[:, t_idx, :] = rows

    # Verify non-target conditional ratios preserved (outside degenerate rows)
    row_sum_err = float((out.sum(dim=-1) - 1.0).abs().max().item())

    # Evaluate diagnostics on eval_mask if supplied (shape [B, T-1] or [B, T])
    if eval_mask is not None:
        m_sub = eval_mask[:, t_idx] if eval_mask.shape[1] == T else eval_mask[:, t_idx[t_idx < eval_mask.shape[1]]]
        t_sel = t_idx if eval_mask.shape[1] == T else t_idx[t_idx < eval_mask.shape[1]]
        m_len = len(t_sel)
        rm_sub = removed_mass[:, :m_len][m_sub]
        mod_sub = modified[:, :m_len][m_sub]
        deg_sub = degen[:, :m_len][m_sub]
    else:
        rm_sub = removed_mass.reshape(-1)
        mod_sub = modified.reshape(-1)
        deg_sub = degen.reshape(-1)

    n_elig = int(rm_sub.numel())
    n_mod = int(mod_sub.sum().item()) if n_elig else 0
    n_deg = int(deg_sub.sum().item()) if n_elig else 0
    mean_rm_elig = float(rm_sub.mean().item()) if n_elig else 0.0
    mean_rm_mod = float(rm_sub[mod_sub].mean().item()) if n_mod else 0.0

    # Check conditional TV on non-target keys for non-degenerate eligible rows
    A_abl_s = A_abl[:, t_idx, :].clone()
    A_out_s = out[:, t_idx, :].clone()
    A_abl_s[:, torch.arange(len(t_idx), device=device), j_idx] = 0.0
    A_out_s[:, torch.arange(len(t_idx), device=device), j_idx] = 0.0
    A_abl_s = A_abl_s / A_abl_s.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    A_out_s = A_out_s / A_out_s.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    cond_tv = 0.5 * (A_out_s - A_abl_s).abs().sum(dim=-1)
    non_deg = ~degen
    max_cond_tv = float(cond_tv[non_deg].max().item()) if non_deg.any() else 0.0

    return out, {
        "dist": dist,
        "mode": mode,
        "eligible_rows": n_elig,
        "modified_rows": n_mod,
        "degenerate_rows": n_deg,
        "mean_removed_mass_eligible": round(mean_rm_elig, 6),
        "mean_removed_mass_modified": round(mean_rm_mod, 6),
        "max_row_sum_err": row_sum_err,
        "max_non_target_cond_tv": max_cond_tv,
    }


def project_mass_matched_control(
    A_abl: torch.Tensor,
    removed_mass_d1: torch.Tensor,
    ctrl_dist: int,
) -> torch.Tensor:
    """Mass-matched control: remove the exact same mass removed at d=1 from another distance `ctrl_dist` (clamped to available mass)."""
    B, T, _ = A_abl.shape
    device = A_abl.device
    out = A_abl.clone()
    t_start = max(1, ctrl_dist)
    if t_start >= T:
        return out
    t_idx = torch.arange(t_start, T, device=device)
    j_idx = t_idx - ctrl_dist
    w_abl = A_abl[:, t_idx, j_idx]
    dm = removed_mass_d1[:, t_idx]
    w_new = (w_abl - dm).clamp(min=0.0)
    rem_abl = (1.0 - w_abl).clamp(min=1e-12)
    rem_new = (1.0 - w_new).clamp(min=0.0)
    scale = rem_new / rem_abl
    rows = A_abl[:, t_idx, :] * scale.unsqueeze(-1)
    rows[:, torch.arange(len(t_idx), device=device), j_idx] = w_new
    tril = torch.ones((T, T), dtype=torch.bool, device=device).tril()
    rows = rows.masked_fill(~tril[t_idx].unsqueeze(0), 0.0)
    rows = rows / rows.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    out[:, t_idx, :] = rows
    return out


def cluster_ratio_bootstrap(
    num_cluster: np.ndarray,
    den_cluster: np.ndarray,
    n_boot: int = 2000,
    seed: int = 122800,
) -> dict[str, Any]:
    """Paired cluster bootstrap (2,000+ draws) over independent parent records in float64."""
    num = np.asarray(num_cluster, dtype=np.float64)
    den = np.asarray(den_cluster, dtype=np.float64)
    n_cl = int(num.shape[0])
    total_den = float(den.sum())
    if n_cl == 0 or total_den <= 0.0:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "se": None, "n_clusters": n_cl, "n_items": 0}
    pt = float(num.sum() / total_den)
    if n_cl < 2:
        return {"mean": round(pt, 6), "ci95_lo": None, "ci95_hi": None, "se": None, "n_clusters": n_cl, "n_items": int(round(total_den))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    b_den = den[idx].sum(axis=1)
    valid = b_den > 0
    b_vals = num[idx].sum(axis=1)[valid] / b_den[valid]
    return {
        "mean": round(pt, 6),
        "ci95_lo": round(float(np.percentile(b_vals, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(b_vals, 97.5)), 6),
        "se": round(float(np.std(b_vals)), 6),
        "n_clusters": n_cl,
        "n_items": int(round(total_den)),
    }


def equal_text_bootstrap(
    text_means: np.ndarray,
    n_boot: int = 2000,
    seed: int = 122801,
) -> dict[str, Any]:
    """Equal-weight-per-text bootstrap in float64 (ignoring NaN texts with zero eligible tokens)."""
    arr = np.asarray(text_means, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_cl = int(arr.shape[0])
    if n_cl == 0:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "se": None, "n_texts": 0}
    pt = float(arr.mean())
    if n_cl < 2:
        return {"mean": round(pt, 6), "ci95_lo": None, "ci95_hi": None, "se": None, "n_texts": n_cl}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    b_vals = arr[idx].mean(axis=1)
    return {
        "mean": round(pt, 6),
        "ci95_lo": round(float(np.percentile(b_vals, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(b_vals, 97.5)), 6),
        "se": round(float(np.std(b_vals)), 6),
        "n_texts": n_cl,
    }


def compute_punct_auroc_metrics(
    probs: torch.Tensor,
    tgt: torch.Tensor,
    valid_mask: np.ndarray,
    punct_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute punctuation probabilities on true/false positions, AUROC, AP, BCE, and subset NLLs."""
    p = probs[:, :-1, :].detach().cpu().to(torch.float64).numpy()
    t = tgt.detach().cpu().numpy()
    B, Tm1, _ = p.shape
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(Tm1)[None, :]
    p_tgt = np.clip(p[b_idx, t_idx, t], 1e-300, 1.0)
    nll = -np.log(p_tgt)
    p_punct = np.clip(p[:, :, PUNCT_IDS_PRIMARY].sum(axis=-1), 1e-15, 1.0 - 1e-15)
    p_period = p[:, :, PERIOD_ID]

    non_pmask = valid_mask & (~punct_mask)
    y_true = punct_mask[valid_mask].astype(np.int32)
    y_score = p_punct[valid_mask]
    has_both = (y_true.sum() > 0) and (y_true.sum() < len(y_true))
    auroc = float(roc_auc_score(y_true, y_score)) if has_both else None
    ap = float(average_precision_score(y_true, y_score)) if has_both else None
    bce = float(-np.mean(y_true * np.log(y_score) + (1 - y_true) * np.log(1.0 - y_score))) if len(y_true) > 0 else None

    return {
        "nll_all": float(nll[valid_mask].mean()) if valid_mask.any() else None,
        "nll_punct": float(nll[punct_mask].mean()) if punct_mask.any() else None,
        "nll_nonpunct": float(nll[non_pmask].mean()) if non_pmask.any() else None,
        "mean_P_punct_true": float(p_punct[punct_mask].mean()) if punct_mask.any() else None,
        "mean_P_punct_false": float(p_punct[non_pmask].mean()) if non_pmask.any() else None,
        "mean_P_period_all": float(p_period[valid_mask].mean()) if valid_mask.any() else None,
        "auroc": auroc,
        "ap": ap,
        "bce": bce,
        "n_valid": int(valid_mask.sum()),
        "n_punct": int(punct_mask.sum()),
        "n_nonpunct": int(non_pmask.sum()),
    }


def rounding_interval(val_pct: float, decimals: int = 2) -> tuple[float, float]:
    """Return [val - 0.5*10^-d, val + 0.5*10^-d] rounding interval for a published percentage."""
    half = 0.5 * (10.0 ** (-decimals))
    return (val_pct - half, val_pct + half)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]
