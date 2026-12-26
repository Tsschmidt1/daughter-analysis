#!/usr/bin/env python3
"""Workstream 1 — Adversarial, Independent From-Scratch Audit of Daughter (Paper I).

HARD INVARIANTS:
- Strictly read-only on checkpoint and all existing files in
  .
- Imports ZERO code from daughter-paper1/src/ or daughter-eim1/daughter.py.
- Independently implements Daughter's forward pass in PyTorch (fp64/fp32) and NumPy (fp64)
  directly from model.safetensors + config.json, plus tests the raw CDN WebWorker JS.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
PAPER_DIR = Path(__file__).resolve().parent.parent
AUDIT_DIR = PAPER_DIR / "audit"
NODE_BIN = Path("node")
JS_REF = PAPER_DIR / "src" / "daughter_js_ref.mjs"

COMP_NAMES = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]
REPORTED_SHA256 = "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982"


# =============================================================================
# 0. INDEPENDENT FROM-SCRATCH DAUGHTER ENGINE (PyTorch + NumPy, zero src imports)
# =============================================================================

def load_raw_checkpoint() -> tuple[dict[str, np.ndarray], dict, list[str]]:
    cfg_raw = json.loads((SEED_DIR / "config.json").read_text(encoding="utf-8"))
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        for k in sorted(f.keys()):
            tensors[k] = f.get_tensor(k).copy()
    return tensors, cfg_raw["config"], cfg_raw["vocab"]


def np_rmsnorm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class IndependentNumpyDaughterF64:
    """Pure NumPy float64 implementation written purely from first principles."""

    def __init__(self, raw_w: dict[str, np.ndarray], cfg: dict) -> None:
        self.W = {k: v.astype(np.float64) for k, v in raw_w.items()}
        self.c = cfg
        self.D = cfg["width"]
        self.V = cfg["vocab"]
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T

    def _scores(self, h: np.ndarray, name: str, pos_idx: int) -> np.ndarray:
        T = h.shape[0]
        half = self.D // 2
        q = h @ self.W[f"{name}.q"].T
        k_raw = h @ self.W[f"{name}.k"].T
        k = np.zeros_like(k_raw)
        if T > 1:
            k[1:, :half] = k_raw[:-1, :half]
        k[:, half:] = k_raw[:, half:]
        s = (q @ k.T) / math.sqrt(self.D) + self.W[f"position.{pos_idx}"][:T, :T]
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        s[mask] = -np.inf
        return s

    def forward_single(self, ids: list[int]) -> tuple[np.ndarray, float]:
        T = len(ids)
        x = self.embed[ids].copy()
        for l in range(self.c["layers"]):
            h = np_rmsnorm(x)
            add = np.zeros_like(x)
            for hi in range(self.c["heads"]):
                n = f"layers.{l}.heads.{hi}"
                a = np_softmax(self._scores(h, n, hi), axis=-1)
                v = h @ self.W[f"{n}.v"].T
                add += (a @ v) @ self.W[f"{n}.o"].T
            x = x + add
            act = np.maximum(0.0, np_rmsnorm(x) @ self.W[f"layers.{l}.first"].T)
            x = x + act @ self.W[f"layers.{l}.second"].T
        xn = np_rmsnorm(x)
        logits = xn @ self.unembed.T + self.W["bias"][:T]
        ptr = self._scores(xn, "pointer", self.c["heads"])
        both = np_softmax(np.concatenate([logits, ptr], axis=-1), axis=-1)
        p_voc = both[-1, : self.V].copy()
        p_cpy = both[-1, self.V :]
        for j, tok in enumerate(ids):
            p_voc[tok] += p_cpy[j]
        return np.log(p_voc), float(np.sum(p_cpy))


class IndependentTorchDaughter:
    """Independent PyTorch implementation supporting ablations, patching, shift-toggles, and freezing."""

    def __init__(self, raw_w: dict[str, np.ndarray], cfg: dict, vocab: list[str], device: torch.device, dtype: torch.dtype) -> None:
        self.W = {k: torch.from_numpy(v).to(device=device, dtype=dtype) for k, v in raw_w.items()}
        self.c = cfg
        self.vocab = vocab
        self.ch2id = {ch: i for i, ch in enumerate(vocab)}
        self.device = device
        self.dtype = dtype
        self.D = cfg["width"]
        self.V = cfg["vocab"]
        self.in_word = self.W["input.word"].T
        self.in_desc = (self.W["input.meaning"] @ self.W["descriptors"]).T
        self.out_word = self.W["output.word"].T
        self.out_desc = (self.W["output.meaning"] @ self.W["descriptors"]).T
        self.embed = self.in_word + self.in_desc
        self.unembed = self.out_word + self.out_desc

    @staticmethod
    def rms_norm(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def _scores(
        self,
        h: torch.Tensor,
        name: str,
        pos_idx: int,
        use_shift: bool = True,
        pos_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = h.shape[1]
        half = self.D // 2
        q = h @ self.W[f"{name}.q"].T
        k = h @ self.W[f"{name}.k"].T
        if use_shift:
            k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], dim=-1)
        pos = self.W[f"position.{pos_idx}"][:T, :T] if pos_override is None else pos_override
        s = (q @ k.transpose(1, 2)) / math.sqrt(self.D) + pos
        tril = torch.ones((T, T), dtype=torch.bool, device=self.device).tril()
        return s.masked_fill(~tril, float("-inf"))

    @torch.no_grad()
    def forward(
        self,
        ids: torch.Tensor,
        *,
        disable: set[str] | None = None,
        replace: dict[str, torch.Tensor] | None = None,
        no_shift: set[str] | None = None,
        pos_overrides: dict[str, torch.Tensor] | None = None,
        embed_override: torch.Tensor | None = None,
        unembed_override: torch.Tensor | None = None,
        record: bool = False,
    ) -> dict:
        disable = disable or set()
        replace = replace or {}
        no_shift = no_shift or set()
        pos_overrides = pos_overrides or {}
        B, T = ids.shape
        emb = self.embed if embed_override is None else embed_override
        unemb = self.unembed if unembed_override is None else unembed_override
        x = emb[ids]
        comps = {}
        if record:
            comps["embed"] = x.clone()

        for l in range(self.c["layers"]):
            h = self.rms_norm(x)
            add = torch.zeros_like(x)
            for hi in range(self.c["heads"]):
                cname = f"L{l}H{hi}"
                if cname in replace:
                    ho = replace[cname]
                elif cname in disable:
                    ho = torch.zeros_like(x)
                else:
                    n = f"layers.{l}.heads.{hi}"
                    a = self._scores(
                        h, n, hi,
                        use_shift=(cname not in no_shift),
                        pos_override=pos_overrides.get(cname),
                    ).softmax(dim=-1)
                    ho = (a @ (h @ self.W[f"{n}.v"].T)) @ self.W[f"{n}.o"].T
                if record:
                    comps[cname] = ho
                add = add + ho
            x = x + add

            mname = f"L{l}MLP"
            if mname in replace:
                mo = replace[mname]
            elif mname in disable:
                mo = torch.zeros_like(x)
            else:
                act = (self.rms_norm(x) @ self.W[f"layers.{l}.first"].T).relu()
                mo = act @ self.W[f"layers.{l}.second"].T
            if record:
                comps[mname] = mo
            x = x + mo

        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = x / rms
        logits = xn @ unemb.T + self.W["bias"][:T]
        if "Pointer" in replace:
            ptr = replace["Pointer"]
        elif "Pointer" in disable:
            ptr = torch.full((B, T, T), float("-inf"), dtype=self.dtype, device=self.device)
        else:
            ptr = self._scores(
                xn, "pointer", 2,
                use_shift=("Pointer" not in no_shift),
                pos_override=pos_overrides.get("Pointer"),
            )
        if record:
            comps["Pointer"] = ptr
            comps["rms"] = rms

        both = torch.cat([logits, ptr], dim=-1).softmax(dim=-1)
        p_vocab = both[..., : self.V]
        p_copy = both[..., self.V :]
        copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        probs = (p_vocab + copied).clamp(min=1e-30)
        return {
            "logits": logits,
            "probs": probs,
            "log_probs": probs.log(),
            "p_vocab": p_vocab,
            "p_copy": p_copy,
            "comps": comps,
        }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def exact_shapley_and_interactions(v_vec: np.ndarray, n_c: int = 7) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Direct textbook implementation of Shapley value & Grabisch-Roubens (1999) interaction index."""
    fact = [math.factorial(k) for k in range(n_c + 1)]
    phi = np.zeros(n_c, dtype=np.float64)
    for i in range(n_c):
        for s in range(1 << n_c):
            if (s >> i) & 1:
                continue
            k = s.bit_count()
            w = (fact[k] * fact[n_c - k - 1]) / fact[n_c]
            phi[i] += w * (v_vec[s | (1 << i)] - v_vec[s])

    pairs = [(i, j) for i in range(n_c) for j in range(i + 1, n_c)]
    inter = np.zeros(len(pairs), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        for s in range(1 << n_c):
            if ((s >> i) & 1) or ((s >> j) & 1):
                continue
            k = s.bit_count()
            w = (fact[k] * fact[n_c - k - 2]) / fact[n_c - 1]
            inter[idx] += w * (
                v_vec[s | (1 << i) | (1 << j)]
                - v_vec[s | (1 << i)]
                - v_vec[s | (1 << j)]
                + v_vec[s]
            )
    return phi, inter, pairs


def build_shapley_mats(n_c: int = 7) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    n_m = 1 << n_c
    fact = [math.factorial(k) for k in range(n_c + 1)]
    W_phi = np.zeros((n_c, n_m), dtype=np.float64)
    for i in range(n_c):
        for s in range(n_m):
            if (s >> i) & 1:
                continue
            k = s.bit_count()
            w = (fact[k] * fact[n_c - k - 1]) / fact[n_c]
            W_phi[i, s | (1 << i)] += w
            W_phi[i, s] -= w
    pairs = [(i, j) for i in range(n_c) for j in range(i + 1, n_c)]
    W_int = np.zeros((len(pairs), n_m), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        for s in range(n_m):
            if ((s >> i) & 1) or ((s >> j) & 1):
                continue
            k = s.bit_count()
            w = (fact[k] * fact[n_c - k - 2]) / fact[n_c - 1]
            W_int[idx, s | (1 << i) | (1 << j)] += w
            W_int[idx, s | (1 << i)] -= w
            W_int[idx, s | (1 << j)] -= w
            W_int[idx, s] += w
    return W_phi, W_int, pairs


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        prev = min(prev, ranked[i] * m / (i + 1))
        q[i] = prev
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out.tolist()


# =============================================================================
# CHECK 1: CDN PROVENANCE & WEIGHT PARTITION
# =============================================================================

def audit_check1_cdn(raw_w: dict[str, np.ndarray], cfg: dict, vocab: list[str]) -> dict:
    html_path = PAPER_DIR / "archive" / "cdn_sampler_index.html"
    raw = html_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8", "replace")

    m_meta = re.search(r"const meta\s*=\s*(\{.*?\});", text)
    assert m_meta is not None, "Could not locate const meta in CDN HTML"
    meta = json.loads(m_meta.group(1))
    b64 = re.findall(r"[A-Za-z0-9+/=]{1000000,}", text)[0]
    w_bytes = base64.b64decode(b64)

    offset = 0
    total_vals = 0
    bit_matches = 0
    max_diff = 0.0
    frozen_names = {"bias", "descriptors", "position.0", "position.1", "position.2"}
    frozen_n, train_n = 0, 0
    nans, infs = 0, 0

    for name, shape in meta["weights"]:
        n = int(np.prod(shape))
        cdn_arr = np.frombuffer(w_bytes, dtype="<f4", count=n, offset=offset).reshape(shape)
        offset += n * 4
        loc_arr = raw_w[name].astype("<f4")
        bit_matches += int(np.sum(cdn_arr.view(np.uint32) == loc_arr.view(np.uint32)))
        max_diff = max(max_diff, float(np.max(np.abs(cdn_arr - loc_arr))))
        total_vals += n
        nans += int(np.isnan(loc_arr).sum())
        infs += int(np.isinf(loc_arr).sum())
        if name in frozen_names:
            frozen_n += n
        else:
            train_n += n

    return {
        "html_bytes": len(raw),
        "sha256": sha,
        "sha256_matches_reported": sha == REPORTED_SHA256,
        "num_tensors": len(meta["weights"]),
        "total_values": total_vals,
        "exact_uint32_matches": bit_matches,
        "max_abs_diff": max_diff,
        "trainable_values": train_n,
        "frozen_values": frozen_n,
        "nan_count": nans,
        "inf_count": infs,
        "vocab_exact_match": meta["page"] == "".join(vocab),
        "config_exact_match": meta["c"] == cfg,
    }


# =============================================================================
# CHECK 2: NUMERICAL EQUIVALENCE + TRUE 48-TOKEN GREEDY ROLLOUT (Py vs JS vs CDN)
# =============================================================================

def audit_check2_equivalence(raw_w: dict[str, np.ndarray], cfg: dict, vocab: list[str], m64_cpu: IndependentTorchDaughter) -> dict:
    np_m = IndependentNumpyDaughterF64(raw_w, cfg)
    poems = json.loads((PAPER_DIR / "results" / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(99001)

    prompts = (
        [[i] for i in range(0, 384, 4)]  # 96 single-char
        + [[int(rng.integers(0, 384)), int(rng.integers(0, 384))] for _ in range(100)]
        + [poems[i] for i in range(50)]
        + [[0] + rng.integers(0, 384, size=127).tolist() for _ in range(20)]
    )

    # 1. Compare Independent NumPy fp64 vs Independent PyTorch fp64
    max_np_pt = 0.0
    for seq in prompts[:80]:
        lp_np, _ = np_m.forward_single(seq)
        lp_pt = m64_cpu.forward(torch.tensor([seq], dtype=torch.long))["log_probs"][0, -1].numpy()
        max_np_pt = max(max_np_pt, float(np.max(np.abs(lp_np - lp_pt))))

    # 2. Compare Independent PyTorch fp64 vs daughter_js_ref.mjs
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "prompts.json"
        p_out = Path(td) / "out.json"
        p_in.write_text(json.dumps(prompts), encoding="utf-8")
        subprocess.check_call([str(NODE_BIN), str(JS_REF), str(SEED_DIR), str(p_in), str(p_out)])
        js_res = json.loads(p_out.read_text(encoding="utf-8"))

    max_js_pt = 0.0
    max_js_copy = 0.0
    top1_eq = 0
    top5_eq = 0
    for seq, jr in zip(prompts, js_res):
        o = m64_cpu.forward(torch.tensor([seq], dtype=torch.long))
        lp_pt = o["log_probs"][0, -1].numpy()
        cp_pt = float(o["p_copy"][0, -1].sum().item())
        lp_js = np.asarray(jr["logProbs"], dtype=np.float64)
        max_js_pt = max(max_js_pt, float(np.max(np.abs(lp_pt - lp_js))))
        max_js_copy = max(max_js_copy, abs(cp_pt - float(jr["copyMass"])))
        top1_eq += int(np.argmax(lp_pt) == np.argmax(lp_js))
        top5_eq += int(np.array_equal(np.argsort(lp_pt)[::-1][:5], np.argsort(lp_js)[::-1][:5]))

    # 3. Extract ACTUAL OpenAI CDN WebWorker JS and run BOTH forward pass AND TRUE 48-token greedy rollout!
    html_text = (PAPER_DIR / "archive" / "cdn_sampler_index.html").read_text(encoding="utf-8", errors="replace")
    worker_src = re.search(r'<script[^>]*id="worker"[^>]*>(.*?)</script>', html_text, re.S).group(1)
    # Strip the worker event listener tail so we can import createModel cleanly in Node
    worker_core = worker_src.split("let model;")[0]
    m_meta = re.search(r"const meta\s*=\s*(\{.*?\});", html_text)
    assert m_meta is not None, "Could not locate const meta in CDN HTML"
    meta_str = m_meta.group(1)
    b64_str = re.findall(r"[A-Za-z0-9+/=]{1000000,}", html_text)[0]

    greedy_seeds = [[0, int(i)] for i in [15, 19, 148, 109, 50, 3, 4, 5, 112, 163, 214, 229, 285, 29, 23, 28, 104, 170, 61, 198]]

    # PyTorch independent 48-token greedy rollouts (2-char seed + 46 generated tokens = 48 total!)
    pt_rollouts_48 = []
    for gs in greedy_seeds:
        seq = list(gs)
        for _ in range(46):
            lp = m64_cpu.forward(torch.tensor([seq], dtype=torch.long))["log_probs"][0, -1].clone()
            lp[1] = float("-inf")
            seq.append(int(lp.argmax().item()))
        pt_rollouts_48.append(seq)

    # Run actual CDN WebWorker createModel() in Node for prompts AND true 48-token greedy rollouts!
    cdn_runner_js = worker_core + r"""
import fs from 'node:fs';
const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const bytes = Buffer.from(cfg.b64, 'base64');
const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
const mdl = createModel(cfg.meta, ab);
const tokens = Array.from(mdl.page);
const promptOut = cfg.prompts.map((ids) => {
  const ctx = mdl.context();
  ctx.write(ids.map(i => tokens[i]).join(''));
  return Array.from(ctx.logProbs()); // note: CDN returns Float32Array!
});
const rolloutOut = cfg.greedySeeds.map((seedIds) => {
  const seq = seedIds.slice();
  const ctx = mdl.context();
  ctx.write(seq.map(i => tokens[i]).join(''));
  for (let s = 0; s < 46; s++) {
    const lp = ctx.logProbs();
    lp[1] = -Infinity;
    let best = 0, bestVal = -Infinity;
    for (let v = 0; v < lp.length; v++) {
      if (lp[v] > bestVal) { bestVal = lp[v]; best = v; }
    }
    seq.push(best);
    ctx.write(tokens[best]);
  }
  return seq;
});
fs.writeFileSync(process.argv[3], JSON.stringify({promptOut, rolloutOut}));
"""
    with tempfile.TemporaryDirectory() as td:
        js_file = Path(td) / "run_cdn.mjs"
        cfg_file = Path(td) / "in.json"
        out_file = Path(td) / "out.json"
        js_file.write_text(cdn_runner_js, encoding="utf-8")
        cfg_file.write_text(json.dumps({
            "meta": json.loads(meta_str),
            "b64": b64_str,
            "prompts": prompts[:60],
            "greedySeeds": greedy_seeds,
        }), encoding="utf-8")
        subprocess.check_call([str(NODE_BIN), str(js_file), str(cfg_file), str(out_file)])
        cdn_res = json.loads(out_file.read_text(encoding="utf-8"))

    max_cdn_f32_diff = 0.0
    cdn_top1_eq = 0
    for seq, lp_cdn in zip(prompts[:60], cdn_res["promptOut"]):
        lp_pt = m64_cpu.forward(torch.tensor([seq], dtype=torch.long))["log_probs"][0, -1].numpy()
        arr = np.asarray(lp_cdn, dtype=np.float64)
        max_cdn_f32_diff = max(max_cdn_f32_diff, float(np.max(np.abs(lp_pt - arr))))
        cdn_top1_eq += int(np.argmax(lp_pt) == np.argmax(arr))

    rollout_exact_matches = sum(1 for a, b in zip(pt_rollouts_48, cdn_res["rolloutOut"]) if a == b)

    # 4. Also check against clean-room src/daughter.py in an isolated subprocess (never imported in this script!)
    sub_code = r"""
import json, sys, torch
sys.path.insert(0, 'src')
import daughter as d
m = d.Daughter.load('checkpoint', dtype=torch.float64)
prompts = json.loads(open(sys.argv[1]).read())
out = [m.forward(torch.tensor([p], dtype=torch.long))[0, -1].tolist() for p in prompts]
open(sys.argv[2], 'w').write(json.dumps(out))
"""
    with tempfile.TemporaryDirectory() as td:
        pi = Path(td) / "p.json"
        po = Path(td) / "o.json"
        pi.write_text(json.dumps(prompts[:60]), encoding="utf-8")
        subprocess.check_call(["python3", "-c", sub_code, str(pi), str(po)])
        dpy_lps = json.loads(po.read_text(encoding="utf-8"))
    max_dpy_diff = 0.0
    for seq, lp_d in zip(prompts[:60], dpy_lps):
        lp_pt = m64_cpu.forward(torch.tensor([seq], dtype=torch.long))["log_probs"][0, -1].numpy()
        max_dpy_diff = max(max_dpy_diff, float(np.max(np.abs(lp_pt - np.asarray(lp_d, dtype=np.float64)))))

    return {
        "n_prompts_js_ref": len(prompts),
        "independent_np_f64_vs_torch_f64_max_diff": max_np_pt,
        "independent_torch_f64_vs_daughter_py_f64_max_diff": max_dpy_diff,
        "independent_torch_f64_vs_js_ref_f64_max_diff": max_js_pt,
        "independent_torch_f64_vs_js_ref_copy_diff": max_js_copy,
        "js_ref_top1_agreement": top1_eq / len(prompts),
        "js_ref_top5_agreement": top5_eq / len(prompts),
        "actual_cdn_webworker_vs_torch_f64_max_diff_note_cdn_casts_f32": max_cdn_f32_diff,
        "actual_cdn_webworker_top1_agreement": cdn_top1_eq / 60.0,
        "true_48tok_greedy_rollout_cdn_js_vs_torch_f64": f"{rollout_exact_matches}/20",
        "phase1_script_bug_note": "phase1_provenance.py:255-264 never ran autoregressive JS rollouts (seq_js unused) and only stepped 30 tokens (len=32), not 48.",
    }


# =============================================================================
# CHECK 3: FROZEN BIAS INTEGER RECONSTRUCTION, STRICT ULP & LAPLACE +1 / 1,689
# =============================================================================

def audit_check3_bias(raw_w: dict[str, np.ndarray], vocab: list[str]) -> dict:
    bias_mat = raw_w["bias"]  # [128, 384] float32
    row_max_diff = float(np.max(np.abs(bias_mat - bias_mat[0:1])))
    b32 = bias_mat[0]
    b64 = b32.astype(np.float64)
    est = np.exp(b64 - b64.min())
    rounded = np.round(est).astype(int)
    abs_err = np.abs(est - rounded)
    rel_err = abs_err / np.maximum(est, 1e-12)

    # Exact float32 ULP spacing via np.spacing (true IEEE-754 ULP)
    ulp_true = np.spacing(np.abs(b32)).astype(np.float64)
    ulp_min = float(ulp_true[int(np.argmin(b32))])
    strict_half_ulp_bound = est * (0.5 * (ulp_true + ulp_min))
    paper_1ulp_bound = est * (1.0 * (ulp_true + ulp_min))

    min_tokens = [
        {"id": int(i), "char": vocab[int(i)], "bias": float(b64[i]), "est": float(est[i]), "rounded": int(rounded[i])}
        for i in np.argsort(rounded)[:10]
    ]

    # Check Laplace +1 with c_min = 0 (unseen tokens get 0+1=1; '~' gets 1689+1=1690)
    est_lap1_cmin0 = est - 1.0
    rounded_lap1 = rounded - 1
    tilde_count = int(rounded[0])
    ch2id = {c: i for i, c in enumerate(vocab)}

    return {
        "row_tiling_max_diff": row_max_diff,
        "sum_rounded_minimal_integers": int(rounded.sum()),
        "sum_if_laplace_plus1_cmin0": int(rounded_lap1.sum()),
        "tilde_start_token_count": tilde_count,
        "tilde_minus_1_excerpts": tilde_count - 1,
        "median_abs_err": float(np.median(abs_err)),
        "max_abs_err": float(np.max(abs_err)),
        "max_rel_err": float(np.max(rel_err)),
        "within_strict_0.5ulp_diff_bound": int(np.sum(abs_err <= strict_half_ulp_bound)),
        "within_paper_1.0ulp_diff_bound": int(np.sum(abs_err <= paper_1ulp_bound)),
        "lowest_10_tokens": min_tokens,
        "gap_between_1_and_5_counts": [int(x) for x in np.sort(rounded)[:15]],
        "gcd_of_rounded_counts": int(math.gcd(*rounded.tolist())),
        "she_count": int(rounded[ch2id["她"]]),
        "he_count": int(rounded[ch2id["他"]]),
        "she_he_ratio": round(int(rounded[ch2id["她"]]) / int(rounded[ch2id["他"]]), 4),
        "she_he_ratio_if_laplace1": round((int(rounded[ch2id["她"]]) - 1) / (int(rounded[ch2id["他"]]) - 1), 4),
        "present_male_kinship_of_11": [c for c in "父爸兄哥弟男夫叔伯公爺" if c in ch2id],
        "laplace_plus1_cmin0_max_abs_err": float(np.max(np.abs(est_lap1_cmin0 - np.round(est_lap1_cmin0)))),
    }


# =============================================================================
# CHECK 4: LOGARITHMIC POSITIONAL BUFFERS (1..64 -> 65..127)
# =============================================================================

def audit_check4_positional(raw_w: dict[str, np.ndarray], m32_gpu: IndependentTorchDaughter, poems_t: torch.Tensor) -> dict:
    out = {"buffers": {}}
    d_tr = np.arange(1, 65, dtype=np.float64)
    d_te = np.arange(65, 128, dtype=np.float64)
    for k in ("position.0", "position.1", "position.2"):
        mat = raw_w[k].astype(np.float64)
        # Check exact upper triangle value (-100000.0)
        upper = mat[np.triu_indices(128, k=1)]
        diags = np.array([np.diag(mat, k=-d)[0] for d in range(128)], dtype=np.float64)
        spread = float(max(np.diag(mat, k=-d).max() - np.diag(mat, k=-d).min() for d in range(128)))
        popt_log, _ = optimize.curve_fit(lambda d, a, b: a - b * np.log(d), d_tr, diags[1:65], p0=[0.0, 1.0])
        err_te_log = float(np.max(np.abs((popt_log[0] - popt_log[1] * np.log(d_te)) - diags[65:128])))
        popt_pow, _ = optimize.curve_fit(
            lambda d, a, b, c: a - b * np.power(d, c), d_tr, diags[1:65],
            p0=[1.0, 1.0, 0.25], bounds=([-100, -100, 1e-4], [100, 100, 5.0]), maxfev=20000,
        )
        err_te_pow = float(np.max(np.abs((popt_pow[0] - popt_pow[1] * np.power(d_te, popt_pow[2])) - diags[65:128])))
        out["buffers"][k] = {
            "upper_tri_unique_values": [float(x) for x in np.unique(upper)],
            "toeplitz_max_spread": spread,
            "d0_minus_d2_abs_diff": float(abs(diags[0] - diags[2])),
            "log_params_offset_slope": [round(float(popt_log[0]), 7), round(float(popt_log[1]), 7)],
            "log_heldout_65_127_max_err": err_te_log,
            "power_law_heldout_65_127_max_err": err_te_pow,
        }

    # Verify A_no_pos and F_no_ptr_pos on heldout_poems_1000.json
    T = poems_t.shape[1]
    tgt = poems_t[:, 1:]
    zero_pos = torch.zeros((T, T), dtype=torch.float32, device=m32_gpu.device)
    const07_pos = torch.full((T, T), 0.7, dtype=torch.float32, device=m32_gpu.device)

    def eval_poem_nll_copy(pos_ov: dict[str, torch.Tensor]):
        nlls, copies = [], []
        for i in range(0, poems_t.shape[0], 250):
            x = poems_t[i : i + 250]
            o = m32_gpu.forward(x, pos_overrides=pos_ov)
            nll = -o["log_probs"][:, :-1, :].gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            nlls.append(nll.cpu().numpy())
            copies.append(o["p_copy"].sum(dim=-1).mean(dim=-1).cpu().numpy())
        return np.concatenate(nlls), float(np.mean(np.concatenate(copies)))

    base_n, base_c = eval_poem_nll_copy({})
    apos_n, apos_c = eval_poem_nll_copy({h: zero_pos for h in ("L0H0", "L0H1", "L1H0", "L1H1")})
    fpos_n, fpos_c = eval_poem_nll_copy({"Pointer": const07_pos})
    _, p_f = stats.wilcoxon(fpos_n - base_n)
    out["behavioral_verification"] = {
        "baseline_poem_nll": round(float(base_n.mean()), 5),
        "baseline_copy_mass": round(base_c, 5),
        "A_no_pos_delta_nll": round(float((apos_n - base_n).mean()), 5),
        "F_no_ptr_pos_delta_nll": round(float((fpos_n - base_n).mean()), 5),
        "F_no_ptr_pos_copy_mass": round(fpos_c, 5),
        "F_no_ptr_pos_wilcoxon_p": float(p_f),
    }
    return out


# =============================================================================
# CHECK 5: FACTORED EMBEDDING PROBES — OUTSIDE-CV LEAKAGE vs STRICT INSIDE-CV
# =============================================================================

def audit_check5_geometry_probes(raw_w: dict[str, np.ndarray], m32_gpu: IndependentTorchDaughter) -> dict:
    ann = json.loads((PAPER_DIR / "results" / "vocab_384_annotated.json").read_text(encoding="utf-8"))
    W = {k: v.astype(np.float64) for k, v in raw_w.items()}
    desc = W["descriptors"]
    spaces = {
        "1_descriptors": desc.T,
        "2_input_word": W["input.word"].T,
        "3_input_proj_desc": (W["input.meaning"] @ desc).T,
        "4_embed_combined": (W["input.word"] + W["input.meaning"] @ desc).T,
        "5_output_word": W["output.word"].T,
        "6_output_proj_desc": (W["output.meaning"] @ desc).T,
        "7_unembed_combined": (W["output.word"] + W["output.meaning"] @ desc).T,
    }
    keep_idx = np.array([i for i, r in enumerate(ann) if not r["is_control_or_punct"]])
    pos_y = np.array([ann[i]["pos_primary"] for i in keep_idx])
    sem_y = np.array([ann[i]["semantic_primary"] for i in keep_idx])
    log_freq = np.array([ann[i]["log_freq"] for i in keep_idx], dtype=np.float64)

    def cv_raw(X: np.ndarray, y: np.ndarray, seed: int = 10400) -> tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        preds = np.empty_like(y)
        for tr, te in skf.split(X, y):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xte = sc.transform(X[te])
            clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
            clf.fit(Xtr, y[tr])
            preds[te] = clf.predict(Xte)
        return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro"))

    def cv_residualize_leaked_outside(X: np.ndarray, y: np.ndarray, f: np.ndarray, seed: int = 10400) -> tuple[float, float]:
        fc = f - f.mean()
        beta = (fc @ X) / (float(np.dot(fc, fc)) + 1e-12)
        X_res = X - np.outer(fc, beta)
        return cv_raw(X_res, y, seed=seed)

    def cv_residualize_strict_inside(X: np.ndarray, y: np.ndarray, f: np.ndarray, seed: int = 10400) -> tuple[float, float]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        preds = np.empty_like(y)
        for tr, te in skf.split(X, y):
            f_mu = f[tr].mean()
            x_mu = X[tr].mean(axis=0, keepdims=True)
            fc_tr = f[tr] - f_mu
            beta = (fc_tr @ (X[tr] - x_mu)) / (float(np.dot(fc_tr, fc_tr)) + 1e-12)
            Xtr_res = (X[tr] - x_mu) - np.outer(fc_tr, beta)
            Xte_res = (X[te] - x_mu) - np.outer(f[te] - f_mu, beta)
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xtr_res)
            Xte = sc.transform(Xte_res)
            clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
            clf.fit(Xtr, y[tr])
            preds[te] = clf.predict(Xte)
        return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro"))

    probe_audit = {}
    for name, M in spaces.items():
        X = M[keep_idx]
        Mc = M - M.mean(axis=0, keepdims=True)
        _, s, _ = np.linalg.svd(Mc, full_matrices=False)
        ev = (s ** 2) / np.sum(s ** 2)
        eff_rank = float(np.exp(-np.sum(ev * np.log(np.maximum(ev, 1e-18)))))

        pos_raw_a, pos_raw_f = cv_raw(X, pos_y)
        pos_leak_a, pos_leak_f = cv_residualize_leaked_outside(X, pos_y, log_freq)
        pos_clean_a, pos_clean_f = cv_residualize_strict_inside(X, pos_y, log_freq)

        sem_raw_a, sem_raw_f = cv_raw(X, sem_y)
        sem_leak_a, sem_leak_f = cv_residualize_leaked_outside(X, sem_y, log_freq)
        sem_clean_a, sem_clean_f = cv_residualize_strict_inside(X, sem_y, log_freq)

        probe_audit[name] = {
            "eff_rank": round(eff_rank, 2),
            "pos_raw_acc": round(pos_raw_a, 4),
            "pos_freq_leaked_acc": round(pos_leak_a, 4),
            "pos_freq_strict_inside_cv_acc": round(pos_clean_a, 4),
            "pos_leakage_delta": round(pos_leak_a - pos_clean_a, 4),
            "sem_raw_acc": round(sem_raw_a, 4),
            "sem_freq_leaked_acc": round(sem_leak_a, 4),
            "sem_freq_strict_inside_cv_acc": round(sem_clean_a, 4),
            "sem_leakage_delta": round(sem_leak_a - sem_clean_a, 4),
        }

    # Verify V3 (idiom divergence vs PMI/cond prob + BH-FDR across 8 tests)
    b = W["bias"][0]
    p_marg = np.exp(b - b.max())
    p_marg /= p_marg.sum()
    ids1 = torch.stack([torch.zeros(384, dtype=torch.long), torch.arange(384, dtype=torch.long)], dim=1).to(m32_gpu.device)
    p1 = m32_gpu.forward(ids1)["probs"][:, -1, :].cpu().numpy()
    p1[:, 1] = 0.0
    content_mask = np.array([not r["is_control_or_punct"] for r in ann])
    max_cond = np.zeros(384)
    max_pmi = np.zeros(384)
    for i in range(384):
        row = p1[i].copy()
        row[~content_mask] = 0.0
        row[i] = 0.0
        j = int(np.argmax(row))
        max_cond[i] = float(row[j])
        max_pmi[i] = math.log(max(row[j], 1e-12) / max(p_marg[j], 1e-12))

    def cos_mat(M: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        U = M / np.where(nrm < 1e-12, 1.0, nrm)
        return U @ U.T

    def div_knn10(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
        a, b_m = sa.copy(), sb.copy()
        np.fill_diagonal(a, -2.0)
        np.fill_diagonal(b_m, -2.0)
        ta = np.argpartition(a, -10, axis=1)[:, -10:]
        tb = np.argpartition(b_m, -10, axis=1)[:, -10:]
        out_v = np.empty(a.shape[0])
        for i in range(a.shape[0]):
            s1, s2 = set(ta[i].tolist()), set(tb[i].tolist())
            out_v[i] = 1.0 - len(s1 & s2) / len(s1 | s2)
        return out_v

    div_du = div_knn10(cos_mat(spaces["1_descriptors"]), cos_mat(spaces["7_unembed_combined"]))
    div_eu = div_knn10(cos_mat(spaces["4_embed_combined"]), cos_mat(spaces["7_unembed_combined"]))

    tests_raw = []
    for label, xv, yv in [
        ("div_du_vs_cond", div_du[keep_idx], max_cond[keep_idx]),
        ("div_du_vs_pmi", div_du[keep_idx], max_pmi[keep_idx]),
        ("div_eu_vs_cond", div_eu[keep_idx], max_cond[keep_idx]),
        ("div_eu_vs_pmi", div_eu[keep_idx], max_pmi[keep_idx]),
    ]:
        r, p = stats.spearmanr(xv, yv)
        rx, ry, rz = stats.rankdata(xv), stats.rankdata(yv), stats.rankdata(log_freq)
        rx_r = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        ry_r = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        rp, pp = stats.pearsonr(rx_r, ry_r)
        tests_raw.append((f"{label}__spearman", float(r), float(p)))
        tests_raw.append((f"{label}__partial", float(rp), float(pp)))

    qs = bh_fdr([x[2] for x in tests_raw])
    v3_audit = {
        name: {"r": round(r, 4), "p": round(p, 5), "q_bh_fdr": round(q, 5)}
        for (name, r, p), q in zip(tests_raw, qs)
    }

    return {"probes_by_space": probe_audit, "v3_idiom_divergence_bh_fdr": v3_audit}


# =============================================================================
# CHECK 6: EXACT 2^7 = 128 SHAPLEY — IN-SAMPLE vs OUT-OF-SAMPLE & POINTER MEAN
# =============================================================================

def audit_check6_shapley(m32_gpu: IndependentTorchDaughter, poems_t: torch.Tensor) -> dict:
    # Compare 3 Mean-Ablation regimes on p250 = poems_t[:250]:
    # (1) Paper's regime: in-sample global means from poems[0:1000], Pointer = -inf (zero/disabled!)
    # (2) Strict out-of-sample global means from poems[250:1000], Pointer = -inf
    # (3) Strict out-of-sample global means from poems[250:1000], Pointer = out-of-sample mean pointer scores!
    # Plus (0) Zero-ablation regime!
    tril48 = torch.ones((48, 48), dtype=torch.bool, device=m32_gpu.device).tril()

    def collect_means(slice_t: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        csum = {k: torch.zeros((48, 128), dtype=torch.float32, device=m32_gpu.device) for k in COMP_NAMES if k != "Pointer"}
        psum = torch.zeros((48, 48), dtype=torch.float32, device=m32_gpu.device)
        n = slice_t.shape[0]
        for i in range(0, n, 250):
            o = m32_gpu.forward(slice_t[i : i + 250], record=True)
            for k in csum:
                csum[k] += o["comps"][k].sum(dim=0)
            ps = o["comps"]["Pointer"]
            psum += torch.where(tril48, ps, torch.zeros_like(ps)).sum(dim=0)
        pos_m = {k: v / n for k, v in csum.items()}
        pos_m["Pointer"] = torch.where(tril48, psum / n, torch.full((48, 48), float("-inf"), device=m32_gpu.device))
        glob_m = {k: pos_m[k].mean(dim=0, keepdim=True).unsqueeze(0) for k in csum}
        glob_m["Pointer"] = pos_m["Pointer"]
        return pos_m, glob_m

    _, insample_glob = collect_means(poems_t)           # poems[0:1000] (leaked!)
    oos_pos, oos_glob = collect_means(poems_t[250:])    # poems[250:1000] (strictly out-of-sample!)

    p250 = poems_t[:250]
    tgt = p250[:, 1:]
    pmask = ((tgt == 2) | (tgt == 8) | (tgt == 18) | (tgt == 90)).cpu().numpy()
    cmask = np.zeros((250, 47), dtype=bool)
    p250_np = p250.cpu().numpy()
    for t in range(47):
        cmask[:, t] = (p250_np[:, : t + 1] == p250_np[:, t + 1 : t + 2]).any(axis=1)

    W_phi, W_int, pairs = build_shapley_mats(7)
    rng_b = np.random.default_rng(77001)
    idx_250 = rng_b.integers(0, 250, size=(1000, 250))

    def run_lattice(regime: str) -> dict:
        poem_mat = np.zeros((128, 250), dtype=np.float64)
        punct_sum = np.zeros((128, 250), dtype=np.float64)
        copy_sum = np.zeros((128, 250), dtype=np.float64)
        p_cnt = pmask.sum(axis=1).astype(np.float64)
        c_cnt = cmask.sum(axis=1).astype(np.float64)

        for mask in range(128):
            off = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
            dis, rep = set(), {}
            if regime == "zero":
                dis = off
            elif regime == "mean_paper_insample_ptr_inf":
                for c in off:
                    if c == "Pointer":
                        dis.add("Pointer")
                    else:
                        rep[c] = insample_glob[c].expand(250, 48, -1)
            elif regime == "mean_oos_glob_ptr_inf":
                for c in off:
                    if c == "Pointer":
                        dis.add("Pointer")
                    else:
                        rep[c] = oos_glob[c].expand(250, 48, -1)
            elif regime == "mean_oos_glob_ptr_mean":
                for c in off:
                    if c == "Pointer":
                        rep["Pointer"] = oos_glob["Pointer"].unsqueeze(0).expand(250, -1, -1)
                    else:
                        rep[c] = oos_glob[c].expand(250, 48, -1)
            elif regime == "mean_oos_pos_ptr_mean":
                for c in off:
                    if c == "Pointer":
                        rep["Pointer"] = oos_pos["Pointer"].unsqueeze(0).expand(250, -1, -1)
                    else:
                        rep[c] = oos_pos[c].unsqueeze(0).expand(250, -1, -1)

            o = m32_gpu.forward(p250, disable=dis, replace=rep)
            nll = (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
            poem_mat[mask] = -nll.mean(axis=1)
            punct_sum[mask] = -(nll * pmask).sum(axis=1)
            copy_sum[mask] = -(nll * cmask).sum(axis=1)

        res = {}
        for mname, v_pt, v_bt in [
            ("poem_neg_nll", poem_mat.mean(axis=1), poem_mat[:, idx_250].mean(axis=2).T),
            ("punct_neg_nll", punct_sum.sum(axis=1) / p_cnt.sum(), (punct_sum[:, idx_250].sum(axis=2).T) / p_cnt[idx_250].sum(axis=1, keepdims=True)),
            ("copy_neg_nll", copy_sum.sum(axis=1) / c_cnt.sum(), (copy_sum[:, idx_250].sum(axis=2).T) / c_cnt[idx_250].sum(axis=1, keepdims=True)),
        ]:
            # Cross-verify W_phi @ v_pt against textbook loop exact_shapley_and_interactions
            phi_loop, int_loop, _ = exact_shapley_and_interactions(v_pt, 7)
            phi_mat = W_phi @ v_pt
            int_mat = W_int @ v_pt
            assert np.max(np.abs(phi_loop - phi_mat)) < 1e-14
            assert np.max(np.abs(int_loop - int_mat)) < 1e-14
            phi_bt = v_bt @ W_phi.T
            int_bt = v_bt @ W_int.T
            eff_err = float(abs(phi_mat.sum() - (v_pt[-1] - v_pt[0])))
            res[mname] = {
                "efficiency_err": eff_err,
                "shapley": {
                    COMP_NAMES[i]: {
                        "point": round(float(phi_mat[i]), 5),
                        "ci95": [round(float(np.percentile(phi_bt[:, i], 2.5)), 5), round(float(np.percentile(phi_bt[:, i], 97.5)), 5)],
                    }
                    for i in range(7)
                },
                "L0H0+L1H0": {
                    "point": round(float(int_mat[pairs.index((0, 2))]), 5),
                    "ci95": [round(float(np.percentile(int_bt[:, pairs.index((0, 2))], 2.5)), 5), round(float(np.percentile(int_bt[:, pairs.index((0, 2))], 97.5)), 5)],
                },
                "L0H0+L0MLP": {
                    "point": round(float(int_mat[pairs.index((0, 4))]), 5),
                    "ci95": [round(float(np.percentile(int_bt[:, pairs.index((0, 4))], 2.5)), 5), round(float(np.percentile(int_bt[:, pairs.index((0, 4))], 97.5)), 5)],
                },
            }
        return res

    return {
        "zero": run_lattice("zero"),
        "mean_paper_insample_ptr_inf": run_lattice("mean_paper_insample_ptr_inf"),
        "mean_oos_glob_ptr_inf": run_lattice("mean_oos_glob_ptr_inf"),
        "mean_oos_glob_ptr_mean": run_lattice("mean_oos_glob_ptr_mean"),
        "mean_oos_pos_ptr_mean": run_lattice("mean_oos_pos_ptr_mean"),
    }


# =============================================================================
# CHECK 7: EXP A (WITH d=0/d=1 & d=4/d=5 BUG CHECK), EXP B (HYDRA VS CONVEXITY),
#          EXP C, & ACTIVATION PATCHING (PSEUDOREPLICATION & CONFOUND-FREE ORDER)
# =============================================================================

def audit_check7_abc_and_patching(m32_gpu: IndependentTorchDaughter, poems: list[list[int]], poems_t: torch.Tensor) -> dict:
    ch2id = m32_gpu.ch2id
    tgt_all = poems_t[:, 1:]
    pmask_t = (tgt_all == 2) | (tgt_all == 8) | (tgt_all == 18) | (tgt_all == 90)
    pmask_np = pmask_t.cpu().numpy()

    # ----- 7A. Experiment A: Split-key isolation + TRUE d=1 vs buggy d=0 + TRUE d=5 vs buggy d=4 -----
    rng_a = np.random.default_rng(10800)
    rep_seqs = [[0] + rng_a.integers(10, 320, size=6).tolist() + [2] for _ in range(500)]
    # Exact match to phase6b rep_seqs:
    rng_a2 = np.random.default_rng(10800)
    rep_seqs = []
    for _ in range(500):
        ph = rng_a2.integers(10, 320, size=6).tolist()
        rep_seqs.append([0] + ph + [2] + ph + [2] + ph + [2])
    rep_t = torch.tensor(rep_seqs, dtype=torch.long, device=m32_gpu.device)

    ref_seqs, ref_tgts = [], []
    for _ in range(400):
        a, b, c = rng_a2.integers(15, 320, size=3).tolist()
        ref_seqs.append([0, a, b, c, 2, 0, a, b])
        ref_tgts.append(c)
    ref_t = torch.tensor(ref_seqs, dtype=torch.long, device=m32_gpu.device)
    ref_tgt_t = torch.tensor(ref_tgts, dtype=torch.long, device=m32_gpu.device)

    exp_a_check = {}
    for cname, no_sh in [
        ("baseline", set()),
        ("A_no_tfm_shift", {"L0H0", "L0H1", "L1H0", "L1H1"}),
        ("B_no_ptr_shift", {"Pointer"}),
        ("C_no_both_shift", {"L0H0", "L0H1", "L1H0", "L1H1", "Pointer"}),
    ]:
        pn = []
        for i in range(0, 1000, 250):
            o = m32_gpu.forward(poems_t[i : i + 250], no_shift=no_sh)
            pn.append((-o["log_probs"][:, :-1, :].gather(-1, tgt_all[i : i + 250].unsqueeze(-1)).squeeze(-1)).mean(dim=-1).cpu().numpy())
        o_rep = m32_gpu.forward(rep_t, no_shift=no_sh)
        rep_nll = (-o_rep["log_probs"][:, 7:-1, :].gather(-1, rep_t[:, 8:].unsqueeze(-1)).squeeze(-1)).mean().item()
        o_ref = m32_gpu.forward(ref_t, no_shift=no_sh)
        ref_lp = o_ref["log_probs"][:, -1, :].gather(-1, ref_tgt_t.unsqueeze(-1)).mean().item()
        ref_cp = o_ref["p_copy"][:, -1, 3].mean().item()
        exp_a_check[cname] = {
            "poem_nll": round(float(np.concatenate(pn).mean()), 4),
            "rep_nll": round(float(rep_nll), 4),
            "refrain_logp": round(float(ref_lp), 4),
            "refrain_copy_prob": round(float(ref_cp), 4),
        }

    # Audit Bug 1A: Paper's d=1 (actually d=0!) vs TRUE d=1 ([0, A, tgt, A] -> copy at idx 2) vs d=2
    fillers = [ch2id[c] for c in "風雲山水的了也在來去春秋冬夏夜天" if c in ch2id]
    targets_80 = [int(i) for i in rng_a2.choice(np.arange(15, 340), size=80, replace=False)]
    a_trig, b_mis = ch2id["的"], ch2id["不"]

    buggy_d1_m = torch.tensor([[0, a_trig, t] for t in targets_80], device=m32_gpu.device)
    buggy_d1_u = torch.tensor([[0, b_mis, t] for t in targets_80], device=m32_gpu.device)
    true_d1_m = torch.tensor([[0, a_trig, t, a_trig] for t in targets_80], device=m32_gpu.device)
    true_d1_u = torch.tensor([[0, b_mis, t, a_trig] for t in targets_80], device=m32_gpu.device)
    true_d2_m, true_d2_u = [], []
    for ti, t in enumerate(targets_80):
        fl = [f for f in fillers if f not in (t, a_trig, b_mis)]
        true_d2_m.append([0, a_trig, t, fl[ti % len(fl)], a_trig])
        true_d2_u.append([0, b_mis, t, fl[ti % len(fl)], a_trig])
    true_d2_m = torch.tensor(true_d2_m, device=m32_gpu.device)
    true_d2_u = torch.tensor(true_d2_u, device=m32_gpu.device)

    def pair_copy(xm, xu):
        cm = float(m32_gpu.forward(xm)["p_copy"][:, -1, 2].mean().item())
        cu = float(m32_gpu.forward(xu)["p_copy"][:, -1, 2].mean().item())
        return {"copy_match": round(cm, 5), "copy_mismatch": round(cu, 5), "lift": round(cm / max(cu, 1e-9), 2), "actual_distance": int(xm.shape[1] - 1 - 2)}

    distance_bug_audit = {
        "paper_labeled_d1_ACTUALLY_d0_selfcopy": pair_copy(buggy_d1_m, buggy_d1_u),
        "corrected_TRUE_d1_bigram_match": pair_copy(true_d1_m, true_d1_u),
        "verified_d2_bigram_match": pair_copy(true_d2_m, true_d2_u),
    }

    # Audit Bug 1B: Frequency-tier sweep labeled d=5 is ACTUALLY d=4 AND high_top20 includes a_trigger='的' (id=9)!
    b0 = m32_gpu.W["bias"][0].cpu().numpy()
    order_freq = np.argsort(b0)[::-1]
    tiers_paper = {
        "high_top20": [int(i) for i in order_freq[:20] if int(i) not in (0, 1, 2, 6, 8, 17)],
        "mid_rank150_190": [int(i) for i in order_freq[150:190]],
        "rare_bottom50": [int(i) for i in order_freq[-50:]],
    }
    freq_bug_audit = {}
    for tname, tids in tiers_paper.items():
        # Paper's exact sequence (len=7, idx 6 - idx 2 = d=4!)
        s_paper = [[0, a_trig, tid, 2, fillers[0], fillers[1], a_trig] for tid in tids]
        collisions = [tid for tid in tids if tid in (a_trig, fillers[0], fillers[1])]
        xt_p = torch.tensor(s_paper, device=m32_gpu.device)
        ot_p = m32_gpu.forward(xt_p)
        cp_p = float(ot_p["p_copy"][:, -1, 2].mean().item())
        vp_p = float(ot_p["p_vocab"][:, -1, :].gather(-1, torch.tensor(tids, device=m32_gpu.device).unsqueeze(-1)).mean().item())

        # Corrected TRUE d=5 (len=8, idx 7 - idx 2 = 5) AND collision-free fillers/targets!
        tids_clean = [tid for tid in tids if tid != a_trig]
        s_clean_d5 = []
        for tid in tids_clean:
            fl = [f for f in fillers if f not in (tid, a_trig)]
            s_clean_d5.append([0, a_trig, tid, 2, fl[0], fl[1], fl[2], a_trig])
        xt_c = torch.tensor(s_clean_d5, device=m32_gpu.device)
        ot_c = m32_gpu.forward(xt_c)
        cp_c = float(ot_c["p_copy"][:, -1, 2].mean().item())
        vp_c = float(ot_c["p_vocab"][:, -1, :].gather(-1, torch.tensor(tids_clean, device=m32_gpu.device).unsqueeze(-1)).mean().item())

        freq_bug_audit[tname] = {
            "paper_actual_d4_collisions": collisions,
            "paper_d4_copy": round(cp_p, 5),
            "paper_d4_vocab": round(vp_p, 5),
            "paper_d4_ratio": round(cp_p / vp_p, 2),
            "corrected_true_d5_no_collision_n": len(tids_clean),
            "corrected_true_d5_copy": round(cp_c, 5),
            "corrected_true_d5_vocab": round(vp_c, 5),
            "corrected_true_d5_ratio": round(cp_c / vp_c, 2),
        }

    # ----- 7B. Experiment B: Conditional Punctuation Redundancy + HYDRA SELF-REPAIR vs STATIC CONVEXITY TEST -----
    # Precompute clean activations + 2-fold out-of-sample means (fold 0: 0..499 uses mean of 500..999, vice versa)
    clean_l0h0, clean_l1h0, clean_rms = [], [], []
    for i in range(0, 1000, 250):
        o = m32_gpu.forward(poems_t[i : i + 250], record=True)
        clean_l0h0.append(o["comps"]["L0H0"])
        clean_l1h0.append(o["comps"]["L1H0"])
        clean_rms.append(o["comps"]["rms"])
    clean_l0h0 = torch.cat(clean_l0h0, dim=0)  # [1000, 48, 128]
    clean_l1h0 = torch.cat(clean_l1h0, dim=0)
    clean_rms = torch.cat(clean_rms, dim=0)

    mean_in_l0h0 = clean_l0h0.mean(dim=0)
    mean_in_l1h0 = clean_l1h0.mean(dim=0)
    # Out-of-sample 2-fold means
    mean_oos_l0h0_f0 = clean_l0h0[500:].mean(dim=0)
    mean_oos_l0h0_f1 = clean_l0h0[:500].mean(dim=0)
    mean_oos_l1h0_f0 = clean_l1h0[500:].mean(dim=0)
    mean_oos_l1h0_f1 = clean_l1h0[:500].mean(dim=0)

    def eval_exp_b_mode(mode: str, oos: bool = False) -> dict:
        def run_cfg(off: set[str], freeze_l1h0_clean: bool = False):
            p_sum, p_cnt = 0.0, 0
            l1h0_logit_contribs = []
            for i in range(0, 1000, 250):
                x = poems_t[i : i + 250]
                B = x.shape[0]
                dis, rep = set(), {}
                if mode == "zero":
                    dis = set(off)
                elif mode == "mean":
                    for c in off:
                        if oos:
                            mu = (mean_oos_l0h0_f0 if i < 500 else mean_oos_l0h0_f1) if c == "L0H0" else (mean_oos_l1h0_f0 if i < 500 else mean_oos_l1h0_f1)
                        else:
                            mu = mean_in_l0h0 if c == "L0H0" else mean_in_l1h0
                        rep[c] = mu.unsqueeze(0).expand(B, -1, -1)
                elif mode == "matched_replace":
                    for c in off:
                        src = clean_l0h0[i : i + 250] if c == "L0H0" else clean_l1h0[i : i + 250]
                        rep[c] = torch.roll(src, shifts=1, dims=0)
                if freeze_l1h0_clean:
                    dis.discard("L1H0")
                    rep["L1H0"] = clean_l1h0[i : i + 250]

                o = m32_gpu.forward(x, disable=dis, replace=rep, record=True)
                nll = (-o["log_probs"][:, :-1, :].gather(-1, tgt_all[i : i + 250].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
                pm = pmask_np[i : i + 250]
                p_sum += float((nll * pm).sum())
                p_cnt += int(pm.sum())

                # Exact RMSNorm-scaled logit contribution of L1H0 to the ground-truth punctuation token (and unscaled dot product!)
                inv_rms = 1.0 / o["comps"]["rms"][:, :-1, :]  # [B, 47, 1]
                l1_act = o["comps"]["L1H0"][:, :-1, :]        # [B, 47, 128]
                u_tgt = m32_gpu.unembed[tgt_all[i : i + 250]] # [B, 47, 128]
                # Centered vs mean unembed for logit-difference scale
                u_mean = m32_gpu.unembed.mean(dim=0, keepdim=True)
                l1_logit_scaled = ((l1_act * inv_rms) * (u_tgt - u_mean)).sum(dim=-1).cpu().numpy()
                l1_logit_raw = (l1_act * (u_tgt - u_mean)).sum(dim=-1).cpu().numpy()
                l1h0_logit_contribs.append((l1_logit_scaled[pm], l1_logit_raw[pm]))

            scaled_all = np.concatenate([a for a, _ in l1h0_logit_contribs])
            raw_all = np.concatenate([b for _, b in l1h0_logit_contribs])
            return p_sum / p_cnt, float(scaled_all.mean()), float(raw_all.mean())

        nn, l1_sc_nn, l1_raw_nn = run_cfg(set())
        fo, l1_sc_fo, l1_raw_fo = run_cfg({"L0H0"})
        fo_frozen, _, _ = run_cfg({"L0H0"}, freeze_l1h0_clean=True)
        of, _, _ = run_cfg({"L1H0"})
        oo, _, _ = run_cfg({"L0H0", "L1H0"})

        dmg_on = of - nn
        dmg_off = oo - fo
        sup_actual = dmg_off - dmg_on
        # If L1H0 is FROZEN at its clean output (zero adaptation possible!), what is super-additivity?
        # Static (no-adaptation) damage of removing L1H0 when L0H0 is off = oo - fo_frozen
        sup_static_frozen = (oo - fo_frozen) - dmg_on
        # True adaptive Hydra compensation = fo_frozen - fo (how much L1H0's adaptation REDUCES NLL when L0H0 is ablated!)
        hydra_adaptive_gain = fo_frozen - fo

        return {
            "on_on": round(nn, 4),
            "off_on_actual": round(fo, 4),
            "off_on_L1H0_frozen_clean": round(fo_frozen, 4),
            "on_off": round(of, 4),
            "off_off": round(oo, 4),
            "L1H0_dmg_L0H0_ON": round(dmg_on, 4),
            "L1H0_dmg_L0H0_OFF": round(dmg_off, 4),
            "total_superadditivity": round(sup_actual, 4),
            "static_superadditivity_with_L1H0_frozen": round(sup_static_frozen, 4),
            "true_hydra_adaptive_nll_savings": round(hydra_adaptive_gain, 4),
            "hydra_adaptive_fraction_of_superadditivity": round(hydra_adaptive_gain / max(abs(sup_actual), 1e-9), 4),
            "L1H0_punct_logit_scaled_baseline": round(l1_sc_nn, 4),
            "L1H0_punct_logit_scaled_when_L0H0_off": round(l1_sc_fo, 4),
            "L1H0_punct_logit_scaled_delta": round(l1_sc_fo - l1_sc_nn, 4),
            "L1H0_punct_logit_unscaled_baseline": round(l1_raw_nn, 4),
            "L1H0_punct_logit_unscaled_when_L0H0_off": round(l1_raw_fo, 4),
            "L1H0_punct_logit_unscaled_delta": round(l1_raw_fo - l1_raw_nn, 4),
        }

    exp_b_audit = {
        "zero": eval_exp_b_mode("zero", oos=False),
        "mean_insample": eval_exp_b_mode("mean", oos=False),
        "mean_oos_2fold": eval_exp_b_mode("mean", oos=True),
        "matched_replace": eval_exp_b_mode("matched_replace", oos=False),
    }

    # ----- 7C. Experiment C: L1H1 generation diversity independent reproduction -----
    g_mean_l1h1 = clean_l1h0  # placeholder removed below
    # Compute global mean of L1H1 cleanly
    l1h1_sum = torch.zeros((48, 128), dtype=torch.float32, device=m32_gpu.device)
    for i in range(0, 1000, 250):
        l1h1_sum += m32_gpu.forward(poems_t[i : i + 250], record=True)["comps"]["L1H1"].sum(dim=0)
    l1h1_gmean = (l1h1_sum / 1000.0).mean(dim=0, keepdim=True).unsqueeze(0)

    def gen_c(disable=None, rep_vec=None):
        g = torch.Generator(device=m32_gpu.device).manual_seed(20000)
        ids = torch.zeros((1000, 1), dtype=torch.long, device=m32_gpu.device)
        ents = []
        for _ in range(47):
            rep = {"L1H1": rep_vec.expand(1000, ids.shape[1], -1)} if rep_vec is not None else None
            lp = m32_gpu.forward(ids, disable=disable, replace=rep)["log_probs"][:, -1, :].clone()
            p = lp.exp()
            ents.append((-(p * (lp / math.log(2.0))).sum(dim=-1)).cpu().numpy())
            lp[:, 1] = float("-inf")
            nxt = torch.multinomial((lp / 0.85).softmax(dim=-1), 1, generator=g)
            ids = torch.cat([ids, nxt], dim=1)
        arr = ids.cpu().numpy()
        d1 = [len(set(r[1:].tolist())) / 47.0 for r in arr]
        d2 = [len(set(zip(r[1:-1], r[2:]))) / 46.0 for r in arr]
        return {"d1": round(float(np.mean(d1)), 4), "d2": round(float(np.mean(d2)), 4), "ent": round(float(np.mean(ents)), 4)}

    exp_c_audit = {
        "baseline": gen_c(),
        "L1H1_zero": gen_c(disable={"L1H1"}),
        "L1H1_mean": gen_c(rep_vec=l1h1_gmean),
    }

    # ----- 7D. Activation Patching Pseudoreplication Audit + Confound-Free Order Sensitivity Test -----
    # Reconstruct exact order_sensitivity prompts from phase5/6a and count UNIQUE pairs!
    nouns_ord = [ch2id[c] for c in "月花風雪夢歌夜春玉影" if c in ch2id]
    c_o, k_o, t_o = [], [], []
    for idx in range(400):
        n_id = nouns_ord[idx % len(nouns_ord)]
        a1, a2 = (ch2id["去"], ch2id["年"]) if idx % 2 == 0 else (ch2id["今"], ch2id["夜"])
        c_o.append((0, a1, a2, ch2id["的"], n_id))
        k_o.append((0, ch2id["的"], a1, n_id, a2))
        t_o.append(2)
    unique_pairs = list(dict.fromkeys(zip(c_o, k_o)))
    # Evaluate on the 10 unique pairs alone!
    u_cl = torch.tensor([p[0] for p in unique_pairs], dtype=torch.long, device=m32_gpu.device)
    u_cr = torch.tensor([p[1] for p in unique_pairs], dtype=torch.long, device=m32_gpu.device)
    u_tgt = torch.full((len(unique_pairs),), 2, dtype=torch.long, device=m32_gpu.device)
    ocl = m32_gpu.forward(u_cl, record=True)
    ocr = m32_gpu.forward(u_cr, record=True)
    lp_cl = ocl["log_probs"][:, -1, 2]
    lp_cr = ocr["log_probs"][:, -1, 2]
    gaps_10 = (lp_cl - lp_cr).cpu().numpy()

    dedup_order = {}
    for cname in COMP_NAMES:
        pf = m32_gpu.forward(u_cr, replace={cname: ocl["comps"][cname]})
        pr = m32_gpu.forward(u_cl, replace={cname: ocr["comps"][cname]})
        dfwd = (pf["log_probs"][:, -1, 2] - lp_cr).cpu().numpy()
        drev = (lp_cl - pr["log_probs"][:, -1, 2]).cpu().numpy()
        _, p_w10 = stats.wilcoxon(dfwd) if np.any(dfwd != 0) else (0.0, 1.0)
        dedup_order[cname] = {
            "fwd_mean_10unique": round(float(dfwd.mean()), 4),
            "rev_mean_10unique": round(float(drev.mean()), 4),
            "wilcoxon_p_vs_0_on_n10": round(float(p_w10), 5),
        }

    # Confound-FREE Order Sensitivity Test:
    # Take 200 distinct real poem prefixes of length 10 where target is next token (non-punct or all),
    # keep pos 0 ('~') AND the LAST token pos 9 IDENTICAL, and permute ONLY the middle tokens [1..8]!
    rng_cf = np.random.default_rng(77002)
    cf_cl, cf_cr, cf_tgt = [], [], []
    for pi in range(200):
        seq = poems[pi][:11]
        cl = list(seq[:10])
        mid = list(cl[1:9])
        rng_cf.shuffle(mid)
        if mid == cl[1:9]:
            mid = mid[::-1]
        cr = [cl[0]] + mid + [cl[9]]  # LAST TOKEN IDENTICAL!
        cf_cl.append(cl)
        cf_cr.append(cr)
        cf_tgt.append(seq[10])
    cf_cl_t = torch.tensor(cf_cl, dtype=torch.long, device=m32_gpu.device)
    cf_cr_t = torch.tensor(cf_cr, dtype=torch.long, device=m32_gpu.device)
    cf_tgt_t = torch.tensor(cf_tgt, dtype=torch.long, device=m32_gpu.device)
    o_cf_cl = m32_gpu.forward(cf_cl_t, record=True)
    o_cf_cr = m32_gpu.forward(cf_cr_t, record=True)
    cf_lp_cl = o_cf_cl["log_probs"][:, -1, :].gather(-1, cf_tgt_t.unsqueeze(-1)).squeeze(-1)
    cf_lp_cr = o_cf_cr["log_probs"][:, -1, :].gather(-1, cf_tgt_t.unsqueeze(-1)).squeeze(-1)
    cf_gap = (cf_lp_cl - cf_lp_cr).cpu().numpy()

    confound_free_order = {"n_unique_poems": 200, "mean_clean_minus_scrambled_gap": round(float(cf_gap.mean()), 4), "components": {}}
    for cname in COMP_NAMES:
        pf = m32_gpu.forward(cf_cr_t, replace={cname: o_cf_cl["comps"][cname]})
        pr = m32_gpu.forward(cf_cl_t, replace={cname: o_cf_cr["comps"][cname]})
        dfwd = (pf["log_probs"][:, -1, :].gather(-1, cf_tgt_t.unsqueeze(-1)).squeeze(-1) - cf_lp_cr).cpu().numpy()
        drev = (cf_lp_cl - pr["log_probs"][:, -1, :].gather(-1, cf_tgt_t.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        confound_free_order["components"][cname] = {
            "fwd_delta_logp": round(float(dfwd.mean()), 4),
            "rev_delta_logp": round(float(drev.mean()), 4),
        }

    return {
        "exp_a_split_key": exp_a_check,
        "bug_1a_distance_d0_vs_d1": distance_bug_audit,
        "bug_1b_freq_tier_d4_vs_d5": freq_bug_audit,
        "exp_b_hydra_vs_static_convexity": exp_b_audit,
        "exp_c_l1h1_diversity": exp_c_audit,
        "patching_order_sensitivity_pseudoreplication": {
            "reported_n": 400,
            "actual_unique_clean_corrupt_pairs": len(unique_pairs),
            "duplication_factor": 400 // len(unique_pairs),
            "unique_pair_gaps": [round(float(x), 4) for x in gaps_10],
            "n_unique_gt_0.1": int(np.sum(gaps_10 > 0.1)),
            "n_unique_gt_0.5": int(np.sum(gaps_10 > 0.5)),
            "n_unique_gt_1.0": int(np.sum(gaps_10 > 1.0)),
            "dedup_n10_results": dedup_order,
        },
        "confound_free_order_sensitivity_fixed_last_token": confound_free_order,
    }


# =============================================================================
# CHECK 8: EXPERIMENT D (EXTERNAL POETRY) — PADDING CONTAMINATION, S->T MAP BUGS,
#          PUNCT MASK MISMATCH, CROSS-FITTED UNPADDED SHAPLEY & TANG SHAPLEY
# =============================================================================

def audit_check8_external_poetry(m32_gpu: IndependentTorchDaughter, poems_t: torch.Tensor) -> dict:
    data_dir = PAPER_DIR / "data" / "external_poetry"
    ch2id = m32_gpu.ch2id
    vocab_set = set(m32_gpu.vocab)

    # 1. Audit SIMP_TO_TRAD_DAUGHTER source code for duplicate keys & bad mappings
    src_6c = (PAPER_DIR / "src" / "phase6c_cdn_and_external_corpus.py").read_text(encoding="utf-8")
    dict_block = src_6c.split("SIMP_TO_TRAD_DAUGHTER = {")[1].split("\n}")[0]
    kv_pairs = re.findall(r'"([^"]+)"\s*:\s*"([^"]+)"', dict_block)
    key_counts = Counter(k for k, _ in kv_pairs)
    dup_keys = {k: [v for kk, v in kv_pairs if kk == k] for k, c in key_counts.items() if c > 1}
    final_map = dict(kv_pairs)
    not_in_vocab_targets = sum(1 for k, v in final_map.items() if v not in vocab_set)
    identity_entries = sum(1 for k, v in final_map.items() if k == v)
    # Check specific destructive collisions where source char is ALREADY in vocab (or ambiguous)
    both_src_and_dst_in_vocab = [(k, v) for k, v in final_map.items() if k != v and k in vocab_set and v in vocab_set]

    # 2. Independently load local external poetry JSONs
    tang = (
        json.loads((data_dir / "tang300.json").read_text(encoding="utf-8"))
        + json.loads((data_dir / "poet_tang_0.json").read_text(encoding="utf-8"))
        + json.loads((data_dir / "poet_tang_1000.json").read_text(encoding="utf-8"))
    )
    song = (
        json.loads((data_dir / "song300.json").read_text(encoding="utf-8"))
        + json.loads((data_dir / "ci_song_0.json").read_text(encoding="utf-8"))
    )
    huajian = []
    for j in range(1, 6):
        huajian.extend(json.loads((data_dir / f"huajianji_{j}.json").read_text(encoding="utf-8")))
    yuanqu = json.loads((data_dir / "yuanqu.json").read_text(encoding="utf-8"))[:1500]

    # Count how many times bad mappings like 里->裡, 发->髮, 余->餘 fire in Song/Huajian/Yuanqu!
    bad_map_hits = Counter()
    for items in (song, huajian, yuanqu):
        for it in items:
            txt = "\n".join(it.get("paragraphs", [])).strip()[:120]
            for ch in ("里", "发", "余"):
                bad_map_hits[ch] += txt.count(ch)

    # Reconstruct exact eligible list & 400-poem eval set as in phase6c
    raw_corpora = [
        ("classical_tang_native_trad", tang, False),
        ("romantic_song_ci_trad_mapped", song, True),
        ("romantic_huajianji_trad_mapped", huajian, True),
        ("vernacular_yuanqu_trad_mapped", yuanqu, True),
    ]
    eligible = []
    eligible_tang = []
    for cname, items, do_conv in raw_corpora:
        for it in items:
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = "\n".join(paras).strip()
            if do_conv:
                txt = "".join(final_map.get(c, c) for c in txt)
            if len(txt) < 16:
                continue
            txt_c = txt[:120]
            ids = [0] + [ch2id.get(c, 1) for c in txt_c]
            cov = sum(1 for tid in ids[1:] if tid != 1) / len(txt_c)
            if cov >= 0.50:
                eligible.append((cname, ids))
                if not do_conv:
                    eligible_tang.append(ids)

    rng_ext = np.random.default_rng(10950)
    sel_all = [(g, s[:48]) for g, s in eligible if len(s) >= 24]
    rng_ext.shuffle(sel_all)
    sel_eval = sel_all[:400]
    N_ext, T_max = len(sel_eval), 48
    ext_ids = np.zeros((N_ext, T_max), dtype=np.int64)
    ext_len = np.zeros(N_ext, dtype=np.int64)
    ext_valid_pos = np.zeros((N_ext, T_max), dtype=bool)
    ext_valid_tgt = np.zeros((N_ext, T_max - 1), dtype=bool)
    ext_punct_4 = np.zeros((N_ext, T_max - 1), dtype=bool)
    ext_punct_6 = np.zeros((N_ext, T_max - 1), dtype=bool)
    ext_copy_tgt = np.zeros((N_ext, T_max - 1), dtype=bool)
    for i, (_, s) in enumerate(sel_eval):
        L = len(s)
        ext_len[i] = L
        ext_ids[i, :L] = s
        ext_valid_pos[i, :L] = True
        for t in range(L - 1):
            tgt = s[t + 1]
            if tgt != 1:
                ext_valid_tgt[i, t] = True
                if tgt in (2, 8, 18, 90):
                    ext_punct_4[i, t] = True
                if tgt in (2, 8, 18, 90, 6, 17):
                    ext_punct_6[i, t] = True
                if tgt in s[: t + 1]:
                    ext_copy_tgt[i, t] = True

    n_padded_poems = int(np.sum(ext_len < 48))
    padded_pos_fraction = float(1.0 - ext_valid_pos.mean())

    ext_t = torch.tensor(ext_ids, dtype=torch.long, device=m32_gpu.device)
    ext_tgt = ext_t[:, 1:]
    base_out = m32_gpu.forward(ext_t, record=True)

    # Compare Paper's PADDED IN-SAMPLE global means vs UNPADDED OUT-OF-SAMPLE (2-fold cross-fit) global means!
    padded_insample_means = {k: base_out["comps"][k].mean(dim=(0, 1), keepdim=True) for k in COMP_NAMES if k != "Pointer"}
    valid_pos_t = torch.tensor(ext_valid_pos, dtype=torch.bool, device=m32_gpu.device)
    unpadded_f0_means = {k: base_out["comps"][k][200:][valid_pos_t[200:]].mean(dim=0, keepdim=True).unsqueeze(0) for k in COMP_NAMES if k != "Pointer"}
    unpadded_f1_means = {k: base_out["comps"][k][:200][valid_pos_t[:200]].mean(dim=0, keepdim=True).unsqueeze(0) for k in COMP_NAMES if k != "Pointer"}

    W_phi, W_int, pairs = build_shapley_mats(7)

    def run_ext_shapley(mode: str) -> dict:
        s_all = np.zeros(128, dtype=np.float64)
        s_pnc = np.zeros(128, dtype=np.float64)
        s_cpy = np.zeros(128, dtype=np.float64)
        c_all, c_pnc, c_cpy = ext_valid_tgt.sum(), ext_punct_4.sum(), ext_copy_tgt.sum()
        for mask in range(128):
            off = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
            if mode == "zero":
                o = m32_gpu.forward(ext_t, disable=off)
                nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
            elif mode == "mean_paper_padded_insample":
                dis = {"Pointer"} if "Pointer" in off else set()
                rep = {c: padded_insample_means[c].expand(N_ext, T_max, -1) for c in off if c != "Pointer"}
                o = m32_gpu.forward(ext_t, disable=dis, replace=rep)
                nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
            elif mode == "mean_clean_unpadded_oos_2fold":
                dis = {"Pointer"} if "Pointer" in off else set()
                rep0 = {c: unpadded_f0_means[c].expand(200, T_max, -1) for c in off if c != "Pointer"}
                rep1 = {c: unpadded_f1_means[c].expand(200, T_max, -1) for c in off if c != "Pointer"}
                o0 = m32_gpu.forward(ext_t[:200], disable=dis, replace=rep0)
                o1 = m32_gpu.forward(ext_t[200:], disable=dis, replace=rep1)
                nll0 = (-o0["log_probs"][:, :-1, :].gather(-1, ext_tgt[:200].unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                nll1 = (-o1["log_probs"][:, :-1, :].gather(-1, ext_tgt[200:].unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
                nll = np.concatenate([nll0, nll1], axis=0)
            s_all[mask] = -(nll * ext_valid_tgt).sum() / c_all
            s_pnc[mask] = -(nll * ext_punct_4).sum() / c_pnc
            s_cpy[mask] = -(nll * ext_copy_tgt).sum() / c_cpy
        return {
            "ext_poem": {COMP_NAMES[i]: round(float((W_phi @ s_all)[i]), 4) for i in range(7)},
            "ext_punct": {COMP_NAMES[i]: round(float((W_phi @ s_pnc)[i]), 4) for i in range(7)},
            "ext_copy": {COMP_NAMES[i]: round(float((W_phi @ s_cpy)[i]), 4) for i in range(7)},
            "punct_L0H0_L1H0_int": round(float((W_int @ s_pnc)[pairs.index((0, 2))]), 4),
        }

    # Check Punctuation Mask Mismatch in Descriptor vs Word Ablation (4-token vs 6-token mask on BOTH Generated & External!)
    gen_tgt = poems_t[:, 1:]
    gen_p4 = ((gen_tgt == 2) | (gen_tgt == 8) | (gen_tgt == 18) | (gen_tgt == 90)).cpu().numpy()
    gen_p6 = ((gen_tgt == 2) | (gen_tgt == 8) | (gen_tgt == 18) | (gen_tgt == 90) | (gen_tgt == 6) | (gen_tgt == 17)).cpu().numpy()

    def desc_word_split(x_t: torch.Tensor, mask4: np.ndarray, mask6: np.ndarray, valid_mask: np.ndarray | None) -> dict:
        tgt_l = x_t[:, 1:]
        res = {}
        for mode, em, um in [
            ("baseline", m32_gpu.embed, m32_gpu.unembed),
            ("no_both_desc", m32_gpu.in_word, m32_gpu.out_word),
            ("no_input_desc", m32_gpu.in_word, m32_gpu.unembed),
            ("no_output_desc", m32_gpu.embed, m32_gpu.out_word),
            ("no_both_word", m32_gpu.in_desc, m32_gpu.out_desc),
        ]:
            nlls = []
            for i in range(0, x_t.shape[0], 250):
                o = m32_gpu.forward(x_t[i : i + 250], embed_override=em, unembed_override=um)
                nlls.append((-o["log_probs"][:, :-1, :].gather(-1, tgt_l[i : i + 250].unsqueeze(-1)).squeeze(-1)).cpu().numpy())
            nll = np.concatenate(nlls, axis=0)
            all_v = float((nll * valid_mask).sum() / valid_mask.sum()) if valid_mask is not None else float(nll.mean())
            p4_v = float((nll * mask4).sum() / mask4.sum())
            p6_v = float((nll * mask6).sum() / mask6.sum())
            res[mode] = {"all": all_v, "p4": p4_v, "p6": p6_v}
        base = res["baseline"]
        return {
            m: {
                "delta_all": round(v["all"] - base["all"], 4),
                "delta_punct_4tok": round(v["p4"] - base["p4"], 4),
                "delta_punct_6tok": round(v["p6"] - base["p6"], 4),
            }
            for m, v in res.items() if m != "baseline"
        }

    # Native Zero-Conversion Tang check: compute BOTH single ablation AND exact Mean/Zero Shapley on n=200!
    n_tang = min(200, len(eligible_tang))
    t_ids = np.zeros((n_tang, T_max), dtype=np.int64)
    t_val = np.zeros((n_tang, T_max - 1), dtype=bool)
    t_pos = np.zeros((n_tang, T_max), dtype=bool)
    for i, s in enumerate(eligible_tang[:n_tang]):
        sc = s[:T_max]
        t_ids[i, : len(sc)] = sc
        t_pos[i, : len(sc)] = True
        for t in range(len(sc) - 1):
            if sc[t + 1] != 1:
                t_val[i, t] = True
    tt = torch.tensor(t_ids, dtype=torch.long, device=m32_gpu.device)
    tt_tgt = tt[:, 1:]
    ob_t = m32_gpu.forward(tt, record=True)
    onp_t = m32_gpu.forward(tt, disable={"Pointer"})
    nb_t = (-ob_t["log_probs"][:, :-1, :].gather(-1, tt_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
    nnp_t = (-onp_t["log_probs"][:, :-1, :].gather(-1, tt_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
    tang_delta_noptr = float((nnp_t * t_val).sum() / t_val.sum() - (nb_t * t_val).sum() / t_val.sum())

    # Exact Mean Shapley on native Tang (unpadded!)
    t_pos_t = torch.tensor(t_pos, dtype=torch.bool, device=m32_gpu.device)
    t_means = {k: ob_t["comps"][k][t_pos_t].mean(dim=0, keepdim=True).unsqueeze(0) for k in COMP_NAMES if k != "Pointer"}
    s_tang_m = np.zeros(128, dtype=np.float64)
    for mask in range(128):
        off = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
        dis = {"Pointer"} if "Pointer" in off else set()
        rep = {c: t_means[c].expand(n_tang, T_max, -1) for c in off if c != "Pointer"}
        o = m32_gpu.forward(tt, disable=dis, replace=rep)
        nll = (-o["log_probs"][:, :-1, :].gather(-1, tt_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
        s_tang_m[mask] = -(nll * t_val).sum() / t_val.sum()
    tang_mean_shapley = {COMP_NAMES[i]: round(float((W_phi @ s_tang_m)[i]), 4) for i in range(7)}

    # Check genres in tang300/poet_tang_0/1000 (confirm NOT exclusively lüshi!)
    tang_lengths = Counter(len("".join(it.get("paragraphs", []))) for it in tang)
    # Typical 5-char lüshi has 8*5 + 8 punct = 48 chars; 7-char lüshi has 8*7 + 8 = 64 chars
    non_lushi_count = sum(v for k, v in tang_lengths.items() if k not in (48, 64))

    return {
        "s2t_map_audit": {
            "total_literal_entries": len(kv_pairs),
            "unique_keys": len(final_map),
            "duplicate_keys_in_source": dup_keys,
            "identity_mappings_count": identity_entries,
            "targets_not_in_daughter_384_vocab": not_in_vocab_targets,
            "destructive_both_in_vocab_mappings": both_src_and_dst_in_vocab,
            "bad_map_occurrences_in_song_huajian_yuanqu": dict(bad_map_hits),
        },
        "padding_contamination_audit": {
            "n_poems_shorter_than_48": n_padded_poems,
            "padded_zero_position_fraction": round(padded_pos_fraction, 4),
        },
        "ext_shapley_comparison": {
            "zero": run_ext_shapley("zero"),
            "mean_paper_padded_insample": run_ext_shapley("mean_paper_padded_insample"),
            "mean_clean_unpadded_oos_2fold": run_ext_shapley("mean_clean_unpadded_oos_2fold"),
        },
        "punct_mask_4tok_vs_6tok_desc_word": {
            "generated_1000": desc_word_split(poems_t, gen_p4, gen_p6, None),
            "external_400": desc_word_split(ext_t, ext_punct_4, ext_punct_6, ext_valid_tgt),
        },
        "native_tang_audit": {
            "n_poems": n_tang,
            "single_zero_ablation_delta_no_pointer": round(tang_delta_noptr, 4),
            "exact_mean_shapley_native_tang": tang_mean_shapley,
            "total_tang_scanned": len(tang),
            "tang_poems_not_standard_lushi_len_48_or_64": non_lushi_count,
            "frac_non_lushi": round(non_lushi_count / len(tang), 4),
        },
    }


# =============================================================================
# MAIN
# =============================================================================

def select_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b >= 2 * (1024 ** 3):
                _ = torch.empty(1, device="cuda")
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def main() -> None:
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"Using compute device: {device}")
    raw_w, cfg, vocab = load_raw_checkpoint()

    m64_cpu = IndependentTorchDaughter(raw_w, cfg, vocab, torch.device("cpu"), torch.float64)
    m32_gpu = IndependentTorchDaughter(raw_w, cfg, vocab, device, torch.float32)

    poems = json.loads((PAPER_DIR / "results" / "heldout_poems_1000.json").read_text(encoding="utf-8"))
    poems_t = torch.tensor(poems, dtype=torch.long, device=device)

    print("[1/8] Auditing live CDN provenance & tensor partition...")
    c1 = audit_check1_cdn(raw_w, cfg, vocab)

    print("[2/8] Auditing numerical equivalence & TRUE 48-token JS/CDN greedy rollouts...")
    c2 = audit_check2_equivalence(raw_w, cfg, vocab, m64_cpu)

    print("[3/8] Auditing frozen bias integer reconstruction, strict ULP & Laplace +1 (1,689 excerpts)...")
    c3 = audit_check3_bias(raw_w, vocab)

    print("[4/8] Auditing logarithmic position.{0,1,2} extrapolation & behavioral variants...")
    c4 = audit_check4_positional(raw_w, m32_gpu, poems_t)

    print("[5/8] Auditing factored geometry probes (outside-CV leakage vs strict inside-CV) & V3 BH-FDR...")
    c5 = audit_check5_geometry_probes(raw_w, m32_gpu)

    print("[6/8] Auditing exact 2^7=128 Shapley (in-sample vs OOS means & Pointer baseline asymmetry)...")
    c6 = audit_check6_shapley(m32_gpu, poems_t)

    print("[7/8] Auditing Exp A (d=0/d=1 & d=4/d=5 bugs), Exp B (Hydra vs static convexity), Exp C & Patching pseudoreplication...")
    c7 = audit_check7_abc_and_patching(m32_gpu, poems, poems_t)

    print("[8/8] Auditing Exp D (external poetry S->T bugs, padding contamination, punct mask mismatch, Tang Shapley)...")
    c8 = audit_check8_external_poetry(m32_gpu, poems_t)

    out = {
        "audit_elapsed_sec": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "check1_cdn_provenance": c1,
        "check2_numerical_equivalence": c2,
        "check3_bias_reconstruction": c3,
        "check4_positional_curves": c4,
        "check5_geometry_probes": c5,
        "check6_shapley_lattice": c6,
        "check7_abc_and_patching": c7,
        "check8_external_poetry": c8,
    }
    out_path = AUDIT_DIR / "ws1_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAudit complete in {out['audit_elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
