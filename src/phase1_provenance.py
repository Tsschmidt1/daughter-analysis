#!/usr/bin/env python3
"""Phase 1 — Provenance Verification & Exhaustive JS vs. PyTorch Forward-Pass Equivalence (RQ1)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
NODE_BIN = __import__("paths").NODE_BIN
JS_REF = ROOT / "src" / "daughter_js_ref.mjs"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402


def verify_tensors() -> dict:
    cfg_raw = json.loads((SEED_DIR / "config.json").read_text(encoding="utf-8"))
    cfg, vocab = cfg_raw["config"], cfg_raw["vocab"]
    tensors_info = {}
    total_vals = 0
    frozen_names = {"bias", "descriptors", "position.0", "position.1", "position.2"}
    frozen_vals = 0
    trainable_vals = 0
    nan_count = 0
    inf_count = 0

    with safe_open(str(SEED_DIR / "model.safetensors"), framework="pt") as f:
        meta = f.metadata() or {}
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            n = int(t.numel())
            total_vals += n
            if k in frozen_names:
                frozen_vals += n
            else:
                trainable_vals += n
            nan_count += int(torch.isnan(t).sum().item())
            inf_count += int(torch.isinf(t).sum().item())
            tensors_info[k] = {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "numel": n,
                "min": round(float(t.min().item()), 6),
                "max": round(float(t.max().item()), 6),
                "std": round(float(t.std().item()), 6),
                "group": "frozen_buffer" if k in frozen_names else "trainable",
            }

    return {
        "metadata": meta,
        "config": cfg,
        "vocab_len": len(vocab),
        "vocab_unique": len(set(vocab)),
        "num_tensors": len(tensors_info),
        "total_values": total_vals,
        "trainable_values": trainable_vals,
        "frozen_values": frozen_vals,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "tensors": tensors_info,
    }


def eval_batch_gpu(m32, m64, seqs: list[list[int]], device: torch.device, batch_size: int = 512) -> dict:
    """Compare PyTorch fp32 (CUDA) vs. PyTorch fp64 (CUDA) across large batches (grouped by length)."""
    by_len: dict[int, list[list[int]]] = {}
    for s in seqs:
        by_len.setdefault(len(s), []).append(s)

    max_lp_diff = 0.0
    sum_lp_diff = 0.0
    max_kl = 0.0
    sum_kl = 0.0
    top1_eq = 0
    top5_eq = 0
    max_copy_diff = 0.0
    n_tot = 0

    with torch.no_grad():
        for length, group in by_len.items():
            for i in range(0, len(group), batch_size):
                chunk = group[i : i + batch_size]
                ids = torch.tensor(chunk, dtype=torch.long, device=device)
                c32, c64 = {}, {}
                lp32 = m32.forward(ids, cache=c32)[:, -1, :].double()
                lp64 = m64.forward(ids, cache=c64)[:, -1, :]
                diff = (lp32 - lp64).abs()
                max_lp_diff = max(max_lp_diff, float(diff.max().item()))
                sum_lp_diff += float(diff.mean(dim=-1).sum().item())

                p64 = lp64.exp()
                kl = (p64 * (lp64 - lp32)).sum(dim=-1).clamp(min=0.0)
                max_kl = max(max_kl, float(kl.max().item()))
                sum_kl += float(kl.sum().item())

                top1_eq += int((lp32.argmax(-1) == lp64.argmax(-1)).sum().item())
                t5_32 = torch.topk(lp32, 5, dim=-1).indices
                t5_64 = torch.topk(lp64, 5, dim=-1).indices
                top5_eq += int((t5_32 == t5_64).all(dim=-1).sum().item())

                cm32 = c32["copy"][:, -1, :].sum(dim=-1).double()
                cm64 = c64["copy"][:, -1, :].sum(dim=-1)
                max_copy_diff = max(max_copy_diff, float((cm32 - cm64).abs().max().item()))
                n_tot += len(chunk)

    return {
        "n": n_tot,
        "max_abs_logprob_diff": max_lp_diff,
        "mean_abs_logprob_diff": sum_lp_diff / max(1, n_tot),
        "max_kl_div": max_kl,
        "mean_kl_div": sum_kl / max(1, n_tot),
        "top1_agreement": top1_eq / max(1, n_tot),
        "top5_exact_agreement": top5_eq / max(1, n_tot),
        "max_copy_mass_diff": max_copy_diff,
    }


def eval_js_vs_py(m64_cpu, prompts: list[list[int]]) -> dict:
    """Compare independent Node.js Float64 implementation directly against PyTorch Float64."""
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "prompts.json"
        p_out = Path(td) / "out.json"
        p_in.write_text(json.dumps(prompts), encoding="utf-8")
        subprocess.check_call([str(NODE_BIN), str(JS_REF), str(SEED_DIR), str(p_in), str(p_out)])
        js_res = json.loads(p_out.read_text(encoding="utf-8"))

    max_diff = 0.0
    sum_diff = 0.0
    max_kl = 0.0
    sum_kl = 0.0
    max_cp_diff = 0.0
    top1_eq = 0
    top5_eq = 0

    with torch.no_grad():
        for ids_list, jr in zip(prompts, js_res):
            ids = torch.tensor([ids_list], dtype=torch.long)
            c64 = {}
            lp_py = m64_cpu.forward(ids, cache=c64)[0, -1].numpy()
            cp_py = float(c64["copy"][0, -1].sum().item())
            lp_js = np.asarray(jr["logProbs"], dtype=np.float64)
            cp_js = float(jr["copyMass"])

            d = np.abs(lp_py - lp_js)
            max_diff = max(max_diff, float(d.max()))
            sum_diff += float(d.mean())
            p_py = np.exp(lp_py)
            kl = float(max(0.0, np.sum(p_py * (lp_py - lp_js))))
            max_kl = max(max_kl, kl)
            sum_kl += kl
            max_cp_diff = max(max_cp_diff, abs(cp_py - cp_js))
            if int(np.argmax(lp_py)) == int(np.argmax(lp_js)):
                top1_eq += 1
            if np.array_equal(np.argsort(lp_py)[::-1][:5], np.argsort(lp_js)[::-1][:5]):
                top5_eq += 1

    n = len(prompts)
    return {
        "n": n,
        "max_abs_logprob_diff": max_diff,
        "mean_abs_logprob_diff": sum_diff / max(1, n),
        "max_kl_div": max_kl,
        "mean_kl_div": sum_kl / max(1, n),
        "top1_agreement": top1_eq / max(1, n),
        "top5_exact_agreement": top5_eq / max(1, n),
        "max_copy_mass_diff": max_cp_diff,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1.1 Verifying checkpoint tensors...")
    tensor_report = verify_tensors()

    # Load PyTorch reference models (strictly read-only, moving copies to GPU)
    m64_cpu = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float64)
    m32_gpu = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float32)
    m64_gpu = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float64)
    for m in (m32_gpu, m64_gpu):
        m.W = {k: v.to(device) for k, v in m.W.items()}
        m.embed = m.embed.to(device)
        m.unembed = m.unembed.to(device)

    rng = np.random.default_rng(10001)  # Held-out validation seed >= 10000

    # Standardized Phase 1 test suites
    s_1char = [[i] for i in range(384)]
    s_2char = [[i, j] for i in range(384) for j in range(384)]  # all 147,456!
    s_rand = [[0] + rng.integers(0, 384, size=int(rng.integers(2, 64))).tolist() for _ in range(10_000)]
    s_rep = []
    for _ in range(1_000):
        motif = rng.integers(2, 384, size=int(rng.integers(2, 6))).tolist()
        rep = ([0] + motif * 16)[: int(rng.integers(12, 80))]
        s_rep.append(rep)
    s_maxlen = [[0] + rng.integers(0, 384, size=127).tolist() for _ in range(1_000)]

    # Reuse immutable held-out poems fixture if present (device-independent reproducibility);
    # pass --regenerate-poems explicitly to resample on current device.
    poems_fixture = RESULTS_DIR / "heldout_poems_1000.json"
    if poems_fixture.exists() and "--regenerate-poems" not in sys.argv:
        print(f"Loading immutable held-out evaluation fixture: {poems_fixture.name}")
        s_poems = json.loads(poems_fixture.read_text(encoding="utf-8"))
    else:
        print("Generating 1,000 held-out validation poems (seed=10002)...")
        poems_gpu_rng = torch.Generator(device=device).manual_seed(10002)
        batch_poems = torch.zeros((1000, 1), dtype=torch.long, device=device)
        with torch.no_grad():
            for _ in range(47):
                lp = m32_gpu.forward(batch_poems)[:, -1, :]
                lp[:, 1] = float("-inf")
                probs = (lp / 0.85).softmax(dim=-1)
                nxt = torch.multinomial(probs, 1, generator=poems_gpu_rng)
                batch_poems = torch.cat([batch_poems, nxt], dim=1)
        s_poems = batch_poems.cpu().tolist()
        poems_fixture.write_text(json.dumps(s_poems), encoding="utf-8")

    print("1.2 Running exhaustive PyTorch fp32 vs fp64 GPU equivalence...")
    fp32_vs_fp64 = {
        "single_char_384": eval_batch_gpu(m32_gpu, m64_gpu, s_1char, device),
        "two_char_147456": eval_batch_gpu(m32_gpu, m64_gpu, s_2char, device, batch_size=2048),
        "random_varlen_10000": eval_batch_gpu(m32_gpu, m64_gpu, s_rand, device, batch_size=512),
        "repetitive_1000": eval_batch_gpu(m32_gpu, m64_gpu, s_rep, device, batch_size=256),
        "max_len_128_1000": eval_batch_gpu(m32_gpu, m64_gpu, s_maxlen, device, batch_size=128),
        "poems_1000": eval_batch_gpu(m32_gpu, m64_gpu, s_poems, device, batch_size=256),
    }

    print("1.2 Running independent Node.js Float64 vs PyTorch Float64 equivalence...")
    # Stratified direct JS vs PyTorch verification (384 single + 256 two-char + 200 random + 100 rep + 100 poems + 60 max-len = 1,100 prompts)
    js_2char = [s_2char[i] for i in rng.choice(len(s_2char), size=256, replace=False)]
    js_vs_py = {
        "single_char_384": eval_js_vs_py(m64_cpu, s_1char),
        "two_char_sample_256": eval_js_vs_py(m64_cpu, js_2char),
        "random_varlen_200": eval_js_vs_py(m64_cpu, s_rand[:200]),
        "repetitive_100": eval_js_vs_py(m64_cpu, s_rep[:100]),
        "poems_100": eval_js_vs_py(m64_cpu, s_poems[:100]),
        "max_len_128_60": eval_js_vs_py(m64_cpu, s_maxlen[:60]),
    }

    # True autoregressive greedy trajectory verification (20 seeds × 46 steps = 48-token sequences)
    greedy_seeds = [[0, int(i)] for i in [15, 19, 148, 109, 50, 3, 4, 5, 112, 163, 214, 229, 285, 29, 23, 28, 104, 170, 61, 198]]
    greedy_steps = 46
    py_trajs: list[list[int]] = []
    with torch.no_grad():
        for gs in greedy_seeds:
            seq_py = list(gs)
            for _ in range(greedy_steps):
                lp = m64_cpu.forward(torch.tensor([seq_py], dtype=torch.long))[0, -1]
                lp[1] = float("-inf")
                seq_py.append(int(lp.argmax().item()))
            py_trajs.append(seq_py)

    # Run independent Node.js Float64Array autoregressive greedy rollouts for all 20 seeds
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "greedy_seeds.json"
        p_out = Path(td) / "greedy_out.json"
        p_in.write_text(json.dumps(greedy_seeds), encoding="utf-8")
        subprocess.run(
            [str(NODE_BIN), str(JS_REF), str(SEED_DIR), str(p_in), str(p_out), "--greedy", str(greedy_steps)],
            check=True,
        )
        js_trajs: list[list[int]] = json.loads(p_out.read_text(encoding="utf-8"))

    greedy_match = sum(1 for a, b in zip(py_trajs, js_trajs) if a == b)
    final_step_chk = eval_js_vs_py(m64_cpu, py_trajs)

    out = {
        "phase": 1,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tensor_verification": tensor_report,
        "fp32_cuda_vs_fp64_cuda": fp32_vs_fp64,
        "independent_nodejs_f64_vs_pytorch_f64": js_vs_py,
        "greedy_trajectory_verification": {
            "tested": len(greedy_seeds),
            "seed_len": 2,
            "steps_generated": greedy_steps,
            "total_tokens": 2 + greedy_steps,
            "autoregressive_js": True,
            "exact_match": greedy_match,
            "final_step_max_abs_logprob_diff": final_step_chk["max_abs_logprob_diff"],
        },
    }
    (RESULTS_DIR / "phase1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Phase 1 complete in {out['elapsed_sec']}s")
    for k, v in fp32_vs_fp64.items():
        print(f"  GPU fp32 vs fp64 [{k:20s}] n={v['n']:6d} max_diff={v['max_abs_logprob_diff']:.2e} top1={v['top1_agreement']:.6f}")
    for k, v in js_vs_py.items():
        print(f"  JS f64 vs Py f64 [{k:20s}] n={v['n']:6d} max_diff={v['max_abs_logprob_diff']:.2e} top1={v['top1_agreement']:.6f}")


if __name__ == "__main__":
    main()
