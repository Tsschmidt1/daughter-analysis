#!/usr/bin/env python3
"""Phase 0 — Freeze original checkpoint provenance, environment, exploratory archive, and pre-registered hypotheses."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import safetensors
import scipy
import sklearn
import torch

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
EXPLORATORY_SRC = Path(__file__).resolve().parent.parent / "archive" / "exploratory"
MANIFEST_DIR = ROOT / "manifest"
ARCHIVE_DIR = ROOT / "archive" / "exploratory"
RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unavailable"


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Record exact file hashes of read-only seed checkpoint (zero mutations; repo-relative paths only)
    checkpoint_files = {}
    for name in ("model.safetensors", "config.json"):
        p = SEED_DIR / name
        if p.is_file():
            checkpoint_files[name] = {
                "path": f"checkpoint/{name}",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    # 2. Archive prior exploratory scripts read-only
    archived_scripts = []
    if EXPLORATORY_SRC.is_dir():
        for fname in ("deep_xray_daughter.py", "explore_all_5.py", "build_english_glosses.py", "english_addon.json"):
            src = EXPLORATORY_SRC / fname
            if src.is_file():
                dst = ARCHIVE_DIR / fname
                shutil.copy2(src, dst)
                archived_scripts.append({"file": fname, "bytes": dst.stat().st_size, "sha256": sha256_file(dst)})

    # 3. Record software & hardware environment
    node_bin = __import__("paths").NODE_BIN
    node_ver = subprocess.check_output([str(node_bin), "--version"]).decode().strip() if node_bin.is_file() else "none"
    env = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "safetensors": safetensors.__version__,
        "node": node_ver,
        "seed_git_head": git_head(SEED_DIR),
        "repo_git_head": git_head(Path(__file__).resolve().parent.parent),
    }

    # 4. Pre-registered hypotheses & strict exploratory vs. held-out validation seed partition
    hypotheses = {
        "seed_partition": {
            "exploratory_seeds_excluded_from_confirmation": [0, 3, 7, 11],
            "validation_seed_base": 10000,
            "policy": "All confirmatory experiments in Phases 1–5 use fresh seeds >= 10000 and read-only checkpoint hooks.",
        },
        "hypotheses": [
            {"id": "H1", "rq": "RQ1", "statement": "All 638,976 float32 values partition exactly into 491,520 trainable weights and 147,456 frozen buffers with forward-pass equivalence < 1e-5 between independent JS and Python implementations."},
            {"id": "H2", "rq": "RQ2", "statement": "exp(bias[0] - min(bias[0])) recovers integer ratios far closer to exact integers than 10,000 matched continuous/Gaussian/uniform negative controls (p < 1e-4)."},
            {"id": "H3", "rq": "RQ3", "statement": "Lower-triangle position.{0,1,2} are exact logarithmic functions offset - slope * ln(d_eff) generalizing from fit distances 1..64 to held-out distances 65..127 with error < 1e-5, outperforming linear, exponential, inverse, and power-law families."},
            {"id": "H4", "rq": "RQ3", "statement": "Removing positional decay (Variant A) or split-key shifting (Variant B) significantly increases held-out NLL and reduces word-order sensitivity relative to Baseline."},
            {"id": "H5", "rq": "RQ4", "statement": "Combined output embeddings (unembed) achieve significantly higher linear-probe grammatical category predictability than frozen descriptors and input embeddings, even after frequency control and shuffled-label controls."},
            {"id": "H6", "rq": "RQ4", "statement": "Characters with greater representational divergence between descriptors/embed and unembed exhibit significantly higher conditional bigram association strength (max PMI / conditional prob) than frequency-matched controls."},
            {"id": "H7", "rq": "RQ5", "statement": "Exact RMSNorm-scaled additive logit decomposition + pointer-copy scatter reproduces forward-pass logits and probabilities within < 1e-5 across exhaustive 1-char, 2-char, random, and poem contexts."},
            {"id": "H8", "rq": "RQ5", "statement": "L0H0 causally specializes in local bigram/idiom associations, L1H0 in punctuation/clause boundaries, and Pointer in exact character/refrain repetition (tested via zero/mean/replacement ablation, activation patching, and exact 2^7=128 Shapley values)."},
            {"id": "H9", "rq": "RQ5", "statement": "Component interactions across the 2^7=128 circuit lattice exhibit non-additive synergy/redundancy (non-zero pairwise Shapley interaction terms), especially between L0 and L1 heads and between vocab logits and the Pointer head."},
            {"id": "H10", "rq": "RQ5", "statement": "Pointer-copy probability increases monotonically with recency (shorter distance), occurrence multiplicity, and preceding-character bigram match."},
        ],
    }

    manifest = {
        "phase": 0,
        "source_url": "https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html",
        "reported_sampler_sha256": "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982",
        "checkpoint_files": checkpoint_files,
        "archived_exploratory_scripts": archived_scripts,
        "environment": env,
    }

    (MANIFEST_DIR / "phase0_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (MANIFEST_DIR / "preregistered_hypotheses.json").write_text(json.dumps(hypotheses, indent=2), encoding="utf-8")
    print("Phase 0 manifest frozen:", MANIFEST_DIR / "phase0_manifest.json")
    for k, v in checkpoint_files.items():
        print(f"  {k:20s} {v['bytes']:9d} B  sha256={v['sha256'][:16]}...")


if __name__ == "__main__":
    main()
