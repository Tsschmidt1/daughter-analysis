"""Portable path resolution for the Analysis of Daughter repository.

All scripts resolve paths relative to this repository root, with optional
environment variable overrides (DAUGHTER_CHECKPOINT_DIR, DAUGHTER_NODE_BIN).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
MANIFEST_DIR = REPO_ROOT / "manifest"
DATA_DIR = REPO_ROOT / "data"
ARCHIVE_DIR = REPO_ROOT / "archive"
SELF_REPAIR_ROOT = REPO_ROOT / "self_repair_study"

SEED_DIR = Path(os.environ.get("DAUGHTER_CHECKPOINT_DIR", str(REPO_ROOT / "checkpoint")))
VOCAB_EN_PATH = DATA_DIR / "vocab_en.json"


def find_node_bin() -> Path:
    env_bin = os.environ.get("DAUGHTER_NODE_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    found = shutil.which("node")
    if found:
        return Path(found)
    # Fallback to sibling bundled Node.js if present in parent workspace
    for cand in sorted(REPO_ROOT.parent.glob(".bin/node-*/bin/node")):
        if cand.exists():
            return cand
    return Path("node")


NODE_BIN = find_node_bin()
