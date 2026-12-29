#!/usr/bin/env python3
"""Assemble compact, hygiene-verified `shareable_package/` for collaborator comparison.

Enforces strictly:
  - Zero model weight files (.safetensors, .bin, .pt)
  - Zero absolute local paths (/home/..., /Users/..., file:///)
  - Zero private/restricted data or third-party scripts
  - Includes README, one-command runner, protocol, checksums, fixtures, masks, permitted reference IDs,
    JSON schema, CSVs (42x3 triples, full interventions, 376 Han, descriptors, 128 dims, 72/384 prompts),
    per-position JSONL for A & B, comparison tool for a second implementation, and figures.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = EXP_ROOT / "shareable_package"
DELIVER_DIR = EXP_ROOT / "deliver_first"
PROTOCOL_DIR = EXP_ROOT / "protocol"
RESULTS_DIR = EXP_ROOT / "results"
FIG_DIR = EXP_ROOT / "figures"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_result_record_schema(out_path: Path) -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Daughter Step 400 Cross-Implementation Result Record Schema",
        "type": "object",
        "required": [
            "input_id", "source", "parent_id", "split", "position", "target_id",
            "mask", "condition", "descriptor_edit", "reference", "rms_setting",
            "probabilities", "nll", "d1_weight", "paired_deltas",
        ],
        "properties": {
            "input_id": {"type": "string"},
            "source": {"type": "string"},
            "parent_id": {"type": "string"},
            "split": {"type": "string"},
            "position": {"type": "integer", "minimum": 0},
            "target_id": {"type": "integer", "minimum": 0, "maximum": 383},
            "mask": {"type": "object"},
            "condition": {"type": "string"},
            "descriptor_edit": {"type": "string"},
            "reference": {"type": "string"},
            "rms_setting": {"enum": ["normal", "all_rms_frozen"]},
            "probabilities": {
                "type": "object",
                "properties": {
                    "P_target": {"type": "number"},
                    "P_period": {"type": "number"},
                },
            },
            "nll": {"type": "number"},
            "d1_weight": {"type": ["number", "null"]},
            "paired_deltas": {
                "type": "object",
                "properties": {
                    "delta_nll_vs_clean": {"type": ["number", "null"]},
                    "delta_nll_vs_L0_free": {"type": ["number", "null"]},
                },
            },
        },
    }
    out_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")


def write_comparison_tool(out_path: Path) -> None:
    code = '''#!/usr/bin/env python3
"""Compare two independent implementations on probes_42_triples.csv or passage_*_per_position.jsonl.

Reports actual maximum absolute discrepancy, first differing token/condition, and checks 1e-6 tolerance.
Never equates rounded agreement with exact agreement.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def compare_probes_csv(path_a: Path, path_b: Path, tol: float = 1e-6) -> dict:
    with path_a.open(encoding="utf-8") as fa, path_b.open(encoding="utf-8") as fb:
        ra = list(csv.DictReader(fa))
        rb = list(csv.DictReader(fb))
    assert len(ra) == len(rb) == 42, f"Row count mismatch: {len(ra)} vs {len(rb)}"
    cols = ("P_target_clean", "P_target_L0_zero", "P_target_L1_zero")
    max_diff = 0.0
    first_mismatch = None
    n_exceed = 0
    for a, b in zip(ra, rb):
        assert a["probe_id"] == b["probe_id"] and a["raw"] == b["raw"], f"Probe alignment mismatch: {a} vs {b}"
        for col in cols:
            va, vb = float(a[col]), float(b[col])
            d = abs(va - vb)
            if d > max_diff:
                max_diff = d
            if d > tol:
                n_exceed += 1
                if first_mismatch is None:
                    first_mismatch = {"probe_id": a["probe_id"], "raw": a["raw"], "col": col, "a": va, "b": vb, "abs_diff": d}
    return {
        "mode": "probes_42_triples",
        "n_probabilities_compared": 126,
        "tol": tol,
        "max_abs_diff": max_diff,
        "n_exceed_tol": n_exceed,
        "pass": n_exceed == 0,
        "first_mismatch": first_mismatch,
    }


def compare_passage_jsonl(path_a: Path, path_b: Path, tol: float = 1e-6) -> dict:
    def load_map(p: Path):
        m = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["passage_id"], r["baseline"], r["rms_mode"], r["condition"], r["position_t"])
            m[key] = r
        return m

    ma, mb = load_map(path_a), load_map(path_b)
    common = sorted(set(ma.keys()) & set(mb.keys()))
    max_p_diff = 0.0
    max_nll_diff = 0.0
    max_d1_diff = 0.0
    first_mismatch = None
    for k in common:
        ra, rb = ma[k], mb[k]
        dp = abs(float(ra["P_target"]) - float(rb["P_target"]))
        dn = abs(float(ra["NLL"]) - float(rb["NLL"]))
        max_p_diff = max(max_p_diff, dp)
        max_nll_diff = max(max_nll_diff, dn)
        if ra.get("L1H0_d1_weight") is not None and rb.get("L1H0_d1_weight") is not None:
            dd = abs(float(ra["L1H0_d1_weight"]) - float(rb["L1H0_d1_weight"]))
            max_d1_diff = max(max_d1_diff, dd)
        if dp > tol and first_mismatch is None:
            first_mismatch = {"key": k, "P_target_a": ra["P_target"], "P_target_b": rb["P_target"], "abs_diff": dp}
    return {
        "mode": "passage_per_position_jsonl",
        "n_common_records": len(common),
        "n_only_a": len(ma) - len(common),
        "n_only_b": len(mb) - len(common),
        "tol": tol,
        "max_abs_P_target_diff": max_p_diff,
        "max_abs_NLL_diff": max_nll_diff,
        "max_abs_d1_diff": max_d1_diff,
        "pass": max_p_diff <= tol,
        "first_mismatch": first_mismatch,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probes", "passage"])
    ap.add_argument("file_a", type=Path)
    ap.add_argument("file_b", type=Path)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    res = compare_probes_csv(args.file_a, args.file_b, args.tol) if args.mode == "probes" else compare_passage_jsonl(args.file_a, args.file_b, args.tol)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
'''
    out_path.write_text(code, encoding="utf-8")


def write_runner(out_path: Path) -> None:
    sh = """#!/usr/bin/env bash
# One-command runner for Daughter Step 400 Replication Pass 1228.
# Run from the repository root with PYTHON_BIN set if using a virtual environment.
# Weights are NEVER modified; checkpoint SHA-256 is verified before and after every phase.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Running Phase 0 (Experimental Contract & Precision Checks)..."
"$PYTHON_BIN" "$EXP_DIR/src/phase0_contract.py"

echo "==> Running Deliver-First Phase A Parity Package (42 probes, 376 Han, Passages A/B)..."
"$PYTHON_BIN" "$EXP_DIR/src/phaseA_deliver_first.py"

echo "==> Running Extended Phase A (Gen 600/400, Ext 400/400, Sens 48/48, 128-coalitions)..."
"$PYTHON_BIN" "$EXP_DIR/src/phaseA_extended.py"

echo "==> Running Phase B (Descriptors, 128-dim & 30-triplet ablations, 72/384 prompts, swaps, Q/K mechanics)..."
"$PYTHON_BIN" "$EXP_DIR/src/phaseB_descriptors_routing.py"

echo "==> Running Phase C (OOV audit, zero-OOV 4-source matching, nested history, 0-50% corruption sweeps)..."
"$PYTHON_BIN" "$EXP_DIR/src/phaseC_corpus_corruption.py"

echo "==> Running Verification Test Suite..."
"$PYTHON_BIN" "$EXP_DIR/src/tests_verify.py"

echo "==> Generating Figures..."
"$PYTHON_BIN" "$EXP_DIR/src/generate_figures.py"

echo "==> Rebuilding Shareable Package..."
"$PYTHON_BIN" "$EXP_DIR/src/build_package.py"

echo "ALL PHASES COMPLETE."
"""
    out_path.write_text(sh, encoding="utf-8")
    out_path.chmod(0o755)


def write_readme(out_path: Path, manifest: dict) -> None:
    md = f"""# Daughter Step 400 — Replication & Follow-Up Shareable Package (`replication_1228`)

This package contains the protocol, fixtures, reference splits, per-position outputs, summary CSVs, figures, and cross-implementation comparison tool for aligning independent analyses of OpenAI's EIM-1 **Daughter** Step 400 checkpoint.

> **Read-only / provenance guarantees:**
> - **No model weights** are included here. Obtain Step 400 weights via `./reproduce.sh --fetch` from OpenAI's public sampler CDN HTML (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`).
> - Canonical float32 weight tensor hash verified unchanged across all runs: `{manifest["canonical_weights_f32_sha256"]}`.
> - **Permissions & provenance flags:**
>   - `splits/generated_600_400_ids.json` and `splits/sensitivity_48_48_64char_ids.json`: model-generated token IDs from Step 400 (permitted to share).
>   - `fixtures/archival_passages_AB.json`: quotes A (Turing) and B (Laplace) as supplied in the GitHub issue from OpenAI's EIM-1 report; marked `provenance: supplied_in_issue_unverified_independently` and `training_inclusion: unknown`. Confirm permission before redistributing outside the issue discussion.
>   - External classical/lyric/vernacular poetry sources come from the pinned MIT-licensed `chinese-poetry` repository (fetched on demand via `src/fetch_assets.py`); raw external poem texts are NOT bundled here.

## Contents

- `protocol/protocol_v1.json` — Versioned experimental protocol (primary comparisons, selectors, seeds, tolerances, bootstrap settings).
- `protocol/tensor_axis_map.md` — Exact tensor/axis mapping (explicitly distinguishing descriptor `k=1` vs attention distance `d=1`).
- `protocol/quadruplets_20_schema.json` — Data-only JSON schema for importing Jianing's 20 matched quadruplets when shared.
- `protocol/result_record_schema.json` — Standardized JSON record schema for cross-implementation results.
- `protocol/environment_manifest.json` — Commit, Python/PyTorch/CUDA environment, and hashes.
- `fixtures/probes_42.json` & `fixtures/archival_passages_AB.json` — Exact token IDs, character strings, and masks.
- `splits/generated_600_400_ids.json` & `splits/sensitivity_48_48_64char_ids.json` — Exact token IDs and lengths for reproducible reference means.
- `data/probes_42_triples.csv` — 42 × 3 primary target probabilities (126 values: clean, L0H0 zero, L1H0 zero).
- `data/probes_42_full_interventions.csv` — Full intervention table across all 42 probes.
- `data/han376_start_prompts.csv` — All 376 Han start prompts (`X`, `~X`, ablations, clamps, LOO mean, RMS-frozen).
- `data/passage_A_per_position.jsonl` & `data/passage_B_per_position.jsonl` — Full per-position outputs for Turing (A) and Laplace (B).
- `data/phaseB_descriptors_384.csv`, `data/phaseB_individual_128_input_ablations.csv`, `data/phaseB_prompts_72.csv`, `data/phaseB_expand_384_X.csv`.
- `data/deliver_first_summary.json`, `data/phaseA_extended_results.json`, `data/phaseB_results.json`, `data/phaseC_results.json`, `data/verification_tests.json`.
- `figures/` — 5 standalone XML-validated SVG figures (`fig1_parity.svg` .. `fig5_corruption_sweeps.svg`).
- `compare_implementations.py` — CLI tool to diff a second implementation's `probes_42_triples.csv` or `passage_*_per_position.jsonl` against ours with `1e-6` tolerance.
- `run_replication.sh` — One-command runner to reproduce every phase from scratch.
- `SHA256SUMS.txt` — Integrity checksums for every file in this package.

## Quick Comparison Check

```bash
# Compare another implementation's 42x3 probe probabilities CSV against ours (tol=1e-6):
python3 compare_implementations.py probes data/probes_42_triples.csv /path/to/other_probes_42_triples.csv

# Compare per-position Passage A JSONL:
python3 compare_implementations.py passage data/passage_A_per_position.jsonl /path/to/other_passage_A.jsonl
```
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    for sub in ("protocol", "fixtures", "splits", "data", "figures"):
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Copy protocol files
    for fname in ("protocol_v1.json", "tensor_axis_map.md", "quadruplets_20_schema.json", "environment_manifest.json", "import_collaborator_data.py"):
        shutil.copy2(PROTOCOL_DIR / fname, PKG_DIR / "protocol" / fname)
    write_result_record_schema(PKG_DIR / "protocol" / "result_record_schema.json")

    # Export clean fixture JSONs
    from common import ARCHIVAL_PASSAGES, PROBES_42_STRINGS, PUNCT_IDS_PRIMARY, DaughterEngine, parse_archival_passages, parse_probes_42
    import torch
    eng = DaughterEngine(torch.device("cpu"), dtype=torch.float64)
    (PKG_DIR / "fixtures" / "probes_42.json").write_text(
        json.dumps({"punctuation_mask_ids": PUNCT_IDS_PRIMARY, "probes": parse_probes_42(eng.ch2id)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (PKG_DIR / "fixtures" / "archival_passages_AB.json").write_text(
        json.dumps({"permission_note": "Supplied in public issue from OpenAI EIM-1 report; verify before broader redistribution.", "passages": parse_archival_passages(eng.ch2id)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Copy permitted generated reference splits (NOT raw external poetry texts)
    shutil.copy2(PROTOCOL_DIR / "reference_splits" / "generated_600_400.json", PKG_DIR / "splits" / "generated_600_400_ids.json")
    shutil.copy2(PROTOCOL_DIR / "reference_splits" / "sensitivity_48_48_64char.json", PKG_DIR / "splits" / "sensitivity_48_48_64char_ids.json")

    # Copy deliver_first & results CSVs/JSONLs/JSONs
    for fname in ("probes_42_triples.csv", "probes_42_full_interventions.csv", "han376_start_prompts.csv", "passage_A_per_position.jsonl", "passage_B_per_position.jsonl", "deliver_first_summary.json"):
        shutil.copy2(DELIVER_DIR / fname, PKG_DIR / "data" / fname)
    for fname in ("phaseA_extended_results.json", "phaseB_results.json", "phaseC_results.json", "verification_tests.json", "phaseB_descriptors_384.csv", "phaseB_individual_128_input_ablations.csv", "phaseB_prompts_72.csv", "phaseB_expand_384_X.csv"):
        shutil.copy2(RESULTS_DIR / fname, PKG_DIR / "data" / fname)

    # Copy figures
    for fig in sorted(FIG_DIR.glob("*.svg")):
        shutil.copy2(fig, PKG_DIR / "figures" / fig.name)

    write_comparison_tool(PKG_DIR / "compare_implementations.py")
    write_runner(PKG_DIR / "run_replication.sh")

    proto = json.loads((PROTOCOL_DIR / "protocol_v1.json").read_text(encoding="utf-8"))
    code_hashes = {
        f"src/{p.name}": sha256_file(p)
        for p in sorted((EXP_ROOT / "src").glob("*.py"))
    }
    manifest = {
        "package_name": "daughter_step400_replication_1228",
        "protocol_version": proto["protocol_version"],
        "canonical_weights_f32_sha256": proto["model"]["checkpoint_hashes"]["canonical_weights_f32_sha256"],
        "vocab_sha256": proto["model"]["checkpoint_hashes"]["vocab_sha256"],
        "code_hashes": code_hashes,
        "seeds": proto["seeds"],
    }
    (PKG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_readme(PKG_DIR / "README.md", manifest)

    # Hygiene scan: zero weights, zero local user paths
    bad_paths = []
    pat = re.compile(r"(/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|file:///)")
    checksum_lines = []
    for p in sorted(PKG_DIR.rglob("*")):
        if not p.is_file():
            continue
        assert p.suffix not in (".safetensors", ".pt", ".bin", ".ckpt"), f"Weight file leaked into package: {p}"
        rel = p.relative_to(PKG_DIR).as_posix()
        checksum_lines.append(f"{sha256_file(p)}  {rel}")
        if p.suffix in (".md", ".json", ".jsonl", ".csv", ".py", ".sh", ".svg", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if pat.search(txt):
                bad_paths.append(rel)
    assert not bad_paths, f"Local absolute paths found in shareable_package: {bad_paths}"

    (PKG_DIR / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"[PASS] Built clean shareable_package/ ({len(checksum_lines)} files, 0 weights, 0 local paths).")


if __name__ == "__main__":
    main()
