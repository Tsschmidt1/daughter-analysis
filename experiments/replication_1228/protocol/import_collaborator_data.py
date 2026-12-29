#!/usr/bin/env python3
"""Safe data-only importer for collaborator JSON inputs (96 archived sequences, 126 probe probabilities, 20 matched quadruplets).

Treats all collaborator files strictly as JSON data (never executes code or loads pickled/serialized objects).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
from common import DaughterEngine, PUNCT_ID_SET, TILDE_ID, UNK_ID  # noqa: E402


def import_96_sequences(json_path: Path, eng: DaughterEngine) -> dict[str, Any]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        ref_raw = raw.get("ref") or raw.get("reference") or raw.get("ref_ids") or raw.get("ref_texts")
        eval_raw = raw.get("eval") or raw.get("evaluation") or raw.get("eval_ids") or raw.get("eval_texts")
        assert ref_raw is not None and eval_raw is not None, "Expected ref and eval keys"
    elif isinstance(raw, list) and len(raw) == 96:
        ref_raw, eval_raw = raw[:48], raw[48:]
    else:
        raise ValueError("Unsupported 96-sequence JSON format")

    def to_ids(items):
        out = []
        for item in items:
            if isinstance(item, str):
                out.append([eng.ch2id.get(c, UNK_ID) for c in item])
            elif isinstance(item, list):
                out.append([int(x) for x in item])
            elif isinstance(item, dict) and "ids" in item:
                out.append([int(x) for x in item["ids"]])
            elif isinstance(item, dict) and "text" in item:
                out.append([eng.ch2id.get(c, UNK_ID) for c in item["text"]])
            else:
                raise ValueError(f"Unsupported sequence entry: {type(item)}")
        return out

    ref_ids = to_ids(ref_raw)
    eval_ids = to_ids(eval_raw)
    overlap = len(set(map(tuple, ref_ids)) & set(map(tuple, eval_ids)))
    n_punct_excl_first = sum(sum(1 for t in s[2:] if t in PUNCT_ID_SET) for s in eval_ids)
    return {
        "source_file": json_path.name,
        "n_ref": len(ref_ids),
        "n_eval": len(eval_ids),
        "n_eval_ref_overlap": overlap,
        "lengths_ref": sorted(set(len(s) for s in ref_ids)),
        "lengths_eval": sorted(set(len(s) for s in eval_ids)),
        "starts_with_tilde_all": all(s[0] == TILDE_ID for s in ref_ids + eval_ids),
        "n_unk_total": sum(sum(1 for t in s if t == UNK_ID) for s in ref_ids + eval_ids),
        "n_eligible_punct_eval_excl_first": n_punct_excl_first,
        "ref_ids": ref_ids,
        "eval_ids": eval_ids,
    }


def import_20_quadruplets(json_path: Path, eng: DaughterEngine) -> dict[str, Any]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records = raw["quadruplets"] if isinstance(raw, dict) and "quadruplets" in raw else raw
    assert isinstance(records, list), "Expected list of quadruplet records"
    validated = []
    for rec in records:
        for req in ("set_id", "source", "parent_id", "text", "target_pos"):
            assert req in rec, f"Missing required field {req} in record {rec}"
        ids = [eng.ch2id.get(c, UNK_ID) for c in rec["text"]]
        validated.append({
            **rec,
            "ids": ids,
            "n_unk": sum(1 for x in ids if x == UNK_ID),
        })
    return {"source_file": json_path.name, "n_records": len(validated), "records": validated}


if __name__ == "__main__":
    print("Collaborator JSON data importer ready. Import functions: import_96_sequences, import_20_quadruplets.")
