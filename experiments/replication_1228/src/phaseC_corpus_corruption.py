#!/usr/bin/env python3
"""Phase C — Resolve the conflicting corpus results:
  C1. Reproduce generated & external classical/ci/yuanqu datasets; direct OOV audit with explicit
      denominators (input & target separately, before & after filtering) + A/B case studies.
  C2. Export strict JSON schema for Jianing's 20 matched quadruplets (no fabricated replication).
  C3. Zero-OOV multi-source matched comparison (Daughter generated vs Tang vs Song/Huajianji vs
      Vernacular Yuanqu + EIM-1 A/B case studies) with pre-fixed covariate matching, balance checks,
      parent-record clustering, common-mask/ref/length ordering test, and cross-reference matrix.
  C4. Nested history-length sweep (2, 4, 8, 16, 32, 64, full) on common targets separating
      synthetic '~' insertion vs genuine history vs positional index, plus fixed-distance prior-boundary
      replacement & non-boundary controls, clean d=1 weights & pre-softmax gaps.
  C5. 0/10/20/30/40/50% nested-mask corruption sweep across 5 seeded draws comparing <unk>,
      frequency-matched in-vocab replacement, bijective Han substitution, shuffled Han preserving
      punctuation, and line-order shuffles — under both fixed and similarly-corrupted calibration,
      stratified by whether corruption touched d=1.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    CHECKPOINT_DIR,
    COMMA_ID,
    EXP_ROOT,
    NON_HAN_IDS,
    PERIOD_ID,
    PUNCT_IDS_PRIMARY,
    PUNCT_ID_SET,
    SRC_DIR,
    TILDE_ID,
    UNK_ID,
    DaughterEngine,
    cluster_ratio_bootstrap,
    compute_masked_pos_mean,
    compute_punct_auroc_metrics,
    get_checkpoint_hashes,
    parse_archival_passages,
)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import daughter as dmod  # noqa: E402
from fetch_assets import POETRY_COMMIT, ensure_external_poetry  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402

SPLITS_DIR = EXP_ROOT / "protocol" / "reference_splits"
PROTOCOL_DIR = EXP_ROOT / "protocol"
RESULTS_DIR = EXP_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_all_external_poems_audited(eng: DaughterEngine) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all 11 pinned MIT external poetry files, auditing OOV before and after 50% filter without silently deleting unknowns."""
    ext_dir = ensure_external_poetry()
    ch2id = eng.ch2id
    vocab_set = set(eng.vocab)
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}

    def load_j(name):
        return json.loads((ext_dir / name).read_text(encoding="utf-8"))

    raw_sets = [
        ("tang", "classical_tang_native_trad", load_j("tang300.json") + load_j("poet_tang_0.json") + load_j("poet_tang_1000.json"), False, False),
        ("song_ci", "song_ci_trad_mapped", load_j("song300.json") + load_j("ci_song_0.json"), True, False),
        ("huajianji", "huajianji_trad_mapped", sum([load_j(f"huajianji_{j}.json") for j in range(1, 6)], []), True, False),
        ("yuanqu", "vernacular_yuanqu_trad_mapped", load_j("yuanqu.json")[:1500], True, True),
    ]

    records = []
    audit_by_genre = {}

    for gkey, glabel, items, conv, strip_dirs in raw_sets:
        n_raw = 0
        n_ge24 = 0
        n_pass50 = 0
        in_tok_raw, in_unk_raw = 0, 0
        tgt_tok_raw, tgt_unk_raw = 0, 0
        in_tok_f, in_unk_f = 0, 0
        tgt_tok_f, tgt_unk_f = 0, 0

        for idx, it in enumerate(items):
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = "\n".join(paras).strip()
            if strip_dirs:
                txt = re.sub(r"[（(][^）)]{1,20}[）)]", "", txt)
            if conv:
                for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
                    if src_c in txt:
                        txt = txt.replace(src_c, dst_c)
                txt = "".join(s2t_active.get(ch, ch) for ch in txt)
            if not txt:
                continue
            n_raw += 1
            txt_c = txt[:120]
            ids_full = [TILDE_ID] + [ch2id.get(ch, UNK_ID) for ch in txt_c]
            ids48 = ids_full[:48]

            # Count input vs target UNK before filtering (on truncated 48-char sequence with leading '~')
            in_tok_raw += len(ids48) - 1
            in_unk_raw += sum(1 for x in ids48[:-1] if x == UNK_ID)
            tgt_tok_raw += len(ids48) - 1
            tgt_unk_raw += sum(1 for x in ids48[1:] if x == UNK_ID)

            cov = sum(1 for x in ids_full[1:] if x != UNK_ID) / max(1, len(txt_c))
            passed = (len(txt) >= 24) and (cov >= 0.50)
            if len(txt) >= 24:
                n_ge24 += 1
            if passed:
                n_pass50 += 1
                in_tok_f += len(ids48) - 1
                in_unk_f += sum(1 for x in ids48[:-1] if x == UNK_ID)
                tgt_tok_f += len(ids48) - 1
                tgt_unk_f += sum(1 for x in ids48[1:] if x == UNK_ID)

            records.append({
                "parent_id": f"{gkey}_{idx}",
                "genre": gkey,
                "genre_label": glabel,
                "text_120": txt_c,
                "ids_full": ids_full,
                "ids_48": ids48,
                "coverage_120": cov,
                "passed_50_filter": passed,
            })

        audit_by_genre[gkey] = {
            "label": glabel,
            "n_raw_poems": n_raw,
            "n_len_ge_24": n_ge24,
            "n_pass_50pct_filter": n_pass50,
            "before_filter_48": {
                "input_unk": in_unk_raw, "input_total": in_tok_raw,
                "input_oov_rate": round(in_unk_raw / max(1, in_tok_raw), 5),
                "target_unk": tgt_unk_raw, "target_total": tgt_tok_raw,
                "target_oov_rate": round(tgt_unk_raw / max(1, tgt_tok_raw), 5),
            },
            "after_50pct_filter_48": {
                "input_unk": in_unk_f, "input_total": in_tok_f,
                "input_oov_rate": round(in_unk_f / max(1, in_tok_f), 5),
                "target_unk": tgt_unk_f, "target_total": tgt_tok_f,
                "target_oov_rate": round(tgt_unk_f / max(1, tgt_tok_f), 5),
            },
        }

    # Also audit the exact 400 eval / 400 ref split used in Phase A & self_repair_study
    ext_sp = json.loads((SPLITS_DIR / "external_400_400.json").read_text(encoding="utf-8"))
    e_in_u = sum(sum(1 for x in s[:-1] if x == UNK_ID) for s in ext_sp["eval_ids"])
    e_in_t = sum(len(s) - 1 for s in ext_sp["eval_ids"])
    e_tg_u = sum(sum(1 for x in s[1:] if x == UNK_ID) for s in ext_sp["eval_ids"])
    e_tg_t = sum(len(s) - 1 for s in ext_sp["eval_ids"])

    gen_sp = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    g_in_u = sum(sum(1 for x in s[:-1] if x == UNK_ID) for s in gen_sp["eval_ids"])
    g_in_t = sum(len(s) - 1 for s in gen_sp["eval_ids"])

    audit = {
        "poetry_commit": POETRY_COMMIT,
        "unk_mapping": {"token_id": UNK_ID, "char": eng.vocab[UNK_ID], "bias0_prior": float(eng.W["bias"][0, UNK_ID].item())},
        "truncation_and_prefix": "Prepend single '~' (id=0), truncate poem text to <=120 chars for coverage filter, then <=48 tokens (incl '~') for standard split; unknowns mapped to id=1 (never silently deleted or concatenated).",
        "by_genre": audit_by_genre,
        "standard_ext_400_eval": {
            "input_unk": e_in_u, "input_total": e_in_t, "input_oov_rate": round(e_in_u / max(1, e_in_t), 5),
            "target_unk": e_tg_u, "target_total": e_tg_t, "target_oov_rate": round(e_tg_u / max(1, e_tg_t), 5),
        },
        "standard_gen_600_eval": {
            "input_unk": g_in_u, "input_total": g_in_t, "input_oov_rate": round(g_in_u / max(1, g_in_t), 5),
        },
        "missing_corpora_note": (
            "Local repository contains Daughter generated texts, pinned MIT classical/lyric/vernacular poetry "
            "(Tang, Song Ci, Huajianji, Yuan Qu), and the two supplied EIM-1 archival case studies (Passages A & B). "
            "No independent Modern Chinese prose/poetry corpus and no broader EIM-1 archive or Jianing's 20 matched "
            "quadruplets are present locally; those are reported as missing rather than fabricated."
        ),
    }
    return records, audit


def export_quadruplets_schema() -> Path:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Daughter Matched Quadruplets Exchange Schema",
        "description": "Data-only schema for importing Jianing's 20 matched quadruplets (EIM-1, Daughter, Tang, Modern) when supplied.",
        "status": "awaiting_collaborator_data",
        "reported_thread_observations_final_period_only_do_not_fabricate": {
            "EIM-1": {"C": -0.003, "A_clamp": 0.028, "frozen_C": -0.034},
            "Daughter": {"C": 0.043, "A_clamp": 0.118, "frozen_C": -0.003},
            "Tang": {"C": 0.358, "A_clamp": 0.171, "frozen_C": 0.148},
            "modern": {"C": 0.204, "A_clamp": 0.221, "frozen_C": 0.038},
        },
        "type": "object",
        "required": ["quadruplets"],
        "properties": {
            "quadruplets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["set_id", "source", "parent_id", "text", "excerpt_start", "excerpt_end", "target_pos", "target_char"],
                    "properties": {
                        "set_id": {"type": "string"},
                        "source": {"enum": ["EIM-1", "Daughter", "Tang", "Modern"]},
                        "parent_id": {"type": "string"},
                        "text": {"type": "string", "description": "Exact text (specify includes_leading_tilde)"},
                        "includes_leading_tilde": {"type": "boolean"},
                        "excerpt_start": {"type": "integer"},
                        "excerpt_end": {"type": "integer"},
                        "target_pos": {"type": "integer"},
                        "target_char": {"type": "string"},
                        "provenance": {"type": "string"},
                    },
                },
            }
        },
    }
    out = PROTOCOL_DIR / "quadruplets_20_schema.json"
    out.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def extract_zero_oov_spans_by_source(
    eng: DaughterEngine,
    ext_records: list[dict[str, Any]],
    gen_eval_ids: list[list[int]],
    min_len: int = 12,
) -> dict[str, list[dict[str, Any]]]:
    """Extract strictly zero-OOV contiguous spans (no deleted chars, no concatenated fragments),
    max 1 span per unique parent record so parent records remain strictly independent!"""
    bias0 = eng.W["bias"][0].detach().cpu().numpy()

    def build_entry(parent_id: str, source: str, ids: list[int], starts_at_origin: bool) -> dict[str, Any]:
        # ids includes leading '~' at pos 0
        T = len(ids)
        # Find all punctuation targets (t >= 1 predicting ids[t+1] in PUNCT_ID_SET)
        # Final period target index (in ids, i.e., pos t predicting ids[t+1] == PERIOD_ID)
        punct_positions = [t for t in range(1, T - 1) if ids[t + 1] in PUNCT_ID_SET]
        final_per_t = (T - 2) if (T >= 3 and ids[-1] == PERIOD_ID) else None
        # Compute prior boundary distance for final_per_t (if any)
        prev_b_dist = None
        prev_b_type = None
        if final_per_t is not None:
            for j in range(final_per_t - 1, 0, -1):
                if ids[j] in PUNCT_ID_SET:
                    prev_b_dist = final_per_t - j
                    prev_b_type = eng.vocab[ids[j]]
                    break
        han_toks = [x for x in ids[1:] if x not in NON_HAN_IDS]
        mean_logfreq = float(np.mean([bias0[x] for x in han_toks])) if han_toks else 0.0
        rep_rate = 1.0 - (len(set(han_toks)) / max(1, len(han_toks)))
        return {
            "parent_id": parent_id,
            "source": source,
            "ids": ids,
            "len_incl_tilde": T,
            "starts_at_origin": starts_at_origin,
            "n_punct_targets": len(punct_positions),
            "final_period_t": final_per_t,
            "has_prev_boundary": prev_b_dist is not None,
            "prev_boundary_dist": prev_b_dist,
            "prev_boundary_type": prev_b_type,
            "mean_char_bias_logfreq": round(mean_logfreq, 4),
            "han_repetition_rate": round(rep_rate, 4),
        }

    # 1. Daughter generated: longest period-ending span per parent for unmatched eval,
    #    PLUS all period-ending prefixes >= min_len kept in candidate pool (strictly 1-per-parent enforced during matching!)
    by_source: dict[str, list[dict[str, Any]]] = {"daughter_gen": [], "tang": [], "song_ci_huajian": [], "yuanqu": []}
    match_candidates: dict[str, list[dict[str, Any]]] = {"daughter_gen": [], "tang": [], "song_ci_huajian": [], "yuanqu": []}
    seen_ids: set[tuple[int, ...]] = set()
    for i, s in enumerate(gen_eval_ids):
        assert UNK_ID not in s
        pid = f"gen_{i}"
        per_positions = [idx for idx in range(min_len - 1, len(s)) if s[idx] == PERIOD_ID]
        for idx_p in per_positions:
            sp_cand = s[: idx_p + 1]
            match_candidates["daughter_gen"].append(build_entry(pid, "daughter_gen", sp_cand, True))
        span = s[: per_positions[-1] + 1] if per_positions else list(s)
        k = tuple(span)
        if k not in seen_ids:
            seen_ids.add(k)
            by_source["daughter_gen"].append(build_entry(pid, "daughter_gen", span, True))

    # 2. External sources: strictly zero-OOV contiguous chunks (NEVER deleting unknowns or concatenating across UNKs!)
    for rec in ext_records:
        raw_ids = rec["ids_full"][1:]
        chunks = []
        cur = []
        for pos, tid in enumerate(raw_ids):
            if tid == UNK_ID:
                if cur:
                    chunks.append((pos - len(cur), cur))
                    cur = []
            else:
                cur.append(tid)
        if cur:
            chunks.append((len(raw_ids) - len(cur), cur))

        src_bucket = "tang" if rec["genre"] == "tang" else ("yuanqu" if rec["genre"] == "yuanqu" else "song_ci_huajian")
        best_chunk = None
        best_start = 0
        for st, ch in chunks:
            ch_cap = ch[:47]
            per_idxs = [idx for idx in range(min_len - 2, len(ch_cap)) if ch_cap[idx] == PERIOD_ID]
            for idx_p in per_idxs:
                match_candidates[src_bucket].append(
                    build_entry(rec["parent_id"], src_bucket, [TILDE_ID] + ch_cap[: idx_p + 1], st == 0)
                )
            cand = ch_cap[: per_idxs[-1] + 1] if per_idxs else ch_cap
            if len(cand) >= min_len - 1:
                if best_chunk is None or (cand[-1] == PERIOD_ID and best_chunk[-1] != PERIOD_ID) or (
                    (cand[-1] == PERIOD_ID) == (best_chunk[-1] == PERIOD_ID) and len(cand) > len(best_chunk)
                ):
                    best_chunk = cand
                    best_start = st
        if best_chunk is None:
            continue
        span = [TILDE_ID] + best_chunk
        k = tuple(span)
        if k in seen_ids:
            continue
        seen_ids.add(k)
        by_source[src_bucket].append(build_entry(rec["parent_id"], src_bucket, span, best_start == 0))

    return by_source, match_candidates


@torch.no_grad()
def eval_span_list(
    eng: DaughterEngine,
    spans: list[dict[str, Any]],
    ref_l0_mean: torch.Tensor,
    *,
    seed: int = 126000,
) -> dict[str, Any]:
    """Evaluate a list of zero-OOV spans (each an independent parent record) under a common reference L0H0 mean."""
    if not spans:
        return {"n_records": 0}
    device = eng.device
    max_len = max(s["len_incl_tilde"] for s in spans)
    N = len(spans)
    mat = np.zeros((N, max_len), dtype=np.int64)
    lens = []
    for i, s in enumerate(spans):
        mat[i, : s["len_incl_tilde"]] = s["ids"]
        lens.append(s["len_incl_tilde"])

    # Extend ref_l0_mean if needed via global tail mean (logged)
    R = ref_l0_mean.shape[1]
    if max_len > R:
        glob = ref_l0_mean.mean(dim=1, keepdim=True)
        pm_l0 = torch.cat([ref_l0_mean, glob.expand(1, max_len - R, -1)], dim=1).expand(N, -1, -1)
    else:
        pm_l0 = ref_l0_mean[:, :max_len, :].expand(N, -1, -1)

    ev_t = torch.tensor(mat, dtype=torch.long, device=device)
    tgt = ev_t[:, 1:]
    tgt_np = tgt.cpu().numpy()

    valid = np.zeros((N, max_len - 1), dtype=bool)
    final_per = np.zeros((N, max_len - 1), dtype=bool)
    for i, L in enumerate(lens):
        valid[i, 1 : L - 1] = True  # exclude first target t=0
        if L >= 3 and tgt_np[i, L - 2] == PERIOD_ID:
            final_per[i, L - 2] = True
    pmask = valid & np.isin(tgt_np, PUNCT_IDS_PRIMARY)
    per_mask = valid & (tgt_np == PERIOD_ID)
    com_mask = valid & (tgt_np == COMMA_ID)
    ord_mask = valid & (~pmask)

    o_cln = eng.forward(ev_t, record=True)
    c_acts, c_rms = o_cln["acts"], o_cln["rms"]
    A10_cln = o_cln["A10"]

    o_free = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, record=True)
    o_clAV = eng.forward(ev_t, replace_acts={"L0H0": pm_l0, "L1H0": c_acts["L1H0"]}, record=False)
    o_clA = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, l1h0_A_override=A10_cln, record=False)
    o_frz_f = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, frozen_rms=c_rms, record=False)
    o_frz_c = eng.forward(ev_t, replace_acts={"L0H0": pm_l0, "L1H0": c_acts["L1H0"]}, frozen_rms=c_rms, record=False)

    def nll(o): return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
    nc, nf, ncAV, ncA = nll(o_cln), nll(o_free), nll(o_clAV), nll(o_clA)
    nff, nfc = nll(o_frz_f), nll(o_frz_c)

    # Clean d=1 weight and pre-softmax score gap
    S_c = o_cln["S10_pre"][:, :-1, :]
    A_c = A10_cln[:, :-1, :].cpu().numpy()
    A_f = o_free["A10"][:, :-1, :].cpu().numpy()
    d1_c = np.zeros((N, max_len - 1), dtype=np.float64)
    d1_f = np.zeros((N, max_len - 1), dtype=np.float64)
    gap_c = np.zeros((N, max_len - 1), dtype=np.float64)
    for t in range(1, max_len - 1):
        d1_c[:, t] = A_c[:, t, t - 1] * 100.0
        d1_f[:, t] = A_f[:, t, t - 1] * 100.0
        row = S_c[:, t, : t + 1].clone()
        sp = row[:, t - 1].clone()
        row[:, t - 1] = float("-inf")
        gap_c[:, t] = (sp - torch.logsumexp(row, dim=-1)).cpu().numpy()

    def sub(msk, s_off):
        if not msk.any():
            return {"n_tokens": 0}
        cnt = msk.sum(axis=1).astype(np.float64)
        return {
            "n_tokens": int(msk.sum()),
            "n_records_with_tokens": int((cnt > 0).sum()),
            "nll_clean": round(float(nc[msk].mean()), 5),
            "C_AV": cluster_ratio_bootstrap(((ncAV - nf) * msk).sum(axis=1), cnt, n_boot=2000, seed=seed + s_off),
            "C_A": cluster_ratio_bootstrap(((ncA - nf) * msk).sum(axis=1), cnt, n_boot=2000, seed=seed + s_off + 1),
            "frozen_C_AV": cluster_ratio_bootstrap(((nfc - nff) * msk).sum(axis=1), cnt, n_boot=2000, seed=seed + s_off + 2),
            "d1_clean_pct": round(float(d1_c[msk].mean()), 4),
            "d1_abl_pct": round(float(d1_f[msk].mean()), 4),
            "d1_shift_pp": round(float((d1_f - d1_c)[msk].mean()), 4),
            "clean_score_gap": round(float(gap_c[msk].mean()), 5),
        }

    au_f = compute_punct_auroc_metrics(o_free["probs"], tgt, valid, pmask)
    au_c = compute_punct_auroc_metrics(o_clAV["probs"], tgt, valid, pmask)
    return {
        "n_records": N,
        "final_period_only": sub(final_per, 0),
        "all_periods": sub(per_mask, 10),
        "all_commas": sub(com_mask, 20),
        "all_punct": sub(pmask, 30),
        "ordinary": sub(ord_mask, 40),
        "all_eligible": sub(valid, 50),
        "dAUROC_free_minus_clampAV": round(au_f["auroc"] - au_c["auroc"], 5) if (au_f["auroc"] and au_c["auroc"]) else None,
    }


def run_c3_zero_oov_matched(
    eng: DaughterEngine,
    ext_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build zero-OOV multi-source comparison with fixed pre-outcome matching rules, balance audit, and cross-ref matrix."""
    device = eng.device
    gen_sp = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    rf_gen = torch.tensor(gen_sp["ref_ids"], dtype=torch.long, device=device)
    o_ref_gen = eng.forward(rf_gen, record=True)
    pm_l0_gen = o_ref_gen["acts"]["L0H0"].mean(dim=0, keepdim=True)  # [1, 48, 128]

    by_src, match_cands = extract_zero_oov_spans_by_source(eng, ext_records, gen_sp["eval_ids"], min_len=12)
    cand_counts = {
        k: {
            "n_unique_parents": len(v),
            "n_with_final_period": sum(1 for x in v if x["final_period_t"] is not None),
            "n_final_period_with_prev_boundary": sum(1 for x in v if x["final_period_t"] is not None and x["has_prev_boundary"]),
            "n_final_period_no_prev_boundary": sum(1 for x in v if x["final_period_t"] is not None and not x["has_prev_boundary"]),
            "n_match_candidate_spans_unique_parents": len({x["parent_id"] for x in match_cands[k]}),
        }
        for k, v in by_src.items()
    }

    # Unmatched zero-OOV evaluation per source under common gen400 ref
    unmatched_eval = {
        src: eval_span_list(eng, spans, pm_l0_gen, seed=126100 + idx * 100)
        for idx, (src, spans) in enumerate(by_src.items())
    }

    # Fixed pre-outcome 1:1 matching across all 4 local sources (daughter_gen, tang, song_ci_huajian, yuanqu)
    # Strictly enforces at most ONE matched excerpt per unique parent_id (reused_records == 0)!
    def match_four_sources(require_prev_boundary: bool, tol_len: int = 2, tol_bdist: int = 2) -> dict[str, Any]:
        pools = {}
        for src in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu"):
            pools[src] = [
                x for x in match_cands[src]
                if x["final_period_t"] is not None and x["has_prev_boundary"] == require_prev_boundary
            ]
        # Anchor on source with fewest unique parent records in this stratum
        anchor_src = min(pools, key=lambda s: len({x["parent_id"] for x in pools[s]}))
        other_srcs = [s for s in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu") if s != anchor_src]
        used_parents: dict[str, set[str]] = {s: set() for s in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu")}
        matched_sets = []

        for anc in pools[anchor_src]:
            if anc["parent_id"] in used_parents[anchor_src]:
                continue
            chosen = {}
            ok = True
            for os in other_srcs:
                best = None
                best_cost = 1e9
                for cand in pools[os]:
                    if cand["parent_id"] in used_parents[os]:
                        continue
                    dl = abs(cand["len_incl_tilde"] - anc["len_incl_tilde"])
                    if dl > tol_len:
                        continue
                    if require_prev_boundary:
                        db = abs(cand["prev_boundary_dist"] - anc["prev_boundary_dist"])
                        if db > tol_bdist:
                            continue
                    else:
                        db = 0
                    dfreq = abs(cand["mean_char_bias_logfreq"] - anc["mean_char_bias_logfreq"])
                    drep = abs(cand["han_repetition_rate"] - anc["han_repetition_rate"])
                    btype_pen = 0.0 if (not require_prev_boundary or cand["prev_boundary_type"] == anc["prev_boundary_type"]) else 0.5
                    cost = dl * 0.5 + db * 0.5 + dfreq * 1.0 + drep * 2.0 + btype_pen
                    if cost < best_cost:
                        best_cost = cost
                        best = cand
                if best is None:
                    ok = False
                    break
                chosen[os] = best
            if ok:
                row = {anchor_src: anc, **chosen}
                for s_k, item in row.items():
                    used_parents[s_k].add(item["parent_id"])
                matched_sets.append(row)

        if not matched_sets:
            return {"n_matched_sets": 0, "anchor_source": anchor_src}

        # Balance diagnostics & evaluation
        balance = {}
        evals_gen_ref = {}
        for src in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu"):
            items = [ms[src] for ms in matched_sets]
            balance[src] = {
                "n": len(items),
                "unique_parents": len({x["parent_id"] for x in items}),
                "mean_len": round(float(np.mean([x["len_incl_tilde"] for x in items])), 2),
                "mean_prev_b_dist": round(float(np.mean([x["prev_boundary_dist"] for x in items])), 2) if require_prev_boundary else None,
                "mean_bias_logfreq": round(float(np.mean([x["mean_char_bias_logfreq"] for x in items])), 3),
                "mean_rep_rate": round(float(np.mean([x["han_repetition_rate"] for x in items])), 3),
            }
            evals_gen_ref[src] = eval_span_list(eng, items, pm_l0_gen, seed=126500)

        return {
            "n_matched_sets": len(matched_sets),
            "reused_records": 0,
            "anchor_source": anchor_src,
            "tolerances": {"len": tol_len, "prev_boundary_dist": tol_bdist if require_prev_boundary else None},
            "balance": balance,
            "eval_under_gen400_ref": evals_gen_ref,
            "matched_parent_ids_sample5": [{s: ms[s]["parent_id"] for s in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu")} for ms in matched_sets[:5]],
        }

    matched_with_prev = match_four_sources(require_prev_boundary=True, tol_len=2, tol_bdist=2)
    matched_no_prev = match_four_sources(require_prev_boundary=False, tol_len=2, tol_bdist=0)
    matched_relaxed = match_four_sources(require_prev_boundary=True, tol_len=6, tol_bdist=4)

    # Cross reference source x evaluation source (excluding eval parent documents!)
    # Use external_400_400 ref split (400 poems) vs generated_600_400 ref split (400 poems)
    ext_sp = json.loads((SPLITS_DIR / "external_400_400.json").read_text(encoding="utf-8"))
    ext_ref_mat = np.zeros((len(ext_sp["ref_ids"]), 48), dtype=np.int64)
    for i, s in enumerate(ext_sp["ref_ids"]):
        ext_ref_mat[i, : len(s)] = s
    o_ref_ext = eng.forward(torch.tensor(ext_ref_mat, dtype=torch.long, device=device), record=True)
    pm_l0_ext, _, _ = compute_masked_pos_mean(o_ref_ext["acts"]["L0H0"], ext_sp["ref_lens"])

    # Filter out any eval spans whose token sequence is a substring of any ext_ref parent poem!
    ext_ref_strs = ["," + ",".join(map(str, r[1:])) + "," for r in ext_sp["ref_ids"]]
    def is_in_ext_ref(ids_seq):
        needle = "," + ",".join(map(str, ids_seq[1:])) + ","
        return any(needle in ref_s for ref_s in ext_ref_strs)

    cross_ref_matrix = {}
    for rname, rmean in [("gen400_ref", pm_l0_gen), ("ext400_ref", pm_l0_ext)]:
        cross_ref_matrix[rname] = {}
        for src in ("daughter_gen", "tang", "song_ci_huajian", "yuanqu"):
            safe_spans = [x for x in by_src[src] if not is_in_ext_ref(x["ids"])]
            ev_r = eval_span_list(eng, safe_spans, rmean, seed=126900)
            cross_ref_matrix[rname][src] = {
                "n_records": ev_r["n_records"],
                "final_period_C_AV": ev_r["final_period_only"].get("C_AV", {}).get("mean"),
                "final_period_C_A": ev_r["final_period_only"].get("C_A", {}).get("mean"),
                "all_punct_C_AV": ev_r["all_punct"].get("C_AV", {}).get("mean"),
                "all_punct_C_A": ev_r["all_punct"].get("C_A", {}).get("mean"),
                "all_punct_d1_clean": ev_r["all_punct"].get("d1_clean_pct"),
                "all_punct_d1_abl": ev_r["all_punct"].get("d1_abl_pct"),
            }

    return {
        "sources_available_locally": ["daughter_gen", "tang", "song_ci_huajian", "yuanqu"],
        "case_studies_separate": ["EIM-1 Passage A (Turing)", "EIM-1 Passage B (Laplace)"],
        "missing_from_four_way": ["Modern Chinese corpus (not locally available)", "Broad EIM-1 archive beyond A/B"],
        "candidate_counts": cand_counts,
        "unmatched_zero_oov_by_source": unmatched_eval,
        "matched_strict_with_prev_boundary": matched_with_prev,
        "matched_strict_no_prev_boundary": matched_no_prev,
        "matched_relaxed_sensitivity": matched_relaxed,
        "cross_ref_source_x_eval_source": cross_ref_matrix,
    }


@torch.no_grad()
def run_c4_nested_history_and_boundaries(eng: DaughterEngine) -> dict[str, Any]:
    """Nested available history lengths (2, 4, 8, 16, 32, 64, full) on common targets separating
    synthetic '~' insertion vs genuine history vs positional index + fixed-distance boundary controls."""
    device = eng.device
    # Generate 120 independent 96-char Daughter texts (80 eval + 40 ref, seeds 1228500..1228619) so full length=64..96 is available!
    m_gen = dmod.Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    long_seqs = []
    for i in range(120):
        txt = m_gen.generate("~", n=95, temperature=0.85, seed=1228500 + i)
        ids = m_gen.encode(txt)
        assert len(ids) == 96 and ids[0] == TILDE_ID and UNK_ID not in ids
        long_seqs.append(ids)
    long_ref = torch.tensor(long_seqs[:40], dtype=torch.long, device=device)
    long_eval = long_seqs[40:120]

    o_ref = eng.forward(long_ref, record=True)
    pm_l0_96 = o_ref["acts"]["L0H0"].mean(dim=0, keepdim=True)  # [1, 96, 128]

    # Pick one common target per eval sequence at position t_tgt >= 65 where target is a period '。' (so ALL lengths 2,4,8,16,32,64 & full exist on the EXACT SAME TARGET!)
    common_targets = []
    for seq_idx, s in enumerate(long_eval):
        # find last period at index >= 66 (so history length before target >= 66)
        cand_t = [t for t in range(65, len(s) - 1) if s[t + 1] == PERIOD_ID]
        if cand_t:
            t_star = cand_t[-1]
            common_targets.append({"parent_id": f"long_gen_{seq_idx}", "ids": s, "t_star": t_star})

    lengths_grid = [2, 4, 8, 16, 32, 64, "full"]
    nested_results: dict[str, dict[str, Any]] = {"with_synthetic_tilde": {}, "raw_genuine_suffix_no_tilde": {}}

    for mode_key in ("with_synthetic_tilde", "raw_genuine_suffix_no_tilde"):
        for L in lengths_grid:
            c_av_list, c_a_list, frz_list, d1c_list, d1a_list, gap_list, nll_c_list = [], [], [], [], [], [], []
            for item in common_targets:
                s = item["ids"]
                t_star = item["t_star"]
                # Input prefix ends at t_star (inclusive), target is s[t_star + 1] == PERIOD_ID
                if L == "full":
                    inp = s[: t_star + 1]
                else:
                    if mode_key == "with_synthetic_tilde":
                        # Prepend synthetic '~' + last (L-1) genuine chars -> total input length L
                        inp = [TILDE_ID] + s[t_star + 1 - (L - 1) : t_star + 1]
                    else:
                        # Pure genuine suffix of length L (no synthetic '~' inserted!)
                        inp = s[t_star + 1 - L : t_star + 1]
                cur_len = len(inp)
                ids_t = torch.tensor([inp], dtype=torch.long, device=device)
                pm_slice = pm_l0_96[:, :cur_len, :]

                oc = eng.forward(ids_t, record=True)
                oa = eng.forward(ids_t, replace_acts={"L0H0": pm_slice}, record=True)
                ocAV = eng.forward(ids_t, replace_acts={"L0H0": pm_slice, "L1H0": oc["acts"]["L1H0"]}, record=False)
                ocA = eng.forward(ids_t, replace_acts={"L0H0": pm_slice}, l1h0_A_override=oc["A10"], record=False)
                off = eng.forward(ids_t, replace_acts={"L0H0": pm_slice}, frozen_rms=oc["rms"], record=False)
                ofc = eng.forward(ids_t, replace_acts={"L0H0": pm_slice, "L1H0": oc["acts"]["L1H0"]}, frozen_rms=oc["rms"], record=False)

                n_c = float(-oc["log_probs"][0, -1, PERIOD_ID].item())
                n_a = float(-oa["log_probs"][0, -1, PERIOD_ID].item())
                n_cAV = float(-ocAV["log_probs"][0, -1, PERIOD_ID].item())
                n_cA = float(-ocA["log_probs"][0, -1, PERIOD_ID].item())
                n_ff = float(-off["log_probs"][0, -1, PERIOD_ID].item())
                n_fc = float(-ofc["log_probs"][0, -1, PERIOD_ID].item())

                d1_c = float(oc["A10"][0, -1, -2].item() * 100.0)
                d1_a = float(oa["A10"][0, -1, -2].item() * 100.0)
                row = oc["S10_pre"][0, -1, :].clone()
                sp = row[-2].clone()
                row[-2] = float("-inf")
                g_c = float((sp - torch.logsumexp(row, dim=-1)).item())

                nll_c_list.append(n_c)
                c_av_list.append(n_cAV - n_a)
                c_a_list.append(n_cA - n_a)
                frz_list.append(n_fc - n_ff)
                d1c_list.append(d1_c)
                d1a_list.append(d1_a)
                gap_list.append(g_c)

            n_ct = len(common_targets)
            ones = np.ones(n_ct, dtype=np.float64)
            nested_results[mode_key][str(L)] = {
                "n_common_targets": n_ct,
                "nll_clean": round(float(np.mean(nll_c_list)), 5),
                "C_AV": cluster_ratio_bootstrap(np.array(c_av_list), ones, n_boot=2000, seed=127000),
                "C_A": cluster_ratio_bootstrap(np.array(c_a_list), ones, n_boot=2000, seed=127001),
                "frozen_C_AV": cluster_ratio_bootstrap(np.array(frz_list), ones, n_boot=2000, seed=127002),
                "d1_clean_pct": round(float(np.mean(d1c_list)), 4),
                "d1_abl_pct": round(float(np.mean(d1a_list)), 4),
                "d1_shift_pp": round(float(np.mean(np.array(d1a_list) - np.array(d1c_list))), 4),
                "clean_score_gap": round(float(np.mean(gap_list)), 5),
            }

    # Fixed-distance prior-boundary replacement test on generated_600_400:
    # Find targets where t >= 10, target == PERIOD_ID, and there is a genuine prior boundary ('。' or '，') at fixed distance b_dist == 5 (clause length 4 Han chars: ... [B] c1 c2 c3 c4 -> 。)
    gen_sp = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    rf_gen = torch.tensor(gen_sp["ref_ids"], dtype=torch.long, device=device)
    pm_l0_48 = eng.forward(rf_gen, record=True)["acts"]["L0H0"].mean(dim=0, keepdim=True)
    han_ctrl_id = eng.ch2id["的"]  # high-frequency non-boundary Han control

    b_cases = []
    for idx_g, s in enumerate(gen_sp["eval_ids"]):
        for t in range(10, 47):
            if s[t + 1] == PERIOD_ID and s[t - 5] in (PERIOD_ID, COMMA_ID) and all(s[j] not in PUNCT_ID_SET for j in range(t - 4, t + 1)):
                b_cases.append((idx_g, s, t, s[t - 5]))
                break  # max 1 per parent poem!

    boundary_variants = {}
    for vname, repl_fn in [
        ("original_boundary", lambda tok: tok),
        ("swapped_boundary_period_comma", lambda tok: COMMA_ID if tok == PERIOD_ID else PERIOD_ID),
        ("non_boundary_han_control_de", lambda tok: han_ctrl_id),
        ("synthetic_tilde_at_boundary", lambda tok: TILDE_ID),
    ]:
        cavs, cas, d1cs, d1as, gaps = [], [], [], [], []
        for _, s, t, btok in b_cases:
            seq_m = list(s[: t + 1])
            seq_m[t - 5] = repl_fn(btok)
            ids_t = torch.tensor([seq_m], dtype=torch.long, device=device)
            pm_s = pm_l0_48[:, : t + 1, :]
            oc = eng.forward(ids_t, record=True)
            oa = eng.forward(ids_t, replace_acts={"L0H0": pm_s}, record=True)
            ocAV = eng.forward(ids_t, replace_acts={"L0H0": pm_s, "L1H0": oc["acts"]["L1H0"]}, record=False)
            ocA = eng.forward(ids_t, replace_acts={"L0H0": pm_s}, l1h0_A_override=oc["A10"], record=False)
            n_a = float(-oa["log_probs"][0, -1, PERIOD_ID].item())
            cavs.append(float(-ocAV["log_probs"][0, -1, PERIOD_ID].item()) - n_a)
            cas.append(float(-ocA["log_probs"][0, -1, PERIOD_ID].item()) - n_a)
            d1cs.append(float(oc["A10"][0, -1, -2].item() * 100.0))
            d1as.append(float(oa["A10"][0, -1, -2].item() * 100.0))
            row = oc["S10_pre"][0, -1, :].clone()
            sp = row[-2].clone()
            row[-2] = float("-inf")
            gaps.append(float((sp - torch.logsumexp(row, dim=-1)).item()))
        ones = np.ones(len(b_cases), dtype=np.float64)
        boundary_variants[vname] = {
            "n_independent_poems": len(b_cases),
            "C_AV": cluster_ratio_bootstrap(np.array(cavs), ones, n_boot=2000, seed=127500),
            "C_A": cluster_ratio_bootstrap(np.array(cas), ones, n_boot=2000, seed=127501),
            "d1_clean_pct": round(float(np.mean(d1cs)), 4),
            "d1_abl_pct": round(float(np.mean(d1as)), 4),
            "clean_score_gap": round(float(np.mean(gaps)), 5),
        }

    # Nested length sweep on Archival Passages A & B (final period target, lengths 2, 4, 8, 16, 32, full)
    passages = parse_archival_passages(eng.ch2id)
    ab_nested = {}
    for pk in ("A", "B"):
        s = passages[pk]["ids"]
        t_last = len(s) - 2  # final period target is s[-1]
        ab_nested[pk] = {}
        for L in (2, 4, 8, 16, 32, "full"):
            inp = s[: t_last + 1] if L == "full" else ([TILDE_ID] + s[t_last + 1 - (L - 1) : t_last + 1])
            ids_t = torch.tensor([inp], dtype=torch.long, device=device)
            pm_s = pm_l0_96[:, : len(inp), :]
            oc = eng.forward(ids_t, record=True)
            oa = eng.forward(ids_t, replace_acts={"L0H0": pm_s}, record=True)
            ocAV = eng.forward(ids_t, replace_acts={"L0H0": pm_s, "L1H0": oc["acts"]["L1H0"]}, record=False)
            ocA = eng.forward(ids_t, replace_acts={"L0H0": pm_s}, l1h0_A_override=oc["A10"], record=False)
            n_a = float(-oa["log_probs"][0, -1, PERIOD_ID].item())
            ab_nested[pk][str(L)] = {
                "C_AV": round(float(-ocAV["log_probs"][0, -1, PERIOD_ID].item()) - n_a, 5),
                "C_A": round(float(-ocA["log_probs"][0, -1, PERIOD_ID].item()) - n_a, 5),
                "d1_clean_pct": round(float(oc["A10"][0, -1, -2].item() * 100.0), 3),
                "d1_abl_pct": round(float(oa["A10"][0, -1, -2].item() * 100.0), 3),
            }

    return {
        "long_gen_common_targets_n": len(common_targets),
        "nested_history_lengths": nested_results,
        "fixed_distance_5_boundary_replacement": boundary_variants,
        "archival_AB_final_period_nested_lengths": ab_nested,
    }


@torch.no_grad()
def run_c5_corruption_sweeps(eng: DaughterEngine) -> dict[str, Any]:
    """0/10/20/30/40/50% nested-mask corruption sweeps across 5 seeded draws on generated_600_400."""
    device = eng.device
    sp_gen = json.loads((SPLITS_DIR / "generated_600_400.json").read_text(encoding="utf-8"))
    ev_orig = np.array(sp_gen["eval_ids"], dtype=np.int64)  # [600, 48]
    rf_orig = np.array(sp_gen["ref_ids"], dtype=np.int64)   # [400, 48]
    N, T = ev_orig.shape
    N_ref = rf_orig.shape[0]

    # Original scoring targets & masks FIXED throughout all corruption conditions!
    tgt_orig = torch.tensor(ev_orig[:, 1:], dtype=torch.long, device=device)
    tgt_np = ev_orig[:, 1:]
    valid = np.ones((N, T - 1), dtype=bool)
    valid[:, 0] = False
    pmask = valid & np.isin(tgt_np, PUNCT_IDS_PRIMARY)
    han_set = set(eng.han_ids)
    han_arr = np.array(eng.han_ids, dtype=np.int64)

    # Empirical Han frequency distribution from ref_ids for matched in-vocab replacement
    ref_han_vals = rf_orig[np.isin(rf_orig, han_arr)]
    counts_han = np.array([(ref_han_vals == h).sum() + 1 for h in han_arr], dtype=np.float64)
    probs_han = counts_han / counts_han.sum()

    # Eligible Han input positions (exclude pos 0 '~' and non-Han tokens)
    elig_ev = np.isin(ev_orig, han_arr)
    elig_ev[:, 0] = False
    elig_rf = np.isin(rf_orig, han_arr)
    elig_rf[:, 0] = False

    # Fixed clean reference mean
    rf_t_clean = torch.tensor(rf_orig, dtype=torch.long, device=device)
    pm_l0_fixed = eng.forward(rf_t_clean, record=True)["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(N, -1, -1)

    rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    seeds = [1228301, 1228302, 1228303, 1228304, 1228305]

    def eval_corrupted_pair(ev_cor: np.ndarray, rf_cor: np.ndarray, cor_mask_ev: np.ndarray, cal_mode: str, use_corrupted_targets: bool = False) -> dict[str, Any]:
        ev_t = torch.tensor(ev_cor, dtype=torch.long, device=device)
        if cal_mode == "fixed_clean_ref":
            pm_l0 = pm_l0_fixed
        else:
            rf_t = torch.tensor(rf_cor, dtype=torch.long, device=device)
            pm_l0 = eng.forward(rf_t, record=True)["acts"]["L0H0"].mean(dim=0, keepdim=True).expand(N, -1, -1)

        oc = eng.forward(ev_t, record=True)
        oa = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, record=True)
        ocAV = eng.forward(ev_t, replace_acts={"L0H0": pm_l0, "L1H0": oc["acts"]["L1H0"]}, record=False)
        ocA = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, l1h0_A_override=oc["A10"], record=False)
        off = eng.forward(ev_t, replace_acts={"L0H0": pm_l0}, frozen_rms=oc["rms"], record=False)
        ofc = eng.forward(ev_t, replace_acts={"L0H0": pm_l0, "L1H0": oc["acts"]["L1H0"]}, frozen_rms=oc["rms"], record=False)

        # For token-corruption sweeps, evaluate against ORIGINAL clean targets;
        # for line_order_shuffle (where punctuation positions moved), evaluate against ALIGNED shuffled targets!
        if use_corrupted_targets:
            tgt_use = torch.tensor(ev_cor[:, 1:], dtype=torch.long, device=device)
            pmask_use = valid & np.isin(ev_cor[:, 1:], PUNCT_IDS_PRIMARY)
        else:
            tgt_use = tgt_orig
            pmask_use = pmask

        def nll(o): return (-o["log_probs"][:, :-1, :].gather(-1, tgt_use.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
        nc, na, ncAV, ncA, nff, nfc = nll(oc), nll(oa), nll(ocAV), nll(ocA), nll(off), nll(ofc)

        A_c = oc["A10"][:, :-1, :].cpu().numpy()
        A_a = oa["A10"][:, :-1, :].cpu().numpy()
        d1_c = np.zeros((N, T - 1), dtype=np.float64)
        d1_a = np.zeros((N, T - 1), dtype=np.float64)
        for t in range(1, T - 1):
            d1_c[:, t] = A_c[:, t, t - 1] * 100.0
            d1_a[:, t] = A_a[:, t, t - 1] * 100.0

        # Stratify punct positions by whether corruption touched d=1 (input pos t-1)!
        touched_d1 = np.zeros((N, T - 1), dtype=bool)
        touched_d1[:, 1:] = cor_mask_ev[:, :-2]  # for query t (t>=1), key d=1 is input index t-1!
        pm_d1_cor = pmask_use & touched_d1
        pm_d1_cln = pmask_use & (~touched_d1)

        au_f = compute_punct_auroc_metrics(oa["probs"], tgt_use, valid, pmask_use)
        au_c = compute_punct_auroc_metrics(ocAV["probs"], tgt_use, valid, pmask_use)
        return {
            "realized_rate": float(cor_mask_ev[elig_ev].mean()),
            "nll_clean_punct": float(nc[pmask_use].mean()),
            "C_AV_punct": float((ncAV - na)[pmask_use].mean()),
            "C_A_punct": float((ncA - na)[pmask_use].mean()),
            "frozen_C_AV_punct": float((nfc - nff)[pmask_use].mean()),
            "C_AV_all": float((ncAV - na)[valid].mean()),
            "dAUROC": float(au_f["auroc"] - au_c["auroc"]),
            "d1_clean_pct": float(d1_c[pmask_use].mean()),
            "d1_abl_pct": float(d1_a[pmask_use].mean()),
            "d1_shift_pp": float((d1_a - d1_c)[pmask_use].mean()),
            "C_AV_punct_d1_corrupted": float((ncAV - na)[pm_d1_cor].mean()) if pm_d1_cor.any() else None,
            "C_AV_punct_d1_clean": float((ncAV - na)[pm_d1_cln].mean()) if pm_d1_cln.any() else None,
            "C_A_punct_d1_corrupted": float((ncA - na)[pm_d1_cor].mean()) if pm_d1_cor.any() else None,
            "C_A_punct_d1_clean": float((ncA - na)[pm_d1_cln].mean()) if pm_d1_cln.any() else None,
            "d1_shift_d1_corrupted_pp": float((d1_a - d1_c)[pm_d1_cor].mean()) if pm_d1_cor.any() else None,
            "d1_shift_d1_clean_pp": float((d1_a - d1_c)[pm_d1_cln].mean()) if pm_d1_cln.any() else None,
        }

    def avg_draws(dlist: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        for k in dlist[0]:
            vals = [d[k] for d in dlist if d[k] is not None]
            if not vals:
                out[k] = None
            else:
                out[k] = round(float(np.mean(vals)), 5)
                if k in ("C_AV_punct", "C_A_punct", "frozen_C_AV_punct", "d1_shift_pp"):
                    out[k + "_sd"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 5)
        return out

    # Pre-draw nested uniform random matrices per seed so masks at 10% <= 20% <= ... <= 50% are strictly nested!
    sweep_out: dict[str, Any] = {"seeds": seeds, "rates": rates, "rate_sweeps": {}, "structural_shuffles": {}}

    for mech in ("unk_replace", "matched_invocab_replace", "bijective_han_sub"):
        sweep_out["rate_sweeps"][mech] = {"fixed_clean_ref": {}, "matched_corrupted_ref": {}}
        for rate in rates:
            draws_fixed, draws_matched = [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                u_ev = rng.random((N, T))
                u_rf = rng.random((N_ref, T))
                m_ev = elig_ev & (u_ev < rate)
                m_rf = elig_rf & (u_rf < rate)

                ev_c = ev_orig.copy()
                rf_c = rf_orig.copy()
                if rate > 0:
                    if mech == "unk_replace":
                        ev_c[m_ev] = UNK_ID
                        rf_c[m_rf] = UNK_ID
                    elif mech == "matched_invocab_replace":
                        repl_ev = rng.choice(han_arr, size=int(m_ev.sum()), p=probs_han)
                        repl_rf = rng.choice(han_arr, size=int(m_rf.sum()), p=probs_han)
                        ev_c[m_ev] = repl_ev
                        rf_c[m_rf] = repl_rf
                    elif mech == "bijective_han_sub":
                        perm_han = rng.permutation(han_arr)
                        lut = np.arange(384, dtype=np.int64)
                        lut[han_arr] = perm_han
                        ev_c[m_ev] = lut[ev_orig[m_ev]]
                        rf_c[m_rf] = lut[rf_orig[m_rf]]

                draws_fixed.append(eval_corrupted_pair(ev_c, rf_c, m_ev, "fixed_clean_ref"))
                draws_matched.append(eval_corrupted_pair(ev_c, rf_c, m_ev, "matched_corrupted_ref"))

            sweep_out["rate_sweeps"][mech]["fixed_clean_ref"][f"{int(rate*100)}pct"] = avg_draws(draws_fixed)
            sweep_out["rate_sweeps"][mech]["matched_corrupted_ref"][f"{int(rate*100)}pct"] = avg_draws(draws_matched)

    # Full-sequence structural controls: 100% bijective Han, shuffled Han preserving punctuation, and line-order shuffle
    for ctrl_name in ("bijective_han_100pct", "shuffled_han_preserve_punct", "line_order_shuffle"):
        draws_fixed, draws_matched = [], []
        for sd in seeds:
            rng = np.random.default_rng(sd + 900)
            ev_c = ev_orig.copy()
            rf_c = rf_orig.copy()
            if ctrl_name == "bijective_han_100pct":
                perm_han = rng.permutation(han_arr)
                lut = np.arange(384, dtype=np.int64)
                lut[han_arr] = perm_han
                ev_c[elig_ev] = lut[ev_orig[elig_ev]]
                rf_c[elig_rf] = lut[rf_orig[elig_rf]]
                m_ev = elig_ev.copy()
            elif ctrl_name == "shuffled_han_preserve_punct":
                for mat_arr, elig_arr in [(ev_c, elig_ev), (rf_c, elig_rf)]:
                    for i in range(mat_arr.shape[0]):
                        idx_h = np.where(elig_arr[i])[0]
                        if len(idx_h) > 1:
                            vals = mat_arr[i, idx_h].copy()
                            rng.shuffle(vals)
                            mat_arr[i, idx_h] = vals
                m_ev = ev_c != ev_orig
            elif ctrl_name == "line_order_shuffle":
                # Shuffle clause segments separated by punctuation/newline while keeping pos 0 '~' fixed
                for mat_arr in (ev_c, rf_c):
                    for i in range(mat_arr.shape[0]):
                        seq = mat_arr[i, 1:].tolist()
                        segs, cur = [], []
                        for tok in seq:
                            cur.append(tok)
                            if tok in PUNCT_ID_SET or tok == 6:
                                segs.append(cur)
                                cur = []
                        if cur:
                            segs.append(cur)
                        if len(segs) >= 2:
                            rng.shuffle(segs)
                            flat = [t for seg in segs for t in seg]
                            mat_arr[i, 1:] = flat[: T - 1]
                m_ev = ev_c != ev_orig

            use_cor_tgt = (ctrl_name == "line_order_shuffle")
            draws_fixed.append(eval_corrupted_pair(ev_c, rf_c, m_ev, "fixed_clean_ref", use_corrupted_targets=use_cor_tgt))
            draws_matched.append(eval_corrupted_pair(ev_c, rf_c, m_ev, "matched_corrupted_ref", use_corrupted_targets=use_cor_tgt))

        sweep_out["structural_shuffles"][ctrl_name] = {
            "fixed_clean_ref": avg_draws(draws_fixed),
            "matched_corrupted_ref": avg_draws(draws_matched),
        }

    return sweep_out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase C: Corpus Matching, Context Length & Corruption Sweeps (device={device}, dtype=float64) ===")
    hashes_before = get_checkpoint_hashes(CHECKPOINT_DIR)

    eng = DaughterEngine(device, dtype=torch.float64)

    print("1/4 C1 & C2: Auditing OOV across all external/generated corpora & exporting quadruplet schema...")
    ext_records, c1_audit = load_all_external_poems_audited(eng)
    schema_path = export_quadruplets_schema()
    print(f"    Standard ext400 OOV: input={c1_audit['standard_ext_400_eval']['input_oov_rate']*100:.2f}%, target={c1_audit['standard_ext_400_eval']['target_oov_rate']*100:.2f}%")
    print(f"    Exported {schema_path.relative_to(EXP_ROOT)}")

    print("2/4 C3: Running zero-OOV multi-source matched comparison & cross-reference matrix...")
    c3 = run_c3_zero_oov_matched(eng, ext_records)
    print(f"    Candidate zero-OOV unique parents: { {k: v['n_unique_parents'] for k, v in c3['candidate_counts'].items()} }")
    print(f"    Strict 4-source matched (with prev boundary): n={c3['matched_strict_with_prev_boundary']['n_matched_sets']}, no prev boundary: n={c3['matched_strict_no_prev_boundary']['n_matched_sets']}")
    if c3["matched_strict_with_prev_boundary"]["n_matched_sets"] > 0:
        for src, ev in c3["matched_strict_with_prev_boundary"]["eval_under_gen400_ref"].items():
            fp = ev["final_period_only"]
            ap = ev["all_punct"]
            print(f"      Matched [{src:16s}]: final_period C={fp['C_AV']['mean']:+.4f} CA={fp['C_A']['mean']:+.4f} | all_punct C={ap['C_AV']['mean']:+.4f} CA={ap['C_A']['mean']:+.4f} d1={ap['d1_clean_pct']:.1f}->{ap['d1_abl_pct']:.1f}%")

    print("3/4 C4: Running nested history length sweep (2..64/full) & fixed-distance boundary controls...")
    c4 = run_c4_nested_history_and_boundaries(eng)
    print(f"    Common targets n={c4['long_gen_common_targets_n']}:")
    for L in ("2", "4", "8", "16", "32", "64", "full"):
        w = c4["nested_history_lengths"]["with_synthetic_tilde"][L]
        r = c4["nested_history_lengths"]["raw_genuine_suffix_no_tilde"][L]
        print(f"      L={L:4s}: +tilde C={w['C_AV']['mean']:+.4f} CA={w['C_A']['mean']:+.4f} d1={w['d1_clean_pct']:.1f}->{w['d1_abl_pct']:.1f}% | raw C={r['C_AV']['mean']:+.4f} CA={r['C_A']['mean']:+.4f} d1={r['d1_clean_pct']:.1f}->{r['d1_abl_pct']:.1f}%")

    print("4/4 C5: Running 0..50% nested-mask corruption sweeps (5 draws x 3 mechs x 2 calibs + structural shuffles)...")
    c5 = run_c5_corruption_sweeps(eng)
    for mech in ("unk_replace", "matched_invocab_replace", "bijective_han_sub"):
        line = " | ".join(
            f"{p}:{c5['rate_sweeps'][mech]['fixed_clean_ref'][p]['C_AV_punct']:+.3f}({c5['rate_sweeps'][mech]['matched_corrupted_ref'][p]['C_AV_punct']:+.3f})"
            for p in ("0pct", "10pct", "20pct", "30pct", "40pct", "50pct")
        )
        print(f"    [{mech:23s}] fix(match) C_AV: {line}")

    hashes_after = get_checkpoint_hashes(CHECKPOINT_DIR)
    assert hashes_before == hashes_after, "CRITICAL: Checkpoint hashes changed!"

    out = {
        "dtype": "float64",
        "device": str(device),
        "checkpoint_hashes_unchanged": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "C1_oov_audit": c1_audit,
        "C2_quadruplets_schema": "protocol/quadruplets_20_schema.json",
        "C3_zero_oov_matched": c3,
        "C4_nested_history_and_boundaries": c4,
        "C5_corruption_sweeps": c5,
    }
    out_path = RESULTS_DIR / "phaseC_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Phase C COMPLETE -> {out_path.relative_to(EXP_ROOT)} in {out['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
