#!/usr/bin/env python3
"""Workstream 5 — Post-Human-Review Unblinding, Inter-Annotator Agreement & Full Recalculation Script.

Ingests a completed blinded human reviewer workbook (.xlsx) or CSV (.csv), unblinds via
audit/ws5_unblinding_key.json, computes exact inter-annotator agreement (Cohen's kappa with
bootstrap 95% CIs, macro-F1, confusion matrices, full disagreement table), and re-runs:
  1. Phase 4 linear classification probes (V2 / H5) across all 7 representation spaces
     (raw + log-frequency residualized + 1,000x bootstrap CIs + shuffled-label controls)
     on both all content characters and the human-filtered low-polysemy subset.
  2. Phase 4 idiom-drift correlations (V3 / H6) across all 8 tests with BH-FDR q-values,
     plus optional Sheet 3 (idiom/prompt naturalness & true-idiom breakdown) and Sheet 4
     (human-verified S->T error rate).
  3. Gender, pronoun, and kinship tabulations under human-reviewed labels.

Pure-Python stdlib .xlsx reader included (no openpyxl dependency required).
STRICT INVARIANT: Never modifies checkpoint or any existing report/results file.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import re
import sys
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
AUDIT_DIR = ROOT / "audit"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402

VALID_POS = {"punct_ctrl", "pronoun", "function", "time_num", "adj_adv", "verb", "noun"}
VALID_SEM = {"structural", "time", "nature", "human_body", "artifact", "action_state"}


# =============================================================================
# 1. PURE-PYTHON .XLSX & .CSV READERS (NO OPENPYXL REQUIRED)
# =============================================================================

def _col_ref_to_idx(ref: str) -> int:
    m = re.match(r"([A-Z]+)", ref)
    if not m:
        return 0
    idx = 0
    for ch in m.group(1):
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheets(xlsx_path: Path) -> dict[str, list[dict[str, str]]]:
    """Read all sheets of an OOXML .xlsx file into {sheet_name: [row_dict, ...]}."""
    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        # Shared strings
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("m:si", ns):
                txt = "".join(t.text or "" for t in si.findall(".//m:t", ns))
                shared.append(txt)

        # Map rId -> target path
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"].lstrip("/")
            for rel in rels_root
        }

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets_out: dict[str, list[dict[str, str]]] = {}
        for sh_el in wb_root.findall(".//m:sheet", ns):
            sname = sh_el.attrib["name"]
            rid = sh_el.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rid_to_target[rid]
            if not target.startswith("xl/"):
                target = "xl/" + target
            sh_root = ET.fromstring(zf.read(target))

            raw_rows: list[list[str]] = []
            for row_el in sh_root.findall(".//m:sheetData/m:row", ns):
                cells: dict[int, str] = {}
                max_c = -1
                for c_el in row_el.findall("m:c", ns):
                    c_idx = _col_ref_to_idx(c_el.attrib.get("r", "A1"))
                    max_c = max(max_c, c_idx)
                    c_type = c_el.attrib.get("t", "")
                    if c_type == "s":
                        v_el = c_el.find("m:v", ns)
                        val = shared[int(v_el.text)] if (v_el is not None and v_el.text is not None) else ""
                    elif c_type == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.findall(".//m:t", ns))
                    else:
                        v_el = c_el.find("m:v", ns)
                        val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                    cells[c_idx] = val.strip()
                if max_c >= 0:
                    raw_rows.append([cells.get(i, "") for i in range(max_c + 1)])

            if not raw_rows:
                sheets_out[sname] = []
                continue
            headers = raw_rows[0]
            dict_rows = []
            for r in raw_rows[1:]:
                if not any(x != "" for x in r):
                    continue
                d = {headers[i]: (r[i] if i < len(r) else "") for i in range(len(headers)) if headers[i]}
                dict_rows.append(d)
            sheets_out[sname] = dict_rows
    return sheets_out


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return [{k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k} for row in csv.DictReader(f)]


def load_review_input(path: Path) -> dict[str, list[dict[str, str]]]:
    if path.suffix.lower() == ".xlsx":
        return read_xlsx_sheets(path)
    if path.suffix.lower() == ".csv":
        return {"2_Blinded_Vocab_384": read_csv_rows(path)}
    raise ValueError(f"Unsupported review file format: {path}")


# =============================================================================
# 2. UNBLINDING & INTER-ANNOTATOR AGREEMENT (IAA)
# =============================================================================

def unblind_vocab_rows(
    blinded_rows: list[dict[str, str]],
    key_list: list[dict],
) -> tuple[list[dict], list[str]]:
    """Unblind Sheet 2 rows into canonical orig_vocab_id order (0..383), validating completeness."""
    key_by_bid = {k["blind_id"]: k for k in key_list}
    rows_by_bid = {r.get("blind_id", "").strip(): r for r in blinded_rows if r.get("blind_id", "").strip()}

    errors: list[str] = []
    unblinded_by_id: dict[int, dict] = {}
    for bid, kinfo in key_by_bid.items():
        if bid not in rows_by_bid:
            errors.append(f"Missing blind_id {bid} ({kinfo['display_char']})")
            continue
        r = rows_by_bid[bid]
        # Verify character alignment
        rev_ch = r.get("character", "").strip()
        if rev_ch and rev_ch not in (kinfo["char"], kinfo["display_char"]):
            errors.append(f"Character mismatch at {bid}: expected {kinfo['display_char']!r}, got {rev_ch!r}")
        p_pos = r.get("primary_pos", "").strip()
        p_sem = r.get("primary_sem", "").strip()
        if p_pos not in VALID_POS:
            errors.append(f"Invalid or blank primary_pos at {bid} ({kinfo['display_char']}): {p_pos!r}")
        if p_sem not in VALID_SEM:
            errors.append(f"Invalid or blank primary_sem at {bid} ({kinfo['display_char']}): {p_sem!r}")
        poly_raw = r.get("polysemy_uncertainty_0_2", "").strip()
        try:
            poly_val = int(float(poly_raw)) if poly_raw != "" else 0
            if poly_val not in (0, 1, 2):
                poly_val = 1
        except ValueError:
            poly_val = 1

        unblinded_by_id[kinfo["orig_vocab_id"]] = {
            "id": kinfo["orig_vocab_id"],
            "blind_id": bid,
            "char": kinfo["char"],
            "primary_pos": p_pos,
            "secondary_pos": [x.strip() for x in r.get("secondary_pos", "").split(",") if x.strip()],
            "primary_sem": p_sem,
            "secondary_sem": [x.strip() for x in r.get("secondary_sem", "").split(",") if x.strip()],
            "english_gloss": r.get("english_gloss", ""),
            "pinyin_readings": r.get("pinyin_readings", ""),
            "classical_vs_vernacular": r.get("classical_vs_vernacular", ""),
            "polysemy_uncertainty_0_2": poly_val,
            "notes": r.get("notes", ""),
        }

    ordered = [unblinded_by_id[i] for i in sorted(unblinded_by_id.keys())]
    return ordered, errors


def compute_iaa(
    y_a: list[str],
    y_b: list[str],
    chars: list[str],
    blind_ids: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 50600,
) -> dict:
    """Exact match, Cohen's kappa + bootstrap 95% CI, macro-F1, confusion matrix, and disagreements."""
    ya = np.array(y_a)
    yb = np.array(y_b)
    acc = float(accuracy_score(ya, yb))
    kap = float(cohen_kappa_score(ya, yb))
    mf1 = float(f1_score(ya, yb, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    n = len(ya)
    b_kaps = np.empty(n_boot)
    b_accs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_accs[i] = accuracy_score(ya[idx], yb[idx])
        b_kaps[i] = cohen_kappa_score(ya[idx], yb[idx])

    conf: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    disagreements = []
    for bid, ch, a, b in zip(blind_ids, chars, y_a, y_b):
        conf[a][b] += 1
        if a != b:
            disagreements.append({"blind_id": bid, "char": ch, "label_a": a, "label_b": b})

    return {
        "n_items": n,
        "exact_match_rate": round(acc, 4),
        "exact_match_ci95": [round(float(np.percentile(b_accs, 2.5)), 4), round(float(np.percentile(b_accs, 97.5)), 4)],
        "cohen_kappa": round(kap, 4),
        "cohen_kappa_ci95": [round(float(np.percentile(b_kaps, 2.5)), 4), round(float(np.percentile(b_kaps, 97.5)), 4)],
        "macro_f1": round(mf1, 4),
        "n_disagreements": len(disagreements),
        "per_class_report": classification_report(ya, yb, output_dict=True, zero_division=0),
        "confusion_matrix_a_to_b": {k: dict(v) for k, v in conf.items()},
        "disagreements": disagreements,
    }


# =============================================================================
# 3. RE-RUN PHASE 4 PROBES (V2/H5), IDIOM DRIFT (V3/H6), & GENDER/KINSHIP
# =============================================================================

def residualize_freq(X: np.ndarray, log_freq: np.ndarray) -> np.ndarray:
    X64 = X.astype(np.float64)
    f = log_freq - log_freq.mean()
    beta = (f @ X64) / (float(np.dot(f, f)) + 1e-12)
    return X64 - np.outer(f, beta)


def run_cv_probe(X: np.ndarray, y: np.ndarray, seed: int = 10400) -> tuple[float, float, np.ndarray]:
    counts = collections.Counter(y.tolist())
    n_splits = min(5, min(counts.values()))
    if n_splits < 2:
        raise ValueError(f"Insufficient class counts for CV: {counts}")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    for tr, te in skf.split(X, y):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr, y[tr])
        preds[te] = clf.predict(Xte)
    return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro")), preds


def bootstrap_ci(y: np.ndarray, preds: np.ndarray, n_boot: int = 1000, seed: int = 10401) -> dict:
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    accs = np.empty(n_boot)
    f1s = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs[b] = accuracy_score(y[idx], preds[idx])
        f1s[b] = f1_score(y[idx], preds[idx], average="macro")
    return {
        "acc_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


def rerun_phase4_and_demographics(
    human_vocab: list[dict],
    orig_ann: list[dict],
    trans_rows: list[dict] | None,
    s2t_rows: list[dict] | None,
    key_data: dict,
) -> dict:
    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        W = {k: f.get_tensor(k).astype(np.float64) for k in f.keys()}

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

    content_idx = np.array([r["id"] for r in human_vocab if r["primary_pos"] != "punct_ctrl"])
    low_poly_idx = np.array([r["id"] for r in human_vocab if r["primary_pos"] != "punct_ctrl" and r["polysemy_uncertainty_0_2"] < 2])
    clear_idx = np.array([r["id"] for r in human_vocab if r["primary_pos"] != "punct_ctrl" and r["polysemy_uncertainty_0_2"] == 0])

    def eval_probe_suite(idxs: np.ndarray) -> dict:
        pos_y = np.array([human_vocab[i]["primary_pos"] for i in idxs])
        sem_y = np.array([human_vocab[i]["primary_sem"] for i in idxs])
        log_f = np.array([orig_ann[i]["log_freq"] for i in idxs])
        f_pa, f_pf, _ = run_cv_probe(log_f[:, None], pos_y)
        f_sa, f_sf, _ = run_cv_probe(log_f[:, None], sem_y)

        # Shuffled-label control (60 perms)
        rng = np.random.default_rng(10402)
        X_ref = spaces["7_unembed_combined"][idxs]
        shuf_accs = []
        for rep in range(60):
            a_s, _, _ = run_cv_probe(X_ref, rng.permutation(pos_y), seed=10400 + rep)
            shuf_accs.append(a_s)

        by_sp = {}
        for sp_name, M in spaces.items():
            X = M[idxs]
            X_res = residualize_freq(X, log_f)
            pa, pf, pp = run_cv_probe(X, pos_y)
            pra, prf, _ = run_cv_probe(X_res, pos_y)
            sa, sf, sp = run_cv_probe(X, sem_y)
            sra, srf, _ = run_cv_probe(X_res, sem_y)
            by_sp[sp_name] = {
                "pos_acc": round(pa, 4),
                "pos_f1": round(pf, 4),
                "pos_ci": bootstrap_ci(pos_y, pp),
                "pos_freq_ctrl_acc": round(pra, 4),
                "pos_freq_ctrl_f1": round(prf, 4),
                "sem_acc": round(sa, 4),
                "sem_f1": round(sf, 4),
                "sem_ci": bootstrap_ci(sem_y, sp),
                "sem_freq_ctrl_acc": round(sra, 4),
                "sem_freq_ctrl_f1": round(srf, 4),
            }
        return {
            "n_chars": int(idxs.size),
            "pos_class_counts": {k: int(np.sum(pos_y == k)) for k in sorted(set(pos_y.tolist()))},
            "sem_class_counts": {k: int(np.sum(sem_y == k)) for k in sorted(set(sem_y.tolist()))},
            "freq_only_baseline": {"pos_acc": round(f_pa, 4), "pos_f1": round(f_pf, 4), "sem_acc": round(f_sa, 4), "sem_f1": round(f_sf, 4)},
            "shuffled_label_control_pos": {
                "mean_acc": round(float(np.mean(shuf_accs)), 4),
                "ci95": [round(float(np.percentile(shuf_accs, 2.5)), 4), round(float(np.percentile(shuf_accs, 97.5)), 4)],
            },
            "by_space": by_sp,
        }

    probes = {"human_all_content": eval_probe_suite(content_idx)}
    if low_poly_idx.size >= 30:
        try:
            probes["human_polysemy_lt2"] = eval_probe_suite(low_poly_idx)
        except ValueError as exc:
            probes["human_polysemy_lt2"] = {"skipped": str(exc)}
    if clear_idx.size >= 30:
        try:
            probes["human_polysemy_0_strict"] = eval_probe_suite(clear_idx)
        except ValueError as exc:
            probes["human_polysemy_0_strict"] = {"skipped": str(exc)}

    # --- V3 / H6 Idiom-Drift Correlations with BH-FDR ---
    b = W["bias"][0]
    p_marg = np.exp(b - b.max())
    p_marg /= p_marg.sum()
    m = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float32)
    ids1 = torch.stack([torch.zeros(384, dtype=torch.long), torch.arange(384, dtype=torch.long)], dim=1)
    with torch.no_grad():
        p1 = m.forward(ids1)[:, -1, :].exp().numpy()
    p1[:, 1] = 0.0
    content_mask = np.zeros(384, dtype=bool)
    content_mask[content_idx] = True
    max_cond = np.zeros(384)
    max_pmi = np.zeros(384)
    for i in range(384):
        row = p1[i].copy()
        row[~content_mask] = 0.0
        row[i] = 0.0
        j = int(np.argmax(row))
        max_cond[i] = float(row[j])
        max_pmi[i] = float(math.log(max(row[j], 1e-12) / max(p_marg[j], 1e-12)))

    def cos_sim(M: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        U = M / np.where(nrm < 1e-12, 1.0, nrm)
        return U @ U.T

    def div_k10(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
        s1, s2 = S1.copy(), S2.copy()
        np.fill_diagonal(s1, -2.0)
        np.fill_diagonal(s2, -2.0)
        t1 = np.argpartition(s1, -10, axis=1)[:, -10:]
        t2 = np.argpartition(s2, -10, axis=1)[:, -10:]
        return np.array([1.0 - len(set(t1[i]) & set(t2[i])) / len(set(t1[i]) | set(t2[i])) for i in range(384)])

    div_du = div_k10(cos_sim(spaces["1_descriptors"]), cos_sim(spaces["7_unembed_combined"]))
    div_eu = div_k10(cos_sim(spaces["4_embed_combined"]), cos_sim(spaces["7_unembed_combined"]))

    def run_v3(idxs: np.ndarray) -> dict:
        lf = np.array([orig_ann[i]["log_freq"] for i in idxs])
        tests = [
            ("div_desc_to_unembed_vs_max_cond_prob", div_du[idxs], max_cond[idxs]),
            ("div_desc_to_unembed_vs_max_pmi", div_du[idxs], max_pmi[idxs]),
            ("div_embed_to_unembed_vs_max_cond_prob", div_eu[idxs], max_cond[idxs]),
            ("div_embed_to_unembed_vs_max_pmi", div_eu[idxs], max_pmi[idxs]),
        ]
        raw_ps, items = [], []
        for nm, x, y in tests:
            rr, pr = stats.spearmanr(x, y)
            rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(lf)
            rp, pp = stats.pearsonr(rx - np.polyval(np.polyfit(rz, rx, 1), rz), ry - np.polyval(np.polyfit(rz, ry, 1), rz))
            items.append((f"{nm}__spearman", float(rr), float(pr)))
            items.append((f"{nm}__freq_partial", float(rp), float(pp)))
            raw_ps.extend([float(pr), float(pp)])
        qs = bh_fdr(raw_ps)
        return {nm: {"r": round(rv, 4), "p": round(pv, 5), "q_bh_fdr": round(qv, 5)} for (nm, rv, pv), qv in zip(items, qs)}

    v3_results = {"human_all_content": run_v3(content_idx)}
    if low_poly_idx.size >= 30:
        v3_results["human_polysemy_lt2"] = run_v3(low_poly_idx)

    # --- Gender, Pronoun & Kinship Re-Tabulation ---
    human_by_ch = {r["char"]: r for r in human_vocab}
    orig_by_ch = {r["char"]: r for r in orig_ann}
    human_pronouns = [
        {"char": r["char"], "est_count": orig_ann[r["id"]]["est_count"], "register": r["classical_vs_vernacular"], "gloss": r["english_gloss"]}
        for r in human_vocab if r["primary_pos"] == "pronoun"
    ]
    human_pronouns.sort(key=lambda x: x["est_count"], reverse=True)
    kinship_candidates = ["兒", "娘", "女", "姊", "妹", "姐", "童", "子", "親", "家", "君", "侯", "老"]
    kinship_table = [
        {
            "char": ch,
            "est_count": orig_by_ch[ch]["est_count"],
            "human_pos": human_by_ch[ch]["primary_pos"],
            "human_sec_pos": human_by_ch[ch]["secondary_pos"],
            "human_sem": human_by_ch[ch]["primary_sem"],
            "human_polysemy": human_by_ch[ch]["polysemy_uncertainty_0_2"],
            "human_notes": human_by_ch[ch]["notes"],
        }
        for ch in kinship_candidates if ch in human_by_ch
    ]

    # --- Optional Sheet 3 (Translations / Idioms) ---
    sheet3_summary = None
    if trans_rows:
        tkey = {k["blind_item_id"]: k for k in key_data["translations_idioms_key"]}
        scored = []
        idiom_cls_counts = collections.Counter()
        nat_by_source = collections.defaultdict(list)
        for r in trans_rows:
            tid = r.get("blind_item_id", "").strip()
            if tid not in tkey:
                continue
            nat = r.get("natural_chinese_1_5", "").strip()
            is_id = r.get("is_true_idiom", "").strip()
            if nat != "" or is_id != "":
                nat_f = float(nat) if nat else None
                if nat_f is not None:
                    nat_by_source[tkey[tid]["source"]].append(nat_f)
                if is_id:
                    idiom_cls_counts[is_id] += 1
                scored.append({
                    "blind_item_id": tid,
                    "chinese_text": tkey[tid]["chinese_text"],
                    "source": tkey[tid]["source"],
                    "manuscript_gloss": tkey[tid]["manuscript_gloss"],
                    "human_translation": r.get("independent_english_translation", ""),
                    "natural_1_5": nat_f,
                    "is_true_idiom": is_id,
                    "notes": r.get("notes", ""),
                })
        if scored:
            sheet3_summary = {
                "n_scored": len(scored),
                "is_true_idiom_counts": dict(idiom_cls_counts),
                "mean_naturalness_by_source": {k: round(float(np.mean(v)), 2) for k, v in nat_by_source.items()},
                "items": scored,
            }

    # --- Optional Sheet 4 (S->T Ambiguity Verification) ---
    sheet4_summary = None
    if s2t_rows:
        skey = {k["blind_s2t_id"]: k for k in key_data["s2t_ambiguity_key"]}
        verified = []
        exact_match = 0
        for r in s2t_rows:
            sid = r.get("blind_s2t_id", "").strip()
            if sid not in skey:
                continue
            hc = r.get("correct_traditional_char", "").strip()
            if not hc:
                continue
            pm = skey[sid]["pipeline_mapped_to"]
            is_ok = (hc == pm)
            if is_ok:
                exact_match += 1
            verified.append({
                "blind_s2t_id": sid,
                "genre": skey[sid]["genre"],
                "source_simplified_char": skey[sid]["source_simplified_char"],
                "context_excerpt": skey[sid]["context_excerpt"],
                "pipeline_mapped_to": pm,
                "human_correct_char": hc,
                "pipeline_correct": is_ok,
            })
        if verified:
            sheet4_summary = {
                "n_verified": len(verified),
                "pipeline_exact_accuracy": round(exact_match / len(verified), 4),
                "pipeline_error_rate": round(1.0 - exact_match / len(verified), 4),
                "items": verified,
            }

    return {
        "V2_H5_linear_probes": probes,
        "V3_H6_idiom_drift_fdr": v3_results,
        "gender_pronoun_kinship_retabulation": {
            "human_tagged_pronouns": human_pronouns,
            "she_vs_he_counts": {"她": orig_by_ch["她"]["est_count"], "他": orig_by_ch["他"]["est_count"]},
            "kinship_and_person_review": kinship_table,
        },
        "sheet3_translations_idioms_summary": sheet3_summary,
        "sheet4_s2t_human_verification": sheet4_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unblind completed human Chinese linguistic review and recalculate Phase 4 & demographic results.")
    ap.add_argument("--vocab-review", type=Path, help="Completed blinded_chinese_review.xlsx OR blinded_vocab_384.csv")
    ap.add_argument("--translations-review", type=Path, default=None, help="Optional completed blinded_translations_idioms.csv")
    ap.add_argument("--reviewer2", type=Path, default=None, help="Optional second human reviewer .xlsx/.csv for human-human IAA")
    ap.add_argument("--key", type=Path, default=AUDIT_DIR / "ws5_unblinding_key.json", help="Unblinding key JSON")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "ws5_post_human_review_results.json", help="Output JSON path")
    ap.add_argument("--dry-run-with-automated-audit", action="store_true", help="Self-test pipeline using automated audit labels (NOT human review!)")
    args = ap.parse_args()

    orig_ann = json.loads((RESULTS_DIR / "vocab_384_annotated.json").read_text(encoding="utf-8"))
    key_data = json.loads(args.key.read_text(encoding="utf-8"))

    is_dry_run = False
    trans_rows = None
    s2t_rows = None

    if args.dry_run_with_automated_audit:
        is_dry_run = True
        aud = json.loads((AUDIT_DIR / "ws5_linguistic_audit_results.json").read_text(encoding="utf-8"))
        aud_by_id = {r["id"]: r for r in aud["1_vocab_384_audit"]["per_char_audit"]}
        sim_blinded = []
        for k in key_data["vocab_384_key"]:
            ar = aud_by_id[k["orig_vocab_id"]]
            sim_blinded.append({
                "blind_id": k["blind_id"],
                "character": k["display_char"],
                "primary_pos": ar["audit_pos_primary"],
                "secondary_pos": ",".join(ar["audit_pos_secondary"]),
                "primary_sem": ar["audit_sem_primary"],
                "secondary_sem": ",".join(ar["audit_sem_secondary"]),
                "english_gloss": ar["orig_en"],
                "pinyin_readings": ar["multi_reading_pinyin"] or ar["orig_pinyin"],
                "classical_vs_vernacular": ar["register"],
                "polysemy_uncertainty_0_2": str(ar["polysemy_level"]),
                "notes": ar["note"],
            })
        human_vocab, errs = unblind_vocab_rows(sim_blinded, key_data["vocab_384_key"])
    else:
        if not args.vocab_review:
            ap.error("Provide --vocab-review PATH (or --dry-run-with-automated-audit for pipeline self-test).")
        sheets = load_review_input(args.vocab_review)
        if "2_Blinded_Vocab_384" not in sheets:
            raise ValueError(f"Expected sheet '2_Blinded_Vocab_384' in {args.vocab_review}; found {list(sheets.keys())}")
        human_vocab, errs = unblind_vocab_rows(sheets["2_Blinded_Vocab_384"], key_data["vocab_384_key"])
        if "3_Blinded_Translations_Idioms" in sheets:
            trans_rows = sheets["3_Blinded_Translations_Idioms"]
        if args.translations_review:
            trans_rows = read_csv_rows(args.translations_review)
        if "4_S2T_Ambiguity_Check" in sheets:
            s2t_rows = sheets["4_S2T_Ambiguity_Check"]

    if errs:
        print(f"VALIDATION ERRORS ({len(errs)}):")
        for e in errs[:25]:
            print("  -", e)
        sys.exit(2)

    assert len(human_vocab) == 384, f"Expected 384 unblinded rows, got {len(human_vocab)}"

    # IAA: Existing Phase 4 vs Reviewer 1 (on 376 non-punct content chars)
    c_ids = [r["id"] for r in orig_ann if not r["is_control_or_punct"]]
    iaa_vs_existing = {
        "POS": compute_iaa(
            [orig_ann[i]["pos_primary"] for i in c_ids],
            [human_vocab[i]["primary_pos"] for i in c_ids],
            [orig_ann[i]["char"] for i in c_ids],
            [human_vocab[i]["blind_id"] for i in c_ids],
        ),
        "SEM": compute_iaa(
            [orig_ann[i]["semantic_primary"] for i in c_ids],
            [human_vocab[i]["primary_sem"] for i in c_ids],
            [orig_ann[i]["char"] for i in c_ids],
            [human_vocab[i]["blind_id"] for i in c_ids],
        ),
    }

    iaa_r1_vs_r2 = None
    if args.reviewer2:
        sh2 = load_review_input(args.reviewer2)
        hv2, errs2 = unblind_vocab_rows(sh2["2_Blinded_Vocab_384"], key_data["vocab_384_key"])
        if errs2:
            print(f"REVIEWER 2 VALIDATION ERRORS ({len(errs2)}):", errs2[:10])
            sys.exit(2)
        iaa_r1_vs_r2 = {
            "POS": compute_iaa(
                [human_vocab[i]["primary_pos"] for i in c_ids],
                [hv2[i]["primary_pos"] for i in c_ids],
                [orig_ann[i]["char"] for i in c_ids],
                [human_vocab[i]["blind_id"] for i in c_ids],
            ),
            "SEM": compute_iaa(
                [human_vocab[i]["primary_sem"] for i in c_ids],
                [hv2[i]["primary_sem"] for i in c_ids],
                [orig_ann[i]["char"] for i in c_ids],
                [human_vocab[i]["blind_id"] for i in c_ids],
            ),
        }

    recalc = rerun_phase4_and_demographics(human_vocab, orig_ann, trans_rows, s2t_rows, key_data)

    out = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "IS_SYNTHETIC_DRY_RUN_NOT_HUMAN_REVIEW": is_dry_run,
        "input_file": str(args.vocab_review) if args.vocab_review else "DRY_RUN_AUTOMATED_AUDIT",
        "iaa_existing_vs_reviewer1": iaa_vs_existing,
        "iaa_reviewer1_vs_reviewer2": iaa_r1_vs_r2,
        "recalculated_analyses": recalc,
    }
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Recalculation complete (dry_run={is_dry_run}) -> {args.output}")
    print(f"  IAA Existing vs R1 — POS: exact={iaa_vs_existing['POS']['exact_match_rate']:.4f}, "
          f"kappa={iaa_vs_existing['POS']['cohen_kappa']:.4f} {iaa_vs_existing['POS']['cohen_kappa_ci95']}, "
          f"macroF1={iaa_vs_existing['POS']['macro_f1']:.4f} ({iaa_vs_existing['POS']['n_disagreements']} disagreements)")
    print(f"  IAA Existing vs R1 — SEM: exact={iaa_vs_existing['SEM']['exact_match_rate']:.4f}, "
          f"kappa={iaa_vs_existing['SEM']['cohen_kappa']:.4f} {iaa_vs_existing['SEM']['cohen_kappa_ci95']}, "
          f"macroF1={iaa_vs_existing['SEM']['macro_f1']:.4f} ({iaa_vs_existing['SEM']['n_disagreements']} disagreements)")
    hp = recalc["V2_H5_linear_probes"]["human_all_content"]["by_space"]
    print(f"  Re-run Probes (n={recalc['V2_H5_linear_probes']['human_all_content']['n_chars']}): "
          f"POS desc={hp['1_descriptors']['pos_acc']:.3f} in_proj={hp['3_input_proj_desc']['pos_acc']:.3f} "
          f"unemb={hp['7_unembed_combined']['pos_acc']:.3f} in_word={hp['2_input_word']['pos_acc']:.3f}")


if __name__ == "__main__":
    main()
