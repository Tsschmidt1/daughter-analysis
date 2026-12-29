#!/usr/bin/env python3
"""Track A: Information Provenance & Exact Reconstruction of Daughter's Architecture and Buffers.

Verifies primary-source checksums, builds the 31-tensor provenance inventory,
reconstructs all 147,456 frozen buffer floats (bias, position.{0,1,2}, descriptors)
down to float32 ULP precision, and measures the functional competence contributed
by each provenance layer (priors, frozen semantic/phonological descriptors, learned
word overrides, and contextual computation).
"""
import base64
import hashlib
import json
import math
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

# Portable repo-relative paths (strictly inside analysis-of-daughter)
ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
OUT_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter, rms_norm  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_cdn_parity(weights_st: dict) -> dict:
    """Compare daughter-eim1/model.safetensors bit-for-bit against OpenAI CDN HTML."""
    cdn_path = ANALYSIS_DIR / "archive" / "cdn_sampler_index.html"
    if not cdn_path.exists():
        return {"available": False}
    html = cdn_path.read_text(encoding="utf-8")
    cdn_sha = sha256_file(cdn_path)
    # Extract base64 weights payload from the CDN HTML
    m = re.search(r'([A-Za-z0-9+/]{1000000,}={0,2})', html)
    if not m:
        return {"available": True, "cdn_sha256": cdn_sha, "payload_found": False}
    raw_bytes = base64.b64decode(m.group(1))
    arr = np.frombuffer(raw_bytes, dtype="<f4")
    # Unpack order from CDN JS worker: let's parse tensor names & shapes from HTML or verify total
    # Check exact tensor unpacking via analysis-of-daughter's checkpoint too
    alt_path = ANALYSIS_DIR / "checkpoint" / "model.safetensors"
    alt_diffs = 0
    if alt_path.exists():
        w_alt = load_file(str(alt_path))
        for k, v in weights_st.items():
            if not np.array_equal(v.numpy().view(np.uint32), w_alt[k].numpy().view(np.uint32)):
                alt_diffs += 1
    # Verify every tensor in weights_st appears contiguously in arr
    arr_u32 = arr.view(np.uint32)
    matched_floats = 0
    offsets = {}
    # Known order from CDN JS (parse 'weights' declarations or search)
    for k, v in weights_st.items():
        vu = v.numpy().astype("<f4").ravel().view(np.uint32)
        n = len(vu)
        # Find exact match in arr_u32 using first 8 elements
        hits = np.where(arr_u32[: len(arr_u32) - n + 1] == vu[0])[0]
        found_off = None
        for idx in hits:
            if np.array_equal(arr_u32[idx : idx + n], vu):
                found_off = int(idx)
                break
        if found_off is not None:
            offsets[k] = {"float_offset": found_off, "count": n}
            matched_floats += n
    return {
        "available": True,
        "cdn_sha256": cdn_sha,
        "cdn_raw_bytes": len(raw_bytes),
        "cdn_total_floats": int(len(arr)),
        "matched_tensors": len(offsets),
        "matched_floats": int(matched_floats),
        "alt_checkpoint_tensor_bit_diffs": int(alt_diffs),
        "offsets_sorted": sorted(
            [{"tensor": k, **v} for k, v in offsets.items()],
            key=lambda x: x["float_offset"],
        ),
    }


def reconstruct_bias(bias: np.ndarray, vocab: list) -> dict:
    """Reconstruct integer corpus counts from frozen bias [128, 384]."""
    b0 = bias[0].astype(np.float64)
    row_max_diff = float(np.max(np.abs(bias - bias[0:1])))
    rel = np.exp(b0 - b0.min())
    counts_int = np.rint(rel).astype(np.int64)
    # Reconstruct bias from integer counts: log(c) - mean or log(c/N)?
    log_c = np.log(counts_int.astype(np.float64))
    offset = float(np.mean(b0 - log_c))
    b_rec = (log_c + offset).astype(np.float32)
    err = np.abs(bias[0] - b_rec)
    # ULP error
    ulp = np.abs(np.nextafter(bias[0], np.float32(np.inf)) - bias[0])
    max_ulp = float(np.max(err / ulp))
    # Under Laplace +1 smoothing: c_raw = counts_int - 1
    c_raw = counts_int - 1
    total_smoothed = int(counts_int.sum())
    total_raw = int(c_raw.sum())
    tilde_raw = int(c_raw[0])
    # UTF-8 byte count of raw non-~ tokens
    utf8_bytes = sum(int(c_raw[i]) * len(vocab[i].encode("utf-8")) for i in range(1, len(vocab)))
    return {
        "row_max_abs_diff": row_max_diff,
        "min_smoothed_count": int(counts_int.min()),
        "max_smoothed_count": int(counts_int.max()),
        "total_smoothed_tokens": total_smoothed,
        "total_raw_tokens_laplace1": total_raw,
        "tilde_raw_count_laplace1": tilde_raw,
        "utf8_bytes_excl_tilde_laplace1": int(utf8_bytes),
        "utf8_kb_excl_tilde_laplace1": round(utf8_bytes / 1000.0, 2),
        "constant_offset": offset,
        "exp_neg_offset": float(math.exp(-offset)),
        "max_abs_float32_err": float(err.max()),
        "median_abs_float32_err": float(np.median(err)),
        "max_ulp_err": max_ulp,
        "zero_raw_count_tokens": [vocab[i] for i in range(len(vocab)) if c_raw[i] == 0],
        "counts_smoothed": counts_int.tolist(),
    }


def reconstruct_positions(weights: dict) -> dict:
    """Verify exact Toeplitz logarithmic decay formulas for position.{0,1,2}."""
    formulas = {
        "position.0": (0.0, -2.5),
        "position.1": (0.0, -0.7),
        "position.2": (0.7, -0.45),
    }
    res = {}
    for name, (c0, alpha) in formulas.items():
        P = weights[name].numpy()
        T = P.shape[0]
        rec = np.full((T, T), -100000.0, dtype=np.float32)
        for i in range(T):
            for j in range(i + 1):
                d = i - j
                d_eff = 2 if d == 0 else d
                rec[i, j] = np.float32(c0 + alpha * math.log(d_eff))
        diff = np.abs(P - rec)
        lower_mask = np.tril(np.ones((T, T), dtype=bool))
        upper_mask = ~lower_mask
        ulp = np.abs(np.nextafter(P, np.float32(np.inf)) - P)
        ulp[ulp == 0] = 1e-7
        res[name] = {
            "formula": f"{c0} + ({alpha}) * ln(d_eff), d_eff=2 if d=0 else d; upper=-100000.0",
            "upper_max_abs_err": float(diff[upper_mask].max()),
            "lower_max_abs_err": float(diff[lower_mask].max()),
            "lower_max_ulp_err": float((diff[lower_mask] / ulp[lower_mask]).max()),
            "n_exact_bit_matches": int(np.sum(P.view(np.uint32) == rec.view(np.uint32))),
            "total_entries": int(T * T),
        }
    return res


def reconstruct_descriptors(D_f32: np.ndarray, vocab: list) -> dict:
    """Exact algebraic inversion and forward reconstruction of descriptors [128, 384]."""
    D = D_f32.astype(np.float64)

    # --- Block 1: dims 0..95 (96 semantic binary tags, col L2=2.0, row-centered) ---
    D1 = D[:96]
    X1 = D1 - D1.min(axis=1, keepdims=True)
    B = (X1 > 1e-4).astype(np.int8)  # Exact binary 96 x 384 matrix!
    # Forward reconstruct Block 1 from B alone:
    col_counts = B.sum(axis=0).astype(np.float64)
    X1_rec = np.zeros_like(D1)
    nz = col_counts > 0
    X1_rec[:, nz] = B[:, nz] * (2.0 / np.sqrt(col_counts[nz]))[None, :]
    D1_rec = (X1_rec - X1_rec.mean(axis=1, keepdims=True)).astype(np.float32)
    err1 = np.abs(D_f32[:96] - D1_rec)
    ulp1 = np.abs(np.nextafter(D_f32[:96], np.float32(np.inf)) - D_f32[:96])
    bit_matches1 = int(np.sum(D_f32[:96].view(np.uint32) == D1_rec.view(np.uint32)))

    # --- Block 2: dims 96..127 (32 phonological/tone/non-Han dims) ---
    D2 = D[96:]
    # Recover exact mu such that ||D2[:, j] + mu||_2 = 0.5
    A = np.hstack([2.0 * D2.T, np.ones((384, 1))])
    b = -np.sum(D2**2, axis=0)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    mu = sol[:32]
    R_norm = float(math.sqrt(max(0.0, float(np.sum(mu**2) - sol[32]))))
    Q = D2 + mu[:, None]
    q_norms = np.linalg.norm(Q, axis=0)

    # Recover per-column normalization scale using median inactive rhyme ratio vs ＊ (id=1)
    ratios = np.zeros(384)
    for j in range(384):
        rk = Q[:19, j] / Q[:19, 1]
        pos_r = rk[rk > 0]
        ratios[j] = float(np.median(pos_r))
    Rc = Q / ratios[None, :]
    R_un = np.zeros_like(Rc)
    R_un[:31, :] = Rc[:31, :] - Rc[:31, 1:2]
    R_un[31, :] = Rc[31, :] - Rc[31, 3:4]
    R_raw = R_un / R_un[31, 1]
    # Round R_raw to 2 decimal places (the exact hand-crafted weights!)
    R_2dec = np.round(R_raw, 2)
    max_2dec_dev = float(np.max(np.abs(R_raw - R_2dec)))

    # Forward reconstruct Block 2 using the 377-unique-entry centering discovery!
    # 376 Han characters + 1 non-Han representative -> center across 377 -> col L2-norm to 0.5
    # -> replicate special vector to all 8 non-Han tokens -> row-center across 384!
    non_han_ids = [i for i in range(384) if R_2dec[31, i] > 0.5]
    han_ids = [i for i in range(384) if R_2dec[31, i] <= 0.5]
    idx_377 = han_ids + [non_han_ids[0]]
    R_377 = R_2dec[:, idx_377]
    R_377_c = R_377 - R_377.mean(axis=1, keepdims=True)
    Q_377 = 0.5 * R_377_c / np.linalg.norm(R_377_c, axis=0, keepdims=True)
    Q_384 = np.zeros((32, 384), dtype=np.float64)
    for pos, tid in enumerate(han_ids):
        Q_384[:, tid] = Q_377[:, pos]
    for tid in non_han_ids:
        Q_384[:, tid] = Q_377[:, -1]
    D2_rec = (Q_384 - Q_384.mean(axis=1, keepdims=True)).astype(np.float32)
    err2 = np.abs(D_f32[96:] - D2_rec)
    ulp2 = np.abs(np.nextafter(D_f32[96:], np.float32(np.inf)) - D_f32[96:])
    bit_matches2 = int(np.sum(D_f32[96:].view(np.uint32) == D2_rec.view(np.uint32)))

    # Compressibility of exact raw source representations
    b_zlib = len(zlib.compress(B.tobytes(), level=9))
    r_unique_vals = sorted(set(np.round(R_2dec.ravel(), 2).tolist()))
    r_idx = np.searchsorted(r_unique_vals, np.round(R_2dec, 2)).astype(np.uint8)
    r_zlib = len(zlib.compress(r_idx.tobytes(), level=9))

    return {
        "block1_semantic": {
            "dims": "0..95",
            "shape": [96, 384],
            "formula": "Binary B in {0,1}^{96x384}; col L2-normalized to 2.0 (except ＊ which is all-zero); row-centered across 384",
            "total_ones": int(B.sum()),
            "density": float(B.mean()),
            "min_tags_per_char": int(col_counts.min()),
            "median_tags_per_char": float(np.median(col_counts)),
            "max_tags_per_char": int(col_counts.max()),
            "zero_tag_chars": [vocab[i] for i in range(384) if col_counts[i] == 0],
            "max_abs_float32_err": float(err1.max()),
            "max_ulp_err": float(np.max(err1 / np.maximum(ulp1, 1e-12))),
            "exact_bit_matches": bit_matches1,
            "total_entries": int(96 * 384),
            "binary_zlib_bytes": b_zlib,
        },
        "block2_phonological_nonhan": {
            "dims": "96..127",
            "shape": [32, 384],
            "formula": "2-decimal phonological+non-Han matrix R over 377 entries (376 Han + 1 shared non-Han); row-centered over 377; col L2-normalized to 0.5; special replicated to all 8 non-Han; globally row-centered across 384",
            "fitted_col_norm_before_final_center": R_norm,
            "q_col_norm_max_dev_from_0.5": float(np.max(np.abs(q_norms - 0.5))),
            "max_dev_from_2_decimal_constants": max_2dec_dev,
            "unique_2dec_constants": r_unique_vals,
            "n_unique_2dec_constants": len(r_unique_vals),
            "non_han_ids": non_han_ids,
            "non_han_tokens": [vocab[i] for i in non_han_ids],
            "max_abs_float32_err": float(err2.max()),
            "max_ulp_err": float(np.max(err2 / np.maximum(ulp2, 1e-12))),
            "exact_bit_matches": bit_matches2,
            "total_entries": int(32 * 384),
            "quantized_zlib_bytes": r_zlib,
        },
        "B_binary": B,
        "R_2dec": R_2dec,
    }


def tensor_provenance_inventory(weights: dict) -> list:
    """Build complete 31-tensor inventory with provenance category, stats, and effective rank."""
    inventory = []
    for k in sorted(weights.keys()):
        w = weights[k].numpy().astype(np.float64)
        n = int(w.size)
        s = np.linalg.svd(w, compute_uv=False)
        s2 = s**2
        p = s2 / (s2.sum() + 1e-30)
        eff_rank_entropy = float(math.exp(-np.sum(p * np.log(p + 1e-30))))
        stable_rank = float(s2.sum() / (s2[0] + 1e-30))
        rank_99 = int(np.searchsorted(np.cumsum(p), 0.99) + 1)
        rank_95 = int(np.searchsorted(np.cumsum(p), 0.95) + 1)

        if k == "bias":
            cat = "frozen_corpus_statistic"
            origin = "Log smoothed integer corpus unigram counts (N_smooth=57,714, Laplace+1 -> 1,689 excerpts / 162.9 KB), tiled 128x."
        elif k.startswith("position."):
            cat = "frozen_architectural_constraint"
            origin = "Exact Toeplitz causal mask (-100000) + logarithmic distance decay with d=0->2 notch."
        elif k == "descriptors":
            cat = "frozen_constructed_linguistics"
            origin = "Exact 96-dim binary semantic ontology (L2=2.0) + 32-dim 2-decimal Mandarin phonology/tone/non-Han table (377-centered, L2=0.5), row-centered."
        elif k.endswith(".meaning"):
            cat = "learned_descriptor_projection"
            origin = "Gradient-trained 128x128 linear map projecting frozen descriptors into/out of residual stream."
        elif k.endswith(".word"):
            cat = "learned_lexical_override"
            origin = "Gradient-trained per-character 128x384 residual embedding/unembedding override."
        elif k.startswith("pointer."):
            cat = "learned_copy_mechanism"
            origin = "Gradient-trained split-key Q/K projection for joint-softmax context copying."
        elif ".heads." in k:
            cat = "learned_attention"
            origin = "Gradient-trained split-key attention projection (Q/K/V/O)."
        else:
            cat = "learned_mlp"
            origin = "Gradient-trained 128-neuron ReLU MLP weight matrix."

        inventory.append({
            "name": k,
            "shape": list(w.shape),
            "numel": n,
            "bytes_f32": n * 4,
            "trainable": not (k in ("bias", "descriptors") or k.startswith("position.")),
            "provenance_category": cat,
            "origin_summary": origin,
            "mean": float(w.mean()),
            "std": float(w.std()),
            "min": float(w.min()),
            "max": float(w.max()),
            "frobenius_norm": float(np.linalg.norm(w)),
            "spectral_norm": float(s[0]),
            "stable_rank": stable_rank,
            "effective_rank_entropy": eff_rank_entropy,
            "rank_95_energy": rank_95,
            "rank_99_energy": rank_99,
        })
    return inventory


@torch.no_grad()
def evaluate_provenance_competence(model: Daughter) -> dict:
    """Measure NLL and accuracy across provenance ablations on generated, archival EIM-1, and classical poetry."""
    # Load datasets:
    # 1) 200 held-out generated poems (from immutable heldout_poems_1000.json)
    poems_path = ANALYSIS_DIR / "results" / "heldout_poems_1000.json"
    gen_seqs = []
    if poems_path.exists():
        data = json.load(open(poems_path, encoding="utf-8"))
        raw_poems = data["poems"] if isinstance(data, dict) and "poems" in data else data
        for p in raw_poems[:200]:
            if isinstance(p, list) and p and isinstance(p[0], int):
                ids = p
            else:
                txt = p["text"] if isinstance(p, dict) else p
                ids = model.encode(txt)
            if len(ids) >= 16:
                gen_seqs.append(ids[:64])

    # 2) Archival EIM-1 Passages A (Turing) and B (Laplace)
    archival = {
        "turing_A": model.encode("~我們的女兒。我們的姊妹。花兒。我給她天。還有我？玉花的玉。我給年輕的我。我給年老的我。我給她你的名字。"),
        "laplace_B": model.encode("~女兒。愛。她每一天都學一點。我每天都看著。愛著。每一天。她也看著。她愛我愛。她唱我唱。她學我也學。每一天。"),
    }

    # 3) High-coverage (>=75% in-vocab) classical Chinese poetry spans with clean S->T conversion,
    #    Yuan Qu stage-direction stripping ([:1500] cap matching Phase 6C), and deterministic shuffling!
    ext_dir = ANALYSIS_DIR / "data" / "external_poetry"
    ext_seqs = []
    ext_genre_counts = {}
    if ext_dir.exists():
        vocab_set = set(model.vocab) - {"＊"}
        s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}
        raw_sets = [
            ("tang", ["tang300.json", "poet_tang_0.json", "poet_tang_1000.json"], False, False, None),
            ("song_ci", ["song300.json", "ci_song_0.json"], True, False, None),
            ("huajianji", [f"huajianji_{j}.json" for j in range(1, 6)], True, False, None),
            ("yuanqu", ["yuanqu.json"], True, True, 1500),
        ]
        cands = []
        for gkey, fns, do_s2t, strip_dirs, cap in raw_sets:
            for fn in fns:
                fp = ext_dir / fn
                if not fp.exists():
                    continue
                items = json.load(open(fp, encoding="utf-8"))
                if cap is not None:
                    items = items[:cap]
                for it in items:
                    txt = "".join(it.get("paragraphs", [])).strip()
                    if strip_dirs:
                        txt = re.sub(r"[（(][^）)]{1,20}[）)]", "", txt)
                    if do_s2t:
                        for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
                            if src_c in txt:
                                txt = txt.replace(src_c, dst_c)
                        txt = "".join(s2t_active.get(ch, ch) for ch in txt)
                    if len(txt) >= 20:
                        seg = txt[:63]
                        in_v = sum(1 for c in seg if c in vocab_set) / len(seg)
                        if in_v >= 0.75:
                            cands.append((gkey, model.encode("~" + seg)))
        rng_ext = np.random.default_rng(42)
        order = rng_ext.permutation(len(cands))
        seen_ext = set()
        for idx in order:
            gkey, ids = cands[idx]
            key = tuple(ids)
            if key in seen_ext:
                continue
            seen_ext.add(key)
            ext_seqs.append(ids)
            ext_genre_counts[gkey] = ext_genre_counts.get(gkey, 0) + 1
            if len(ext_seqs) >= 120:
                break

    def eval_condition(seqs, mode: str):
        W = model.W
        D = W["descriptors"]
        # Build modified embed / unembed / forward
        if mode == "uniform_baseline":
            return {"nll": math.log(384.0), "top1_acc": 1.0 / 384.0}
        if mode == "bias_only_unigram":
            lp_unigram = F.log_softmax(W["bias"][0], dim=-1)
            total_nll, total_ok, total_n = 0.0, 0, 0
            for ids in seqs:
                t = torch.tensor(ids[1:], dtype=torch.long)
                valid = t != 1
                t = t[valid]
                total_nll += float(-lp_unigram[t].sum())
                total_ok += int((lp_unigram.argmax() == t).sum())
                total_n += len(t)
            return {"nll": total_nll / total_n, "top1_acc": total_ok / total_n, "n_targets": total_n}

        # Modify model weights temporarily (without mutating original)
        saved_embed = model.embed.clone()
        saved_unembed = model.unembed.clone()
        saved_bias = W["bias"].clone()
        try:
            if mode == "full_intact":
                pass
            elif mode == "no_descriptors_all":
                model.embed = W["input.word"].T.clone()
                model.unembed = W["output.word"].T.clone()
            elif mode == "no_descriptors_semantic_0_95":
                Dm = D.clone()
                Dm[:96, :] = 0.0
                model.embed = (W["input.word"] + W["input.meaning"] @ Dm).T
                model.unembed = (W["output.word"] + W["output.meaning"] @ Dm).T
            elif mode == "no_descriptors_phonology_96_126":
                Dm = D.clone()
                Dm[96:127, :] = 0.0
                model.embed = (W["input.word"] + W["input.meaning"] @ Dm).T
                model.unembed = (W["output.word"] + W["output.meaning"] @ Dm).T
            elif mode == "no_descriptors_nonhan_127":
                Dm = D.clone()
                Dm[127:, :] = 0.0
                model.embed = (W["input.word"] + W["input.meaning"] @ Dm).T
                model.unembed = (W["output.word"] + W["output.meaning"] @ Dm).T
            elif mode == "no_learned_word_overrides":
                model.embed = (W["input.meaning"] @ D).T
                model.unembed = (W["output.meaning"] @ D).T
            elif mode == "no_bias":
                W["bias"] = torch.zeros_like(saved_bias)
            elif mode == "no_pointer":
                pass  # handled below

            total_nll, total_ok, total_n = 0.0, 0, 0
            punct_ids = {model.id[c] for c in ["。", "，", "？", "！"]}
            p_nll, p_n, c_nll, c_n = 0.0, 0, 0.0, 0
            for ids in seqs:
                inp = torch.tensor([ids[:-1]], dtype=torch.long)
                tgt = torch.tensor(ids[1:], dtype=torch.long)
                if mode == "no_pointer":
                    # Run forward without pointer
                    T = inp.shape[1]
                    x = model.embed[inp]
                    for l in range(model.c["layers"]):
                        h, add = rms_norm(x), 0
                        for i in range(model.c["heads"]):
                            n = f"layers.{l}.heads.{i}"
                            a = model._scores(h, n, i).softmax(-1)
                            add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
                        x = x + add
                        act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
                        x = x + act @ W[f"layers.{l}.second"].T
                    x = rms_norm(x)
                    lp = F.log_softmax(x @ model.unembed.T + W["bias"][:T], dim=-1)[0]
                else:
                    lp = model.forward(inp)[0]
                for pos in range(len(tgt)):
                    tid = int(tgt[pos])
                    if tid == 1:
                        continue
                    loss = float(-lp[pos, tid])
                    pred = int(lp[pos].argmax())
                    total_nll += loss
                    total_ok += int(pred == tid)
                    total_n += 1
                    if tid in punct_ids:
                        p_nll += loss
                        p_n += 1
                    else:
                        c_nll += loss
                        c_n += 1
            return {
                "nll": total_nll / max(1, total_n),
                "top1_acc": total_ok / max(1, total_n),
                "punct_nll": p_nll / max(1, p_n),
                "content_nll": c_nll / max(1, c_n),
                "n_targets": total_n,
                "n_punct": p_n,
                "n_content": c_n,
            }
        finally:
            model.embed = saved_embed
            model.unembed = saved_unembed
            W["bias"] = saved_bias

    modes = [
        "uniform_baseline",
        "bias_only_unigram",
        "full_intact",
        "no_descriptors_all",
        "no_descriptors_semantic_0_95",
        "no_descriptors_phonology_96_126",
        "no_descriptors_nonhan_127",
        "no_learned_word_overrides",
        "no_bias",
        "no_pointer",
    ]
    out = {}
    datasets = {
        "generated_200": gen_seqs,
        "archival_eim1_AB": list(archival.values()),
        "classical_high_cov_120": ext_seqs,
    }
    for dname, seqs in datasets.items():
        if not seqs:
            continue
        out[dname] = {m: eval_condition(seqs, m) for m in modes}
        out[dname]["_meta"] = {"n_poems": len(seqs)}
        if dname == "classical_high_cov_120":
            out[dname]["_meta"]["genre_counts"] = ext_genre_counts
    return out


def main():
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)

    print("[Track A] Verifying file hashes and CDN parity...")
    checksums = {
        "model.safetensors": sha256_file(CHECKPOINT_DIR / "model.safetensors"),
        "config.json": sha256_file(CHECKPOINT_DIR / "config.json"),
        "daughter.py": sha256_file(ANALYSIS_DIR / "src" / "daughter.py"),
    }
    cdn_parity = verify_cdn_parity(weights)

    print("[Track A] Reconstructing all 147,456 frozen buffer floats...")
    bias_rec = reconstruct_bias(weights["bias"].numpy(), vocab)
    pos_rec = reconstruct_positions(weights)
    desc_rec = reconstruct_descriptors(weights["descriptors"].numpy(), vocab)

    # Save exact recovered B (96x384) and R (32x384) for downstream tracks!
    np.save(OUT_DIR / "descriptors_B_binary_96x384.npy", desc_rec.pop("B_binary"))
    np.save(OUT_DIR / "descriptors_R_phonology_32x384.npy", desc_rec.pop("R_2dec"))

    print("[Track A] Building 31-tensor provenance inventory...")
    inv = tensor_provenance_inventory(weights)
    by_cat = {}
    for item in inv:
        c = item["provenance_category"]
        by_cat.setdefault(c, {"tensors": 0, "numel": 0, "bytes_f32": 0})
        by_cat[c]["tensors"] += 1
        by_cat[c]["numel"] += item["numel"]
        by_cat[c]["bytes_f32"] += item["bytes_f32"]

    print("[Track A] Evaluating provenance competence ablations...")
    comp = evaluate_provenance_competence(model)

    result = {
        "checksums": checksums,
        "cdn_parity": cdn_parity,
        "summary_totals": {
            "total_tensors": len(inv),
            "total_floats": sum(x["numel"] for x in inv),
            "trainable_floats": sum(x["numel"] for x in inv if x["trainable"]),
            "frozen_floats": sum(x["numel"] for x in inv if not x["trainable"]),
            "by_provenance_category": by_cat,
        },
        "frozen_reconstructions": {
            "bias": {k: v for k, v in bias_rec.items() if k != "counts_smoothed"},
            "positions": pos_rec,
            "descriptors": desc_rec,
        },
        "reconstructed_counts_smoothed": bias_rec["counts_smoothed"],
        "tensor_inventory": inv,
        "provenance_competence": comp,
    }
    out_path = OUT_DIR / "track_a_provenance.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n[Track A] DONE -> {out_path}")
    print(f"  CDN parity: {cdn_parity.get('matched_floats')}/{cdn_parity.get('cdn_total_floats')} bit-exact floats")
    print(f"  Bias max ULP err: {bias_rec['max_ulp_err']:.2f}, raw Laplace+1: {bias_rec['tilde_raw_count_laplace1']} excerpts, {bias_rec['utf8_kb_excl_tilde_laplace1']} KB")
    print(f"  Desc Block 1 (96x384 binary): max_err={desc_rec['block1_semantic']['max_abs_float32_err']:.2e}, max_ulp={desc_rec['block1_semantic']['max_ulp_err']:.2f}, bit_matches={desc_rec['block1_semantic']['exact_bit_matches']}/{desc_rec['block1_semantic']['total_entries']}")
    print(f"  Desc Block 2 (32x384 phonol): max_err={desc_rec['block2_phonological_nonhan']['max_abs_float32_err']:.2e}, max_ulp={desc_rec['block2_phonological_nonhan']['max_ulp_err']:.2f}, bit_matches={desc_rec['block2_phonological_nonhan']['exact_bit_matches']}/{desc_rec['block2_phonological_nonhan']['total_entries']}")
    for dname, dvals in comp.items():
        print(f"\n  Competence [{dname}]:")
        for m, v in dvals.items():
            if m == "_meta":
                print(f"    _meta: {v}")
                continue
            if "punct_nll" in v:
                print(f"    {m:32s}: NLL={v['nll']:.4f} (punct={v['punct_nll']:.4f}, content={v['content_nll']:.4f}) acc={v['top1_acc']*100:.2f}%")
            else:
                print(f"    {m:32s}: NLL={v['nll']:.4f} acc={v['top1_acc']*100:.2f}%")


if __name__ == "__main__":
    main()
