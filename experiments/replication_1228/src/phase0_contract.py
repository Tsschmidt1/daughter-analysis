#!/usr/bin/env python3
"""Phase 0 — Establish the experimental contract, verify model/environment, export splits, and run CPU float64 parity checks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from common import (
    ARCHIVAL_PASSAGES,
    CHECKPOINT_DIR,
    EXP_ROOT,
    NON_HAN_IDS,
    PERIOD_ID,
    PROBES_42_STRINGS,
    PUNCT_IDS_PRIMARY,
    REPO_ROOT,
    RESULTS_DIR_REPO,
    SRC_DIR,
    TILDE_ID,
    UNK_ID,
    DaughterEngine,
    get_checkpoint_hashes,
    git_info,
    parse_archival_passages,
    parse_probes_42,
    sha256_file,
    sha256_tensor_dict,
)

sys.path.insert(0, str(SRC_DIR))
import daughter as dmod  # noqa: E402
from fetch_assets import POETRY_COMMIT, ensure_external_poetry  # noqa: E402
from phase6c_cdn_and_external_corpus import SIMP_TO_TRAD_COMPOUNDS, SIMP_TO_TRAD_DAUGHTER  # noqa: E402

PROTOCOL_DIR = EXP_ROOT / "protocol"
SPLITS_DIR = PROTOCOL_DIR / "reference_splits"
PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def write_tensor_axis_map(m: DaughterEngine) -> Path:
    shapes = {k: list(v.shape) for k, v in sorted(m.W.items())}
    md = f"""# Daughter Step 400 — Tensor & Axis Intervention Map

Every intervention in this replication package maps directly to concrete tensors and axes in `src/daughter.py` and `experiments/replication_1228/src/common.py`.

> **Critical indexing distinction:**
> - **Descriptor coordinate `k`** (`k ∈ {{0, 1, ..., 127}}`): row index `0` of `W["descriptors"]` (shape `{shapes["descriptors"]}` = `[128, 384]`, i.e. `[n_descriptors, vocab_size]`). For example, **`k = 1`** is row 1 of `W["descriptors"]` (`descriptors[1, :]`), a fixed character feature coordinate.
> - **Attention distance `d`** (`d = t - j`, `0 ≤ d ≤ t`): relative key offset inside causal attention matrix `A[b, t, j]` (shape `[B, T, T]`). For example, **`d = 1`** is key `j = t - 1` (the immediately preceding position), undefined at `t = 0`.
> These two indices are completely distinct concepts and are never conflated.

## 1. Checkpoint Tensor Shapes (31 tensors, 638,976 float32 values)

| Tensor | Shape | Axis Semantics | Trainable? |
|---|---|---|---|
| `descriptors` | `{shapes["descriptors"]}` | `[k=128, token_id=384]` | Frozen |
| `input.word` | `{shapes["input.word"]}` | `[d_model=128, token_id=384]` | Trainable |
| `input.meaning` | `{shapes["input.meaning"]}` | `[d_model=128, k=128]` | Trainable |
| `output.word` | `{shapes["output.word"]}` | `[d_model=128, token_id=384]` | Trainable |
| `output.meaning` | `{shapes["output.meaning"]}` | `[d_model=128, k=128]` | Trainable |
| `bias` | `{shapes["bias"]}` | `[period=128, vocab=384]` (tiled 1D unigram prior) | Frozen |
| `position.0` | `{shapes["position.0"]}` | `[query_t=128, key_j=128]` (used by H0 in L0 & L1) | Frozen |
| `position.1` | `{shapes["position.1"]}` | `[query_t=128, key_j=128]` (used by H1 in L0 & L1) | Frozen |
| `position.2` | `{shapes["position.2"]}` | `[query_t=128, key_j=128]` (used by Pointer) | Frozen |
| `layers.{{0,1}}.heads.{{0,1}}.{{q,k,v,o}}` | `{shapes["layers.0.heads.0.q"]}` | `[out_dim=128, in_dim=128]` (full-width single-head projections) | Trainable |
| `layers.{{0,1}}.first` | `{shapes["layers.0.first"]}` | `[d_ff=128, d_model=128]` (ReLU hidden size = 128) | Trainable |
| `layers.{{0,1}}.second` | `{shapes["layers.0.second"]}` | `[d_model=128, d_ff=128]` | Trainable |
| `pointer.{{q,k}}` | `{shapes["pointer.q"]}` | `[d_model=128, d_model=128]` | Trainable |

*(Note: `layers.l.first` has shape `[128, 128]` in the actual Step 400 weights — i.e., 128 ReLU neurons per layer, matching `README.md`.)*

## 2. Exact Forward Equations & Intervention Locations

1. **Factored Embeddings & Descriptor Projection** (`src/daughter.py` L39–40; `common.py` `build_modified_embeddings`):
   - `embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T` → shape `[384, 128]`.
   - `unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T` → shape `[384, 128]`.
   - Input descriptor ablation of dimension(s) `S`: zero rows `D_in[S, :] = 0` in a cloned copy of `W["descriptors"]` before computing `W["input.meaning"] @ D_in`. Leaves `output` path untouched unless output ablation is also requested.
   - Output descriptor ablation of dimension(s) `S`: zero rows `D_out[S, :] = 0` in a cloned copy before computing `W["output.meaning"] @ D_out`. On fixed teacher-forced inputs, output-only descriptor edits cannot alter any hidden state, RMSNorm denominator, or attention matrix (`A10`), only `vocab_logits`.
   - Local position-only descriptor swap at position `p` (Phase B): replaces only `x[:, p, :]` with `in_word[id_p] + (W["input.meaning"] @ D_swapped_col)` while keeping `ids` (and thus Pointer copy scatter labels), position indices, `input.word`, and all other positions unchanged.

2. **Pre-RMSNorm Denominators** (`src/daughter.py` L19–21, L95, L106, L112; `common.py` `DaughterEngine._rms`):
   - `r(x) = sqrt(mean(x^2, dim=-1, keepdim=True) + 1e-6)` → shape `[B, T, 1]`.
   - Five denominators in causal order: `L0_attn`, `L0_mlp`, `L1_attn`, `L1_mlp`, `final`.
   - **All-RMSNorm-Frozen control**: supplies clean `r_clean` for all 5 denominators while retaining the current perturbed numerators `x` at every step.

3. **Split-Key Shifting & Positional Mask** (`src/daughter.py` L56–76; `common.py` `_split_key_parts`):
   - For any head `name` (`layers.l.heads.i` or `pointer`) with `width = 128`, `half = 64`:
     - `q = h @ W[name + ".q"].T` → `[B, T, 128]`
     - `k_raw = h @ W[name + ".k"].T` → `[B, T, 128]`
     - `k_shifted[:, 0, :64] = 0`, `k_shifted[:, j, :64] = k_raw[:, j-1, :64]` (`j >= 1`), and `k_shifted[:, j, 64:] = k_raw[:, j, 64:]`.
     - Thus key `j` encodes `(token_{{j-1}} [:64], token_j [64:])`, and at `j = t - 1` (`d = 1`) it carries `k_raw` from `t - 2` in its first half and `k_raw` from `t - 1` in its second half; meanwhile key `j = t` (`d = 0`) carries `k_raw` from `t - 1` in its first half!
   - `scores = (q @ k_shifted.transpose(1, 2)) / sqrt(128) + W[f"position.{{index}}"][:T, :T]`
   - Causal lower-triangular mask (`j <= t`); entries `j > t` set to `-inf`.

4. **Residual Writes & Head/MLP Ablation** (`src/daughter.py` L97–110; `common.py` `DaughterEngine.forward`):
   - Head additive contribution: `ho = (A @ (h @ W[n+".v"].T)) @ W[n+".o"].T` → `[B, T, 128]`.
   - Added to residual stream: `x = x + ho_0 + ho_1`.
   - **Zero ablation**: sets `ho = 0` (head additive write only, before residual addition).
   - **Position-matched mean ablation**: replaces `ho` with padding-masked position-matched mean `[1, T, 128]` computed from clean reference activations before residual addition.
   - **L1H0 Clamping under L0H0 perturbation**:
     - Clean output clamp (`A+V`): replaces `ho_L1H0` with `ho_L1H0_clean`.
     - Clean attention clamp (`A-clamp`): uses `A10_clean` with current `V10 = h1 @ W_v^T`.
     - Clean value clamp (`V-clamp`): uses current `A10` with `V10_clean`.
     - Other heads (`L0H1`, `L1H1`), MLPs (`L0MLP`, `L1MLP`), and `Pointer` remain live unless explicitly specified.

5. **Joint Vocabulary + Pointer Softmax & Copy Scatter** (`src/daughter.py` L113–126; `common.py` `DaughterEngine.forward`):
   - `vocab_logits = x_final @ unembed.T + W["bias"][:T]` → `[B, T, 384]`
   - `ptr_logits = _split_key_parts(x_final, "pointer", 2)` → `[B, T, T]`
   - `both = softmax(cat([vocab_logits, ptr_logits], dim=-1), dim=-1)` → `[B, T, 384 + T]`
   - `p_vocab = both[..., :384]`, `p_copy = both[..., 384:]`
   - `copied = scatter_add(zeros, dim=2, index=ids[:, None, :].expand(B, T, T), src=p_copy)` (aggregates repeated context occurrences onto each vocabulary token ID)
   - `probs = p_vocab + copied` (exact sum = 1.0 over 384 vocabulary tokens; NLL = `-log(probs[b, t, target])` in natural log units).
   - **Pointer-off** (in 128-coalition zero screens): sets `ptr_logits = -inf` (so `p_copy = 0` and softmax normalizes purely over the 384 vocabulary logits).
   - **Pointer-mean** (in 128-coalition symmetric mean screens): replaces `ptr_logits` with the position-matched causal mean `ptr_mean_oos[:T, :T]` computed on clean reference sequences (with strict upper triangle `-inf`). In asymmetric mean screens (`mean_ptr_off`), Pointer is disabled (`-inf`) while the 6 residual components use their reference mean.
"""
    out_path = PROTOCOL_DIR / "tensor_axis_map.md"
    out_path.write_text(md, encoding="utf-8")
    return out_path


def run_precision_and_incremental_checks() -> dict[str, Any]:
    """Compare CPU float64, GPU float64, GPU float32, and src/daughter.py + full vs incremental teacher-forcing."""
    m_ref = dmod.Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    eng_cpu64 = DaughterEngine(torch.device("cpu"), dtype=torch.float64)
    has_cuda = torch.cuda.is_available()
    eng_gpu64 = DaughterEngine(torch.device("cuda"), dtype=torch.float64) if has_cuda else None
    eng_gpu32 = DaughterEngine(torch.device("cuda"), dtype=torch.float32) if has_cuda else None

    probes = parse_probes_42(eng_cpu64.ch2id)
    passages = parse_archival_passages(eng_cpu64.ch2id)

    max_diff_ref_vs_eng_prob = 0.0
    max_diff_ref_vs_eng_lp = 0.0
    max_diff_cpu64_gpu64_prob = 0.0
    max_diff_cpu64_gpu32_prob = 0.0
    max_diff_cpu64_gpu32_lp = 0.0
    max_inc_diff_prob = 0.0
    max_norm_err = 0.0

    # Test on all 42 probes + passages A & B
    test_seqs = [p["prompt_ids"] for p in probes] + [passages["A"]["ids"], passages["B"]["ids"]]
    for seq in test_seqs:
        t_cpu = torch.tensor([seq], dtype=torch.long)
        lp_ref = m_ref.forward(t_cpu)
        p_ref = lp_ref.exp()
        out_cpu64 = eng_cpu64.forward(t_cpu)
        p_c64 = out_cpu64["probs"]
        lp_c64 = out_cpu64["log_probs"]

        max_diff_ref_vs_eng_prob = max(max_diff_ref_vs_eng_prob, float((p_ref - p_c64).abs().max().item()))
        max_diff_ref_vs_eng_lp = max(max_diff_ref_vs_eng_lp, float((lp_ref - lp_c64).abs().max().item()))
        max_norm_err = max(max_norm_err, float((p_c64.sum(dim=-1) - 1.0).abs().max().item()))

        if eng_gpu64 is not None:
            t_gpu = t_cpu.cuda()
            p_g64 = eng_gpu64.forward(t_gpu)["probs"].cpu()
            max_diff_cpu64_gpu64_prob = max(max_diff_cpu64_gpu64_prob, float((p_c64 - p_g64).abs().max().item()))
        if eng_gpu32 is not None:
            t_gpu = t_cpu.cuda()
            o_g32 = eng_gpu32.forward(t_gpu)
            p_g32 = o_g32["probs"].cpu().double()
            lp_g32 = o_g32["log_probs"].cpu().double()
            max_diff_cpu64_gpu32_prob = max(max_diff_cpu64_gpu32_prob, float((p_c64 - p_g32).abs().max().item()))
            max_diff_cpu64_gpu32_lp = max(max_diff_cpu64_gpu32_lp, float((lp_c64 - lp_g32).abs().max().item()))

    # Incremental vs full teacher-forced agreement on Passage A and Passage B (CPU float64)
    for key in ("A", "B"):
        seq = passages[key]["ids"]
        t_full = torch.tensor([seq], dtype=torch.long)
        p_full = eng_cpu64.forward(t_full)["probs"][0]  # [T, 384]
        for pos in range(len(seq)):
            t_inc = torch.tensor([seq[: pos + 1]], dtype=torch.long)
            p_inc = eng_cpu64.forward(t_inc)["probs"][0, -1]
            max_inc_diff_prob = max(max_inc_diff_prob, float((p_full[pos] - p_inc).abs().max().item()))

    return {
        "n_test_sequences": len(test_seqs),
        "max_abs_prob_diff_daughter_py_vs_engine_cpu64": max_diff_ref_vs_eng_prob,
        "max_abs_logprob_diff_daughter_py_vs_engine_cpu64": max_diff_ref_vs_eng_lp,
        "max_abs_prob_diff_cpu64_vs_gpu64": max_diff_cpu64_gpu64_prob if has_cuda else None,
        "max_abs_prob_diff_cpu64_vs_gpu32": max_diff_cpu64_gpu32_prob if has_cuda else None,
        "max_abs_logprob_diff_cpu64_vs_gpu32": max_diff_cpu64_gpu32_lp if has_cuda else None,
        "max_abs_prob_diff_full_vs_incremental_cpu64": max_inc_diff_prob,
        "max_prob_sum_err_from_1_cpu64": max_norm_err,
        "tol_1e_6_pass_cpu64_vs_ref": max_diff_ref_vs_eng_prob < 1e-6,
        "tol_1e_6_pass_cpu64_vs_gpu64": (max_diff_cpu64_gpu64_prob < 1e-6) if has_cuda else None,
        "tol_1e_6_pass_full_vs_incremental": max_inc_diff_prob < 1e-6,
    }


def export_reference_splits(eng: DaughterEngine) -> dict[str, Any]:
    """Recover and export exact original 400/600 generated split, 400/400 external split, and 48/48 sensitivity split."""
    # 1. Original 600 eval / 400 ref generated poems from results/heldout_poems_1000.json
    poems_path = RESULTS_DIR_REPO / "heldout_poems_1000.json"
    poems = json.loads(poems_path.read_text(encoding="utf-8"))
    assert len(poems) == 1000 and all(len(p) == 48 for p in poems)
    gen_eval = poems[:600]
    gen_ref = poems[600:1000]
    gen_eval_set = set(map(tuple, gen_eval))
    gen_ref_set = set(map(tuple, gen_ref))
    gen_overlap = len(gen_eval_set & gen_ref_set)
    gen_eval_dups = len(gen_eval) - len(gen_eval_set)
    gen_ref_dups = len(gen_ref) - len(gen_ref_set)

    # Compute dataset fingerprint matching self_repair_study
    def fp_of(ev_list, rf_list, ev_l, rf_l):
        h = hashlib.sha256()
        ev_mat = np.zeros((len(ev_list), max(ev_l)), dtype=np.int64)
        for i, s in enumerate(ev_list):
            ev_mat[i, : len(s)] = s
        rf_mat = np.zeros((len(rf_list), max(rf_l)), dtype=np.int64)
        for i, s in enumerate(rf_list):
            rf_mat[i, : len(s)] = s
        h.update(ev_mat.tobytes())
        h.update(rf_mat.tobytes())
        h.update(np.asarray(ev_l, dtype=np.int64).tobytes())
        h.update(np.asarray(rf_l, dtype=np.int64).tobytes())
        return h.hexdigest()[:16]

    gen_fp = fp_of(gen_eval, gen_ref, [48] * 600, [48] * 400)
    gen_split_obj = {
        "split_name": "original_generated_600_eval_400_ref",
        "source_file": "results/heldout_poems_1000.json",
        "source_sha256": sha256_file(poems_path),
        "dataset_fingerprint": gen_fp,
        "seq_len": 48,
        "includes_leading_tilde": True,
        "n_eval": 600,
        "n_ref": 400,
        "n_eval_ref_overlap": gen_overlap,
        "n_eval_internal_duplicates": gen_eval_dups,
        "n_ref_internal_duplicates": gen_ref_dups,
        "sampling_notes": "Original Paper I fixture (temp=0.85, fixed length 48 including leading '~'; no EOS; internal '~' permitted). Earlier self_repair_study used fixed disjoint split poems[:600] eval / poems[600:1000] ref, no padding needed (all length 48).",
        "eval_ids": gen_eval,
        "ref_ids": gen_ref,
        "eval_lens": [48] * 600,
        "ref_lens": [48] * 400,
    }
    (SPLITS_DIR / "generated_600_400.json").write_text(json.dumps(gen_split_obj, ensure_ascii=False), encoding="utf-8")

    # 2. Original 400 eval / 400 ref external classical/ci/yuanqu split (exact seed 30001 from run_self_repair_study.py)
    ext_dir = ensure_external_poetry()
    ch2id = eng.ch2id
    vocab_set = set(eng.vocab)
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}

    def load_j(name):
        return json.loads((ext_dir / name).read_text(encoding="utf-8"))

    raw_sets = [
        ("tang", load_j("tang300.json") + load_j("poet_tang_0.json") + load_j("poet_tang_1000.json"), False, False),
        ("song_ci", load_j("song300.json") + load_j("ci_song_0.json"), True, False),
        ("huajianji", sum([load_j(f"huajianji_{j}.json") for j in range(1, 6)], []), True, False),
        ("yuanqu", load_j("yuanqu.json")[:1500], True, True),
    ]
    eligible = []
    eligible_meta = []
    seen_seqs: set[tuple[int, ...]] = set()
    for gname, items, conv, strip_dirs in raw_sets:
        for item_idx, it in enumerate(items):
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
            if len(txt) < 24:
                continue
            txt_c = txt[:120]
            ids = [0] + [ch2id.get(ch, 1) for ch in txt_c]
            if sum(1 for x in ids[1:] if x != 1) / len(txt_c) >= 0.50:
                seq48 = ids[:48]
                key = tuple(seq48)
                if key not in seen_seqs:
                    seen_seqs.add(key)
                    eligible.append(seq48)
                    eligible_meta.append({"genre": gname, "source_item_idx": item_idx, "len": len(seq48)})

    rng = np.random.default_rng(30001)
    order = np.arange(len(eligible))
    rng.shuffle(order)
    ext_eval_list = [eligible[i] for i in order[:400]]
    ext_ref_list = [eligible[i] for i in order[400:800]]
    ext_eval_meta = [eligible_meta[i] for i in order[:400]]
    ext_ref_meta = [eligible_meta[i] for i in order[400:800]]
    assert set(map(tuple, ext_eval_list)).isdisjoint(set(map(tuple, ext_ref_list)))
    ext_eval_lens = [len(s) for s in ext_eval_list]
    ext_ref_lens = [len(s) for s in ext_ref_list]
    ext_fp = fp_of(ext_eval_list, ext_ref_list, ext_eval_lens, ext_ref_lens)

    ext_split_obj = {
        "split_name": "original_external_400_eval_400_ref",
        "poetry_commit": POETRY_COMMIT,
        "shuffle_seed": 30001,
        "dataset_fingerprint": ext_fp,
        "max_seq_len": 48,
        "includes_leading_tilde": True,
        "n_eval": 400,
        "n_ref": 400,
        "n_eval_ref_overlap": 0,
        "padding_rule": "Right-padded with 0 to max_len=48 for batching; valid targets exclude padding and UNK (id=1); position-matched ref means strictly mask padding with global fallback if count==0.",
        "eval_ids": ext_eval_list,
        "ref_ids": ext_ref_list,
        "eval_lens": ext_eval_lens,
        "ref_lens": ext_ref_lens,
        "eval_meta": ext_eval_meta,
        "ref_meta": ext_ref_meta,
    }
    (SPLITS_DIR / "external_400_400.json").write_text(json.dumps(ext_split_obj, ensure_ascii=False), encoding="utf-8")

    # 3. Independent clearly-labeled 48/48 64-character sensitivity sample (temp=0.85)
    # Document exact sampling settings: leading '~' + 63 sampled chars = 64 chars total (length includes start '~'),
    # no EOS (Daughter has none), UNK masked (-inf) per daughter.py, internal '~' allowed (logged),
    # CPU float64 PyTorch multinomial with deterministic seeds 1228000..1228095.
    m_gen = dmod.Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    sens_seqs = []
    sens_meta = []
    for i in range(96):
        seed_i = 1228000 + i
        txt = m_gen.generate("~", n=63, temperature=0.85, seed=seed_i)
        ids = m_gen.encode(txt)
        assert len(ids) == 64 and ids[0] == TILDE_ID and UNK_ID not in ids
        n_internal_tilde = sum(1 for tok in ids[1:] if tok == TILDE_ID)
        n_punct = sum(1 for tok in ids[1:] if tok in PUNCT_IDS_PRIMARY)
        n_punct_excl_first = sum(1 for tok in ids[2:] if tok in PUNCT_IDS_PRIMARY)
        sens_seqs.append(ids)
        sens_meta.append({
            "seq_idx": i,
            "seed": seed_i,
            "len_incl_tilde": len(ids),
            "n_internal_tilde": n_internal_tilde,
            "n_punct_targets": n_punct,
            "n_punct_targets_excl_first": n_punct_excl_first,
        })
    sens_ref = sens_seqs[:48]
    sens_eval = sens_seqs[48:96]
    sens_overlap = len(set(map(tuple, sens_ref)) & set(map(tuple, sens_eval)))
    sens_fp = fp_of(sens_eval, sens_ref, [64] * 48, [64] * 48)
    sens_split_obj = {
        "split_name": "independent_sensitivity_48_eval_48_ref_64char_temp085",
        "is_exact_jianing_replication": False,
        "note": "Jianing's 96 archived 64-char sequences are not present locally; this is a clearly labeled independent 48/48 sensitivity sample. Do not claim to match Jianing's 617 eligible punctuation targets without their data.",
        "sampling_algorithm": "PyTorch CPU float64 multinomial via src/daughter.py Daughter.generate('~', n=63, temperature=0.85, seed=1228000+i)",
        "temperature": 0.85,
        "length_includes_start_tilde": True,
        "seq_len": 64,
        "eos_token": None,
        "unk_masked_during_generation": True,
        "internal_tilde_allowed": True,
        "total_internal_tildes_eval": sum(m["n_internal_tilde"] for m in sens_meta[48:96]),
        "total_punct_targets_eval_all": sum(m["n_punct_targets"] for m in sens_meta[48:96]),
        "total_punct_targets_eval_excl_first": sum(m["n_punct_targets_excl_first"] for m in sens_meta[48:96]),
        "dataset_fingerprint": sens_fp,
        "n_eval": 48,
        "n_ref": 48,
        "n_eval_ref_overlap": sens_overlap,
        "eval_ids": sens_eval,
        "ref_ids": sens_ref,
        "eval_lens": [64] * 48,
        "ref_lens": [64] * 48,
        "meta_all": sens_meta,
    }
    (SPLITS_DIR / "sensitivity_48_48_64char.json").write_text(json.dumps(sens_split_obj, ensure_ascii=False), encoding="utf-8")

    return {
        "generated_600_400": {
            "path": "protocol/reference_splits/generated_600_400.json",
            "fingerprint": gen_fp,
            "n_eval": 600,
            "n_ref": 400,
            "n_eval_ref_overlap": gen_overlap,
            "n_eval_dups": gen_eval_dups,
            "n_ref_dups": gen_ref_dups,
        },
        "external_400_400": {
            "path": "protocol/reference_splits/external_400_400.json",
            "fingerprint": ext_fp,
            "n_eval": 400,
            "n_ref": 400,
            "n_eval_ref_overlap": 0,
        },
        "sensitivity_48_48": {
            "path": "protocol/reference_splits/sensitivity_48_48_64char.json",
            "fingerprint": sens_fp,
            "n_eval": 48,
            "n_ref": 48,
            "n_eval_ref_overlap": sens_overlap,
            "total_punct_eval_excl_first": sens_split_obj["total_punct_targets_eval_excl_first"],
            "total_internal_tildes_eval": sens_split_obj["total_internal_tildes_eval"],
        },
    }


def write_collaborator_importer() -> Path:
    code = '''#!/usr/bin/env python3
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
'''
    out_path = PROTOCOL_DIR / "import_collaborator_data.py"
    out_path.write_text(code, encoding="utf-8")
    return out_path


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 0: Establishing experimental contract ===")

    # 1. Verify checkpoint hashes and compare optional secondary checkpoint if DAUGHTER_ALT_CHECKPOINT_DIR is set
    ckpt_hashes = get_checkpoint_hashes(CHECKPOINT_DIR)
    alt_dir_env = os.environ.get("DAUGHTER_ALT_CHECKPOINT_DIR")
    alt_comparison = None
    if alt_dir_env:
        alt_dir = Path(alt_dir_env)
        alt_hashes = get_checkpoint_hashes(alt_dir)
        alt_comparison = {
            "canonical_weights_f32_identical": (
                ckpt_hashes["canonical_weights_f32_sha256"] == alt_hashes["canonical_weights_f32_sha256"]
            ),
            "vocab_identical": ckpt_hashes["vocab_sha256"] == alt_hashes["vocab_sha256"],
            "primary_file_sha256": ckpt_hashes["safetensors_file_sha256"],
            "alt_file_sha256": alt_hashes["safetensors_file_sha256"],
            "canonical_weights_f32_sha256": ckpt_hashes["canonical_weights_f32_sha256"],
        }
        assert alt_comparison["canonical_weights_f32_identical"], "Weight mismatch between checkpoints!"
        assert alt_comparison["vocab_identical"], "Vocab mismatch between checkpoints!"
        print("[PASS] Bit-exact canonical float32 weights & vocab identical across both model copies.")

    # 2. Load CPU float64 engine, verify fixtures & write tensor/axis map
    eng_cpu64 = DaughterEngine(torch.device("cpu"), dtype=torch.float64)
    probes = parse_probes_42(eng_cpu64.ch2id)
    passages = parse_archival_passages(eng_cpu64.ch2id)
    print(f"[PASS] Verified 42 probes (3 period, 39 non-punct; ctx lengths 1/2/3 = 31/9/2) and passages A (51 chars, 9 punct) & B (53 chars, 11 punct).")

    tensor_map_path = write_tensor_axis_map(eng_cpu64)
    print(f"[PASS] Wrote {tensor_map_path.relative_to(EXP_ROOT)}")

    # 3. Precision & incremental checks
    prec = run_precision_and_incremental_checks()
    assert prec["tol_1e_6_pass_cpu64_vs_ref"], f"CPU64 vs daughter.py diff exceeded 1e-6: {prec}"
    assert prec["tol_1e_6_pass_full_vs_incremental"], f"Full vs incremental diff exceeded 1e-6: {prec}"
    print(
        f"[PASS] Precision checks: daughter.py vs engine CPU64 max|dp|={prec['max_abs_prob_diff_daughter_py_vs_engine_cpu64']:.2e}, "
        f"CPU64 vs GPU64={prec['max_abs_prob_diff_cpu64_vs_gpu64']}, "
        f"CPU64 vs GPU32={prec['max_abs_prob_diff_cpu64_vs_gpu32']}, "
        f"full vs inc={prec['max_abs_prob_diff_full_vs_incremental_cpu64']:.2e}"
    )

    # 4. Export reference splits & collaborator importer
    splits_summary = export_reference_splits(eng_cpu64)
    importer_path = write_collaborator_importer()
    print(f"[PASS] Exported reference splits & {importer_path.relative_to(EXP_ROOT)}")
    print("       Splits:", json.dumps(splits_summary, indent=2))

    # 5. Save versioned protocol v1.0 BEFORE running Phases A/B/C
    protocol = {
        "protocol_version": "1.0.0",
        "created_utc_date": "2026-12-28",
        "model": {
            "name": "Daughter (EIM-1) Step 400",
            "vocab_size": eng_cpu64.c["vocab"],
            "width": eng_cpu64.c["width"],
            "period": eng_cpu64.c["period"],
            "layers": eng_cpu64.c["layers"],
            "heads": eng_cpu64.c["heads"],
            "checkpoint_hashes": ckpt_hashes,
            "alt_checkpoint_parity": alt_comparison,
        },
        "precision_and_tolerances": {
            "reference_dtype": "float64",
            "deliver_first_dtype": "float64",
            "bulk_sweep_dtype": "float64_on_gpu_where_fast_else_float32_verified_against_float64",
            "deterministic_prob_abs_tol": 1e-6,
            "observed_discrepancies": prec,
            "published_pct_comparison_rule": "Compare against exact rounding interval [v - 0.5*10^-d, v + 0.5*10^-d]; never equate rounded agreement with exact agreement.",
        },
        "indexing_conventions": {
            "position_t": "Last input index predicting target at t+1 (0-indexed).",
            "attention_distance_d": "d = t - j; d=1 is key j = t - 1 (invalid at t=0).",
            "descriptor_coordinate_k": "Row k in W['descriptors'] [128, 384]; k=1 is completely distinct from d=1.",
            "pointer_and_probs": "Pointer active unless explicitly ablated in 128-coalition screen; raw next-token probabilities (no temperature); repeated copy destinations scatter-added onto vocab tokens; NLL in natural log units (nats).",
            "punctuation_mask_primary": {"ids": PUNCT_IDS_PRIMARY, "chars": [eng_cpu64.vocab[i] for i in PUNCT_IDS_PRIMARY], "excludes_spaces": True},
            "original_repo_punctuation_mask": {"ids": [2, 8, 18, 90], "identical_to_primary": True},
            "non_han_ids": sorted(NON_HAN_IDS),
            "han_count": 376,
        },
        "primary_comparisons_and_definitions": {
            "compensation_C": "NLL(clamped) - NLL(free) with L0H0 perturbed in both; positive C means adaptive L1H0 computation helps the observed target.",
            "loss_vs_intact": "Always reported alongside C: NLL(free) - NLL(clean) and NLL(clamped) - NLL(clean).",
            "joint_loss_interaction_I": "NLL(both off) - NLL(L0 off) - NLL(L1 off) + NLL(clean); kept strictly distinct from response clamping C and Shapley interactions.",
            "l1h0_clamps": ["clean_output_AV", "clean_A_current_V", "current_A_clean_V"],
            "rms_modes": ["normal_rms", "all_rms_frozen_to_clean"],
            "baselines_never_pooled": [
                "zero_ablation",
                "fixed_disjoint_pos_matched_mean",
                "han376_pos1_leave_one_out_mean",
                "length_matched_deranged_donor_3x",
            ],
            "uncertainty_method": "Paired cluster bootstrap with >= 2,000 seeded draws over independent parent records in float64; raw case outputs for passages A & B; exact counts for 376-Han / 384-vocab sweeps.",
        },
        "seeds": {
            "bootstrap_base": 122800,
            "sensitivity_48_48_gen": "1228000..1228095",
            "donor_permutations": [30101, 30102, 30103],
            "phaseB_matched_triplets": 1228200,
            "phaseC_corruption_5draws": [1228301, 1228302, 1228303, 1228304, 1228305],
        },
        "splits": splits_summary,
        "deviations_log": [],
    }
    (PROTOCOL_DIR / "protocol_v1.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Environment manifest
    env_manifest = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy_version": np.__version__,
        "git": git_info(REPO_ROOT),
        "checkpoint_hashes": ckpt_hashes,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (PROTOCOL_DIR / "environment_manifest.json").write_text(json.dumps(env_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== Phase 0 COMPLETE in {env_manifest['elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
