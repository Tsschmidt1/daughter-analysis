#!/usr/bin/env python3
"""Track B: Semantic Archaeology of the 128 x 384 Character Descriptor Table.

Decodes all 96 exact binary semantic dimensions (0..95) and all 32 exact
phonological/tonal/non-Han dimensions (96..127), maps containment hierarchies,
community graphs, twin/exceptional characters, pinyin mismatches/heteronyms,
per-dimension learned projection weights, causal ablation impacts, and
line-final rhyme utilization.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from safetensors.torch import load_file
from scipy import stats

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter  # noqa: E402


def load_vocab_annotations():
    ann_path = ANALYSIS_DIR / "results" / "vocab_384_annotated.json"
    en_path = ANALYSIS_DIR / "data" / "vocab_en.json"
    ann = {}
    if ann_path.exists():
        for row in json.load(open(ann_path, encoding="utf-8")):
            ann[row["id"]] = row
    gloss_en = {}
    if en_path.exists():
        g = json.load(open(en_path, encoding="utf-8"))["g"]
        for i, pair in enumerate(g):
            gloss_en[i] = {"en": pair[0], "pinyin": pair[1]}
    return ann, gloss_en


def strip_tone_and_parse_pinyin(py_raw: str):
    """Parse tone number and normalized base syllable from annotated pinyin string."""
    if not py_raw or py_raw in ("-", "", "—"):
        return None, None
    # Take first reading if slash-separated
    py = py_raw.split("/")[0].strip().lower()
    tone_map = {
        "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
        "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
        "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
        "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
        "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
        "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
        "ü": ("v", 0),
    }
    tone = 5  # neutral if no mark
    out = []
    for ch in py:
        if ch in tone_map:
            base, t = tone_map[ch]
            out.append(base)
            if t > 0:
                tone = t
        elif ch.isalpha():
            out.append(ch)
    return "".join(out), tone


@torch.no_grad()
def compute_per_dim_causal_ablation(model: Daughter, gen_seqs: list):
    """Measure NLL impact of zeroing each individual descriptor dimension k=0..127 (jointly in+out)."""
    W = model.W
    D = W["descriptors"]
    saved_embed = model.embed.clone()
    saved_unembed = model.unembed.clone()
    punct_ids = {model.id[c] for c in ["。", "，", "？", "！"]}

    # Pack sequences into a single batch [N, T] (all length 48)
    batch = torch.tensor([s[:48] for s in gen_seqs], dtype=torch.long)
    inp = batch[:, :-1]
    tgt = batch[:, 1:]
    # Identify line-final content positions (preceding punct/newline)
    is_punct_tgt = torch.zeros_like(tgt, dtype=torch.bool)
    for pid in punct_ids:
        is_punct_tgt |= (tgt == pid)
    is_boundary_next = torch.zeros_like(tgt, dtype=torch.bool)
    for bid in punct_ids | {model.id["\n"]}:
        is_boundary_next[:, :-1] |= (tgt[:, 1:] == bid)
    is_line_final_content = is_boundary_next & (~is_punct_tgt) & (tgt != 1)
    is_other_content = (~is_boundary_next) & (~is_punct_tgt) & (tgt != 1)

    def eval_batch():
        lp = model.forward(inp)  # [N, T-1, 384]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [N, T-1]
        valid = tgt != 1
        return {
            "all_nll": float(nll[valid].mean()),
            "punct_nll": float(nll[is_punct_tgt].mean()),
            "line_final_nll": float(nll[is_line_final_content].mean()),
            "other_content_nll": float(nll[is_other_content].mean()),
        }

    base = eval_batch()
    per_dim = []
    for k in range(128):
        # Fast rank-1 update: subtract D[k] contribution from embed and unembed
        dk = D[k : k + 1, :]  # [1, 384]
        in_delta = (W["input.meaning"][:, k : k + 1] @ dk).T
        out_delta = (W["output.meaning"][:, k : k + 1] @ dk).T
        model.embed = saved_embed - in_delta
        model.unembed = saved_unembed - out_delta
        m = eval_batch()
        per_dim.append({
            "dim": k,
            "delta_all_nll": m["all_nll"] - base["all_nll"],
            "delta_punct_nll": m["punct_nll"] - base["punct_nll"],
            "delta_line_final_nll": m["line_final_nll"] - base["line_final_nll"],
            "delta_other_content_nll": m["other_content_nll"] - base["other_content_nll"],
        })
    # Also test full rhyme block (96..114), initial/medial block (115..122), tone block (123..126), full phonology (96..126)
    block_tests = {}
    for bname, idx_slice in [
        ("semantic_0_95", slice(0, 96)),
        ("rhyme_96_114", slice(96, 115)),
        ("initial_medial_115_122", slice(115, 123)),
        ("tone_123_126", slice(123, 127)),
        ("phonology_all_96_126", slice(96, 127)),
        ("nonhan_127", slice(127, 128)),
        ("punctuation_core_0_1_127", [0, 1, 127]),
    ]:
        Dm = D.clone()
        Dm[idx_slice, :] = 0.0
        model.embed = (W["input.word"] + W["input.meaning"] @ Dm).T
        model.unembed = (W["output.word"] + W["output.meaning"] @ Dm).T
        m = eval_batch()
        block_tests[bname] = {
            "delta_all_nll": m["all_nll"] - base["all_nll"],
            "delta_punct_nll": m["punct_nll"] - base["punct_nll"],
            "delta_line_final_nll": m["line_final_nll"] - base["line_final_nll"],
            "delta_other_content_nll": m["other_content_nll"] - base["other_content_nll"],
        }

    # Test rhyme-matching behavior specifically: on pairs of consecutive lines in gen_seqs
    # where line 1 ends on char c1 (with rhyme group r1) and line 2 ends on char c2 (same rhyme r1),
    # measure probability mass assigned to same-rhyme characters with vs without rhyme block 96..114!
    R = np.load(RES_DIR / "descriptors_R_phonology_32x384.npy")
    rhyme_primary = np.argmax(R[:19, :], axis=0)  # 0..18
    has_rhyme = (R[:19, :].max(axis=0) > 0.5)
    boundary_set = {model.id[c] for c in ["。", "，", "？", "！", "\n"]}

    def eval_rhyme_mass(zero_rhyme: bool):
        if zero_rhyme:
            Dm = D.clone()
            Dm[96:115, :] = 0.0
            model.embed = (W["input.word"] + W["input.meaning"] @ Dm).T
            model.unembed = (W["output.word"] + W["output.meaning"] @ Dm).T
        else:
            model.embed = saved_embed
            model.unembed = saved_unembed
        lp = model.forward(inp)
        probs = lp.exp().numpy()
        same_rhyme_masses = []
        actual_rhyming_nlls = []
        non_rhyming_line_final_nlls = []
        for bi, seq in enumerate(batch.numpy()):
            prev_line_end_rhyme = None
            for t in range(1, len(seq) - 1):
                if seq[t + 1] in boundary_set and has_rhyme[seq[t]]:
                    # Position t-1 predicts line-final character seq[t]
                    cur_rhyme = int(rhyme_primary[seq[t]])
                    if prev_line_end_rhyme is not None:
                        same_mask = has_rhyme & (rhyme_primary == prev_line_end_rhyme)
                        same_rhyme_masses.append(float(probs[bi, t - 1, same_mask].sum()))
                        if cur_rhyme == prev_line_end_rhyme:
                            actual_rhyming_nlls.append(float(-lp[bi, t - 1, seq[t]]))
                        else:
                            non_rhyming_line_final_nlls.append(float(-lp[bi, t - 1, seq[t]]))
                    prev_line_end_rhyme = cur_rhyme
        return {
            "n_line_pairs": len(same_rhyme_masses),
            "mean_same_rhyme_prob_mass": float(np.mean(same_rhyme_masses)),
            "n_actual_rhyming_ends": len(actual_rhyming_nlls),
            "actual_rhyming_nll": float(np.mean(actual_rhyming_nlls)) if actual_rhyming_nlls else None,
            "n_non_rhyming_ends": len(non_rhyming_line_final_nlls),
            "non_rhyming_nll": float(np.mean(non_rhyming_line_final_nlls)) if non_rhyming_line_final_nlls else None,
        }

    rhyme_intact = eval_rhyme_mass(False)
    rhyme_ablated = eval_rhyme_mass(True)

    model.embed = saved_embed
    model.unembed = saved_unembed
    return base, per_dim, block_tests, {"intact": rhyme_intact, "rhyme_block_zeroed": rhyme_ablated}


def main():
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    B = np.load(RES_DIR / "descriptors_B_binary_96x384.npy")  # (96, 384) int8
    R = np.load(RES_DIR / "descriptors_R_phonology_32x384.npy")  # (32, 384) float64
    D = weights["descriptors"].numpy().astype(np.float64)
    W_in_m = weights["input.meaning"].numpy().astype(np.float64)
    W_out_m = weights["output.meaning"].numpy().astype(np.float64)
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    counts = np.array(prov["reconstructed_counts_smoothed"], dtype=np.int64)
    ann, gloss_en = load_vocab_annotations()

    # Column norms of W_in.meaning and W_out.meaning (how strongly training weights each descriptor dim)
    in_col_norms = np.linalg.norm(W_in_m, axis=0)   # (128,)
    out_col_norms = np.linalg.norm(W_out_m, axis=0)  # (128,)
    # Effective RMS contribution of dim k to embed[j] is W_in_m[:, k] * D[k, j], so mean squared norm over j is ||W_in_m[:, k]||^2 * mean(D[k,:]^2)
    d_row_rms = np.sqrt(np.mean(D**2, axis=1))
    in_eff_energy = in_col_norms * d_row_rms
    out_eff_energy = out_col_norms * d_row_rms

    # 1. Load 200 generated poems and run per-dimension causal ablations
    print("[Track B] Running per-dimension causal ablation for all 128 dimensions + rhyme utilization test...")
    poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_seqs = poems[:200]
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    base_metrics, per_dim_abl, block_tests, rhyme_test = compute_per_dim_causal_ablation(model, gen_seqs)

    # 2. Build complete 128-dimension atlas
    print("[Track B] Cataloging all 128 dimensions (0..95 semantic binary + 96..127 phonology/tone/non-Han)...")
    atlas_dims = []
    for k in range(128):
        if k < 96:
            members = np.where(B[k] == 1)[0].tolist()
            # Sort members by reconstructed frequency descending
            members_sorted = sorted(members, key=lambda i: (-int(counts[i]), i))
            pos_counts = Counter(ann[i]["pos_primary"] for i in members if i in ann)
            sem_counts = Counter(ann[i]["semantic_primary"] for i in members if i in ann)
            entry = {
                "dim": k,
                "block": "semantic_binary",
                "n_members": len(members),
                "members_chars": [vocab[i] for i in members_sorted],
                "members_ids": members_sorted,
                "members_glosses": [
                    f"{vocab[i]}({gloss_en.get(i, {}).get('en', '?')})" for i in members_sorted
                ],
                "total_corpus_count": int(counts[members].sum()),
                "mean_corpus_count": float(counts[members].mean()) if members else 0.0,
                "top_pos": pos_counts.most_common(3),
                "top_sem_annotated": sem_counts.most_common(3),
            }
        else:
            rk = R[k - 96]
            primary = np.where(rk > 0.75)[0].tolist()
            secondary = np.where((rk > 0.05) & (rk <= 0.75))[0].tolist()
            neg = np.where(rk < -0.05)[0].tolist()
            primary_sorted = sorted(primary, key=lambda i: (-int(counts[i]), i))
            secondary_sorted = sorted(secondary, key=lambda i: (-float(rk[i]), -int(counts[i])))
            neg_sorted = sorted(neg, key=lambda i: (float(rk[i]), -int(counts[i])))
            subblock = (
                "rhyme_final" if k <= 114
                else "initial_medial" if k <= 122
                else "tone" if k <= 126
                else "non_han"
            )
            entry = {
                "dim": k,
                "block": subblock,
                "unique_raw_weights": sorted(set(np.round(rk, 2).tolist())),
                "n_primary": len(primary_sorted),
                "primary_chars": [vocab[i] for i in primary_sorted],
                "n_secondary": len(secondary_sorted),
                "secondary_chars_sample": [
                    f"{vocab[i]}:{rk[i]:.2f}" for i in secondary_sorted[:20]
                ],
                "n_negative": len(neg_sorted),
                "negative_chars_sample": [
                    f"{vocab[i]}:{rk[i]:.2f}" for i in neg_sorted[:20]
                ],
                "primary_pinyins_sample": [
                    f"{vocab[i]}({gloss_en.get(i, {}).get('pinyin', '?')})"
                    for i in (primary_sorted if primary_sorted else secondary_sorted)[:20]
                ],
            }
        entry.update({
            "d_row_rms": float(d_row_rms[k]),
            "w_in_col_norm": float(in_col_norms[k]),
            "w_out_col_norm": float(out_col_norms[k]),
            "in_eff_energy": float(in_eff_energy[k]),
            "out_eff_energy": float(out_eff_energy[k]),
            **{mk: mv for mk, mv in per_dim_abl[k].items() if mk != "dim"},
        })
        atlas_dims.append(entry)

    # 3. Exact Hierarchy (strict subset S_a ⊂ S_b) and near-subset (≥85%) in Block 1 (0..95)
    print("[Track B] Analyzing hierarchy, co-occurrence communities, twins, and exceptions...")
    sets = [set(np.where(B[k] == 1)[0].tolist()) for k in range(96)]
    strict_subsets = []
    near_subsets = []
    jaccard_pairs = []
    for a in range(96):
        for b in range(96):
            if a == b:
                continue
            inter = len(sets[a] & sets[b])
            if inter == 0:
                continue
            if sets[a] < sets[b]:
                strict_subsets.append({
                    "child_dim": a,
                    "parent_dim": b,
                    "child_size": len(sets[a]),
                    "parent_size": len(sets[b]),
                    "child_chars": "".join(vocab[i] for i in sorted(sets[a])),
                    "parent_chars": "".join(vocab[i] for i in sorted(sets[b])),
                })
            elif len(sets[a]) < len(sets[b]) and inter / len(sets[a]) >= 0.85:
                near_subsets.append({
                    "child_dim": a,
                    "parent_dim": b,
                    "overlap": inter,
                    "child_size": len(sets[a]),
                    "parent_size": len(sets[b]),
                    "containment": round(inter / len(sets[a]), 4),
                    "exceptions": [vocab[i] for i in sorted(sets[a] - sets[b])],
                })
            if a < b:
                jac = inter / len(sets[a] | sets[b])
                if jac >= 0.25:
                    jaccard_pairs.append({
                        "dim_a": a,
                        "dim_b": b,
                        "intersection": inter,
                        "jaccard": round(jac, 4),
                        "shared_chars": "".join(vocab[i] for i in sorted(sets[a] & sets[b])),
                    })
    jaccard_pairs.sort(key=lambda x: -x["jaccard"])

    # Build dimension co-occurrence graph (Jaccard >= 0.10) & detect communities
    G_dim = nx.Graph()
    for k in range(96):
        G_dim.add_node(k, size=len(sets[k]))
    for a in range(96):
        for b in range(a + 1, 96):
            inter = len(sets[a] & sets[b])
            if inter > 0:
                jac = inter / len(sets[a] | sets[b])
                if jac >= 0.10:
                    G_dim.add_edge(a, b, weight=jac, shared=inter)
    comms = list(nx.algorithms.community.greedy_modularity_communities(G_dim, weight="weight"))
    modularity = float(nx.algorithms.community.modularity(G_dim, comms, weight="weight"))
    dim_communities = []
    for ci, comm in enumerate(sorted(comms, key=lambda c: -len(c))):
        dims_list = sorted(comm)
        union_chars = set().union(*(sets[d] for d in dims_list))
        top_chars = sorted(union_chars, key=lambda i: -int(counts[i]))[:20]
        dim_communities.append({
            "community_id": ci,
            "n_dims": len(dims_list),
            "dims": dims_list,
            "n_unique_chars": len(union_chars),
            "top_chars_by_freq": "".join(vocab[i] for i in top_chars),
        })

    # 4. Character-level archaeology: tag counts, twins (identical B cols), singletons, hubs
    tag_counts = B.sum(axis=0)
    sig_groups = defaultdict(list)
    for j in range(384):
        sig = tuple(np.where(B[:, j] == 1)[0].tolist())
        sig_groups[sig].append(j)
    semantic_twins = []
    for sig, ids in sorted(sig_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(ids) >= 2:
            semantic_twins.append({
                "chars": [vocab[i] for i in ids],
                "ids": ids,
                "glosses": [gloss_en.get(i, {}).get("en", "?") for i in ids],
                "shared_dims": list(sig),
                "n_tags": len(sig),
                "counts": [int(counts[i]) for i in ids],
            })
    # Check full 128-dim exact twins (same B AND same R)
    full_twins = []
    for i in range(384):
        for j in range(i + 1, 384):
            if np.allclose(D[:, i], D[:, j], atol=1e-6):
                full_twins.append({
                    "char_a": vocab[i], "id_a": i,
                    "char_b": vocab[j], "id_b": j,
                    "max_abs_diff": float(np.max(np.abs(D[:, i] - D[:, j]))),
                })

    singletons = [
        {
            "id": j, "char": vocab[j],
            "en": gloss_en.get(j, {}).get("en", "?"),
            "dim": int(np.where(B[:, j] == 1)[0][0]),
            "count": int(counts[j]),
        }
        for j in range(384) if tag_counts[j] == 1
    ]
    hubs = [
        {
            "id": j, "char": vocab[j],
            "en": gloss_en.get(j, {}).get("en", "?"),
            "n_tags": int(tag_counts[j]),
            "dims": np.where(B[:, j] == 1)[0].tolist(),
            "count": int(counts[j]),
        }
        for j in np.argsort(-tag_counts)[:20]
    ]

    # 5. Phonological audit of Block 2 (dims 96..126): exact cross-rhyme matrix + tone/pinyin cross-check
    # Extract the 19x19 cross-rhyme coupling matrix!
    rhyme_matrix = np.zeros((19, 19))
    for r_src in range(19):
        members_r = np.where(R[r_src] > 0.9)[0]
        if len(members_r) > 0:
            # Median weight on target rhyme dim r_tgt across characters whose primary rhyme is r_src
            rhyme_matrix[r_src, :] = np.median(R[:19, members_r], axis=1)

    # Check tone dims 123, 124, 125, 126 against parsed pinyin tones!
    tone_crosstab = defaultdict(lambda: Counter())
    tone_mismatches = []
    for j in range(384):
        if R[31, j] > 0.5:
            continue
        base_py, py_tone = strip_tone_and_parse_pinyin(gloss_en.get(j, {}).get("pinyin", ""))
        t_vec = tuple(int(R[27 + t, j] > 0.05) for t in range(4))  # dims 123,124,125,126
        tone_crosstab[str(t_vec)][py_tone] += 1
        # Expected mapping (let's verify from crosstab):
        # Record for inspection
    # Identify dominant mapping from t_vec -> tone
    tvec_to_dominant = {
        tv: cnt.most_common(1)[0][0] for tv, cnt in tone_crosstab.items()
    }
    for j in range(384):
        if R[31, j] > 0.5:
            continue
        base_py, py_tone = strip_tone_and_parse_pinyin(gloss_en.get(j, {}).get("pinyin", ""))
        t_vec = tuple(int(R[27 + t, j] > 0.05) for t in range(4))
        dom = tvec_to_dominant[str(t_vec)]
        if py_tone != dom:
            tone_mismatches.append({
                "id": j, "char": vocab[j],
                "annotated_pinyin": gloss_en.get(j, {}).get("pinyin", ""),
                "annotated_tone": py_tone,
                "descriptor_tone_vec_123_126": list(t_vec),
                "expected_tone_from_vec": dom,
            })

    # Correlation between learned projection weight (in/out_eff_energy) and causal ablation delta_all_nll
    all_deltas = np.array([d["delta_all_nll"] for d in per_dim_abl])
    rho_in, p_in = stats.spearmanr(in_eff_energy, all_deltas)
    rho_out, p_out = stats.spearmanr(out_eff_energy, all_deltas)
    rho_freq, p_freq = stats.spearmanr(
        [d["total_corpus_count"] for d in atlas_dims[:96]],
        all_deltas[:96],
    )

    out = {
        "base_metrics_gen200": base_metrics,
        "block_causal_ablations": block_tests,
        "rhyme_utilization_test": rhyme_test,
        "energy_vs_causal_correlations": {
            "in_eff_energy_vs_delta_nll_spearman": {"rho": float(rho_in), "p": float(p_in)},
            "out_eff_energy_vs_delta_nll_spearman": {"rho": float(rho_out), "p": float(p_out)},
            "semantic_dim_corpus_count_vs_delta_nll_spearman": {"rho": float(rho_freq), "p": float(p_freq)},
        },
        "ontology_structure": {
            "tag_count_distribution": {str(k): int(v) for k, v in sorted(Counter(tag_counts.tolist()).items())},
            "n_strict_subsets": len(strict_subsets),
            "strict_subsets": strict_subsets,
            "n_near_subsets_ge85": len(near_subsets),
            "near_subsets_top25": sorted(near_subsets, key=lambda x: -x["containment"])[:25],
            "top_jaccard_pairs_30": jaccard_pairs[:30],
            "graph_modularity": modularity,
            "n_communities": len(dim_communities),
            "communities": dim_communities,
            "n_semantic_twin_groups": len(semantic_twins),
            "n_chars_in_semantic_twin_groups": sum(len(g["ids"]) for g in semantic_twins),
            "semantic_twins": semantic_twins,
            "full_128d_twins": full_twins,
            "n_singletons": len(singletons),
            "singletons": singletons,
            "top20_hub_chars": hubs,
        },
        "phonology_audit": {
            "rhyme_19x19_coupling_matrix": np.round(rhyme_matrix, 3).tolist(),
            "tone_crosstab_123_126_vs_pinyin": {k: dict(v) for k, v in tone_crosstab.items()},
            "n_tone_mismatches_or_heteronyms": len(tone_mismatches),
            "tone_mismatches": tone_mismatches,
        },
        "atlas_128_dims": atlas_dims,
    }
    out_path = RES_DIR / "track_b_descriptor_atlas.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            out,
            f,
            ensure_ascii=False,
            indent=2,
            default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o),
        )

    print(f"\n[Track B] DONE -> {out_path}")
    print(f"  Strict subset pairs in 0..95: {len(strict_subsets)}")
    print(f"  Communities: {len(dim_communities)} (modularity={modularity:.3f})")
    print(f"  Semantic twin groups: {len(semantic_twins)} ({sum(len(g['ids']) for g in semantic_twins)} chars); Full 128d twins: {len(full_twins)}")
    print(f"  Singletons (m=1): {len(singletons)}; Max tags/char: {int(tag_counts.max())}")
    print(f"  Tone mismatches/heteronyms vs vocab_en: {len(tone_mismatches)}")
    print("  Tone crosstab:", {k: dict(v) for k, v in tone_crosstab.items()})
    print("  Block ablations:")
    for bname, bv in block_tests.items():
        print(f"    {bname:26s}: dAll={bv['delta_all_nll']:+.4f}, dPunct={bv['delta_punct_nll']:+.4f}, dLineFinal={bv['delta_line_final_nll']:+.4f}, dOther={bv['delta_other_content_nll']:+.4f}")
    print("  Rhyme test (line pairs):", rhyme_test)
    print("\n  Top 15 most causally impactful single dimensions (by delta_all_nll):")
    for d in sorted(atlas_dims, key=lambda x: -x["delta_all_nll"])[:15]:
        sample = "".join(d.get("members_chars", d.get("primary_chars", []))[:10])
        print(f"    dim {d['dim']:3d} [{d['block']:15s}] dAll={d['delta_all_nll']:+.4f} dPunct={d['delta_punct_nll']:+.4f} inE={d['in_eff_energy']:.3f} outE={d['out_eff_energy']:.3f} | {sample}")


if __name__ == "__main__":
    main()
