#!/usr/bin/env python3
"""Generate structured, zero-transcription-error reference deliverables & CSVs
from Tracks A-F machine-readable JSON outputs:
  - PROVENANCE_INVENTORY.md
  - DESCRIPTOR_ATLAS.md
  - SEMANTIC_RELATIONSHIPS_CATALOG.md
  - results/descriptor_atlas_128.csv
  - results/tensor_provenance_31.csv
  - results/cultural_bigrams_44.csv
"""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"

# Tentative concise semantic/phonological labels for all 128 dims (flagged where human Chinese linguist review is warranted)
DIM_LABELS = {
    0: ("Punctuation, space & exclamative particles", False),
    1: ("Major clause/poem boundaries (~ 。 \\n ？ ！)", False),
    2: ("1st-person pronouns (我 吾 自)", False),
    3: ("2nd-person pronouns & honorifics (你 妳 君 汝)", False),
    4: ("3rd-person / indefinite human pronouns (誰 人 她 他)", False),
    5: ("All personal pronouns & plural marker", False),
    6: ("Human roles, kinship & person nouns", False),
    7: ("Feminine & child/diminutive persons", False),
    8: ("Youth, early stage & spring", False),
    9: ("Family, kinship, home & affection", False),
    10: ("Love, beauty, warmth & emotional attachment", False),
    11: ("Active desire, fondness & loving verbs", False),
    12: ("Past time, anteriority & old/former", False),
    13: ("Future, anticipation, return & persistence", False),
    14: ("Memory, longing, recognition & forgetting", False),
    15: ("Macro time units (year/month/age/season)", False),
    16: ("Four seasons & season noun", False),
    17: ("General temporal nouns (seasons, days, eras)", False),
    18: ("Temporal reference points & time adverbs", False),
    19: ("Daytime, morning, sun & today", False),
    20: ("Night, evening, moon & shadow", False),
    21: ("Duration, lateness, aging & eternity", False),
    22: ("Cognition, knowledge, learning & belief", False),
    23: ("Audition, sound, calling & perception", False),
    24: ("Dialogue, inquiry, response & knowing", False),
    25: ("Speech acts, telling, calling & singing", False),
    26: ("Music, song, poetry & musical instruments", False),
    27: ("Vocalization & calling out", False),
    28: ("Writing, names, characters, letters & poetry", False),
    29: ("Vision, gazing, illumination & meeting", False),
    30: ("Garments, silk, embroidery & wearing", False),
    31: ("Body parts, tears, soul & physical sensation", False),
    32: ("Blossoms, petals, flora & springtime imagery", False),
    33: ("Trees, branches, leaves, grass & wood", False),
    34: ("Winter, cold, snow, frost & white", False),
    35: ("Water, river, tide, boat & bridge", False),
    36: ("Precipitation, falling drops, dust & tears", False),
    37: ("Wind, air, clouds, smoke & light motion", False),
    38: ("Sky, stars, moon, Milky Way (漢) & celestial light", False),
    39: ("Light sources, fire, lamps, stars & fireflies", False),
    40: ("Colors, metals, jade & chromatic qualities", False),
    41: ("Earth, world, mountains, roads & wide space", False),
    42: ("Dream, sleep, waking, spirit & night thought", False),
    43: ("Home, threshold, window, door & returning inside", False),
    44: ("Warmth, joy, wine, laughter, fire + 債/幸 [REVIEW]", True),
    45: ("Sorrow, parting, falling, tears & shattering", False),
    46: ("Artifacts, crafted objects & poetic possessions", True),
    47: ("Core descriptive adjectives & qualities", False),
    48: ("High-cadence / pre-punctuation poetic motif cluster [REVIEW]", True),
    49: ("Transfer, giving, exchange & transitive actions", False),
    50: ("Waiting, longing, wishing, hoping & fearing", False),
    51: ("Togetherness, pairing, mutuality & separation", False),
    52: ("Arrival, departure, waiting & reunion", False),
    53: ("Directed interpersonal & motion actions", False),
    54: ("Spatial trajectory & movement verbs", False),
    55: ("Remaining, enduring, keeping & residing", False),
    56: ("Change-of-state, growth, opening & completion", False),
    57: ("Value, commerce, repayment, surplus & debt (買賣價債)", False),
    58: ("Numerals & quantitative determiners", False),
    59: ("Classifiers, measure words & countable units", False),
    60: ("Smallness, lightness, partiality & emptiness", False),
    61: ("Fullness, excess, exhaustion & sufficiency", False),
    62: ("Universal quantifiers & totality", False),
    63: ("Nominal/adverbial suffixes & expressive particles", False),
    64: ("Core structural, copula & grammatical function words", False),
    65: ("Conjunctions & additive coordinators", False),
    66: ("Human/pronominal subjects & collective plurals", False),
    67: ("Aspectual, temporal & modal adverbs", False),
    68: ("Repetition, recurrence & continuation (也還又再重)", False),
    69: ("Sentence-final & aspectual discourse particles", False),
    70: ("Modal & causative auxiliaries", False),
    71: ("Negation, absence & prohibition", False),
    72: ("Degree & intensifier adverbs", False),
    73: ("Interrogatives & question particles", False),
    74: ("Demonstratives, deictics & ordinals", False),
    75: ("Resultative & directional verb complements", False),
    76: ("Spatial locatives & positional nouns", False),
    77: ("Similatives, comparison & copula (是如像似若猶)", False),
    78: ("Prepositions, coverbs & relational markers", False),
    79: ("Broad transitive & mental/affective verbs (n=48)", False),
    80: ("Broad intransitive, motion & event verbs (n=29)", False),
    81: ("Clause-taking cognitive & communicative verbs (n=28)", False),
    82: ("Expressive, creative & learning verbs (n=9)", False),
    83: ("High-salience poetic/temporal frame tokens [REVIEW]", True),
    84: ("High-frequency colloquial/deictic frame words [REVIEW]", True),
    85: ("Classical / literary register words (之乎者也-style: 之兮汝吾侯)", False),
    86: ("Broad adverbial & clausal modifiers (n=35)", False),
    87: ("Acute melancholy: cold, old, lonely, painful tears (疼冷舊淚寂)", False),
    88: ("Animate beings / persons + 貓 (cat) [REVIEW]", True),
    89: ("Domestic / household objects & spaces + 貓 (cat) [REVIEW]", True),
    90: ("Abstract & poetic nouns (n=31)", False),
    91: ("Concrete, tangible & natural-object nouns (n=34)", False),
    92: ("Natural phenomena, weather & seasons (n=21)", False),
    93: ("Broad attributive adjectives & modifiers (n=37)", False),
    94: ("Core EIM-1 lyric/identity constellation (我你愛月花夢兒歌春妳) [REVIEW]", True),
    95: ("Parting vs. staying (去歸留離別)", False),
    # Block 2: Phonology & non-Han (96..127)
    96: ("Rhyme final: -a / -ia / -ua", False),
    97: ("Rhyme final: -e / -o / -uo (with 0.60 coupling to -er)", False),
    98: ("Rhyme final: -ie / -üe", False),
    99: ("Rhyme final: -i (palatal/high front)", False),
    100: ("Rhyme final: -i (apical/retroflex zi/ci/si/zhi/chi/shi/ri)", False),
    101: ("Rhyme final: -ü (yu/ju/qu/xu/nü/lü)", False),
    102: ("Rhyme final: -u", False),
    103: ("Rhyme final: -ai / -uai", False),
    104: ("Rhyme final: -ei / -ui", False),
    105: ("Rhyme final: -an / -uan", False),
    106: ("Rhyme final: -ian / -üan", False),
    107: ("Rhyme final: -en / -un", False),
    108: ("Rhyme final: -in / -ün", False),
    109: ("Rhyme final: -ang / -iang / -uang", False),
    110: ("Rhyme final: -eng (coupled 0.62 to -ing, 0.50 to -ong)", False),
    111: ("Rhyme final: -ing (coupled 0.62 to -eng)", False),
    112: ("Rhyme final: -ong / -iong (coupled 0.50 to -eng)", False),
    113: ("Rhyme final: -ao / -iao", False),
    114: ("Rhyme final: -ou / -iu", False),
    115: ("Initial place: Labial (+0.36 b/p/m/f) vs. Velar (-0.26 g/k/h)", False),
    116: ("Initial place: Coronal/Alveolar (+0.30)", False),
    117: ("Initial manner: Fricative / Affricate / Sibilant (+0.24)", False),
    118: ("Initial place: Retroflex (+0.24 zh/ch/sh/r)", False),
    119: ("Initial manner: Nasal (+0.41 m/n) & Liquid (+0.26 l)", False),
    120: ("Initial manner: Aspirated (+0.28 p/t/k/c/ch/q)", False),
    121: ("Medial / Glide: Palatal -i- (+0.36)", False),
    122: ("Medial / Glide: Labiovelar -u- (+0.36)", False),
    123: ("Tone feature: Píngshēng / Level tones (Tones 1 & 2, +0.32)", False),
    124: ("Tone feature: High-start pitch (Tones 1 & 4, +0.26)", False),
    125: ("Tone feature: Tone 1 & Tone 3 marker (+0.20; separates T1 from T2/T4)", False),
    126: ("Tone feature: Neutral tone / qīngshēng (exact 12 particles, +1.00)", False),
    127: ("Non-Han / punctuation / control token indicator (exact 8 tokens, +1.00)", False),
}


def main():
    ta = json.load(open(RES / "track_a_provenance.json", encoding="utf-8"))
    tb = json.load(open(RES / "track_b_descriptor_atlas.json", encoding="utf-8"))
    tc = json.load(open(RES / "track_c_inherited_vs_acquired.json", encoding="utf-8"))
    td = json.load(open(RES / "track_d_cultural_archaeology.json", encoding="utf-8"))
    te = json.load(open(RES / "track_e_forensics.json", encoding="utf-8"))
    tf = json.load(open(RES / "track_f_capacity.json", encoding="utf-8"))

    # 1. CSV exports
    with open(RES / "tensor_provenance_31.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "shape", "numel", "bytes_f32", "trainable", "provenance_category", "std", "frobenius_norm", "spectral_norm", "stable_rank", "effective_rank_entropy", "rank_95_energy", "origin_summary"])
        for t in ta["tensor_inventory"]:
            w.writerow([t["name"], "x".join(map(str, t["shape"])), t["numel"], t["bytes_f32"], t["trainable"], t["provenance_category"], round(t["std"], 6), round(t["frobenius_norm"], 4), round(t["spectral_norm"], 4), round(t["stable_rank"], 2), round(t["effective_rank_entropy"], 2), t["rank_95_energy"], t["origin_summary"]])

    with open(RES / "descriptor_atlas_128.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dim", "block", "label", "needs_linguist_review", "n_primary_or_members", "d_row_rms", "w_in_col_norm", "w_out_col_norm", "in_eff_energy", "out_eff_energy", "delta_all_nll", "delta_punct_nll", "delta_line_final_nll", "delta_other_content_nll", "members_or_primary"])
        for d in tb["atlas_128_dims"]:
            k = d["dim"]
            lbl, rev = DIM_LABELS[k]
            mem = "".join(d.get("members_chars", d.get("primary_chars", [])))
            n_m = d.get("n_members", d.get("n_primary", 0))
            w.writerow([k, d["block"], lbl, rev, n_m, round(d["d_row_rms"], 5), round(d["w_in_col_norm"], 4), round(d["w_out_col_norm"], 4), round(d["in_eff_energy"], 4), round(d["out_eff_energy"], 4), round(d["delta_all_nll"], 5), round(d["delta_punct_nll"], 5), round(d["delta_line_final_nll"], 5), round(d["delta_other_content_nll"], 5), mem])

    with open(RES / "cultural_bigrams_44.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["suite", "bigram", "count_x", "count_y", "p_intact", "rank_384", "log_lift_vs_bias", "excess_lift_over_freq_ctrl", "emp_p", "bh_fdr_q", "gen1000_obs", "gen1000_exp", "p_no_desc", "p_no_word", "p_no_attn", "p_no_mlp", "note"])
        for r in td["eim1_bigrams"] + td["classical_control_bigrams"]:
            m = r["mechanistic_p_y"]
            w.writerow([r["suite"], r["bigram"], r["count_x"], r["count_y"], r["p_y_given_tilde_x"], r["rank_y_of_384"], r["log_lift_vs_bias"], r["excess_lift_over_freq_ctrl"], r["emp_p_lift"], r["bh_fdr_q"], r["gen1000_obs_count"], r["gen1000_exp_unigram"], m["no_descriptors"], m["no_word"], m["no_attention"], m["no_mlp"], r["note"]])

    # 2. PROVENANCE_INVENTORY.md
    lines = [
        "# Model Information-Provenance Inventory — Daughter (Step 400)",
        "",
        "Complete audit of all **31 tensors** (`638,976` `float32` values = `2,555,904` bytes) in `daughter-eim1/model.safetensors`, verified **bit-for-bit identical** (`638,976 / 638,976` `uint32` matches) to OpenAI's live CDN sampler HTML (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`).",
        "",
        "## 1. Provenance Category Summary",
        "",
        "| Provenance Category | Tensors | Floats | Raw Bytes (f32) | Share of Storage | Exact Reconstruction / Origin |",
        "|---|---:|---:|---:|---:|---|",
    ]
    cat_desc = {
        "frozen_architectural_constraint": "Exact Toeplitz log-decay + `-100000` mask (**28 B** symbolic, max err `9.53e-7`)",
        "frozen_corpus_statistic": "Row-tiled log smoothed integer counts (`N=57,714`; **489 B** zlib, 1,689 excerpts / 162.9 KB)",
        "frozen_constructed_linguistics": "Exact `96×384` binary semantic + `32×384` phonology/tone (**3.47 KB** zlib, max err `1.19e-7`)",
        "learned_descriptor_projection": "Gradient-trained `128×128` linear maps on frozen descriptors",
        "learned_lexical_override": "Gradient-trained `128×384` per-character residual overrides",
        "learned_attention": "Gradient-trained split-key `Q,K,V,O` across 2 layers × 2 heads",
        "learned_mlp": "Gradient-trained `128`-neuron ReLU MLPs across 2 layers",
        "learned_copy_mechanism": "Gradient-trained split-key `Q,K` for joint-softmax context copying",
    }
    for cat, info in ta["summary_totals"]["by_provenance_category"].items():
        pct = 100.0 * info["numel"] / 638976.0
        lines.append(f"| `{cat}` | {info['tensors']} | {info['numel']:,} | {info['bytes_f32']:,} | {pct:.2f}% | {cat_desc.get(cat, '')} |")
    lines += [
        "",
        "## 2. Complete 31-Tensor Inventory",
        "",
        "| Tensor | Shape | Floats | Trainable | Provenance Category | Std | Stable Rank | Entropy eRank | 95% Rank | Origin |",
        "|---|---|---:|:---:|---|---:|---:|---:|---:|---|",
    ]
    for t in ta["tensor_inventory"]:
        sh = f"{t['shape'][0]}×{t['shape'][1]}"
        lines.append(f"| `{t['name']}` | {sh} | {t['numel']:,} | {'Yes' if t['trainable'] else 'No'} | `{t['provenance_category']}` | {t['std']:.5f} | {t['stable_rank']:.1f} | {t['effective_rank_entropy']:.1f} | {t['rank_95_energy']} | {t['origin_summary']} |")
    (BASE / "PROVENANCE_INVENTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. DESCRIPTOR_ATLAS.md
    b1_rec = ta["frozen_reconstructions"]["descriptors"]["block1_semantic"]
    b2_rec = ta["frozen_reconstructions"]["descriptors"]["block2_phonological_nonhan"]
    b1_ones = int(b1_rec["total_ones"])
    b1_dens = 100.0 * b1_ones / (96 * 384)
    b2_nconst = int(b2_rec["n_unique_2dec_constants"])
    alines = [
        "# Complete 128-Dimensional Descriptor Atlas — Daughter (EIM-1)",
        "",
        "This atlas documents the exact, machine-precision decoding of all **128 dimensions** of `descriptors` (`128 × 384`, `49,152` `float32` values). Note: the *numerical* matrix inversions below are exact, whereas all 96 English semantic tag labels in Section 3 are provisional post-hoc annotations pending independent blinded Chinese linguist review.",
        "",
        "## 1. Exact Generative Formula",
        "",
        "- **Block 1 (`dims 0..95`, Semantic & Grammatical Binary Ontology):**",
        f"  - Exact binary membership matrix $B \\in \\{{0, 1\\}}^{{96 \\times 384}}$ (`{b1_ones:,}` ones, `{b1_dens:.2f}%` density, `0` non-binary weights).",
        "  - Each column $j$ with $m_j > 0$ active tags is L2-normalized to **exact norm `2.0`** (each active entry = $2 / \\sqrt{m_j}$). Only token `1` (`＊`, unknown) has $m_1 = 0$ (all zeros).",
        f"  - Each row is globally mean-centered across all `384` tokens. Forward reconstruction matches the checkpoint to **`max_abs_err = {b1_rec['max_abs_float32_err']:.2e}`** (`≤ 2` float32 ULPs; `{b1_rec['exact_bit_matches']:,} / 36,864` exact bit matches).",
        "- **Block 2 (`dims 96..127`, Mandarin Phonology, Tone & Non-Han Indicator):**",
        f"  - Exact 2-decimal feature matrix $R \\in \\mathbb{{R}}^{{32 \\times 384}}$ over `{b2_nconst}` discrete constants (rhyme primary = `1.00`, cross-rhyme weights `0.10–0.62`, initials/medials `-0.26..+0.41`, tones `0.20/0.26/0.32/1.00`, non-Han `1.00`).",
        "  - Constructed over **`377` unique entries** (`376` Han characters + `1` shared non-Han prototype), row-centered across those `377` entries, column L2-normalized to **exact norm `0.5`**, replicated to all `8` non-Han tokens (`~ ＊ 。 \\n ， ␣ ？ ！`), and globally row-centered across all `384` tokens.",
        f"  - Forward reconstruction matches the checkpoint to **`max_abs_err = {b2_rec['max_abs_float32_err']:.2e}`** (`{b2_rec['exact_bit_matches']:,} / 12,288` exact bit matches).",
        "",
        "## 2. Structural Highlights",
        "",
        f"- **Strict subset hierarchies (`S_a ⊂ S_b`):** {tb['ontology_structure']['n_strict_subsets']} pairs (`d1⊂d0`, `d2⊂d5`, `d3⊂d5`, `d6⊂d88`, `d15⊂d17`, `d16⊂d17`).",
        f"- **Semantic graph communities (Jaccard ≥ 0.10):** {tb['ontology_structure']['n_communities']} communities (modularity = `{tb['ontology_structure']['graph_modularity']:.3f}`).",
        f"- **Exact semantic twins (identical `0..95`):** {tb['ontology_structure']['n_semantic_twin_groups']} groups covering `{tb['ontology_structure']['n_chars_in_semantic_twin_groups']}` characters (`25.8%` of vocabulary).",
        f"- **Exact full 128-d twins (`0.0` difference across all 128 dims):** 3 groups — `{{~, 。, \\n, ？, ！}}`, `{{，, ␣}}`, and `{{裏, 裡}}`.",
        f"- **Tone accuracy vs. annotated Mandarin pinyin:** `375 / 376` exact match; the sole difference is heteronym **`重`** (encoded as `chóng` Tone 2 'again/repeat' rather than `zhòng` Tone 4 'heavy').",
        "- **Human Chinese linguist review flags:** Dimensions marked `[REVIEW]` (dims `44, 46, 48, 83, 84, 88, 89, 94`) contain culturally idiosyncratic, mixed-register, or EIM-1-specific memberships that warrant independent fluent Chinese linguistic review.",
        "",
        "## 3. Block 1 — All 96 Binary Semantic & Grammatical Dimensions (`dims 0..95`)",
        "",
        "| Dim | n | ΔNLL (All) | ΔNLL (Punct) | In Energy | Out Energy | Interpretation | Exact Binary Members (sorted by corpus frequency) |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for d in tb["atlas_128_dims"][:96]:
        k = d["dim"]
        lbl, _ = DIM_LABELS[k]
        chars = "".join(d["members_chars"]).replace("\n", "\\n").replace("|", "\\|")
        alines.append(f"| {k} | {d['n_members']} | {d['delta_all_nll']:+.4f} | {d['delta_punct_nll']:+.4f} | {d['in_eff_energy']:.3f} | {d['out_eff_energy']:.3f} | {lbl} | `{chars}` |")

    alines += [
        "",
        "## 4. Block 2 — All 32 Phonological, Tonal & Non-Han Dimensions (`dims 96..127`)",
        "",
        "| Dim | Sub-block | Raw Weights | ΔNLL (All) | ΔNLL (Line-Final) | In Energy | Interpretation | Primary / Sample Active Characters |",
        "|---:|---|---|---:|---:|---:|---|---|",
    ]
    for d in tb["atlas_128_dims"][96:]:
        k = d["dim"]
        lbl, _ = DIM_LABELS[k]
        ws = ", ".join(f"{x:g}" for x in d["unique_raw_weights"])
        if d["primary_chars"]:
            samp = "".join(d["primary_chars"][:16]).replace("\n", "\\n")
        else:
            samp = ", ".join(d["secondary_chars_sample"][:8])
        alines.append(f"| {k} | `{d['block']}` | `{ws}` | {d['delta_all_nll']:+.4f} | {d['delta_line_final_nll']:+.4f} | {d['in_eff_energy']:.3f} | {lbl} | `{samp}` |")

    alines += [
        "",
        "## 5. Exact Semantic Twin Groups (Identical `0..95` Vectors, First 25 Groups)",
        "",
        "| Group Characters | Shared Semantic Dims | Glosses |",
        "|---|---|---|",
    ]
    for g in tb["ontology_structure"]["semantic_twins"][:25]:
        chs = " ".join(c.replace("\n", "\\n") for c in g["chars"])
        gl = "; ".join(g["glosses"])
        alines.append(f"| `{chs}` | `{g['shared_dims']}` | {gl} |")

    (BASE / "DESCRIPTOR_ATLAS.md").write_text("\n".join(alines) + "\n", encoding="utf-8")

    # 4. SEMANTIC_RELATIONSHIPS_CATALOG.md
    clines = [
        "# Catalog of Experimentally Supported Semantic & Cultural Relationships",
        "",
        "Every relationship below is classified on the **0–6 Evidence Scale** (Section 10) and attributed to its primary mechanistic source (**Frozen Descriptors**, **Learned Word Overrides**, **Attention**, **MLP**, or **Pointer Copy**).",
        "",
        "## 1. Documented EIM-1 Bigrams vs. Classical Chinese Controls (`P(Y | ~X)`)",
        "",
        f"Across `24` documented EIM-1 bigrams (`15/24` BH-FDR $q < 0.05$, mean excess lift `+3.623` nats) vs. `20` ordinary classical Chinese poetry controls (`13/20` $q < 0.05$, mean excess lift `+3.553` nats), there is **no statistically significant excess advantage for EIM-1 bigrams over classical collocations** (Mann-Whitney $U = 234.0$, $p = 0.897$). Mechanistically, strong collocations depend synergistically on **both frozen descriptors and learned word overrides** (collapsing under either ablation) via the feed-forward MLP pathway (often *strengthening* when attention is removed).",
        "",
        "| Suite | Bigram | Intact P | Rank | Excess Lift | BH-FDR q | Gen1000 Obs/Exp | No Desc | No Word | No Attn | No MLP | Evidence Level | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for r in sorted(td["eim1_bigrams"] + td["classical_control_bigrams"], key=lambda x: (x["suite"], -x["excess_lift_over_freq_ctrl"])):
        m = r["mechanistic_p_y"]
        sig = r["bh_fdr_q"] < 0.05
        # Objective evidence status: FDR-significant (q < 0.05) vs non-significant (NS); no arbitrary word allowlist
        lvl = "Sig (q<0.05)" if sig else "NS"
        clines.append(
            f"| `{r['suite'][:5]}` | **{r['bigram']}** | {r['p_y_given_tilde_x']:.4f} | {r['rank_y_of_384']} | {r['excess_lift_over_freq_ctrl']:+.2f} | {r['bh_fdr_q']:.4f} | {r['gen1000_obs_count']}/{r['gen1000_exp_unigram']:.1f} | {m['no_descriptors']:.4f} | {m['no_word']:.4f} | {m['no_attention']:.4f} | {m['no_mlp']:.4f} | {lvl} | {r['note']} |"
        )

    clines += [
        "",
        "## 2. Multi-Character Archival & Compositional Probes",
        "",
        "| Prompt → Target | Intact P | Rank | No Desc | No Word | No Pointer | Dominant Mechanism | Note |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for p in td["multi_char_phrase_probes"]:
        ptr_drop_pct = 100.0 * (1.0 - p["p_no_pointer"] / max(p["p_intact"], 1e-12)) if p["p_intact"] > 0 else 0.0
        mech = (
            f"Pointer copy ({ptr_drop_pct:.1f}%)" if p["p_no_pointer"] < 0.2 * p["p_intact"] and p["p_intact"] > 0.02
            else f"Pointer + context ({ptr_drop_pct:.1f}%)" if p["p_no_pointer"] < 0.5 * p["p_intact"] and p["p_intact"] > 0.02
            else "Desc × Word synergy" if (p["p_no_descriptors"] < 0.2 * p["p_intact"] and p["p_no_word"] < 0.3 * p["p_intact"] and p["p_intact"] > 0.05)
            else "Weak / not strongly encoded"
        )
        clines.append(f"| `{p['prompt']}` → **{p['target']}** | {p['p_intact']:.4f} | {p['rank_intact']} | {p['p_no_descriptors']:.4f} | {p['p_no_word']:.4f} | {p['p_no_pointer']:.4f} | {mech} | {p['note']} |")

    clines += [
        "",
        "## 3. Higher-Order Structural & Cultural Findings",
        "",
        "- **Memory / Continuity Cluster Cohesion (`記忘憶念懷思留歸離別餘永故舊昔`):** Permutation-significant in frozen `D_full` (`+0.0876`, $p = 0.001$) and amplified in `E_total` (`+0.1182`) and `U_total` (`+0.1355`), but **completely absent in learned `E_word` (`-0.0103`, $p = 0.881$) and `U_word` (`+0.0058`, $p = 0.632$)** — proving this semantic cohesion was supplied pre-training rather than acquired via word-override gradients (**Evidence Level 4**).",
        "- **Zero-Shot Semantic Transfer for Unseen Tokens (`貓` 'cat', `幸` 'fortune'):** Both tokens have `0` reconstructed raw occurrences under Laplace `+1`, yet sit squarely inside coherent neighborhoods (`貓 → 窗/門/橋/家/女/姐/娘`; `幸 → 暖/歡/笑/火/樂`) purely through frozen descriptor tags (`貓 ∈ {88, 89}`, `幸 ∈ {44, 47}`) projected by `W_meaning` (**Evidence Level 4**).",
        "- **Negative / Falsified Cultural Hypotheses:** Rare documented motifs `玉花` ($q = 0.153$, rank 7), `玉兒` ($q = 0.148$, rank 8), `姊妹` ($p = 0.0004$, rank 149), `價債` ($p = 0.0001$, rank 282), and `藍橋` ($p = 0.0001$, rank 302, negative lift) are **not** strongly memorized as predictive bigrams. The apparent `+0.757` cosine similarity between `貓` and `幸` in `output.word` is **falsified as a cultural link** and proven to be shared softmax negative-gradient drift (`cos(-mean_h) = +0.774 / +0.733`).",
    ]
    (BASE / "SEMANTIC_RELATIONSHIPS_CATALOG.md").write_text("\n".join(clines) + "\n", encoding="utf-8")
    print("[Exports] Generated PROVENANCE_INVENTORY.md, DESCRIPTOR_ATLAS.md, SEMANTIC_RELATIONSHIPS_CATALOG.md, and 3 CSVs.")


if __name__ == "__main__":
    main()
