#!/usr/bin/env python3
"""Generate 6 publication-grade, data-derived SVG figures + index.html gallery
for the Information Provenance & Computational Archaeology investigation in Daughter.
"""
import html
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "grid": "#e2e8f0",
    "axis": "#475569",
    "text": "#0f172a",
    "muted": "#64748b",
    "blue": "#2563eb",
    "indigo": "#4f46e5",
    "teal": "#0d9488",
    "orange": "#ea580c",
    "amber": "#d97706",
    "rose": "#e11d48",
    "purple": "#7c3aed",
    "slate": "#334155",
}


def svg_wrap(w, h, body, title=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, \'Noto Sans CJK TC\', sans-serif; background:{PALETTE["bg"]};">\n'
        f"<title>{html.escape(title)}</title>\n"
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{PALETTE["bg"]}"/>\n'
        f"{body}\n</svg>\n"
    )


def fig01_provenance_budget(track_a, track_f):
    w, h = 1040, 480
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 1: Information Provenance — Raw Storage, Symbolic Compression, and Functional Competence</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Left: Frozen buffers (23.1% of raw floats) reconstruct to machine precision from 3.99 KB (147.9x). Right: Ablation NLL penalties across 3 corpora.</text>')

    # Left panel: Stacked horizontal bars (log-scale bytes or dual comparison)
    parts.append(f'<rect x="28" y="74" width="465" height="378" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="100" font-size="14" font-weight="600" fill="{PALETTE["text"]}">A. Parameter Storage vs. Lossless Symbolic Size</text>')

    sc = track_f["storage_and_compressibility"]
    sym = sc["frozen_symbolic_reconstructed_bytes"]
    rows_left = [
        ("Trainable weights (26 tensors)", 1966080, 1787300, PALETTE["blue"], "491,520 f32 | ~91% zlib"),
        ("Frozen: descriptors (128×384)", 196608, sym["descriptors_block1_bitpacked_zlib"] + sym["descriptors_block2_quant_zlib"], PALETTE["orange"], "49,152 f32 → 3.47 KB exact"),
        ("Frozen: bias (128×384)", 196608, sym["bias_384_ints_zlib"], PALETTE["amber"], "49,152 f32 → 0.49 KB exact"),
        ("Frozen: position.0/1/2 (3×128²)", 196608, sym["positions_7_floats"], PALETTE["teal"], "49,152 f32 → 28 B exact"),
    ]
    # Log10 scale from 10 B (1) to 3 MB (6.5)
    lx0, lw = 46, 425
    def log_x(b):
        return lx0 + (math.log10(max(b, 10)) - 1.0) / 5.5 * lw

    for tick_b, lbl in [(10, "10 B"), (100, "100 B"), (1000, "1 KB"), (10000, "10 KB"), (100000, "100 KB"), (1000000, "1 MB")]:
        tx = log_x(tick_b)
        parts.append(f'<line x1="{tx:.1f}" y1="118" x2="{tx:.1f}" y2="412" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="428" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">{lbl}</text>')

    for idx, (label, raw_b, comp_b, col, sub) in enumerate(rows_left):
        y = 132 + idx * 70
        parts.append(f'<text x="{lx0}" y="{y}" font-size="11.5" font-weight="600" fill="{PALETTE["text"]}">{html.escape(label)}</text>')
        parts.append(f'<text x="{lx0 + lw}" y="{y}" font-size="10.5" text-anchor="end" fill="{PALETTE["muted"]}">{html.escape(sub)}</text>')
        w_raw = log_x(raw_b) - lx0
        w_cmp = log_x(comp_b) - lx0
        parts.append(f'<rect x="{lx0}" y="{y+8}" width="{w_raw:.1f}" height="15" rx="3" fill="{col}" opacity="0.28"/>')
        parts.append(f'<rect x="{lx0}" y="{y+26}" width="{w_cmp:.1f}" height="15" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx0 + w_raw + 4:.1f}" y="{y+19}" font-size="9.5" fill="{PALETTE["slate"]}">Raw {raw_b/1000:.0f} KB</text>')
        lbl_c = f"{comp_b} B" if comp_b < 1000 else f"{comp_b/1000:.2f} KB"
        parts.append(f'<text x="{lx0 + w_cmp + 4:.1f}" y="{y+37}" font-size="9.5" font-weight="600" fill="{col}">Min {lbl_c}</text>')

    # Legend left
    parts.append(f'<rect x="{lx0}" y="438" width="12" height="8" fill="{PALETTE["slate"]}" opacity="0.28"/><text x="{lx0+16}" y="446" font-size="10" fill="{PALETTE["muted"]}">Raw float32 storage</text>')
    parts.append(f'<rect x="{lx0+145}" y="438" width="12" height="8" fill="{PALETTE["slate"]}"/><text x="{lx0+161}" y="446" font-size="10" fill="{PALETTE["muted"]}">Lossless symbolic / zlib minimum (log scale)</text>')

    # Right panel: Competence ablation delta NLL (Gen200, Archival AB, Classical120)
    parts.append(f'<rect x="510" y="74" width="502" height="378" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="528" y="100" font-size="14" font-weight="600" fill="{PALETTE["text"]}">B. Predictive Damage (ΔNLL, nats) When Removing Each Source</text>')

    comp = track_a["provenance_competence"]
    abl_keys = [
        ("no_descriptors_all", "All Descriptors (0..127)"),
        ("no_descriptors_semantic_0_95", "Semantic Block (0..95)"),
        ("no_bias", "Frozen Bias Prior"),
        ("no_learned_word_overrides", "Learned Word Overrides"),
        ("no_pointer", "Pointer Copy Head"),
        ("no_descriptors_phonology_96_126", "Phonology Block (96..126)"),
        ("no_descriptors_nonhan_127", "Non-Han Flag (dim 127)"),
    ]
    corpora = [
        ("generated_200", "Generated (200)", PALETTE["blue"]),
        ("archival_eim1_AB", "Archival EIM-1 (A+B)", PALETTE["orange"]),
        ("classical_high_cov_120", "Classical (120)", PALETTE["teal"]),
    ]
    rx0, rw = 690, 295
    max_dnll = 1.15
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = rx0 + (tick / max_dnll) * rw
        parts.append(f'<line x1="{tx:.1f}" y1="120" x2="{tx:.1f}" y2="405" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="421" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">+{tick:.2f}</text>')
    parts.append(f'<text x="{rx0 + rw/2:.1f}" y="440" font-size="10.5" text-anchor="middle" fill="{PALETTE["muted"]}">Increase in NLL vs. Intact Model (nats; higher = more critical)</text>')

    for idx, (akey, albl) in enumerate(abl_keys):
        y_base = 128 + idx * 39
        parts.append(f'<text x="{rx0 - 8}" y="{y_base + 18}" font-size="11" text-anchor="end" fill="{PALETTE["text"]}">{html.escape(albl)}</text>')
        for ci, (ckey, clbl, ccol) in enumerate(corpora):
            dval = comp[ckey][akey]["nll"] - comp[ckey]["full_intact"]["nll"]
            bw = max(0.0, dval / max_dnll * rw)
            by = y_base + ci * 10
            parts.append(f'<rect x="{rx0}" y="{by}" width="{bw:.1f}" height="8.5" rx="2" fill="{ccol}"/>')
            if dval > 0.08:
                parts.append(f'<text x="{rx0 + bw + 3:.1f}" y="{by + 7.5}" font-size="8.5" fill="{PALETTE["slate"]}">{dval:+.2f}</text>')

    # Legend right
    for ci, (_, clbl, ccol) in enumerate(corpora):
        lx = 532 + ci * 155
        parts.append(f'<rect x="{lx}" y="108" width="10" height="8" rx="1.5" fill="{ccol}"/>')
        parts.append(f'<text x="{lx + 14}" y="116" font-size="10" fill="{PALETTE["text"]}">{clbl}</text>')

    (FIG / "fig01_provenance_budget.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 1: Provenance Budget"), encoding="utf-8")


def fig02_descriptor_atlas(track_b):
    w, h = 1040, 500
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 2: Complete 128-Dimensional Descriptor Architecture &amp; Causal Utilization</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Top: Single-dimension causal ΔNLL across all 128 dimensions (Block 1: 0..95 exact binary semantic; Block 2: 96..127 phonology/tone/non-Han). Bottom: Block ablations by token role.</text>')

    dims = track_b["atlas_128_dims"]
    # Top chart: bar chart of delta_all_nll across k=0..127
    parts.append(f'<rect x="28" y="70" width="984" height="215" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    x0, y0, pw, ph = 78, 92, 912, 155
    max_d = max(d["delta_all_nll"] for d in dims) * 1.12
    # Shade block backgrounds
    block_spans = [
        (0, 96, "#dbeafe", "Block 1: Semantic Binary Ontology (0..95, L2=2.0)"),
        (96, 115, "#ccfbf1", "Rhymes (96..114)"),
        (115, 123, "#fef3c7", "Init/Med"),
        (123, 127, "#fce7f3", "Tone"),
        (127, 128, "#e2e8f0", ""),
    ]
    for s, e, bg, lbl in block_spans:
        bx = x0 + s / 128.0 * pw
        bw = (e - s) / 128.0 * pw
        parts.append(f'<rect x="{bx:.1f}" y="{y0}" width="{bw:.1f}" height="{ph}" fill="{bg}" opacity="0.45"/>')
        if lbl:
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{y0 + 13}" font-size="9.5" font-weight="600" text-anchor="middle" fill="{PALETTE["slate"]}">{lbl}</text>')

    for tv in [0.0, 0.02, 0.04, 0.06, 0.08]:
        ty = y0 + ph - (tv / max_d) * ph
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0 + pw}" y2="{ty:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{x0 - 6}" y="{ty + 3:.1f}" font-size="9.5" text-anchor="end" fill="{PALETTE["muted"]}">{tv:+.2f}</text>')

    bar_w = pw / 128.0 - 1.2
    for d in dims:
        k = d["dim"]
        val = max(0.0, d["delta_all_nll"])
        bx = x0 + k / 128.0 * pw + 0.6
        bh = (val / max_d) * ph
        col = PALETTE["blue"] if k < 96 else PALETTE["teal"] if k <= 114 else PALETTE["amber"] if k <= 122 else PALETTE["rose"]
        parts.append(f'<rect x="{bx:.1f}" y="{y0 + ph - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}"/>')
    # Annotate top notable dims
    ann_dims = [(0, "d0 Punct+呀啊"), (1, "d1 Boundary"), (48, "d48 Cadence/Refrain"), (58, "d58 Numbers"), (69, "d69 Particles"), (90, "d90 Abstract"), (94, "d94 EIM-1 Core")]
    for dk, albl in ann_dims:
        val = dims[dk]["delta_all_nll"]
        bx = x0 + (dk + 0.5) / 128.0 * pw
        by = y0 + ph - (val / max_d) * ph
        dy = -8 if dk not in (1, 94) else -18
        anchor = "start" if dk < 10 else "end" if dk > 85 else "middle"
        parts.append(f'<text x="{bx:.1f}" y="{by + dy:.1f}" font-size="9.5" font-weight="600" text-anchor="{anchor}" fill="{PALETTE["text"]}">{albl}</text>')
    for tick in [0, 16, 32, 48, 64, 80, 96, 112, 127]:
        tx = x0 + (tick + 0.5) / 128.0 * pw
        parts.append(f'<text x="{tx:.1f}" y="{y0 + ph + 14}" font-size="9.5" text-anchor="middle" fill="{PALETTE["muted"]}">{tick}</text>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 30}" font-size="10.5" text-anchor="middle" fill="{PALETTE["muted"]}">Descriptor Dimension Index (0..127)</text>')
    parts.append(f'<text x="20" y="{y0 + ph/2:.1f}" font-size="10.5" text-anchor="middle" transform="rotate(-90 20 {y0 + ph/2:.1f})" fill="{PALETTE["muted"]}">Single-Dim ΔNLL (nats)</text>')

    # Bottom left: Line-final vs mid-line impact of Phonology sub-blocks
    parts.append(f'<rect x="28" y="300" width="484" height="178" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="324" font-size="13" font-weight="600" fill="{PALETTE["text"]}">B. Phonology Block Disproportionately Aids Line-Final Tokens</text>')
    bt = track_b["block_causal_ablations"]
    ph_blocks = [
        ("phonology_all_96_126", "All Phonology (96..126)"),
        ("rhyme_96_114", "Rhyme Finals (96..114)"),
        ("tone_123_126", "Mandarin Tones (123..126)"),
        ("initial_medial_115_122", "Initials/Medials (115..122)"),
    ]
    bx0, bw_max = 215, 270
    max_pb = 0.13
    for i, (bk, blbl) in enumerate(ph_blocks):
        yb = 342 + i * 31
        parts.append(f'<text x="{bx0 - 8}" y="{yb + 13}" font-size="10.5" text-anchor="end" fill="{PALETTE["text"]}">{blbl}</text>')
        v_lf = bt[bk]["delta_line_final_nll"]
        v_ot = bt[bk]["delta_other_content_nll"]
        w1 = max(0, v_lf / max_pb * bw_max)
        w2 = max(0, v_ot / max_pb * bw_max)
        parts.append(f'<rect x="{bx0}" y="{yb}" width="{w1:.1f}" height="10" rx="2" fill="{PALETTE["teal"]}"/>')
        parts.append(f'<rect x="{bx0}" y="{yb+12}" width="{w2:.1f}" height="10" rx="2" fill="{PALETTE["slate"]}" opacity="0.5"/>')
        parts.append(f'<text x="{bx0 + w1 + 4:.1f}" y="{yb+9}" font-size="9" font-weight="600" fill="{PALETTE["teal"]}">+{v_lf:.4f} ({v_lf/max(v_ot,1e-4):.1f}×)</text>')
        parts.append(f'<text x="{bx0 + w2 + 4:.1f}" y="{yb+21}" font-size="9" fill="{PALETTE["muted"]}">+{v_ot:.4f}</text>')
    parts.append(f'<rect x="215" y="464" width="10" height="7" fill="{PALETTE["teal"]}"/><text x="229" y="471" font-size="9.5" fill="{PALETTE["text"]}">Line-final content ΔNLL</text>')
    parts.append(f'<rect x="355" y="464" width="10" height="7" fill="{PALETTE["slate"]}" opacity="0.5"/><text x="369" y="471" font-size="9.5" fill="{PALETTE["muted"]}">Mid-line content ΔNLL</text>')

    # Bottom right: Tone crosstab summary & ontology stats
    parts.append(f'<rect x="528" y="300" width="484" height="178" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="546" y="324" font-size="13" font-weight="600" fill="{PALETTE["text"]}">C. Exact Decoded Ontology &amp; Tone Encoding Summary</text>')
    bullets = [
        ("Block 1 (0..95):", "96 binary semantic tags, 1,219 total memberships (density 3.31%), col L2 = 2.0"),
        ("Reconstruction:", "Max float32 error 1.19e-7 (Block 1) & 5.96e-8 (Block 2 via 377-entry center)"),
        ("Hierarchy & Graph:", "6 strict subsets, 12 communities (modularity 0.665), 60 singletons"),
        ("Descriptor Twins:", "40 semantic twin groups (99 chars); 3 full 128-d twin groups ({~。\\n？！}, {，␣}, {裏裡})"),
        ("Tone Accuracy:", "375/376 exact match vs pinyin; sole diff is heteronym 重 (chóng T2 vs zhòng T4)"),
        ("Tone Code (123..126):", "T1=(1,1,1,0) [87] · T2=(1,0,0,0) [82] · T3=(0,0,1,0) [74] · T4=(0,1,0,0) [121] · T5=(0,0,0,1) [12]"),
    ]
    for i, (head, txt) in enumerate(bullets):
        yy = 348 + i * 21
        parts.append(f'<text x="546" y="{yy}" font-size="10.5" font-weight="700" fill="{PALETTE["indigo"]}">{html.escape(head)}</text>')
        parts.append(f'<text x="665" y="{yy}" font-size="10.2" fill="{PALETTE["text"]}">{html.escape(txt)}</text>')

    (FIG / "fig02_descriptor_atlas_heatmap.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 2: Descriptor Atlas"), encoding="utf-8")


def fig03_inherited_vs_acquired(track_c):
    w, h = 1040, 460
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 3: Inherited Descriptors vs. Acquired Per-Character Overrides</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Left: Frozen descriptors dominate all Han frequency strata (2.3x–7.4x), whereas learned overrides dominate boundary tokens (0.31x). Right: Twin repulsion in learned space.</text>')

    # Left: Frequency-stratified ablation
    parts.append(f'<rect x="28" y="72" width="540" height="364" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">A. ΔNLL From Removing Descriptors vs. Word Overrides by Frequency</text>')
    strata = track_c["frequency_stratified_ablation"]
    labels_map = {
        "rare_1_20": "Rare Han (1–20)",
        "low_21_50": "Low Han (21–50)",
        "mid_51_150": "Mid Han (51–150)",
        "high_151_500": "High Han (151–500)",
        "very_high_501+": "Top Han (501+)",
        "structural_punct_nonhan": "Punct / Non-Han",
    }
    x0, y0, pw, ph = 86, 122, 462, 240
    max_y = 1.8
    for tv in [0.0, 0.4, 0.8, 1.2, 1.6]:
        ty = y0 + ph - tv / max_y * ph
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0 + pw}" y2="{ty:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{x0 - 8}" y="{ty + 3.5:.1f}" font-size="10" text-anchor="end" fill="{PALETTE["muted"]}">+{tv:.1f}</text>')
    grp_w = pw / len(strata)
    for i, s in enumerate(strata):
        gx = x0 + i * grp_w + 12
        bw = (grp_w - 28) / 2
        h1 = s["delta_nll_no_desc"] / max_y * ph
        h2 = s["delta_nll_no_word"] / max_y * ph
        parts.append(f'<rect x="{gx:.1f}" y="{y0 + ph - h1:.1f}" width="{bw:.1f}" height="{h1:.1f}" rx="2" fill="{PALETTE["orange"]}"/>')
        parts.append(f'<rect x="{gx + bw + 4:.1f}" y="{y0 + ph - h2:.1f}" width="{bw:.1f}" height="{h2:.1f}" rx="2" fill="{PALETTE["blue"]}"/>')
        parts.append(f'<text x="{gx + bw:.1f}" y="{y0 + ph - max(h1, h2) - 6:.1f}" font-size="9.5" font-weight="700" text-anchor="middle" fill="{PALETTE["slate"]}">{s["desc_to_word_damage_ratio"]:.2f}×</text>')
        lbl = labels_map.get(s["stratum"], s["stratum"])
        parts.append(f'<text x="{gx + bw + 2:.1f}" y="{y0 + ph + 15}" font-size="9.5" text-anchor="middle" fill="{PALETTE["text"]}">{lbl}</text>')
        parts.append(f'<text x="{gx + bw + 2:.1f}" y="{y0 + ph + 28}" font-size="8.5" text-anchor="middle" fill="{PALETTE["muted"]}">n={s["n_targets"]}</text>')
    parts.append(f'<rect x="100" y="410" width="12" height="9" fill="{PALETTE["orange"]}"/><text x="116" y="418" font-size="10.5" fill="{PALETTE["text"]}">Remove Frozen Descriptors</text>')
    parts.append(f'<rect x="290" y="410" width="12" height="9" fill="{PALETTE["blue"]}"/><text x="306" y="418" font-size="10.5" fill="{PALETTE["text"]}">Remove Learned Word Overrides</text>')

    # Right: Twin de-collision + Counterfactual conflict summary
    parts.append(f'<rect x="586" y="72" width="426" height="364" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="604" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">B. Twin De-Collision in Learned Word Space</text>')
    parts.append(f'<text x="604" y="114" font-size="10.5" fill="{PALETTE["muted"]}">Mean pairwise cosine in output.word for exact descriptor-twin groups</text>')

    key_twins = []
    for g in track_c["twin_separation"]["group_details"]:
        ch_s = "".join(g["chars"])
        if any(c in g["chars"] for c in ["，", "~", "醒", "買", "千", "姊", "呀", "裏"]):
            key_twins.append((ch_s, g["mean_E_word_cos"], g["mean_U_word_cos"]))
    key_twins.sort(key=lambda x: x[2])
    cx_zero = 845
    scale = 240
    parts.append(f'<line x1="{cx_zero}" y1="126" x2="{cx_zero}" y2="322" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')
    for tv in [-0.5, -0.25, 0.0, 0.25]:
        tx = cx_zero + tv * scale
        parts.append(f'<line x1="{tx:.1f}" y1="126" x2="{tx:.1f}" y2="322" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="336" font-size="9.5" text-anchor="middle" fill="{PALETTE["muted"]}">{tv:+.2f}</text>')
    for i, (chs, ew, uw) in enumerate(key_twins[:8]):
        yy = 136 + i * 23
        parts.append(f'<text x="712" y="{yy + 11}" font-size="11" text-anchor="end" fill="{PALETTE["text"]}">{html.escape(chs)}</text>')
        for off, val, col in [(0, ew, PALETTE["teal"]), (9, uw, PALETTE["rose"])]:
            bx = cx_zero if val >= 0 else cx_zero + val * scale
            bw = abs(val) * scale
            parts.append(f'<rect x="{bx:.1f}" y="{yy + off}" width="{bw:.1f}" height="7.5" rx="1.5" fill="{col}"/>')
    parts.append(f'<rect x="610" y="348" width="10" height="7" fill="{PALETTE["teal"]}"/><text x="624" y="355" font-size="10" fill="{PALETTE["text"]}">input.word cos</text>')
    parts.append(f'<rect x="730" y="348" width="10" height="7" fill="{PALETTE["rose"]}"/><text x="744" y="355" font-size="10" fill="{PALETTE["text"]}">output.word cos</text>')

    # Callout box bottom right
    na = track_c["norm_and_alignment_summary"]
    cr = track_c["counterfactual_conflict_resolution"]
    parts.append(f'<rect x="604" y="368" width="390" height="56" rx="6" fill="#eef2ff" stroke="#c7d2fe"/>')
    parts.append(f'<text x="616" y="386" font-size="10.5" font-weight="600" fill="{PALETTE["indigo"]}">Variance &amp; Conflict Summary:</text>')
    parts.append(f'<text x="616" y="402" font-size="10" fill="{PALETTE["text"]}">Projected descriptors hold {na["in_meaning_variance_share"]*100:.1f}% (in) / {na["out_meaning_variance_share"]*100:.1f}% (out) of variance.</text>')
    parts.append(f'<text x="616" y="416" font-size="10" fill="{PALETTE["text"]}">Counterfactual swap share: Descriptor {cr["mean_descriptor_share_of_log_odds_shift"]*100:.1f}% vs Word {cr["mean_word_share_of_log_odds_shift"]*100:.1f}%.</text>')

    (FIG / "fig03_inherited_vs_acquired.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 3: Inherited vs Acquired"), encoding="utf-8")


def fig04_cultural_associations(track_d):
    w, h = 1040, 500
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 4: Cultural Associations vs. Classical Controls &amp; Mechanistic Attribution</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Left: Excess log-lift over frequency-matched random controls (EIM-1 vs. Classical: Mann-Whitney p = 0.897). Right: Survival under component ablation.</text>')

    # Left panel: EIM-1 bigrams vs Classical controls ranked by excess lift
    parts.append(f'<rect x="28" y="72" width="490" height="404" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">A. Excess Log-Lift Over Frequency-Matched Controls</text>')

    eim_sorted = sorted(track_d["eim1_bigrams"], key=lambda x: -x["excess_lift_over_freq_ctrl"])
    # Show top 10 + bottom 6 EIM-1 to avoid cherry-picking, plus top 4 classical controls
    selected = eim_sorted[:10] + eim_sorted[-5:]
    x0, rw = 148, 340
    max_ex = 7.2
    for tv in [0, 2, 4, 6]:
        tx = x0 + (tv / max_ex) * rw
        parts.append(f'<line x1="{tx:.1f}" y1="112" x2="{tx:.1f}" y2="438" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="454" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">+{tv}</text>')
    # Classical mean reference line
    cm = track_d["eim1_vs_classical_excess_lift"]["classical_mean_excess_lift"]
    cmx = x0 + (cm / max_ex) * rw
    parts.append(f'<line x1="{cmx:.1f}" y1="112" x2="{cmx:.1f}" y2="438" stroke="{PALETTE["teal"]}" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{cmx + 4:.1f}" y="124" font-size="9.5" font-weight="600" fill="{PALETTE["teal"]}">Classical ctrl mean (+{cm:.2f})</text>')

    for i, r in enumerate(selected):
        yy = 132 + i * 20
        sig = r["bh_fdr_q"] < 0.05
        col = PALETTE["orange"] if sig else PALETTE["muted"]
        val = max(0.0, r["excess_lift_over_freq_ctrl"])
        bw = val / max_ex * rw
        star = "*" if sig else ""
        parts.append(f'<text x="{x0 - 8}" y="{yy + 11}" font-size="11" text-anchor="end" fill="{PALETTE["text"]}">{html.escape(r["bigram"])}{star} (r{r["rank_y_of_384"]})</text>')
        parts.append(f'<rect x="{x0}" y="{yy + 1}" width="{bw:.1f}" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{x0 + bw + 4:.1f}" y="{yy + 11}" font-size="9.5" fill="{PALETTE["slate"]}">{r["excess_lift_over_freq_ctrl"]:+.2f}</text>')
    parts.append(f'<text x="46" y="468" font-size="9.5" fill="{PALETTE["muted"]}">* BH-FDR q &lt; 0.05. Bottom 5 negative/weak EIM-1 pairs shown explicitly (no cherry-picking).</text>')

    # Right panel: Mechanistic ablation of top 8 EIM-1 bigrams (Intact vs noDesc vs noWord vs noAttn)
    parts.append(f'<rect x="534" y="72" width="478" height="404" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="552" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">B. Mechanistic Source of Strong Bigrams (P(Y | ~X))</text>')
    parts.append(f'<text x="552" y="114" font-size="10.5" fill="{PALETTE["muted"]}">Collocations collapse without Descriptors OR Word, yet strengthen without Attention.</text>')

    top_mech = [r for r in eim_sorted if r["p_y_given_tilde_x"] >= 0.12][:8]
    mx0, mw = 618, 370
    for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = mx0 + tv * mw
        parts.append(f'<line x1="{tx:.1f}" y1="130" x2="{tx:.1f}" y2="424" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="440" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">{tv:.2f}</text>')
    conds = [
        ("intact", "Intact", PALETTE["blue"]),
        ("no_descriptors", "No Descriptors", PALETTE["rose"]),
        ("no_word", "No Word", PALETTE["amber"]),
        ("no_attention", "No Attention", PALETTE["teal"]),
    ]
    for i, r in enumerate(top_mech):
        yb = 136 + i * 36
        parts.append(f'<text x="{mx0 - 8}" y="{yb + 18}" font-size="11.5" font-weight="600" text-anchor="end" fill="{PALETTE["text"]}">{html.escape(r["bigram"])}</text>')
        mp = r["mechanistic_p_y"]
        for ci, (ck, _, cc) in enumerate(conds):
            bw = mp[ck] * mw
            parts.append(f'<rect x="{mx0}" y="{yb + ci * 7.5}" width="{bw:.1f}" height="6.5" rx="1.5" fill="{cc}"/>')
    for ci, (_, clbl, cc) in enumerate(conds):
        lx = 552 + ci * 114
        parts.append(f'<rect x="{lx}" y="454" width="10" height="8" rx="1.5" fill="{cc}"/>')
        parts.append(f'<text x="{lx + 14}" y="462" font-size="10" fill="{PALETTE["text"]}">{clbl}</text>')

    (FIG / "fig04_cultural_associations.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 4: Cultural Associations"), encoding="utf-8")


def fig05_forensics(track_e):
    w, h = 1040, 480
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 5: Passive Model Forensics — Spectral Spikes &amp; IEEE-754 Bit-Plane Control</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Left: Marchenko-Pastur signal energy fraction across trainable matrices. Right: Mantissa bit-0 bias (47.6%) is reproduced by synthetic float32 AdamW (46.3%).</text>')

    # Left: MP spike energy across top 16 trainable tensors
    parts.append(f'<rect x="28" y="72" width="494" height="382" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">A. Marchenko-Pastur Spike Energy (%) by Trainable Matrix</text>')
    tr_aud = [r for r in track_e["per_tensor_audit"] if not r["frozen"]]
    tr_sorted = sorted(tr_aud, key=lambda x: -x["mp_spectral"]["spike_energy_fraction"])
    # Show top 9 + bottom 6 to span full range
    show_tr = tr_sorted[:9] + tr_sorted[-6:]
    lx0, lw = 198, 295
    for tv in [0, 25, 50, 75, 100]:
        tx = lx0 + tv / 100.0 * lw
        parts.append(f'<line x1="{tx:.1f}" y1="112" x2="{tx:.1f}" y2="424" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="440" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">{tv}%</text>')
    for i, r in enumerate(show_tr):
        yy = 118 + i * 20
        ef = r["mp_spectral"]["spike_energy_fraction"] * 100
        sp = r["mp_spectral"]["n_mp_spikes"]
        col = PALETTE["indigo"] if ef > 70 else PALETTE["blue"] if ef > 40 else PALETTE["muted"]
        bw = ef / 100.0 * lw
        parts.append(f'<text x="{lx0 - 8}" y="{yy + 11}" font-size="10" text-anchor="end" fill="{PALETTE["text"]}">{html.escape(r["name"])}</text>')
        parts.append(f'<rect x="{lx0}" y="{yy + 1}" width="{bw:.1f}" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx0 + bw + 4:.1f}" y="{yy + 11}" font-size="9" fill="{PALETTE["slate"]}">{ef:.1f}% ({sp})</text>')

    # Right: Mantissa bit planes 0..22 + AdamW synthetic control!
    parts.append(f'<rect x="538" y="72" width="474" height="382" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="556" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">B. IEEE-754 Mantissa Bit Planes (0..22) &amp; AdamW Control</text>')
    bp = track_e["mantissa_bit_plane_and_adamw_control"]
    rx0, ry0, rw, rh = 594, 120, 396, 215
    y_min, y_max = 0.40, 0.52
    def py(v):
        return ry0 + rh - (v - y_min) / (y_max - y_min) * rh

    for tv in [0.42, 0.44, 0.46, 0.48, 0.50, 0.52]:
        yy = py(tv)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{rx0 - 6}" y="{yy + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="{PALETTE["muted"]}">{tv*100:.0f}%</text>')
    # 50% line
    parts.append(f'<line x1="{rx0}" y1="{py(0.5):.1f}" x2="{rx0 + rw}" y2="{py(0.5):.1f}" stroke="{PALETTE["axis"]}" stroke-dasharray="4,3"/>')

    pts = []
    for item in bp["all_23_mantissa_bits"]:
        b = item["bit"]
        bx = rx0 + b / 22.0 * rw
        by = py(item["ones_frac"])
        pts.append(f"{bx:.1f},{by:.1f}")
        col = PALETTE["rose"] if b == 0 else PALETTE["blue"] if b <= 16 else PALETTE["amber"]
        parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="{4.5 if b==0 else 3.2}" fill="{col}"/>')
    parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{PALETTE["blue"]}" stroke-width="1.8"/>')
    # Plot synthetic AdamW bit-0 and Gaussian bit-0 at x=0!
    adam_y = py(bp["synthetic_20step_adamw_f32_bit0_ones"])
    gauss_y = py(bp["pure_gaussian_f32_bit0_ones"])
    parts.append(f'<rect x="{rx0 - 5:.1f}" y="{adam_y - 5:.1f}" width="10" height="10" fill="{PALETTE["teal"]}"/>')
    parts.append(f'<text x="{rx0 + 10:.1f}" y="{adam_y + 4:.1f}" font-size="9.5" font-weight="600" fill="{PALETTE["teal"]}">Synthetic f32 AdamW ctrl: {bp["synthetic_20step_adamw_f32_bit0_ones"]*100:.2f}%</text>')
    parts.append(f'<text x="{rx0 + 10:.1f}" y="{py(bp["daughter_trainable_bit0_ones"]) + 3:.1f}" font-size="9.5" font-weight="600" fill="{PALETTE["rose"]}">Daughter bit-0: {bp["daughter_trainable_bit0_ones"]*100:.2f}% (z={bp["daughter_trainable_bit0_z"]})</text>')
    parts.append(f'<text x="{rx0 + 18/22.0*rw:.1f}" y="{py(0.455):.1f}" font-size="9" text-anchor="middle" fill="{PALETTE["amber"]}">High bits (18–22):</text>')
    parts.append(f'<text x="{rx0 + 18/22.0*rw:.1f}" y="{py(0.445):.1f}" font-size="9" text-anchor="middle" fill="{PALETTE["amber"]}">Gaussian density</text>')

    for b in [0, 4, 8, 12, 16, 20, 22]:
        bx = rx0 + b / 22.0 * rw
        parts.append(f'<text x="{bx:.1f}" y="{ry0 + rh + 15}" font-size="9.5" text-anchor="middle" fill="{PALETTE["muted"]}">{b}</text>')
    parts.append(f'<text x="{rx0 + rw/2:.1f}" y="{ry0 + rh + 31}" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">IEEE-754 Float32 Mantissa Bit Position (0 = LSB, 22 = MSB)</text>')

    # Fossil init callout
    fi = track_e["fossil_init_and_zero_count_audit"]
    parts.append(f'<rect x="556" y="380" width="438" height="62" rx="6" fill="#f0fdf4" stroke="#bbf7d0"/>')
    parts.append(f'<text x="568" y="398" font-size="10.5" font-weight="700" fill="{PALETTE["teal"]}">Zero-Count Fossil Verification (貓 &amp; 幸):</text>')
    parts.append(f'<text x="568" y="414" font-size="10" fill="{PALETTE["text"]}">Untouched input.word std = {fi["in_word_std_by_frequency_tier"]["zero_raw_c1_n2"]:.5f} (grows to {fi["in_word_std_by_frequency_tier"]["top_c501+"]:.5f} at top freq).</text>')
    parts.append(f'<text x="568" y="429" font-size="10" fill="{PALETTE["text"]}">output.word cos(-mean h): 貓={fi["cat_out_word_cos_with_neg_mean_h_final"]:+.3f}, 幸={fi["luck_out_word_cos_with_neg_mean_h_final"]:+.3f} (softmax neg-grad drift).</text>')

    (FIG / "fig05_forensics_spectral_bitplanes.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 5: Forensics"), encoding="utf-8")


def fig06_capacity_curves(track_f):
    w, h = 1040, 470
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["text"]}">Figure 6: Capacity Utilization, Compression Resilience &amp; Feature Concentration</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">Left: Low-rank SVD, unstructured pruning, and quantization retention curves. Right: Top-k descriptor and MLP neuron Pareto curves.</text>')

    # Left panel: ΔNLL vs retained trainable fraction (SVD, Pruning, Quantization)
    parts.append(f'<rect x="28" y="72" width="494" height="372" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="46" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">A. Functional Loss (ΔNLL) Under Trainable Weight Compression</text>')
    lx0, ly0, lw, lh = 82, 118, 418, 255
    max_dn = 1.05
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = ly0 + lh - tv / max_dn * lh
        parts.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0 + lw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{lx0 - 6}" y="{yy + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="{PALETTE["muted"]}">+{tv:.1f}</text>')
    for txv in [0, 20, 40, 60, 80, 100]:
        xx = lx0 + txv / 100.0 * lw
        parts.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0 + lh}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ly0 + lh + 15}" font-size="9.5" text-anchor="middle" fill="{PALETTE["muted"]}">{txv}%</text>')
    parts.append(f'<text x="{lx0 + lw/2:.1f}" y="{ly0 + lh + 32}" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">Retained Effective Trainable Payload (% of fp32)</text>')

    # Series 1: Magnitude pruning
    p_pts = []
    for row in track_f["magnitude_pruning_curve"]:
        px = lx0 + row["kept_fraction"] * lw
        py = ly0 + lh - min(row["delta_gen_nll"], max_dn) / max_dn * lh
        p_pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{PALETTE["orange"]}"/>')
    parts.append(f'<polyline points="{" ".join(p_pts)}" fill="none" stroke="{PALETTE["orange"]}" stroke-width="2"/>')

    # Series 2: SVD low-rank (filter param_fraction <= 1.0)
    s_pts = []
    for row in track_f["svd_low_rank_curve"]:
        if row["param_fraction"] > 1.01 or row["delta_gen_nll"] > max_dn:
            continue
        px = lx0 + row["param_fraction"] * lw
        py = ly0 + lh - row["delta_gen_nll"] / max_dn * lh
        s_pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{PALETTE["blue"]}"/>')
    parts.append(f'<polyline points="{" ".join(s_pts)}" fill="none" stroke="{PALETTE["blue"]}" stroke-width="2"/>')

    # Series 3: Quantization
    q_pts = []
    for row in track_f["quantization_curve"]:
        frac = row["bits_per_weight"] / 32.0
        px = lx0 + frac * lw
        py = ly0 + lh - min(row["delta_gen_nll"], max_dn) / max_dn * lh
        q_pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{PALETTE["teal"]}"/>')
        if row["format"] in ("int4", "int3", "int8"):
            parts.append(f'<text x="{px + 4:.1f}" y="{py - 7:.1f}" font-size="9" font-weight="600" fill="{PALETTE["teal"]}">{row["format"]}</text>')
    parts.append(f'<polyline points="{" ".join(q_pts)}" fill="none" stroke="{PALETTE["teal"]}" stroke-width="2.2"/>')

    for i, (lbl, col) in enumerate([("Bit Quantization (int3–fp32)", PALETTE["teal"]), ("Low-Rank SVD Truncation", PALETTE["blue"]), ("Magnitude Pruning", PALETTE["orange"])]):
        lx = 52 + i * 158
        parts.append(f'<line x1="{lx}" y1="428" x2="{lx+16}" y2="428" stroke="{col}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx+20}" y="432" font-size="9.5" fill="{PALETTE["text"]}">{lbl}</text>')

    # Right panel: Descriptor Top-k Pareto & MLP Neuron Pareto (fraction of component benefit recovered!)
    parts.append(f'<rect x="538" y="72" width="474" height="372" rx="8" fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}"/>')
    parts.append(f'<text x="556" y="96" font-size="13.5" font-weight="600" fill="{PALETTE["text"]}">B. Pareto Concentration: Descriptors &amp; MLP Neurons</text>')
    rx0, ry0, rw, rh = 592, 118, 400, 255
    for tv in [0, 25, 50, 75, 100]:
        yy = ry0 + rh - tv / 100.0 * rh
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        parts.append(f'<text x="{rx0 - 6}" y="{yy + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="{PALETTE["muted"]}">{tv}%</text>')
        xx = rx0 + tv / 100.0 * rw
        parts.append(f'<line x1="{xx:.1f}" y1="{ry0}" x2="{xx:.1f}" y2="{ry0 + rh}" stroke="{PALETTE["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ry0 + rh + 15}" font-size="9.5" text-anchor="middle" fill="{PALETTE["muted"]}">{tv}%</text>')
    parts.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0}" stroke="{PALETTE["axis"]}" stroke-dasharray="4,4" opacity="0.6"/>')
    parts.append(f'<text x="{rx0 + rw/2:.1f}" y="{ry0 + rh + 32}" font-size="10" text-anchor="middle" fill="{PALETTE["muted"]}">Fraction of Features / Neurons Kept (%)</text>')

    # Descriptor Pareto
    d0_loss = track_f["descriptor_top_k_pareto"][0]["delta_gen_nll"]
    d_pts = []
    for row in track_f["descriptor_top_k_pareto"]:
        rec = 1.0 - row["delta_gen_nll"] / d0_loss
        px = rx0 + row["kept_fraction"] * rw
        py = ry0 + rh - rec * rh
        d_pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{PALETTE["purple"]}"/>')
        if row["k_dims_kept"] in (10, 32, 64):
            parts.append(f'<text x="{px + 5:.1f}" y="{py + 12:.1f}" font-size="9" font-weight="600" fill="{PALETTE["purple"]}">top {row["k_dims_kept"]}: {rec*100:.0f}%</text>')
    parts.append(f'<polyline points="{" ".join(d_pts)}" fill="none" stroke="{PALETTE["purple"]}" stroke-width="2.2"/>')

    # MLP neuron Pareto
    m0_loss = track_f["mlp_neuron_pareto"][-1]["delta_gen_nll"]
    m_pts = []
    for row in reversed(track_f["mlp_neuron_pareto"]):
        rec = 1.0 - row["delta_gen_nll"] / m0_loss
        px = rx0 + row["kept_fraction"] * rw
        py = ry0 + rh - rec * rh
        m_pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{PALETTE["rose"]}"/>')
    parts.append(f'<polyline points="{" ".join(m_pts)}" fill="none" stroke="{PALETTE["rose"]}" stroke-width="2.2"/>')

    parts.append(f'<line x1="565" y1="428" x2="583" y2="428" stroke="{PALETTE["purple"]}" stroke-width="2.5"/><text x="588" y="432" font-size="9.5" fill="{PALETTE["text"]}">Descriptor Dims (of 128, ΔNLL_full=1.033)</text>')
    parts.append(f'<line x1="825" y1="428" x2="843" y2="428" stroke="{PALETTE["rose"]}" stroke-width="2.5"/><text x="848" y="432" font-size="9.5" fill="{PALETTE["text"]}">MLP Neurons (of 256, Δ=0.164)</text>')

    (FIG / "fig06_capacity_utilization_curves.svg").write_text(svg_wrap(w, h, "\n".join(parts), "Figure 6: Capacity & Pareto"), encoding="utf-8")


def write_gallery():
    figs = [
        ("fig01_provenance_budget.svg", "Figure 1: Information Provenance — Storage, Symbolic Compression & Functional Competence"),
        ("fig02_descriptor_atlas_heatmap.svg", "Figure 2: Complete 128-Dimensional Descriptor Architecture & Causal Utilization"),
        ("fig03_inherited_vs_acquired.svg", "Figure 3: Inherited Descriptors vs. Acquired Per-Character Overrides"),
        ("fig04_cultural_associations.svg", "Figure 4: Cultural Associations vs. Classical Controls & Mechanistic Attribution"),
        ("fig05_forensics_spectral_bitplanes.svg", "Figure 5: Passive Model Forensics — Spectral Spikes & IEEE-754 Bit-Plane Control"),
        ("fig06_capacity_utilization_curves.svg", "Figure 6: Capacity Utilization, Compression Resilience & Feature Concentration"),
    ]
    cards = "\n".join(
        f'<section class="card"><h2>{html.escape(t)}</h2><img src="{fn}" alt="{html.escape(t)}"/></section>'
        for fn, t in figs
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Daughter Provenance &amp; Archaeology Figures</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1120px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin-bottom:24px;box-shadow:0 1px 3px rgba(0,0,0,.04)}}
h2{{margin:0 0 12px;font-size:16px}}img{{width:100%;height:auto;display:block}}</style></head>
<body><h1>Information Provenance &amp; Computational Archaeology in Daughter — Figures 1–6</h1>{cards}</body></html>"""
    (FIG / "index.html").write_text(page, encoding="utf-8")


def main():
    ta = json.load(open(RES / "track_a_provenance.json", encoding="utf-8"))
    tb = json.load(open(RES / "track_b_descriptor_atlas.json", encoding="utf-8"))
    tc = json.load(open(RES / "track_c_inherited_vs_acquired.json", encoding="utf-8"))
    td = json.load(open(RES / "track_d_cultural_archaeology.json", encoding="utf-8"))
    te = json.load(open(RES / "track_e_forensics.json", encoding="utf-8"))
    tf = json.load(open(RES / "track_f_capacity.json", encoding="utf-8"))

    fig01_provenance_budget(ta, tf)
    fig02_descriptor_atlas(tb)
    fig03_inherited_vs_acquired(tc)
    fig04_cultural_associations(td)
    fig05_forensics(te)
    fig06_capacity_curves(tf)
    write_gallery()
    print(f"[Figures] Generated 6 SVG figures + index.html in {FIG}")


if __name__ == "__main__":
    main()
