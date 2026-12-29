#!/usr/bin/env python3
"""Generate Figures 1-3 (unified muted-mineral SVG palette) for Final Mechanistic Pass."""
import json
import pathlib
import xml.etree.ElementTree as ET
from html import escape

BASE = pathlib.Path(__file__).resolve().parent
RES = BASE / "results"
FIG = BASE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

e1 = json.loads((RES / "exp1_presoftmax_results.json").read_text(encoding="utf-8"))
e2 = json.loads((RES / "exp2_descriptors_results.json").read_text(encoding="utf-8"))

C = {
    "bg": "#f9f8f5", "card": "#ffffff", "subtle": "#f3f1ec", "border": "#e5e2da",
    "grid": "#ebe8e0", "ink": "#1c222b", "ink2": "#424c5c", "muted": "#6e7785",
    "indigo": "#46638c", "indigo_soft": "#edf2f7",
    "steel": "#5e7fa6",
    "amber": "#b5743b", "amber_soft": "#fbf5ec",
    "teal": "#3e7b76", "teal_soft": "#eef6f5",
    "rose": "#b5565c", "rose_soft": "#faf1f1",
    "plum": "#74608c", "slate": "#8a94a2",
}
FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def wrap_svg(w, h, parts):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" style="background:{C["bg"]};font-family:{FONT_SANS};">\n'
        f'  <rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="{C["bg"]}" stroke="{C["border"]}"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )
    ET.fromstring(svg)
    return svg


# ==============================================================================
# FIGURE 1: Pre-Softmax Decomposition & Causal Interventions vs. Random Controls
# ==============================================================================
def make_fig1():
    w, h = 960, 445
    parts = []
    parts.append(f'<text x="24" y="32" font-size="15.5" font-weight="700" fill="{C["ink"]}">Experiment 1: Pre-Softmax Logit Decomposition &amp; Causal Sufficiency</text>')
    parts.append(f'<text x="24" y="51" font-size="11.2" fill="{C["muted"]}">Left: Exact bilinear &amp; split-key decomposition of ΔGap(Han − nonHan) = +0.8715 (punct targets, A). Right: Causal C_A_punct retention vs. 20 matched random groups.</text>')

    # LEFT CARD: Bilinear + Category Centered Logit Deltas
    lx, ly, lw, lh = 20, 64, 438, 362
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="9" fill="{C["card"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="{lx+16}" y="{ly+23}" font-size="12" font-weight="700" fill="{C["ink"]}">A. Decomposing ΔGap(Han − nonHan) in L1H0 (A_orig)</text>')

    bd = e1["pos_mean"]["A_original"]["bilinear_decomposition"]["punct_targets_Han_minus_nonHan"]
    cp = e1["pos_mean"]["A_original"]["punct_targets"]["categories"]
    ce = e1["external_classical_unk_check"]["punct_targets"]["categories"]

    rows_l = [
        ("Total ΔGap (Han−nonHan)", bd["total_delta_gap"], C["indigo"], True),
        ("  Query term ΔS_Q",       bd["query_term_dS_Q"], C["teal"], False),
        ("  Key term ΔS_K",         bd["key_term_dS_K"], C["slate"], False),
        ("  Interaction ΔS_QK",     bd["interaction_dS_QK"], C["slate"], False),
        ("  Unshifted [64:] half",  bd["total_curr64_half"], C["teal"], False),
        ("  Shifted [:64] half",    bd["total_prev64_half"], C["steel"], False),
        ("  Q direction only",      bd["query_direction_only"], C["teal"], False),
        ("  Q magnitude only",      bd["query_magnitude_only"], C["amber"], False),
        ("Centered Δ: Han",         cp["han"]["centered_raw_delta"], C["teal"], False),
        ("Centered Δ: PrevPunct",   cp["punct"]["centered_raw_delta"], C["rose"], False),
        ("Centered Δ: BOS (~)",     cp["bos"]["centered_raw_delta"], C["rose"], False),
        ("Classical Δ: <unk> (＊)", ce["unk"]["centered_raw_delta"], C["plum"], False),
    ]

    px0 = lx + 162
    pw = 228
    xmin, xmax = -0.80, 1.00
    def xm(v): return px0 + ((v - xmin) / (xmax - xmin)) * pw
    xz = xm(0.0)
    for gv in [-0.5, 0.0, 0.5, 1.0]:
        gx = xm(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ly+34}" x2="{gx:.1f}" y2="{ly+332}" stroke="{C["ink2"] if gv==0 else C["grid"]}" stroke-width="{"1.2" if gv==0 else "1"}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ly+348}" font-size="9.5" text-anchor="middle" fill="{C["muted"]}" font-family="{FONT_MONO}">{gv:+.1f}</text>')

    # Group separator above Centered Δ
    parts.append(f'<line x1="{lx+12}" y1="{ly+236}" x2="{lx+lw-12}" y2="{ly+236}" stroke="{C["border"]}" stroke-dasharray="4,3"/>')

    for idx, (lbl, val, col, is_top) in enumerate(rows_l):
        yy = ly + 42 + idx * 24 + (6 if idx >= 8 else 0)
        parts.append(f'<text x="{px0-8}" y="{yy+12}" font-size="9.8" font-weight="{"700" if is_top else "500"}" text-anchor="end" fill="{C["ink"]}">{escape(lbl)}</text>')
        vc = max(xmin, min(xmax, val))
        if vc >= 0:
            bx, bw = xz, xm(vc) - xz
            tx, anc = xm(vc) + 4, "start"
        else:
            bx, bw = xm(vc), xz - xm(vc)
            tx, anc = xm(vc) - 4, "end"
        parts.append(f'<rect x="{bx:.1f}" y="{yy+2}" width="{max(bw, 1.5):.1f}" height="12" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{tx:.1f}" y="{yy+11.5}" font-size="9" font-weight="700" text-anchor="{anc}" fill="{col}" font-family="{FONT_MONO}">{val:+.3f}</text>')

    # RIGHT CARD: Causal Intervention Retention (% of C_A_punct) across A, L1H0_neutral, A_D
    rx, ry, rw, rh = 474, 64, 466, 362
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="9" fill="{C["card"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="{rx+16}" y="{ry+23}" font-size="12" font-weight="700" fill="{C["ink"]}">B. Causal Interventions (% of C_A_punct Retained)</text>')
    leg = [("A (orig)", C["indigo"]), ("L1H0 neutral", C["teal"]), ("A_D (all neutral)", C["amber"])]
    for i, (ll, col) in enumerate(leg):
        xx = rx + 16 + i * 140
        parts.append(f'<rect x="{xx}" y="{ry+32}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{xx+15}" y="{ry+41}" font-size="9.8" fill="{C["ink2"]}">{ll}</text>')

    c_rows = [
        ("Inject ONLY Han−nonHan gap",   "2_inject_ONLY_Han_nonHan_logit_gap", "ret"),
        ("Clean within + altered mass",  "3_clean_within_altered_cat_mass",    "ret"),
        ("Restore all Keys (free Q)",    "7_restore_all_Keys_keep_free_Q",     "ret"),
        ("Restore Q mag (keep Q dir)",   "6_restore_Q_magnitude_keep_free_dir","ret"),
        ("Restore Q dir (keep Q mag)",   "5_restore_Q_direction_keep_free_mag","ret"),
        ("Restore Han−nonHan gap",       "1_restore_Han_nonHan_logit_gap",     "ret"),
        ("Clean mass + altered within",  "4_clean_cat_mass_altered_within",    "ret"),
        ("Random group gap restore*",    "9_matched_random_group_controls_n20","rand"),
    ]
    rx0 = rx + 174
    rw_max = 248
    rmin, rmax = -10.0, 115.0
    def rxm(v): return rx0 + ((v - rmin) / (rmax - rmin)) * rw_max
    rxz = rxm(0.0)
    for gv in [0, 50, 100]:
        gx = rxm(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ry+50}" x2="{gx:.1f}" y2="{ry+328}" stroke="{C["ink2"] if gv==0 else C["grid"]}" stroke-dasharray="{"0" if gv==0 else "3,3"}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ry+344}" font-size="9.5" text-anchor="middle" fill="{C["muted"]}" font-family="{FONT_MONO}">{gv}%</text>')

    reg_k = [("A_original", C["indigo"]), ("L1H0_neutral_only", C["teal"]), ("A_D_all_neutral", C["amber"])]
    for idx, (lbl, ckey, mode) in enumerate(c_rows):
        yy = ry + 56 + idx * 33.5
        if idx in (0, 5):
            parts.append(f'<rect x="{rx+8}" y="{yy-2}" width="{rw-16}" height="31" rx="4" fill="{C["subtle"]}"/>')
        parts.append(f'<text x="{rx0-8}" y="{yy+16}" font-size="9.5" font-weight="{"700" if idx in (0,5,7) else "500"}" text-anchor="end" fill="{C["ink"]}">{escape(lbl)}</text>')
        for ri, (rk, col) in enumerate(reg_k):
            ci = e1["pos_mean"][rk]["causal_interventions"][ckey]
            if mode == "ret":
                pct = ci["C_A_punct_pct_retained"]
            else:
                # 100 - random_logit_gap_pct_of_C_A = retained after restoring random gap!
                pct = 100.0 - ci["random_logit_gap_pct_of_C_A"]
            vc = max(rmin, min(rmax, pct))
            by = yy + ri * 9.5
            if vc >= 0:
                bx, bw = rxz, rxm(vc) - rxz
                tx = rxm(vc) + 4
            else:
                bx, bw = rxm(vc), rxz - rxm(vc)
                tx = rxz + 4
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bw, 1.5):.1f}" height="7.8" rx="2" fill="{col}"/>')
            if ri == 0 or (idx in (0, 5, 7) and ri == 2):
                parts.append(f'<text x="{tx:.1f}" y="{by+7.2:.1f}" font-size="8.2" font-weight="700" fill="{col}" font-family="{FONT_MONO}">{pct:.0f}%</text>')

    parts.append(f'<text x="{rx+14}" y="{ry+rh-4}" font-size="8.8" fill="{C["muted"]}">*Random control (n=20 matched for size/dist/mass) retains 92–95% of C_A vs. −5%..12% for Han−nonHan.</text>')
    (FIG / "fig1_presoftmax_vs_postsoftmax.svg").write_text(wrap_svg(w, h, parts), encoding="utf-8")


# ==============================================================================
# FIGURE 2: Descriptor Factorial, Counterfactual Transplantation & Stage Patching
# ==============================================================================
def make_fig2():
    w, h = 960, 445
    parts = []
    parts.append(f'<text x="24" y="32" font-size="15.5" font-weight="700" fill="{C["ink"]}">Experiment 2: {{d0, d1, d127}} Factorial Additivity, Transplantation &amp; Stage Patching</text>')
    parts.append(f'<text x="24" y="51" font-size="11.2" fill="{C["muted"]}">Left: Exact 2³ Yates effects on C_A_punct. Middle: ~你XY transplantation (呀/啊 ↔ ，/。). Right: Stage patching restoring M_orig into M_no3.</text>')

    # PANEL A: 2^3 Factorial Effects on C_A_punct
    ax, ay, aw, ah = 20, 64, 294, 362
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="9" fill="{C["card"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="{ax+14}" y="{ay+23}" font-size="11.8" font-weight="700" fill="{C["ink"]}">A. 2³ Factorial Effects (C_A_p)</text>')
    parts.append(f'<text x="{ax+14}" y="{ay+39}" font-size="9.5" fill="{C["muted"]}">Additive main effects; tiny interactions</text>')

    fe = e2["exp2_2_factorial_ablation"]["input_side"]["factorial_effects"]["C_A_punct"]
    f_rows = [
        ("Main: d0 (pause)",   fe["main_d0"],       C["indigo"]),
        ("Main: d1 (bound)",   fe["main_d1"],       C["teal"]),
        ("Main: d127 (nHan)",  fe["main_d127"],     C["amber"]),
        ("2-way: d0 × d1",     fe["int_d0_d1"],     C["slate"]),
        ("2-way: d0 × d127",   fe["int_d0_d127"],   C["slate"]),
        ("2-way: d1 × d127",   fe["int_d1_d127"],   C["slate"]),
        ("3-way: d0×d1×d127",  fe["int_d0_d1_127"], C["rose"]),
    ]
    fx0 = ax + 112
    fw = 136
    fmin, fmax = -0.02, 0.17
    def fxm(v): return fx0 + ((v - fmin) / (fmax - fmin)) * fw
    fxz = fxm(0.0)
    for gv in [0.0, 0.05, 0.10, 0.15]:
        gx = fxm(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ay+52}" x2="{gx:.1f}" y2="{ay+274}" stroke="{C["ink2"] if gv==0 else C["grid"]}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ay+288}" font-size="9" text-anchor="middle" fill="{C["muted"]}" font-family="{FONT_MONO}">{gv:.2f}</text>')
    for idx, (lbl, val, col) in enumerate(f_rows):
        yy = ay + 58 + idx * 30
        parts.append(f'<text x="{fx0-6}" y="{yy+13}" font-size="9.5" font-weight="{"700" if idx<3 else "500"}" text-anchor="end" fill="{C["ink"]}">{escape(lbl)}</text>')
        if val >= 0:
            bx, bw = fxz, fxm(val) - fxz
            tx = fxm(val) + 4
        else:
            bx, bw = fxm(val), fxz - fxm(val)
            tx = fxz + 4
        parts.append(f'<rect x="{bx:.1f}" y="{yy+2}" width="{max(bw, 1.5):.1f}" height="15" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{tx:.1f}" y="{yy+13}" font-size="9" font-weight="700" fill="{col}" font-family="{FONT_MONO}">{val:+.4f}</text>')
    parts.append(f'<rect x="{ax+12}" y="{ay+300}" width="{aw-24}" height="48" rx="6" fill="{C["subtle"]}"/>')
    parts.append(f'<text x="{ax+20}" y="{ay+318}" font-size="9.2" font-weight="700" fill="{C["ink"]}">30 Matched Random Triplets</text>')
    parts.append(f'<text x="{ax+20}" y="{ay+334}" font-size="9" fill="{C["ink2"]}">C_A_p = +0.2487 ± 0.0073 (vs. +0.0335)</text>')

    # PANEL B: Counterfactual Transplantation at X (呀/啊 <- ，/。 and reverse)
    bx, by, bw_c, bh = 328, 64, 304, 362
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw_c}" height="{bh}" rx="9" fill="{C["card"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="{bx+14}" y="{by+23}" font-size="11.8" font-weight="700" fill="{C["ink"]}">B. Local X Swap (Δd1 in ~你XY)</text>')
    parts.append(f'<rect x="{bx+14}" y="{by+32}" width="10" height="10" rx="2" fill="{C["teal"]}"/>')
    parts.append(f'<text x="{bx+28}" y="{by+41}" font-size="9.5" fill="{C["ink2"]}">呀/啊 ← ，/。</text>')
    parts.append(f'<rect x="{bx+128}" y="{by+32}" width="10" height="10" rx="2" fill="{C["amber"]}"/>')
    parts.append(f'<text x="{bx+142}" y="{by+41}" font-size="9.5" fill="{C["ink2"]}">，/。 ← 呀/啊</text>')

    p2p = e2["exp2_3_counterfactual_transplantation"]["local_X_particles_from_punct"]
    q2p = e2["exp2_3_counterfactual_transplantation"]["local_X_punct_from_particles"]
    t_rows = [
        ("Baseline (none)", "baseline_none"),
        ("d127 only",       "d127_only"),
        ("d0 + d1 + d127",  "d0_d1_d127"),
        ("All 128 D only",  "all_128_D_only"),
        ("W_word only",     "W_word_only"),
        ("All D + W_word",  "all_128_D_and_Wword"),
    ]
    tx0 = bx + 98
    tw = 172
    tmin, tmax = -3.0, 23.0
    def txm(v): return tx0 + ((v - tmin) / (tmax - tmin)) * tw
    txz = txm(0.0)
    for gv in [0, 10, 20]:
        gx = txm(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{by+52}" x2="{gx:.1f}" y2="{by+310}" stroke="{C["ink2"] if gv==0 else C["grid"]}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{by+324}" font-size="9" text-anchor="middle" fill="{C["muted"]}" font-family="{FONT_MONO}">{gv:+d}pp</text>')
    for idx, (lbl, tk) in enumerate(t_rows):
        yy = by + 60 + idx * 41
        parts.append(f'<text x="{tx0-6}" y="{yy+16}" font-size="9.5" font-weight="{"700" if tk in ("d0_d1_d127","W_word_only") else "500"}" text-anchor="end" fill="{C["ink"]}">{escape(lbl)}</text>')
        for si, (val, col) in enumerate([(p2p[tk]["d1_shift_pp"], C["teal"]), (q2p[tk]["d1_shift_pp"], C["amber"])]):
            y2 = yy + si * 13
            if val >= 0:
                x1, w1 = txz, txm(val) - txz
                tx_p = txm(val) + 4
            else:
                x1, w1 = txm(val), txz - txm(val)
                tx_p = txz + 4
            parts.append(f'<rect x="{x1:.1f}" y="{y2}" width="{max(w1, 1.5):.1f}" height="10.5" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{tx_p:.1f}" y="{y2+9}" font-size="8.6" font-weight="700" fill="{col}" font-family="{FONT_MONO}">{val:+.1f}</text>')
    parts.append(f'<text x="{bx+14}" y="{by+bh-12}" font-size="8.9" fill="{C["ink2"]}">W_word explains 50–65% of swap; {{0,1,127}} only 8–14%.</text>')

    # PANEL C: Stage-by-Stage Patching Restoring M_orig into M_no3
    cx, cy, cw, ch = 646, 64, 294, 362
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="9" fill="{C["card"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="{cx+14}" y="{cy+23}" font-size="11.8" font-weight="700" fill="{C["ink"]}">C. Stage Patching into M_no3</text>')
    parts.append(f'<text x="{cx+14}" y="{cy+39}" font-size="9.5" fill="{C["muted"]}">Restoring M_orig stage → C_A_p (and recov.)</text>')

    sp = e2["exp2_4_stage_patching_trace"]["stage_patching"]
    s_rows = [
        ("M_no3 baseline",  "0_M_no3_baseline",              C["slate"]),
        ("+ L0H0 only",     "restore_into_no3__L0H0_only",   C["amber"]),
        ("+ L0MLP only",    "restore_into_no3__L0MLP_only",  C["amber"]),
        ("+ L1H0 Q only",   "restore_into_no3__L1H0_Q_only", C["steel"]),
        ("+ L1H0 K only",   "restore_into_no3__L1H0_K_only", C["indigo"]),
        ("+ L1H0 QK",       "restore_into_no3__L1H0_QK",     C["indigo"]),
        ("+ L1H0 V only",   "restore_into_no3__L1H0_V_only", C["plum"]),
        ("+ L1H0 QKV",      "restore_into_no3__L1H0_QKV",    C["teal"]),
        ("M_orig full",     "0_M_orig_baseline",             C["teal"]),
    ]
    sx0 = cx + 96
    sw = 142
    def sxm(v): return sx0 + (v / 0.27) * sw
    for gv in [0.0, 0.1, 0.2]:
        gx = sxm(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{cy+50}" x2="{gx:.1f}" y2="{cy+322}" stroke="{C["grid"]}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{cy+336}" font-size="9" text-anchor="middle" fill="{C["muted"]}" font-family="{FONT_MONO}">+{gv:.1f}</text>')
    for idx, (lbl, sk, col) in enumerate(s_rows):
        yy = cy + 56 + idx * 29.5
        val = sp[sk]["C_A_punct"]
        rec = sp[sk]["recov_C_A_p"] * 100.0
        parts.append(f'<text x="{sx0-6}" y="{yy+13}" font-size="9.3" font-weight="{"700" if sk in ("restore_into_no3__L1H0_QKV","0_M_orig_baseline") else "500"}" text-anchor="end" fill="{C["ink"]}">{escape(lbl)}</text>')
        bw = (val / 0.27) * sw
        parts.append(f'<rect x="{sx0}" y="{yy+2}" width="{max(bw, 1.5):.1f}" height="14" rx="2.5" fill="{col}"/>')
        parts.append(f'<text x="{sx0+bw+4:.1f}" y="{yy+12.5}" font-size="8.4" font-weight="700" fill="{col}" font-family="{FONT_MONO}">+{val:.3f} ({rec:.0f}%)</text>')
    parts.append(f'<text x="{cx+14}" y="{cy+ch-8}" font-size="8.8" fill="{C["ink2"]}">Q, K, and V all needed (QKV restores 95% of C_A_p).</text>')

    (FIG / "fig2_descriptor_interactions_transplantation.svg").write_text(wrap_svg(w, h, parts), encoding="utf-8")


# ==============================================================================
# FIGURE 3: Best-Supported Computational Pathway Diagram
# ==============================================================================
def make_fig3():
    w, h = 960, 410
    parts = []
    parts.append(f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C["ink2"]}"/></marker>'
                 f'<marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C["teal"]}"/></marker>'
                 f'<marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{C["amber"]}"/></marker></defs>')

    parts.append(f'<text x="24" y="32" font-size="15.5" font-weight="700" fill="{C["ink"]}">Best-Supported Computational Pathway for L0H0 → L1H0 Compensation (Pos-Mean Ablation)</text>')
    parts.append(f'<text x="24" y="51" font-size="11" fill="{C["muted"]}">Solid arrows = causally established by patching/interventions; dashed = modulation / spatial expression. Exact magnitudes from Step-400 Daughter.</text>')

    def box(x, y, bw, bh, title, lines, fill, stroke, tcol):
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{x+12}" y="{y+20}" font-size="11" font-weight="700" fill="{tcol}">{escape(title)}</text>')
        for i, ln in enumerate(lines):
            parts.append(f'<text x="{x+12}" y="{y+36+i*14}" font-size="9.5" fill="{C["ink2"]}">{escape(ln)}</text>')

    # Stage 1: Input Embeddings
    box(24, 80, 196, 118, "1. Factored Input (x0)", [
        "W_word + W_meaning @ D",
        "d0 (pause) & d1 (boundary)",
        "drive main effects (additive;",
        "d127 is minor: ~7% of C_A).",
        "W_word separates 呀/啊 vs ，/。",
    ], C["amber_soft"], C["amber"], C["amber"])

    # Stage 2A: Upstream L0H0 + L0MLP (disrupted path)
    box(256, 74, 206, 98, "2A. L0H0 (pos.0) + L0MLP", [
        "Pos-mean ablation of L0H0:",
        "D_init_punct = +0.550 nats.",
        "Alters x_in_l1 at query pos t",
        "(RMSNorm1 slightly dampens ΔQ).",
    ], C["rose_soft"], C["rose"], C["rose"])

    # Stage 2B: Static Historical Stream (Keys & Values)
    box(256, 206, 206, 108, "2B. Static Historical K & V", [
        "ΔS_K ≈ 0 (−1.2% of ΔGap),",
        "but static K encodes {d0, d1}",
        "(corrupting K cuts C_A −65%).",
        "Static V carries boundary-vs-Han",
        "value contrast (corrupt V −46%).",
    ], C["indigo_soft"], C["indigo"], C["indigo"])

    # Stage 3: L1H0 Pre-Softmax Gate
    box(504, 74, 212, 134, "3. L1H0 QK Boundary Gate", [
        "Δq_t (99.7% of ΔGap; 89% dir;",
        "87% in unshifted [64:] half)",
        "× static k_j ⇒ ΔGap(Han−nHan)",
        "= +0.872 (punct) vs +0.081 (nonp).",
        "Single scalar gap: 95–106% suf.,",
        "88–105% nec. (rand ctrl 5–8%).",
    ], C["teal_soft"], C["teal"], C["teal"])

    # Stage 3B: Positional Funnel (position.0)
    box(504, 232, 212, 86, "Positional Funnel (position.0)", [
        "−2.5 ln(d) in L1H0 is NOT needed",
        "for compensation (L1H0 neut C_A",
        "= +0.334), but funnels shed mass",
        "onto d=1 (+9.4pp) & Tang failure.",
    ], C["subtle"], C["amber"], C["amber"])

    # Stage 4: L1H0 Output + Readout
    box(752, 92, 186, 128, "4. Retrieval & Readout", [
        "Shedding non-Han → Han",
        "retrieves Han V contrast.",
        "C_AV_p = +0.225 (41% recov.)",
        "ΔAUROC = +0.0223.",
        "Output {d0,d1} scales logit",
        "gain without changing A10.",
    ], C["card"], C["indigo"], C["indigo"])

    # Bottom caution bar
    parts.append(f'<rect x="24" y="338" width="914" height="54" rx="8" fill="{C["subtle"]}" stroke="{C["border"]}"/>')
    parts.append(f'<text x="38" y="357" font-size="10.2" font-weight="700" fill="{C["ink"]}">Boundary Conditions &amp; Scope Limits</text>')
    parts.append(f'<text x="38" y="373" font-size="9.5" fill="{C["ink2"]}">• Specific to pos-mean ablation: under zero ablation, ΔGap(Han−nonHan) flips negative (−0.28) and C_A_p collapses (+0.002).  • &lt;unk&gt; behaves like Han (+0.08), not punct (−1.22).</text>')
    parts.append(f'<text x="38" y="386" font-size="9.5" fill="{C["ink2"]}">• Requires trained L1H0 (H1 damage-matched random L1H0 recovers 0.2% vs. 40.9%).  • Breaks on 5/7-char Tang meter when L1H0 keeps −2.5 ln(d).</text>')

    # Arrows
    # 1 -> 2A and 1 -> 2B
    parts.append(f'<path d="M 220 124 L 252 118" fill="none" stroke="{C["ink2"]}" stroke-width="1.6" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M 220 166 L 252 246" fill="none" stroke="{C["ink2"]}" stroke-width="1.6" marker-end="url(#arr)"/>')
    # 2A -> 3 (Δq_t)
    parts.append(f'<path d="M 462 118 L 500 118" fill="none" stroke="{C["teal"]}" stroke-width="2.0" marker-end="url(#arrTeal)"/>')
    parts.append(f'<text x="481" y="111" font-size="9" font-weight="700" text-anchor="middle" fill="{C["teal"]}" font-family="{FONT_MONO}">Δq_t</text>')
    # 2B -> 3 (static K)
    parts.append(f'<path d="M 462 232 L 500 176" fill="none" stroke="{C["indigo"]}" stroke-width="1.6" marker-end="url(#arr)"/>')
    parts.append(f'<text x="476" y="196" font-size="8.8" font-weight="700" text-anchor="middle" fill="{C["indigo"]}" font-family="{FONT_MONO}">K</text>')
    # 2B -> 4 (static V)
    parts.append(f'<path d="M 462 292 C 560 328, 690 326, 780 224" fill="none" stroke="{C["indigo"]}" stroke-width="1.5" marker-end="url(#arr)"/>')
    parts.append(f'<text x="738" y="302" font-size="8.8" font-weight="700" fill="{C["indigo"]}" font-family="{FONT_MONO}">V (46% of C_A)</text>')
    # 3B -> 3 (dashed modulation)
    parts.append(f'<path d="M 610 232 L 610 212" fill="none" stroke="{C["amber"]}" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arrAmber)"/>')
    # 3 -> 4
    parts.append(f'<path d="M 716 144 L 748 144" fill="none" stroke="{C["teal"]}" stroke-width="2.0" marker-end="url(#arrTeal)"/>')
    parts.append(f'<text x="732" y="137" font-size="8.8" font-weight="700" text-anchor="middle" fill="{C["teal"]}" font-family="{FONT_MONO}">A10</text>')

    (FIG / "fig3_computational_pathway.svg").write_text(wrap_svg(w, h, parts), encoding="utf-8")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 SVG figures cleanly.")
