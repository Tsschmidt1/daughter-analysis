#!/usr/bin/env python3
"""Generate Figures SR-4 (20-Replica Randomization Battery) and SR-5 (QK vs OV Mechanism Dissection).

All displayed labels, counts, and summary numbers are computed dynamically from JSON.
"""
import html
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
RES = STUDY / "results"
FIG = STUDY / "figures"

rig = json.loads((RES / "rigorous_randomization_and_anatomy.json").read_text(encoding="utf-8"))
sr_main = json.loads((RES / "self_repair_results.json").read_text(encoding="utf-8"))

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
BLUE = "#1d4ed8"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
PINK = "#be185d"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT = "#e2e8f0"
PANEL = "#f8fafc"

def esc(s): return html.escape(str(s), quote=True)

def svg_wrap(w, h, body, title=""):
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:#ffffff;font-family:{FONT};">\n'
        f'<title>{esc(title)}</title>\n<rect width="{w}" height="{h}" fill="#ffffff"/>\n{body}\n</svg>\n'
    )

def header(w, tag, title, subtitle):
    return (
        f'<text x="28" y="28" font-size="10.5" font-weight="700" fill="{BLUE}" letter-spacing="0.8">{esc(tag)}</text>\n'
        f'<text x="28" y="50" font-size="17.5" font-weight="700" fill="#0f172a">{esc(title)}</text>\n'
        f'<text x="28" y="68" font-size="11.2" fill="{MUTED}">{esc(subtitle)}</text>\n'
        f'<line x1="28" y1="78" x2="{w-28}" y2="78" stroke="{LIGHT}" stroke-width="1"/>\n'
    )

# ==============================================================================
# FIGURE SR-4: 20-Replica Norm- & SVD-Controlled Randomization Battery
# ==============================================================================
def make_sr_fig4():
    w, h = 1080, 545
    b = [header(w, "SELF-REPAIR FIGURE 4 — RIGOROUS RANDOMIZATION BATTERY (20 REPLICAS EACH)",
                "Circuit-Specificity Test: Original vs. Participating, Unrelated & Sub-Circuit Randomizations",
                "L0H0 -> L1H0 punctuation clamping ΔNLL (padding-masked Position-Matched Mean, recomputed per replica) | Error bars = ±1 SD")]

    rows = [
        ("original", "Original Daughter (1)", BLUE),
        ("rand_L0H1_svd_ortho", "Unrelated L0H1 (SVD Ortho)", TEAL),
        ("rand_L0H1_norm_matched", "Unrelated L0H1 (Norm-Match)", TEAL),
        ("rand_L1H1_svd_ortho", "Unrelated L1H1 (SVD Ortho)", TEAL),
        ("rand_L1H1_norm_matched", "Unrelated L1H1 (Norm-Match)", TEAL),
        ("full_svd_ortho", "Full Trainable (SVD Ortho)", SLATE),
        ("full_gauss_std", "Full Trainable (Gauss Std)", SLATE),
        ("rand_L0H0_norm_matched", "Rand L0H0 (Norm-Match)", ORANGE),
        ("rand_L0H0_svd_ortho", "Rand L0H0 (SVD Ortho)", ORANGE),
        ("rand_L1H0_norm_matched", "Rand L1H0 (Norm-Match)", RED),
        ("rand_L1H0_svd_ortho", "Rand L1H0 (SVD Ortho)", RED),
        ("rand_L1H0_QK_only_svd", "Rand L1H0 QK-Only (SVD)", PINK),
        ("rand_L1H0_OV_only_norm", "Rand L1H0 OV-Only (Norm)", PINK),
    ]

    def draw_ds(ds_name, title, px, py, pw, ph, vmin, vmax, show_labels):
        out = [
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>',
            f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">{esc(title)}</text>',
        ]
        def sx(v): return px + (v - vmin) / (vmax - vmin) * pw
        xz = sx(0.0)
        out.append(f'<line x1="{xz:.1f}" y1="{py}" x2="{xz:.1f}" y2="{py+ph}" stroke="#475569" stroke-width="1.2"/>')
        orig_v = rig[ds_name]["randomization_battery"]["original"]["clamp_free_punct"]
        out.append(f'<line x1="{sx(orig_v):.1f}" y1="{py}" x2="{sx(orig_v):.1f}" y2="{py+ph}" stroke="{BLUE}" stroke-width="1.2" stroke-dasharray="4,3"/>')

        step = 0.05
        ticks = [round(-0.05 + k * step, 2) for k in range(int((vmax - vmin) / step) + 3) if vmin - 1e-6 <= -0.05 + k * step <= vmax + 1e-6]
        for tk in ticks:
            gx = sx(tk)
            out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="{LIGHT}" stroke-width="0.7"/>')
            out.append(f'<text x="{gx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="8.6" fill="{MUTED}">{tk:+.2f}</text>')

        rb = rig[ds_name]["randomization_battery"]
        rh = (ph - 10) / len(rows)
        for i, (ck, lbl, col) in enumerate(rows):
            cy = py + 5 + (i + 0.5) * rh
            if show_labels:
                out.append(f'<text x="{px-8}" y="{cy+3.5:.1f}" text-anchor="end" font-size="9.3" font-weight="{"700" if ck in ("original","rand_L1H0_norm_matched","rand_L1H0_QK_only_svd") else "500"}" fill="#0f172a">{esc(lbl)}</text>')
            if ck == "original":
                m, sd = rb[ck]["clamp_free_punct"], 0.0
            else:
                m, sd = rb[ck]["clamp_free_punct"]["mean"], rb[ck]["clamp_free_punct"]["std"]
            x0, x1 = min(xz, sx(m)), max(xz, sx(m))
            out.append(f'<rect x="{x0:.1f}" y="{cy-7:.1f}" width="{max(1.8, x1-x0):.1f}" height="14" rx="2.5" fill="{col}" opacity="0.88"/>')
            if sd > 0:
                out.append(f'<line x1="{sx(m-sd):.1f}" y1="{cy:.1f}" x2="{sx(m+sd):.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
            tx = sx(m + sd) + 4 if m >= 0 else sx(m - sd) - 4
            anc = "start" if m >= 0 else "end"
            out.append(f'<text x="{tx:.1f}" y="{cy+3:.1f}" text-anchor="{anc}" font-size="8.2" font-weight="600" fill="{SLATE}">{m:+.3f}</text>')
        return "".join(out)

    gp = sr_main["generated"]["token_counts"]["punct"]
    ep = sr_main["external"]["token_counts"]["punct"]
    b.append(draw_ds("generated", f"A. Generated Poems (n=600, {gp:,} punct)", 205, 114, 415, 365, -0.095, 0.32, True))
    b.append(draw_ds("external", f"B. External Chinese Poetry (n=400, {ep:,} punct)", 665, 114, 385, 365, -0.09, 0.165, False))

    unrel_keys = ("rand_L0H1_norm_matched", "rand_L0H1_svd_ortho", "rand_L1H1_norm_matched", "rand_L1H1_svd_ortho")
    g_rb = rig["generated"]["randomization_battery"]
    e_rb = rig["external"]["randomization_battery"]
    g_unrel_pos = sum(g_rb[k]["n_positive_gt0"] for k in unrel_keys)
    e_unrel_pos = sum(e_rb[k]["n_positive_gt0"] for k in unrel_keys)
    g_unrel_ge = sum(g_rb[k]["n_ge_orig"] for k in unrel_keys)
    e_unrel_ge = sum(e_rb[k]["n_ge_orig"] for k in unrel_keys)
    g_l1h0_ge = g_rb["rand_L1H0_norm_matched"]["n_ge_orig"]
    e_l1h0_ge = e_rb["rand_L1H0_norm_matched"]["n_ge_orig"]

    b.append(f'<text x="540" y="{h-34}" text-anchor="middle" font-size="10" fill="{SLATE}">Clamping Extra Punctuation Loss ΔNLL_clamp (nats; blue dashed = Original Daughter)</text>')
    b.append(f'<text x="28" y="{h-12}" font-size="9.0" fill="{MUTED}">Unrelated heads (L0H1, L1H1): >0 in {g_unrel_pos}/80 Gen &amp; {e_unrel_pos}/80 Ext (&gt;=orig in {g_unrel_ge}/80 Gen, {e_unrel_ge}/80 Ext). Norm-matched Rand L1H0 &gt;=orig: {g_l1h0_ge}/20 Gen, {e_l1h0_ge}/20 Ext.</text>')
    (FIG / "sr_fig4_rigorous_randomization.svg").write_text(svg_wrap(w, h, "".join(b), "Self-Repair Figure 4"), encoding="utf-8")

# ==============================================================================
# FIGURE SR-5: QK Attention Re-Routing vs OV Value Cascade Mechanism
# ==============================================================================
def make_sr_fig5():
    w, h = 1060, 485
    b = [header(w, "SELF-REPAIR FIGURE 5 — MICROSCOPIC CIRCUIT MECHANISM",
                "How L1H0 Responds to L0H0 Ablation: QK Attention Re-Routing vs. Value-Side Cascade",
                "Exact runtime clamping of L1H0 Attention Pattern (A) vs. Value Input (V) + Attention Distance Shift on Intact Daughter")]

    # Panel A: Runtime QK vs OV Clamping (Generated & External, Free vs All-RMS-Frozen)
    ax, ay, aw, ah = 185, 118, 435, 295
    b.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">A. Runtime Surgery Inside L1H0 (Punctuation ΔNLL)</text>')

    ga_f = rig["generated"]["circuit_anatomy"]["runtime_qk_ov_clamping"]["free_rms"]
    ga_a = rig["generated"]["circuit_anatomy"]["runtime_qk_ov_clamping"]["all_rms_frozen"]
    ea_f = rig["external"]["circuit_anatomy"]["runtime_qk_ov_clamping"]["free_rms"]
    ea_a = rig["external"]["circuit_anatomy"]["runtime_qk_ov_clamping"]["all_rms_frozen"]

    s_rows = [
        ("Gen: Total Clamp (A+V)", ga_f["total_clamp_AV"], ga_a["total_clamp_AV"]),
        ("Gen: QK Only (Clamp A)", ga_f["clamp_A_only_QK_part"], ga_a["clamp_A_only_QK_part"]),
        ("Gen: OV Only (Clamp V)", ga_f["clamp_V_only_OV_part"], ga_a["clamp_V_only_OV_part"]),
        ("Gen: Direct (L0MLP Frz)", ga_f["direct_L0H0_to_L1H0_with_L0MLP_clamped"], ga_a["direct_L0H0_to_L1H0_with_L0MLP_clamped"]),
        ("Ext: Total Clamp (A+V)", ea_f["total_clamp_AV"], ea_a["total_clamp_AV"]),
        ("Ext: QK Only (Clamp A)", ea_f["clamp_A_only_QK_part"], ea_a["clamp_A_only_QK_part"]),
        ("Ext: OV Only (Clamp V)", ea_f["clamp_V_only_OV_part"], ea_a["clamp_V_only_OV_part"]),
        ("Ext: Direct (L0MLP Frz)", ea_f["direct_L0H0_to_L1H0_with_L0MLP_clamped"], ea_a["direct_L0H0_to_L1H0_with_L0MLP_clamped"]),
    ]
    vmin, vmax = -0.18, 0.28
    def sx(v): return ax + (v - vmin) / (vmax - vmin) * aw
    xz = sx(0.0)
    b.append(f'<line x1="{xz:.1f}" y1="{ay}" x2="{xz:.1f}" y2="{ay+ah}" stroke="#475569" stroke-width="1.2"/>')
    for tk in [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        gx = sx(tk)
        b.append(f'<line x1="{gx:.1f}" y1="{ay}" x2="{gx:.1f}" y2="{ay+ah}" stroke="{LIGHT}" stroke-width="0.7"/>')
        b.append(f'<text x="{gx:.1f}" y="{ay+ah+15}" text-anchor="middle" font-size="8.2" fill="{MUTED}">{tk:+.2f}</text>')

    rh = (ah - 24) / len(s_rows)
    for i, (lbl, df, da) in enumerate(s_rows):
        yt = ay + 24 + i * rh
        if i == 4:
            b.append(f'<line x1="{ax}" y1="{yt-3}" x2="{ax+aw}" y2="{yt-3}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')
        b.append(f'<text x="{ax-8}" y="{yt+15}" text-anchor="end" font-size="9.1" font-weight="{"700" if "QK Only" in lbl or "OV Only" in lbl else "500"}" fill="#0f172a">{esc(lbl)}</text>')
        for d_item, col, dy_b in [(df, BLUE, 1), (da, ORANGE, 13)]:
            v = d_item["mean"]
            x0, x1 = min(xz, sx(v)), max(xz, sx(v))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.8, x1-x0):.1f}" height="10" rx="2" fill="{col}" opacity="0.88"/>')
            b.append(f'<line x1="{sx(d_item["ci95_lo"]):.1f}" y1="{yt+dy_b+5}" x2="{sx(d_item["ci95_hi"]):.1f}" y2="{yt+dy_b+5}" stroke="#0f172a" stroke-width="1.3"/>')
    b.append(f'<rect x="{ax+10}" y="{ay+6}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{ax+23}" y="{ay+14}" font-size="8.5" fill="#0f172a">Free RMSNorm (95% CI)</text>')
    b.append(f'<rect x="{ax+155}" y="{ay+6}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{ax+168}" y="{ay+14}" font-size="8.5" fill="#0f172a">ALL RMSNorms Frozen</text>')
    b.append(f'<text x="{ax+aw/2}" y="{ay+ah+34}" text-anchor="middle" font-size="9.6" fill="{SLATE}">Clamping Penalty ΔNLL (+ = mechanism repairs; - = cascades)</text>')

    # Panel B: L1H0 Attention Re-Routing Diagram (d=1 jump & mean distance contraction)
    bx, by, bw, bh = 665, 118, 365, 295
    b.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{bx+bw/2}" y="{by-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">B. L1H0 Attention Re-Routing Under L0H0 Ablation</text>')

    g_at = rig["generated"]["circuit_anatomy"]["l1h0_attention_shift"]
    e_at = rig["external"]["circuit_anatomy"]["l1h0_attention_shift"]
    bars = [
        ("Gen: d=1 Weight", g_at["d1_weight_punct_clean"], g_at["d1_weight_punct_abl"], 0.72, "%"),
        ("Ext: d=1 Weight", e_at["d1_weight_punct_clean"], e_at["d1_weight_punct_abl"], 0.72, "%"),
        ("Gen: Mean Dist", g_at["mean_attn_dist_punct_clean"], g_at["mean_attn_dist_punct_abl"], 2.3, "tok"),
        ("Ext: Mean Dist", e_at["mean_attn_dist_punct_clean"], e_at["mean_attn_dist_punct_abl"], 2.3, "tok"),
    ]
    for i, (lbl, vc, va, mxv, unit) in enumerate(bars):
        yt = by + 26 + i * 44
        b.append(f'<text x="{bx+105}" y="{yt+15}" text-anchor="end" font-size="9.2" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
        wc = (vc / mxv) * 185
        wa = (va / mxv) * 185
        b.append(f'<rect x="{bx+112}" y="{yt}" width="{wc:.1f}" height="12" rx="2" fill="{SLATE}" opacity="0.65"/>')
        b.append(f'<rect x="{bx+112}" y="{yt+14}" width="{wa:.1f}" height="12" rx="2" fill="{TEAL}" opacity="0.9"/>')
        fc = f"{vc*100:.1f}%" if unit == "%" else f"{vc:.2f}"
        fa = f"{va*100:.1f}%" if unit == "%" else f"{va:.2f}"
        b.append(f'<text x="{bx+116+wc:.1f}" y="{yt+10}" font-size="8.4" fill="{SLATE}">{fc}</text>')
        b.append(f'<text x="{bx+116+wa:.1f}" y="{yt+24}" font-size="8.5" font-weight="700" fill="{TEAL}">{fa}</text>')

    b.append(f'<rect x="{bx+112}" y="{by+6}" width="9" height="9" rx="2" fill="{SLATE}" opacity="0.7"/>')
    b.append(f'<text x="{bx+125}" y="{by+14}" font-size="8.5" fill="#0f172a">Clean</text>')
    b.append(f'<rect x="{bx+178}" y="{by+6}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{bx+191}" y="{by+14}" font-size="8.5" fill="#0f172a">L0H0 Mean-Ablated</text>')

    # Data-derived summary callout box inside bottom of Panel B
    my = by + 204
    g_lin_ov = rig["generated"]["circuit_anatomy"]["ov_negative_feedback_geometry"]["linear_OV_self_repair_logit_punct"]
    g_qk_m, e_qk_m = ga_f["clamp_A_only_QK_part"]["mean"], ea_f["clamp_A_only_QK_part"]["mean"]
    g_ov_m, e_ov_m = ga_f["clamp_V_only_OV_part"]["mean"], ea_f["clamp_V_only_OV_part"]["mean"]
    g_int_m, e_int_m = ga_f["qk_ov_nonadditive_interaction"]["mean"], ea_f["qk_ov_nonadditive_interaction"]["mean"]
    b.append(f'<rect x="{bx+14}" y="{my}" width="{bw-28}" height="80" rx="6" fill="#ecfdf5" stroke="{TEAL}" stroke-width="1"/>')
    b.append(f'<text x="{bx+24}" y="{my+17}" font-size="9.5" font-weight="700" fill="#065f46">Data-Derived Runtime Surgery Summary:</text>')
    b.append(f'<text x="{bx+24}" y="{my+34}" font-size="8.6" fill="#0f172a">1. Clamp A (QK): {g_qk_m:+.3f} Gen / {e_qk_m:+.3f} Ext (interaction {g_int_m:+.3f} / {e_int_m:+.3f}).</text>')
    b.append(f'<text x="{bx+24}" y="{my+49}" font-size="8.6" fill="#0f172a">2. Clamp V (OV): {g_ov_m:+.3f} Gen / {e_ov_m:+.3f} Ext (linear OV = {g_lin_ov:+.3f}).</text>')
    b.append(f'<text x="{bx+24}" y="{my+64}" font-size="8.6" fill="#0f172a">3. d=1 weight jumps {g_at["d1_weight_punct_clean"]*100:.1f}%-&gt;{g_at["d1_weight_punct_abl"]*100:.1f}% Gen, {e_at["d1_weight_punct_clean"]*100:.1f}%-&gt;{e_at["d1_weight_punct_abl"]*100:.1f}% Ext.</text>')

    g_dir_f = 100.0 * ga_f["direct_L0H0_to_L1H0_with_L0MLP_clamped"]["mean"] / max(1e-9, ga_f["total_clamp_AV"]["mean"])
    g_dir_a = 100.0 * ga_a["direct_L0H0_to_L1H0_with_L0MLP_clamped"]["mean"] / max(1e-9, ga_a["total_clamp_AV"]["mean"])
    e_dir_f = 100.0 * ea_f["direct_L0H0_to_L1H0_with_L0MLP_clamped"]["mean"] / max(1e-9, ea_f["total_clamp_AV"]["mean"])
    b.append(f'<text x="28" y="{h-12}" font-size="9.1" fill="{MUTED}">Direct residual path (L0MLP clamped) = {g_dir_f:.0f}% (Free) / {g_dir_a:.0f}% (All-RMS-Frozen) on Generated and {e_dir_f:.0f}% (Free) on External.</text>')
    (FIG / "sr_fig5_qk_ov_mechanism.svg").write_text(svg_wrap(w, h, "".join(b), "Self-Repair Figure 5"), encoding="utf-8")

if __name__ == "__main__":
    make_sr_fig4()
    make_sr_fig5()
    print("Generated sr_fig4 and sr_fig5.")
