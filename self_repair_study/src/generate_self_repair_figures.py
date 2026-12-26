#!/usr/bin/env python3
"""Generate publication-grade SVG figures for the standalone Self-Repair Study."""
import html
import json
import math
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
RES = STUDY / "results"
FIG = STUDY / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sr = json.loads((RES / "self_repair_results.json").read_text(encoding="utf-8"))
sup = json.loads((RES / "l0mlp_l1h1_supplement.json").read_text(encoding="utf-8"))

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

def div_color(val, vmin, vmax):
    """Teal/Green (+) = genuine self-repair (clamping hurts); Crimson/Red (-) = cascading damage (clamping helps)."""
    if val >= 0:
        t = min(1.0, val / max(vmax, 1e-9))
        r = int(255 - t * (255 - 15))
        g = int(255 - t * (255 - 118))
        b = int(255 - t * (255 - 110))
    else:
        t = min(1.0, abs(val) / max(abs(vmin), 1e-9))
        r = int(255 - t * (255 - 185))
        g = int(255 - t * (255 - 28))
        b = int(255 - t * (255 - 28))
    return f"rgb({r},{g},{b})"

def text_on(rgb_str):
    nums = [int(x) for x in rgb_str[4:-1].split(",")]
    return "#ffffff" if (0.299 * nums[0] + 0.587 * nums[1] + 0.114 * nums[2]) < 145 else "#0f172a"

# ==============================================================================
# FIGURE SR-1: Exhaustive 19-Pair Directed Compensation Heatmap (Exp A & B)
# ==============================================================================
def make_sr_fig1():
    w, h = 1100, 620
    b = [header(w, "SELF-REPAIR FIGURE 1 — EXPERIMENTS A & B",
                "Exhaustive Directed Compensation Matrix (All 19 Causal Pairs x 3 Interventions x 2 Datasets)",
                "Clamping penalty ΔNLL = NLL(u abl, d clamped) - NLL(u abl, d free) on Punctuation | Teal (+) = Self-Repair, Red (-) = Cascading Error")]

    ups = ["L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP"]
    dns = ["L0MLP", "L1H0", "L1H1", "L1MLP", "Pointer"]
    causal = {
        "L0H0": set(dns), "L0H1": set(dns),
        "L0MLP": {"L1H0", "L1H1", "L1MLP", "Pointer"},
        "L1H0": {"L1MLP", "Pointer"}, "L1H1": {"L1MLP", "Pointer"}, "L1MLP": {"Pointer"},
    }

    cw, ch = 58, 34
    panels = [
        ("generated", "zero", "Generated (n=600) — Zero", 84, 126),
        ("generated", "pos_mean", "Generated (n=600) — Pos-Mean", 422, 126),
        ("generated", "matched_replace", "Generated (n=600) — Matched Repl. (3x)", 760, 126),
        ("external", "zero", "External (n=400) — Zero", 84, 378),
        ("external", "pos_mean", "External (n=400) — Pos-Mean", 422, 378),
        ("external", "matched_replace", "External (n=400) — Matched Repl. (3x)", 760, 378),
    ]

    for ds, mode, title, gx, gy in panels:
        b.append(f'<text x="{gx+2.5*cw}" y="{gy-24}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        for j, d in enumerate(dns):
            b.append(f'<text x="{gx+j*cw+cw/2}" y="{gy-7}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{SLATE}">{esc(d)}</text>')
        pairs = sr[ds]["exp_AB_compensation_map"][mode]["pairs"]
        for i, u in enumerate(ups):
            if gx < 120:
                b.append(f'<text x="{gx-8}" y="{gy+i*ch+21}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0f172a">{esc(u)}</text>')
            for j, d in enumerate(dns):
                if d not in causal[u]:
                    b.append(f'<rect x="{gx+j*cw}" y="{gy+i*ch}" width="{cw-3}" height="{ch-3}" rx="3" fill="#f1f5f9" stroke="#e2e8f0"/>')
                    b.append(f'<text x="{gx+j*cw+cw/2-1.5}" y="{gy+i*ch+20}" text-anchor="middle" font-size="8.5" fill="#cbd5e1">n/a</text>')
                else:
                    v = pairs[f"{u}->{d}"]["punct"]["clamp_delta_nll"]["mean"]
                    vmax = 0.25 if (ds == "generated" or mode != "zero") else 0.55
                    fill = div_color(v, -0.25, vmax)
                    b.append(f'<rect x="{gx+j*cw}" y="{gy+i*ch}" width="{cw-3}" height="{ch-3}" rx="3" fill="{fill}" stroke="#fff" stroke-width="1"/>')
                    b.append(f'<text x="{gx+j*cw+cw/2-1.5}" y="{gy+i*ch+21}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{text_on(fill)}">{v:+.3f}</text>')

    b.append(f'<text x="28" y="{h-24}" font-size="9.5" fill="{SLATE}"><tspan font-weight="700">Key Pattern:</tspan> Only L0H0-&gt;L1H0 repairs punctuation across ALL 6 dataset/intervention panels (+0.026 to +0.208). L0MLP-&gt;L1H1 surges under Zero (+0.135 gen / +0.597 ext) but collapses under Pos-Mean (+0.023 / -0.024).</text>')
    b.append(f'<text x="28" y="{h-9}" font-size="9.3" fill="{MUTED}">Most causal edges (especially L0H0-&gt;L0MLP, L0H0-&gt;Pointer, L0MLP-&gt;Pointer) are strongly red (negative): downstream components amplify upstream error rather than repairing it.</text>')
    (FIG / "sr_fig1_compensation_heatmap.svg").write_text(svg_wrap(w, h, "".join(b), "Self-Repair Figure 1"), encoding="utf-8")

# ==============================================================================
# FIGURE SR-2: Experiment C — Clamping Isolation & RMSNorm Controls
# ==============================================================================
def make_sr_fig2():
    w, h = 1060, 490
    b = [header(w, "SELF-REPAIR FIGURE 2 — EXPERIMENT C",
                "Compensation Isolation: Free vs. Final-RMSNorm-Frozen vs. All-RMSNorms-Frozen & Logit Decomposition",
                "Proving L0H0->L1H0 is genuine active QK/OV computation (65–80% survives freezing ALL RMSNorms), while L0MLP->L1H1 is Zero-ablation-specific")]

    # Left: Clamping Extra NLL across Free / Final-RMS-Frozen / All-RMS-Frozen (Punctuation)
    lx, ly, lw, lh = 195, 118, 360, 305
    b.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{lx+lw/2}" y="{ly-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">A. Clamping ΔNLL Under RMSNorm Freezing (Punct)</text>')

    def get_c(ds, mode, pair):
        if pair == "L0MLP->L1H1":
            return sup[ds]["exp_C"][mode]["punct"]
        return sr[ds]["exp_C_isolation_and_rms_controls"][mode][pair]["punct"]

    rows = [
        ("Gen Mean: L0H0->L1H0", get_c("generated", "pos_mean", "L0H0->L1H0")),
        ("Gen Repl: L0H0->L1H0", get_c("generated", "matched_replace", "L0H0->L1H0")),
        ("Ext Zero: L0H0->L1H0", get_c("external", "zero", "L0H0->L1H0")),
        ("Ext Mean: L0H0->L1H0", get_c("external", "pos_mean", "L0H0->L1H0")),
        ("Gen Mean: L0MLP->L1H0", get_c("generated", "pos_mean", "L0MLP->L1H0")),
        ("Gen Zero: L0MLP->L1H1", get_c("generated", "zero", "L0MLP->L1H1")),
        ("Gen Mean: L0MLP->L1H1", get_c("generated", "pos_mean", "L0MLP->L1H1")),
        ("Gen Mean: L0H0->L0MLP", get_c("generated", "pos_mean", "L0H0->L0MLP")),
    ]
    vmin, vmax = -0.22, 0.26
    def sx(v): return lx + (v - vmin) / (vmax - vmin) * lw
    xz = sx(0.0)
    b.append(f'<line x1="{xz:.1f}" y1="{ly}" x2="{xz:.1f}" y2="{ly+lh}" stroke="#475569" stroke-width="1.2"/>')
    for tick in [-0.2, -0.1, 0.0, 0.1, 0.2]:
        gx = sx(tick)
        b.append(f'<line x1="{gx:.1f}" y1="{ly}" x2="{gx:.1f}" y2="{ly+lh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="8.8" fill="{MUTED}">{tick:+.1f}</text>')

    rh = (lh - 26) / len(rows)
    for i, (rlbl, item) in enumerate(rows):
        yt = ly + 24 + i * rh
        b.append(f'<text x="{lx-8}" y="{yt+17}" text-anchor="end" font-size="9.2" font-weight="{"700" if "L0H0->L1H0" in rlbl else "500"}" fill="#0f172a">{esc(rlbl)}</text>')
        for key, col, dy_b in [
            ("free_clamp_extra_nll", BLUE, 0),
            ("final_rms_frozen_clamp_extra_nll", TEAL, 10),
            ("all_rms_frozen_clamp_extra_nll", ORANGE, 20),
        ]:
            v = item[key]["mean"]
            x0, x1 = min(xz, sx(v)), max(xz, sx(v))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.5, x1-x0):.1f}" height="8.5" rx="2" fill="{col}" opacity="0.88"/>')

    b.append(f'<rect x="{lx+10}" y="{ly+6}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{lx+23}" y="{ly+14}" font-size="8.4" fill="#0f172a">Free RMSNorm</text>')
    b.append(f'<rect x="{lx+108}" y="{ly+6}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{lx+121}" y="{ly+14}" font-size="8.4" fill="#0f172a">Final RMS Frozen</text>')
    b.append(f'<rect x="{lx+222}" y="{ly+6}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{lx+235}" y="{ly+14}" font-size="8.4" fill="#0f172a">ALL RMS Frozen</text>')
    b.append(f'<text x="{lx+lw/2}" y="{ly+lh+34}" text-anchor="middle" font-size="9.8" fill="{SLATE}">Clamping Extra Loss ΔNLL (nats; + = self-repair)</text>')

    # Right: 3-Way Direct Logit Shift Decomposition (Active Comp vs Passive Final RMS vs Cross)
    rx, ry, rw, rh_p = 630, 118, 395, 305
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh_p}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">B. Direct Target-Logit Decomposition (Active vs. RMSNorm)</text>')
    vmin2, vmax2 = -0.38, 0.34
    def srx(v): return rx + (v - vmin2) / (vmax2 - vmin2) * rw
    xz2 = srx(0.0)
    b.append(f'<line x1="{xz2:.1f}" y1="{ry}" x2="{xz2:.1f}" y2="{ry+rh_p}" stroke="#475569" stroke-width="1.2"/>')
    for tick in [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]:
        gx = srx(tick)
        b.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry+rh_p}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ry+rh_p+15}" text-anchor="middle" font-size="8.8" fill="{MUTED}">{tick:+.1f}</text>')

    for i, (rlbl, item) in enumerate(rows):
        yt = ry + 24 + i * rh
        for key, col, dy_b in [
            ("logit_decomp_active_comp", TEAL, 0),
            ("logit_decomp_passive_final_rms", PURPLE, 10),
            ("logit_decomp_all_rms_frozen_comp", ORANGE, 20),
        ]:
            v = item[key]["mean"]
            x0, x1 = min(xz2, srx(v)), max(xz2, srx(v))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.5, x1-x0):.1f}" height="8.5" rx="2" fill="{col}" opacity="0.88"/>')

    b.append(f'<rect x="{rx+10}" y="{ry+6}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{rx+23}" y="{ry+14}" font-size="8.4" fill="#0f172a">Active Comp (raw Δd)</text>')
    b.append(f'<rect x="{rx+142}" y="{ry+6}" width="9" height="9" rx="2" fill="{PURPLE}"/>')
    b.append(f'<text x="{rx+155}" y="{ry+14}" font-size="8.4" fill="#0f172a">Passive Final-RMS</text>')
    b.append(f'<rect x="{rx+258}" y="{ry+6}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{rx+271}" y="{ry+14}" font-size="8.4" fill="#0f172a">All-RMS-Frz Comp</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+rh_p+34}" text-anchor="middle" font-size="9.8" fill="{SLATE}">Direct Target-Logit Shift ΔC_d (nats on punctuation)</text>')

    b.append(f'<text x="28" y="{h-12}" font-size="9.3" fill="{MUTED}">Notice L0H0-&gt;L0MLP (bottom row): passive final-RMSNorm rescaling (+0.165) partially masks massive negative computational cascading (-0.323 raw / -0.381 all-RMS-frozen).</text>')
    (FIG / "sr_fig2_isolation_and_rms_controls.svg").write_text(svg_wrap(w, h, "".join(b), "Self-Repair Figure 2"), encoding="utf-8")

# ==============================================================================
# FIGURE SR-3: Experiment D — Partial Damage Curves (0%, 25%, 50%, 75%, 100%)
# ==============================================================================
def make_sr_fig3():
    w, h = 1080, 480
    b = [header(w, "SELF-REPAIR FIGURE 3 — EXPERIMENT D",
                "Partial Damage Interpolation Curves (0% -> 100%): Four Distinct Dynamical Regimes",
                "Clamping ΔNLL (nats on punctuation) with 95% document-level bootstrap CIs across alpha in {0, 25, 50, 75, 100}%")]

    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]

    def draw_panel(px, py, pw, ph, title, sub, series_list, ymin, ymax):
        out = [
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>',
            f'<text x="{px+pw/2}" y="{py-20}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">{esc(title)}</text>',
            f'<text x="{px+pw/2}" y="{py-6}" text-anchor="middle" font-size="8.8" fill="{MUTED}">{esc(sub)}</text>',
        ]
        def cx(a): return px + 18 + a * (pw - 36)
        def cy(v): return py + ph - (v - ymin) / (ymax - ymin) * ph

        # Zero line
        if ymin <= 0 <= ymax:
            out.append(f'<line x1="{px}" y1="{cy(0):.1f}" x2="{px+pw}" y2="{cy(0):.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="3,3"/>')
        for a in alphas:
            gx = cx(a)
            out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="{LIGHT}" stroke-width="0.8"/>')
            out.append(f'<text x="{gx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="8.6" fill="{MUTED}">{int(a*100)}%</text>')
        step = 0.05 if (ymax - ymin) <= 0.32 else 0.10
        tv = math.ceil(ymin / step) * step
        while tv <= ymax + 1e-9:
            gy = cy(tv)
            out.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.7"/>')
            out.append(f'<text x="{px-6}" y="{gy+3:.1f}" text-anchor="end" font-size="8.4" fill="{MUTED}">{tv:+.2f}</text>')
            tv += step

        for idx_s, (curve, col, lbl, dash) in enumerate(series_list):
            # CI ribbon
            top_pts = [f"{cx(r['alpha']):.1f},{cy(r['punct']['clamp_extra_nll']['ci95_hi']):.1f}" for r in curve]
            bot_pts = [f"{cx(r['alpha']):.1f},{cy(r['punct']['clamp_extra_nll']['ci95_lo']):.1f}" for r in reversed(curve)]
            out.append(f'<polygon points="{" ".join(top_pts + bot_pts)}" fill="{col}" opacity="0.14"/>')
            pts = " ".join(f"{cx(r['alpha']):.1f},{cy(r['punct']['clamp_extra_nll']['mean']):.1f}" for r in curve)
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.3"{dash}/>')
            for r in curve:
                out.append(f'<circle cx="{cx(r["alpha"]):.1f}" cy="{cy(r["punct"]["clamp_extra_nll"]["mean"]):.1f}" r="3.2" fill="{col}" stroke="#fff" stroke-width="0.9"/>')
            ly_l = py + 15 + idx_s * 14
            out.append(f'<line x1="{px+10}" y1="{ly_l-3}" x2="{px+26}" y2="{ly_l-3}" stroke="{col}" stroke-width="2.3"{dash}/>')
            out.append(f'<text x="{px+31}" y="{ly_l}" font-size="8.4" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
        return "".join(out)

    # Panel 1: L0H0 -> L1H0 (Generated: Progressive Convex, Saturation, Threshold)
    b.append(draw_panel(
        64, 124, 300, 275,
        "A. L0H0 -> L1H0 (Generated n=600)",
        "Progressive (Mean) · Saturating (Repl) · Threshold (Zero)",
        [
            (sr["generated"]["exp_D_partial_damage"]["pos_mean"]["L0H0->L1H0"], BLUE, "Pos-Mean (+0.208)", ""),
            (sr["generated"]["exp_D_partial_damage"]["matched_replace"]["L0H0->L1H0"], TEAL, "Matched Repl (+0.137)", ' stroke-dasharray="5,3"'),
            (sr["generated"]["exp_D_partial_damage"]["zero"]["L0H0->L1H0"], ORANGE, "Zero (threshold +0.026)", ' stroke-dasharray="2,2"'),
        ], -0.04, 0.24
    ))

    # Panel 2: L0MLP -> L1H0 (Non-monotonic Destabilization & Sign Flip!)
    b.append(draw_panel(
        412, 124, 300, 275,
        "B. L0MLP -> L1H0 (Destabilization)",
        "Repairs at 25–50%, then destabilizes & flips negative",
        [
            (sr["generated"]["exp_D_partial_damage"]["pos_mean"]["L0MLP->L1H0"], BLUE, "Gen Pos-Mean (+0.067)", ""),
            (sr["generated"]["exp_D_partial_damage"]["zero"]["L0MLP->L1H0"], ORANGE, "Gen Zero (peaks 50%)", ' stroke-dasharray="4,2"'),
            (sr["external"]["exp_D_partial_damage"]["matched_replace"]["L0MLP->L1H0"], RED, "Ext Repl (+0.015 -> -0.123)", ""),
        ], -0.15, 0.10
    ))

    # Panel 3: L0MLP -> L1H1 vs L0H0 -> L0MLP (Zero Artifact vs Cascading Error)
    b.append(draw_panel(
        758, 124, 294, 275,
        "C. Zero-Artifact vs. Cascading Error",
        "L0MLP->L1H1 (Zero-only) vs L0H0->L0MLP (always cascades)",
        [
            (sup["generated"]["exp_D"]["zero"], PINK, "Gen Zero: L0MLP->L1H1", ""),
            (sup["generated"]["exp_D"]["pos_mean"], PURPLE, "Gen Mean: L0MLP->L1H1", ' stroke-dasharray="4,2"'),
            (sr["generated"]["exp_D_partial_damage"]["pos_mean"]["L0H0->L0MLP"], RED, "Gen Mean: L0H0->L0MLP", ""),
        ], -0.22, 0.18
    ))

    b.append(f'<text x="540" y="{h-36}" text-anchor="middle" font-size="10.2" fill="{SLATE}">Upstream Intervention Strength α (0% = Intact, 100% = Full Ablation)</text>')
    b.append(f'<text x="28" y="{h-14}" font-size="9.2" fill="{MUTED}">Shaded ribbons = 95% document-level cluster bootstrap CIs (1,000 resamples). All dynamics persist under Final-RMSNorm-Frozen control (results JSON).</text>')
    (FIG / "sr_fig3_partial_damage_curves.svg").write_text(svg_wrap(w, h, "".join(b), "Self-Repair Figure 3"), encoding="utf-8")

if __name__ == "__main__":
    make_sr_fig1()
    make_sr_fig2()
    make_sr_fig3()
    print("Generated 3 self-repair SVG figures in", FIG)
