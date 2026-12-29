#!/usr/bin/env python3
"""Generate 5 publication-grade standalone SVG figures directly from verified JSON results (no external plotting deps):
  1. fig1_parity.svg                  — Phase A Deliver-First parity (376 Han, 3 period triples, passages A/B vs thread)
  2. fig2_routing_vs_loss.svg         — Routing shift (d=1 pp) vs predictive compensation (C_AV, C_A, frozen C, d=1 cap) across splits & baselines
  3. fig3_descriptor_interactions.svg — Phase B {0,1,127} factorial (input/output/both) + 30 matched triplets + B4 swap decomposition
  4. fig4_context_length.svg          — Phase C nested history length sweep (2..64/full, +tilde vs raw) & boundary controls
  5. fig5_corruption_sweeps.svg       — Phase C 0–50% corruption sweeps (<unk> vs in-vocab vs bijective, fixed vs matched calibration)
"""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
DELIVER_DIR = EXP_ROOT / "deliver_first"
RESULTS_DIR = EXP_ROOT / "results"
FIG_DIR = EXP_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def svg_wrap(w: int, h: int, title: str, subtitle: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:#ffffff;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif">\n'
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>\n'
        f'  <text x="24" y="30" font-size="16" font-weight="700" fill="#111827">{html.escape(title)}</text>\n'
        f'  <text x="24" y="48" font-size="11.5" fill="#4b5563">{html.escape(subtitle)}</text>\n'
        f'{body}\n</svg>\n'
    )


def save_svg(name: str, content: str) -> Path:
    p = FIG_DIR / name
    p.write_text(content, encoding="utf-8")
    ET.parse(p)  # assert well-formed XML
    return p


def make_fig1_parity(df: dict) -> Path:
    W, H = 920, 440
    lines = []
    # Left panel: 376 Han + 3 triples observed vs thread reported (12 + 9 = 21 checks)
    lx, ly, lw, lh = 56, 80, 380, 300
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">A. 376-Han &amp; Probe Triples (21/21 Exact Rounding Match)</text>')
    # Diagonal line y = x (0 to 100%)
    lines.append(f'  <line x1="{lx}" y1="{ly + lh}" x2="{lx + lw}" y2="{ly}" stroke="#9ca3af" stroke-dasharray="4,4"/>')
    for tick in (0, 25, 50, 75, 100):
        px = lx + lw * (tick / 100.0)
        py = ly + lh * (1.0 - tick / 100.0)
        lines.append(f'  <line x1="{px}" y1="{ly + lh}" x2="{px}" y2="{ly + lh + 4}" stroke="#6b7280"/>')
        lines.append(f'  <text x="{px}" y="{ly + lh + 17}" text-anchor="middle" font-size="10" fill="#4b5563">{tick}%</text>')
        lines.append(f'  <line x1="{lx - 4}" y1="{py}" x2="{lx}" y2="{py}" stroke="#6b7280"/>')
        lines.append(f'  <text x="{lx - 8}" y="{py + 3}" text-anchor="end" font-size="10" fill="#4b5563">{tick}%</text>')
    lines.append(f'  <text x="{lx + lw/2}" y="{ly + lh + 34}" text-anchor="middle" font-size="11" fill="#374151">Reported in Thread (%)</text>')
    lines.append(f'  <text x="16" y="{ly + lh/2}" text-anchor="middle" font-size="11" fill="#374151" transform="rotate(-90 16 {ly + lh/2})">Observed Float64 (%)</text>')

    pts_han = list(df["han_376"]["thread_crosscheck"].values())
    for pt in pts_han:
        cx = lx + lw * (pt["reported_pct"] / 100.0)
        cy = ly + lh * (1.0 - pt["observed_pct"] / 100.0)
        lines.append(f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.5" fill="#2563eb" opacity="0.85"/>')
    for pkey, tc in df["probes_42"]["triple_crosscheck"].items():
        for pt in tc.values():
            cx = lx + lw * (pt["reported_pct"] / 100.0)
            cy = ly + lh * (1.0 - pt["observed_pct"] / 100.0)
            lines.append(f'  <rect x="{cx - 4:.2f}" y="{cy - 4:.2f}" width="8" height="8" fill="#dc2626" opacity="0.85"/>')
    lines.append(f'  <circle cx="{lx + 18}" cy="{ly + 20}" r="4.5" fill="#2563eb"/><text x="{lx + 28}" y="{ly + 24}" font-size="10.5" fill="#111827">376-Han checks (12/12 PASS)</text>')
    lines.append(f'  <rect x="{lx + 14}" y="{ly + 34}" width="8" height="8" fill="#dc2626"/><text x="{lx + 28}" y="{ly + 42}" font-size="10.5" fill="#111827">Period probe triples (9/9 PASS)</text>')

    # Right panel: Passages A & B C_AV, C_A, frozen_C across Thread, Gen400-ref, Sens48-ref, Zero
    rx, ry, rw, rh = 500, 80, 395, 300
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">B. Archival Passages A &amp; B (Punct Compensation, nats)</text>')
    ymin, ymax = -0.10, 0.30
    def ymap(v): return ry + rh * (1.0 - (v - ymin) / (ymax - ymin))
    y0 = ymap(0.0)
    lines.append(f'  <line x1="{rx}" y1="{y0:.1f}" x2="{rx + rw}" y2="{y0:.1f}" stroke="#374151" stroke-width="1"/>')
    for tick in (-0.1, 0.0, 0.1, 0.2, 0.3):
        py = ymap(tick)
        lines.append(f'  <line x1="{rx - 4}" y1="{py:.1f}" x2="{rx}" y2="{py:.1f}" stroke="#6b7280"/>')
        lines.append(f'  <text x="{rx - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tick:+.1f}</text>')

    groups = [
        ("A: C", "A", "C_AV"),
        ("A: A-cl", "A", "C_A"),
        ("A: Froz", "A", "frozen_C_AV"),
        ("B: C", "B", "C_AV"),
        ("B: A-cl", "B", "C_A"),
        ("B: Froz", "B", "frozen_C_AV"),
    ]
    series = [
        ("Thread", "#111827"),
        ("Gen400 ref", "#2563eb"),
        ("Sens48 ref", "#10b981"),
        ("Zero abl", "#f59e0b"),
    ]
    gw = rw / len(groups)
    bw = gw * 0.19
    for gi, (glabel, pk, metric) in enumerate(groups):
        gx = rx + gi * gw + gw * 0.12
        cc_g = df["archival_passages"][pk]["thread_crosscheck"]["fixed_ref_gen400_len48_tail_fallback"][metric]
        cc_s = df["archival_passages"][pk]["thread_crosscheck"]["fixed_ref_sens48_len64_no_fallback"][metric]
        cc_z = df["archival_passages"][pk]["thread_crosscheck"]["zero"][metric]
        vals = [cc_g["jianing_reported"], cc_g["observed"], cc_s["observed"], cc_z["observed"]]
        for si, (v, (_, col)) in enumerate(zip(vals, series)):
            bx = gx + si * bw
            top = ymap(max(v, 0.0))
            bot = ymap(min(v, 0.0))
            lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bw - 1.5:.1f}" height="{max(1.0, bot - top):.1f}" fill="{col}" opacity="0.88"/>')
        lines.append(f'  <text x="{rx + (gi + 0.5)*gw:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="10" fill="#374151">{glabel}</text>')

    for si, (sname, col) in enumerate(series):
        lx_i = rx + 10 + si * 95
        lines.append(f'  <rect x="{lx_i}" y="{ry + rh + 28}" width="10" height="10" fill="{col}"/>')
        lines.append(f'  <text x="{lx_i + 14}" y="{ry + rh + 37}" font-size="10" fill="#111827">{sname}</text>')

    return save_svg("fig1_parity.svg", svg_wrap(W, H, "Figure 1. Implementation Parity (Deliver-First Float64 Cross-Checks)", "Left: Exact rounding-interval agreement on 21/21 deterministic 376-Han & probe checks. Right: Passages A & B across reference baselines.", "\n".join(lines)))


def make_fig2_routing_vs_loss(pa: dict) -> Path:
    W, H = 920, 420
    lines = []
    # Compare Gen 600/400, Sens 48/48, Ext 400/400 across pos_mean, zero, donor_3x
    splits = [
        ("Gen 600/400", "generated_600_400"),
        ("Sens 48/48 (64ch)", "sensitivity_48_48"),
        ("Ext 400/400 (~40% UNK)", "external_400_400"),
    ]
    # Left panel: Punctuation C_AV, C_A, frozen C_AV, d=1 cap under pos_mean
    lx, ly, lw, lh = 60, 80, 410, 270
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">A. Pos-Mean Punctuation Compensation Decomposition (nats)</text>')
    ymin, ymax = -0.05, 0.30
    def ymap(v): return ly + lh * (1.0 - (v - ymin) / (ymax - ymin))
    lines.append(f'  <line x1="{lx}" y1="{ymap(0):.1f}" x2="{lx + lw}" y2="{ymap(0):.1f}" stroke="#374151"/>')
    for tk in (0.0, 0.1, 0.2, 0.3):
        py = ymap(tk)
        lines.append(f'  <text x="{lx - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.1f}</text>')

    bars = [("C_AV", "#2563eb"), ("C_A (QK)", "#7c3aed"), ("Frozen C", "#059669"), ("d=1 cap", "#d97706")]
    gw = lw / len(splits)
    bw = gw * 0.18
    for gi, (slabel, skey) in enumerate(splits):
        pm = pa["splits"][skey]["baselines"]["pos_mean"]
        p_n = pm["normal"]["subsets"]["punct_only"]
        p_f = pm["all_rms_frozen"]["subsets"]["punct_only"]
        d1c = pm["normal"]["distance_caps"]["d1"]["C_cap_punct"]["pooled_token"]["mean"]
        vals = [p_n["C_AV"]["pooled_token"]["mean"], p_n["C_A"]["pooled_token"]["mean"], p_f["C_AV"]["pooled_token"]["mean"], d1c]
        gx = lx + gi * gw + gw * 0.14
        for bi, (v, (_, col)) in enumerate(zip(vals, bars)):
            bx = gx + bi * bw
            top, bot = ymap(max(v, 0)), ymap(min(v, 0))
            lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bw - 2:.1f}" height="{max(1.0, bot - top):.1f}" fill="{col}"/>')
            lines.append(f'  <text x="{bx + bw/2 - 1:.1f}" y="{top - 4:.1f}" text-anchor="middle" font-size="8.5" fill="#111827">{v:+.2f}</text>')
        lines.append(f'  <text x="{lx + (gi + 0.5)*gw:.1f}" y="{ly + lh + 16}" text-anchor="middle" font-size="10.5" fill="#374151">{html.escape(slabel)}</text>')
    for bi, (blabel, col) in enumerate(bars):
        bx = lx + 12 + bi * 98
        lines.append(f'  <rect x="{bx}" y="{ly + lh + 32}" width="10" height="10" fill="{col}"/><text x="{bx + 14}" y="{ly + lh + 41}" font-size="10" fill="#111827">{blabel}</text>')

    # Right panel: Routing shift (Δd=1 pp) vs C_A scatter across all 3 splits x 3 baselines
    rx, ry, rw, rh = 520, 80, 370, 270
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">B. Routing Shift (Δd=1 pp) vs QK Benefit (C_A)</text>')
    xmin, xmax = 0.0, 16.0
    ymin2, ymax2 = -0.02, 0.30
    def xmap2(v): return rx + rw * ((v - xmin) / (xmax - xmin))
    def ymap2(v): return ry + rh * (1.0 - (v - ymin2) / (ymax2 - ymin2))
    for tk in (0, 4, 8, 12, 16):
        px = xmap2(tk)
        lines.append(f'  <text x="{px:.1f}" y="{ry + rh + 15}" text-anchor="middle" font-size="10" fill="#4b5563">+{tk}pp</text>')
    for tk in (0.0, 0.1, 0.2, 0.3):
        py = ymap2(tk)
        lines.append(f'  <text x="{rx - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.1f}</text>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry + rh + 34}" text-anchor="middle" font-size="11" fill="#374151">Mean Δd=1 Attention Shift on Punct (pp)</text>')

    cols_sp = {"generated_600_400": "#2563eb", "sensitivity_48_48": "#059669", "external_400_400": "#dc2626"}
    for slabel, skey in splits:
        for bname, bshort in [("pos_mean", "PM"), ("zero", "Z"), ("donor_3x", "D3")]:
            p_n = pa["splits"][skey]["baselines"][bname]["normal"]["subsets"]["punct_only"]
            dx = p_n["d1_shift_pp"]["pooled_token"]["mean"]
            cy = p_n["C_A"]["pooled_token"]["mean"]
            px, py = xmap2(max(xmin, min(xmax, dx))), ymap2(max(ymin2, min(ymax2, cy)))
            lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{cols_sp[skey]}" opacity="0.88"/>')
            lines.append(f'  <text x="{px + 7:.1f}" y="{py + 3:.1f}" font-size="9" fill="#1f2937">{bshort}</text>')
    for si, (slabel, skey) in enumerate(splits):
        lines.append(f'  <circle cx="{rx + 14}" cy="{ry + 18 + si*16}" r="4.5" fill="{cols_sp[skey]}"/>')
        lines.append(f'  <text x="{rx + 24}" y="{ry + 22 + si*16}" font-size="10" fill="#111827">{html.escape(slabel)} (PM/Z/D3)</text>')

    return save_svg("fig2_routing_vs_loss.svg", svg_wrap(W, H, "Figure 2. Routing Shift vs Predictive Benefit Across Splits & Baselines", "Comparing generated (600/400), sensitivity (48/48, 64-char), and external (~40% OOV) splits in float64.", "\n".join(lines)))


def make_fig3_descriptors(pb: dict) -> Path:
    W, H = 940, 430
    lines = []
    # Left: {0,1,127} input-only vs output-only vs 30 matched triplets on Gen600 (C_A)
    lx, ly, lw, lh = 65, 80, 420, 270
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">A. Gen600 QK Compensation (C_A) Under Descriptor Ablations</text>')
    g_in = pb["B2_ablations"]["generated_600_400"]["factorial_8subsets"]["input_only"]
    g_out = pb["B2_ablations"]["generated_600_400"]["factorial_8subsets"]["output_only"]
    g_st = pb["B2_ablations"]["generated_600_400"]["structural_ablations"]
    tr = pb["B2_ablations"]["generated_600_400"]["matched_30_triplets_summary"]

    items = [
        ("Base", g_in["none"]["C_A"], "#111827"),
        ("-k0 (in)", g_in["k0"]["C_A"], "#2563eb"),
        ("-k1 (in)", g_in["k1"]["C_A"], "#3b82f6"),
        ("-k127 (in)", g_in["k127"]["C_A"], "#60a5fa"),
        ("-{0,1,127} in", g_in["k0_k1_k127"]["C_A"], "#dc2626"),
        ("-{0,1,127} out", g_out["k0_k1_k127"]["C_A"], "#f59e0b"),
        ("Keep3 (-125)", g_st["remove_other125_keep3_input"]["C_A"], "#059669"),
        ("30 Match Trip", tr["C_A_mean_std_min_max"][0], "#6b7280"),
    ]
    ymin, ymax = -0.02, 0.30
    def ymap(v): return ly + lh * (1.0 - (v - ymin) / (ymax - ymin))
    lines.append(f'  <line x1="{lx}" y1="{ymap(0):.1f}" x2="{lx + lw}" y2="{ymap(0):.1f}" stroke="#374151"/>')
    for tk in (0.0, 0.1, 0.2, 0.3):
        py = ymap(tk)
        lines.append(f'  <text x="{lx - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.1f}</text>')
    bw = lw / len(items)
    for i, (lbl, val, col) in enumerate(items):
        bx = lx + i * bw + 7
        w_bar = bw - 14
        top, bot = ymap(max(val, 0)), ymap(min(val, 0))
        lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{w_bar:.1f}" height="{max(1.0, bot - top):.1f}" fill="{col}"/>')
        lines.append(f'  <text x="{bx + w_bar/2:.1f}" y="{top - 4:.1f}" text-anchor="middle" font-size="9" fill="#111827">{val:.3f}</text>')
        lines.append(f'  <text x="{bx + w_bar/2:.1f}" y="{ly + lh + 15}" text-anchor="middle" font-size="8.5" fill="#374151" transform="rotate(-22 {bx + w_bar/2:.1f} {ly + lh + 15})">{lbl}</text>')

    # Right: B5 Q vs K patching on Gen600 & B4 swap contrast summary
    rx, ry, rw, rh = 530, 80, 385, 270
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">B. Q vs K Patching &amp; Local Swap Test (~你XY)</text>')
    qk = pb["B5_qk_mechanics"]["gen600_qk_patching"]
    p2p = pb["B3_B4_prompts_and_swaps"]["reciprocal_swaps_B4"]["directions"]["particle_to_punct"]["by_subset"]
    u2p = pb["B3_B4_prompts_and_swaps"]["reciprocal_swaps_B4"]["directions"]["punct_to_particle"]["by_subset"]
    # Plot horizontal summary bars of Δd=1 routing shift (pp) for key B4/B5 conditions
    h_items = [
        ("Gen600: Abl free (Δd1)", qk["abl_free_d1_pct"] - qk["clean_d1_pct"], "#2563eb"),
        ("Gen600: Patch clean Q", qk["patch_clean_Q_only"]["d1_pct"] - qk["clean_d1_pct"], "#059669"),
        ("Gen600: Patch clean K", qk["patch_clean_K_only"]["d1_pct"] - qk["clean_d1_pct"], "#f59e0b"),
        ("~你(呀/啊)Y base", p2p["none"]["d1_shift_pp"], "#6b7280"),
        ("~你(呀/啊)Y swap {0,1,127}", p2p["k0_k1_k127"]["d1_shift_pp"], "#7c3aed"),
        ("~你(，/。)Y base", u2p["none"]["d1_shift_pp"], "#dc2626"),
        ("~你(，/。)Y swap {0,1,127}", u2p["k0_k1_k127"]["d1_shift_pp"], "#ec4899"),
    ]
    xmax = 22.0
    x0 = rx + 160
    xspan = rw - 180
    row_h = rh / len(h_items)
    lines.append(f'  <line x1="{x0}" y1="{ry}" x2="{x0}" y2="{ry + rh}" stroke="#374151"/>')
    for i, (lbl, val, col) in enumerate(h_items):
        cy = ry + i * row_h + row_h * 0.22
        bh = row_h * 0.56
        wbar = max(1.0, abs(val) / xmax * xspan)
        bx = x0 if val >= 0 else x0 - wbar
        lines.append(f'  <text x="{x0 - 6}" y="{cy + bh*0.72:.1f}" text-anchor="end" font-size="9.5" fill="#1f2937">{html.escape(lbl)}</text>')
        lines.append(f'  <rect x="{bx:.1f}" y="{cy:.1f}" width="{wbar:.1f}" height="{bh:.1f}" fill="{col}"/>')
        lines.append(f'  <text x="{bx + wbar + 4:.1f}" y="{cy + bh*0.72:.1f}" font-size="9.5" fill="#111827">{val:+.2f}pp</text>')

    return save_svg("fig3_descriptor_interactions.svg", svg_wrap(W, H, "Figure 3. Descriptor Ablations, Q vs K Patching & Local Reciprocal Swaps", "Global {0,1,127} input ablation removes 86.5% of C_A (0/30 matched triplets); Q-patching recovers 93%; local swaps at X shift routing <2pp.", "\n".join(lines)))


def make_fig4_context_length(pc: dict) -> Path:
    W, H = 920, 410
    lines = []
    nh = pc["C4_nested_history_and_boundaries"]["nested_history_lengths"]
    lens = ["2", "4", "8", "16", "32", "64", "full"]
    lx, ly, lw, lh = 65, 80, 400, 260
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">A. Common-Target Nested History Length (C_AV &amp; C_A, n=80)</text>')
    ymin, ymax = -0.15, 0.25
    def ymap(v): return ly + lh * (1.0 - (v - ymin) / (ymax - ymin))
    def xmap(i): return lx + 25 + i * ((lw - 50) / (len(lens) - 1))
    lines.append(f'  <line x1="{lx}" y1="{ymap(0):.1f}" x2="{lx + lw}" y2="{ymap(0):.1f}" stroke="#374151" stroke-dasharray="3,3"/>')
    for tk in (-0.1, 0.0, 0.1, 0.2):
        lines.append(f'  <text x="{lx - 8}" y="{ymap(tk) + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.1f}</text>')
    for i, L in enumerate(lens):
        lines.append(f'  <text x="{xmap(i):.1f}" y="{ly + lh + 16}" text-anchor="middle" font-size="10" fill="#374151">{L}</text>')

    series_c4 = [
        ("+tilde C_AV", "with_synthetic_tilde", "C_AV", "#2563eb", ""),
        ("+tilde C_A", "with_synthetic_tilde", "C_A", "#7c3aed", "4,3"),
        ("raw suffix C_AV", "raw_genuine_suffix_no_tilde", "C_AV", "#059669", ""),
        ("raw suffix C_A", "raw_genuine_suffix_no_tilde", "C_A", "#d97706", "4,3"),
    ]
    for slbl, mkey, metric, col, dash in series_c4:
        pts = [(xmap(i), ymap(nh[mkey][L][metric]["mean"])) for i, L in enumerate(lens)]
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2"{da} points="{pstr}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
    for si, (slbl, _, _, col, _) in enumerate(series_c4):
        bx = lx + 10 + (si % 2) * 180
        by = ly + lh + 32 + (si // 2) * 15
        lines.append(f'  <rect x="{bx}" y="{by - 8}" width="10" height="8" fill="{col}"/><text x="{bx + 14}" y="{by}" font-size="10" fill="#111827">{slbl}</text>')

    # Right panel: Fixed-distance-5 boundary replacement controls
    rx, ry, rw, rh = 520, 80, 375, 260
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#d1d5db"/>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">B. Fixed-Distance (d=5) Prior Boundary Replacement</text>')
    bv = pc["C4_nested_history_and_boundaries"]["fixed_distance_5_boundary_replacement"]
    b_items = [
        ("Orig Boundary", "original_boundary", "#2563eb"),
        ("Swap 。↔，", "swapped_boundary_period_comma", "#7c3aed"),
        ("Non-Bnd (的)", "non_boundary_han_control_de", "#dc2626"),
        ("Synth ~", "synthetic_tilde_at_boundary", "#059669"),
    ]
    ymin2, ymax2 = -0.05, 0.35
    def ymap2(v): return ry + rh * (1.0 - (v - ymin2) / (ymax2 - ymin2))
    lines.append(f'  <line x1="{rx}" y1="{ymap2(0):.1f}" x2="{rx + rw}" y2="{ymap2(0):.1f}" stroke="#374151"/>')
    for tk in (0.0, 0.1, 0.2, 0.3):
        lines.append(f'  <text x="{rx - 8}" y="{ymap2(tk) + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.1f}</text>')
    gw = rw / len(b_items)
    for i, (lbl, k, col) in enumerate(b_items):
        cav = bv[k]["C_AV"]["mean"]
        ca = bv[k]["C_A"]["mean"]
        gx = rx + i * gw + gw * 0.18
        w1 = gw * 0.28
        for j, (v, op) in enumerate([(cav, "0.95"), (ca, "0.55")]):
            bx = gx + j * (w1 + 4)
            top, bot = ymap2(max(v, 0)), ymap2(min(v, 0))
            lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{w1:.1f}" height="{max(1.0, bot - top):.1f}" fill="{col}" opacity="{op}"/>')
            lines.append(f'  <text x="{bx + w1/2:.1f}" y="{top - 4:.1f}" text-anchor="middle" font-size="8.5" fill="#111827">{v:+.2f}</text>')
        lines.append(f'  <text x="{rx + (i + 0.5)*gw:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="9.5" fill="#374151">{lbl}</text>')
    lines.append(f'  <text x="{rx + rw/2}" y="{ry + rh + 34}" text-anchor="middle" font-size="10" fill="#4b5563">Dark bar = C_AV, Light bar = C_A (nats)</text>')

    return save_svg("fig4_context_length.svg", svg_wrap(W, H, "Figure 4. Context Length & Prior-Boundary Dependence (Phase C4)", "Left: Nested history lengths on identical targets separate synthetic '~' insertion from genuine history. Right: Replacing a d=5 boundary.", "\n".join(lines)))


def make_fig5_corruption(pc: dict) -> Path:
    W, H = 920, 410
    lines = []
    rs = pc["C5_corruption_sweeps"]["rate_sweeps"]
    rates_k = ["0pct", "10pct", "20pct", "30pct", "40pct", "50pct"]
    rates_x = [0, 10, 20, 30, 40, 50]

    for p_idx, (cal_key, title_p, ox) in enumerate([
        ("fixed_clean_ref", "A. Fixed Clean Reference Calibration (C_AV, nats)", 65),
        ("matched_corrupted_ref", "B. Matched Corrupted Reference Calibration (C_AV, nats)", 510),
    ]):
        ly, lw, lh = 80, 385, 255
        lines.append(f'  <rect x="{ox}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db"/>')
        lines.append(f'  <text x="{ox + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">{title_p}</text>')
        ymin, ymax = 0.08, 0.32
        def ymap(v): return ly + lh * (1.0 - (v - ymin) / (ymax - ymin))
        def xmap(r): return ox + 20 + (r / 50.0) * (lw - 40)
        for tk in (0.10, 0.15, 0.20, 0.25, 0.30):
            py = ymap(tk)
            lines.append(f'  <line x1="{ox}" y1="{py:.1f}" x2="{ox + lw}" y2="{py:.1f}" stroke="#e5e7eb"/>')
            lines.append(f'  <text x="{ox - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{tk:+.2f}</text>')
        for r in rates_x:
            lines.append(f'  <text x="{xmap(r):.1f}" y="{ly + lh + 16}" text-anchor="middle" font-size="10" fill="#374151">{r}%</text>')
        lines.append(f'  <text x="{ox + lw/2}" y="{ly + lh + 32}" text-anchor="middle" font-size="10.5" fill="#374151">Eligible Han Input Corruption Rate</text>')

        mechs = [
            ("unk_replace", "<unk> (＊) replacement", "#dc2626"),
            ("matched_invocab_replace", "Freq-matched in-vocab", "#2563eb"),
            ("bijective_han_sub", "Consistent bijective Han", "#059669"),
        ]
        for mkey, mlbl, col in mechs:
            pts = [(xmap(r), ymap(rs[mkey][cal_key][rk]["C_AV_punct"])) for r, rk in zip(rates_x, rates_k)]
            pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" points="{pstr}"/>')
            for x, y in pts:
                lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
        if p_idx == 0:
            for mi, (_, mlbl, col) in enumerate(mechs):
                lines.append(f'  <rect x="{ox + 12}" y="{ly + 12 + mi*16}" width="10" height="10" fill="{col}"/>')
                lines.append(f'  <text x="{ox + 26}" y="{ly + 21 + mi*16}" font-size="10" fill="#111827">{html.escape(mlbl)}</text>')

    return save_svg("fig5_corruption_sweeps.svg", svg_wrap(W, H, "Figure 5. Unknown-Token vs In-Vocab vs Bijective Corruption Sweeps (Phase C5)", "5 seeded nested draws on Gen600. <unk> increases C_AV under fixed clean calibration (+0.208→+0.287) but decreases it under matched corrupted calibration (+0.208→+0.134).", "\n".join(lines)))


def main() -> None:
    df = json.loads((DELIVER_DIR / "deliver_first_summary.json").read_text(encoding="utf-8"))
    pa = json.loads((RESULTS_DIR / "phaseA_extended_results.json").read_text(encoding="utf-8"))
    pb = json.loads((RESULTS_DIR / "phaseB_results.json").read_text(encoding="utf-8"))
    pc = json.loads((RESULTS_DIR / "phaseC_results.json").read_text(encoding="utf-8"))

    figs = [
        make_fig1_parity(df),
        make_fig2_routing_vs_loss(pa),
        make_fig3_descriptors(pb),
        make_fig4_context_length(pc),
        make_fig5_corruption(pc),
    ]
    print(f"Generated and XML-validated {len(figs)} SVG figures in {FIG_DIR.relative_to(EXP_ROOT)}:")
    for p in figs:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
