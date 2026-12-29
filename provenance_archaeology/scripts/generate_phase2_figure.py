#!/usr/bin/env python3
"""Generate Figure 7 (4-panel summary of Phase 2 Deep Probes 1-4) and update figures/index.html."""
import html
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG = BASE / "figures"

PAL = {
    "bg": "#ffffff", "panel": "#f8fafc", "grid": "#e2e8f0", "axis": "#475569",
    "text": "#0f172a", "muted": "#64748b", "blue": "#2563eb", "indigo": "#4f46e5",
    "teal": "#0d9488", "orange": "#ea580c", "amber": "#d97706", "rose": "#e11d48",
    "purple": "#7c3aed", "slate": "#334155",
}


def main():
    d = json.load(open(RES / "phase2_deep_probes.json", encoding="utf-8"))
    p1 = d["probe1_dim48"]
    p2 = d["probe2_quirky_tags"]
    p3 = d["probe3_l1h1_circuit"]
    p4 = d["probe4_ood_self_repair"]

    w, h = 1080, 760
    parts = []
    parts.append(f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PAL["text"]}">Figure 7: Phase 2 Deep Mechanistic Probes — Resolving dim 48, 債/dim 44, L1H1, and OOD Self-Repair</text>')
    parts.append(f'<text x="28" y="54" font-size="12" fill="{PAL["muted"]}">Zero-training causal interventions on Step-400 Daughter across four previously open anomalies (ANOM-01, ANOM-02, ANOM-04, ANOM-05).</text>')

    # ---------------- PANEL A (Top Left): Probe 1 — dim 48 local injection vs 30 control dims ----------------
    parts.append(f'<rect x="28" y="70" width="504" height="320" rx="8" fill="{PAL["panel"]}" stroke="{PAL["grid"]}"/>')
    parts.append(f'<text x="46" y="94" font-size="13.5" font-weight="600" fill="{PAL["text"]}">A. Probe 1: dim 48 Is a Causal Input-Side Punctuation Trigger</text>')
    parts.append(f'<text x="46" y="111" font-size="10.5" fill="{PAL["muted"]}">Local single-position edit on P(punct): +6.54 pp inject (99.4% pos, p=5.8e-28) | -10.13 pp remove</text>')

    inj = p1["counterfactual_local_injection"]
    bars_a = [
        ("Inject dim 48 (160 prompts)", inj["inject_dim48_mean_pp_shift"], PAL["rose"]),
        (f"Best ctrl: dim {inj['ctrl_30_dims_top5'][0]['dim']}", inj["ctrl_30_dims_top5"][0]["mean_pp_shift"], PAL["blue"]),
        (f"2nd ctrl: dim {inj['ctrl_30_dims_top5'][1]['dim']}", inj["ctrl_30_dims_top5"][1]["mean_pp_shift"], PAL["blue"]),
        (f"3rd ctrl: dim {inj['ctrl_30_dims_top5'][2]['dim']}", inj["ctrl_30_dims_top5"][2]["mean_pp_shift"], PAL["blue"]),
        ("Mean of 30 ctrl dims", inj["ctrl_30_dims_mean_pp_shift"], PAL["muted"]),
        ("Remove dim 48 from members", inj["remove_dim48_from_members_mean_pp_shift"], PAL["teal"]),
    ]
    ax0 = 335
    scale_a = 15.5  # px per pp
    parts.append(f'<line x1="{ax0}" y1="126" x2="{ax0}" y2="310" stroke="{PAL["axis"]}" stroke-width="1.2"/>')
    for tv in [-10, -5, 0, 5, 10]:
        tx = ax0 + tv * scale_a
        parts.append(f'<line x1="{tx:.1f}" y1="126" x2="{tx:.1f}" y2="310" stroke="{PAL["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="324" font-size="9.5" text-anchor="middle" fill="{PAL["muted"]}">{tv:+d} pp</text>')
    for i, (lbl, val, col) in enumerate(bars_a):
        yy = 136 + i * 28
        parts.append(f'<text x="172" y="{yy + 12}" font-size="10.2" text-anchor="end" fill="{PAL["text"]}">{html.escape(lbl)}</text>')
        bx = ax0 if val >= 0 else ax0 + val * scale_a
        bw = max(2.0, abs(val) * scale_a)
        parts.append(f'<rect x="{bx:.1f}" y="{yy + 1}" width="{bw:.1f}" height="15" rx="2.5" fill="{col}"/>')
        tx_lbl = (ax0 + bw + 5) if val >= 0 else (ax0 - bw - 5)
        anc = "start" if val >= 0 else "end"
        parts.append(f'<text x="{tx_lbl:.1f}" y="{yy + 12}" font-size="9.5" font-weight="600" text-anchor="{anc}" fill="{col}">{val:+.2f} pp</text>')
    parts.append(f'<text x="46" y="350" font-size="10" fill="{PAL["slate"]}">Path split: input-only punct-after-d48 ΔNLL = +0.237 vs output-only = -0.012.</text>')
    parts.append(f'<text x="46" y="366" font-size="10" fill="{PAL["slate"]}">Pre-punct rate: 45.6% vs 27.1% (Gen, p=0.0003) &amp; 21.7% vs 17.2% (Classical, p=0.033).</text>')
    parts.append(f'<text x="46" y="381" font-size="10" fill="{PAL["slate"]}">Independent of L0H0→L1H0 self-repair (C_A: 0.244 → 0.242 when dim 48 removed).</text>')

    # ---------------- PANEL B (Top Right): Probe 2 — 債 in dim 44 counterfactual ----------------
    parts.append(f'<rect x="548" y="70" width="504" height="320" rx="8" fill="{PAL["panel"]}" stroke="{PAL["grid"]}"/>')
    parts.append(f'<text x="566" y="94" font-size="13.5" font-weight="600" fill="{PAL["text"]}">B. Probe 2: Counterfactual Removal of 債 From dim 44 (Warmth/Joy)</text>')
    parts.append(f'<text x="566" y="111" font-size="10.5" fill="{PAL["muted"]}">Ratio P(債 | no dim 44) / P(債 | intact): drops 51–82% after wine/joy cues, rises after commerce</text>')

    warm = p2["debt_in_dim44_counterfactual"]["p_debt_after_warm_contexts"][:6]
    comm = p2["debt_in_dim44_counterfactual"]["p_debt_after_commerce_contexts"][:5]
    items_b = [(x["prompt"], x["ratio_no44_over_intact"], PAL["rose"]) for x in warm] + [(x["prompt"], x["ratio_no44_over_intact"], PAL["teal"]) for x in comm]
    bx0, bw_tot = 640, 385
    # Log2 ratio from -2.6 to +1.2 (0 = 1.0x)
    import math
    def x_rat(r):
        lr = math.log2(max(r, 0.12))
        return bx0 + (lr + 2.8) / 4.0 * bw_tot
    x1 = x_rat(1.0)
    parts.append(f'<line x1="{x1:.1f}" y1="124" x2="{x1:.1f}" y2="338" stroke="{PAL["axis"]}" stroke-width="1.3"/>')
    for rv in [0.25, 0.5, 1.0, 1.5, 2.0]:
        tx = x_rat(rv)
        parts.append(f'<line x1="{tx:.1f}" y1="124" x2="{tx:.1f}" y2="338" stroke="{PAL["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="352" font-size="9.5" text-anchor="middle" fill="{PAL["muted"]}">{rv:g}×</text>')
    for i, (pr, rat, col) in enumerate(items_b):
        yy = 128 + i * 19
        parts.append(f'<text x="{bx0 - 8}" y="{yy + 11}" font-size="10.5" text-anchor="end" fill="{PAL["text"]}">{html.escape(pr)}</text>')
        xr = x_rat(rat)
        x_start = min(x1, xr)
        parts.append(f'<rect x="{x_start:.1f}" y="{yy + 2}" width="{abs(xr - x1):.1f}" height="11" rx="2" fill="{col}"/>')
        anc = "end" if rat < 1.0 else "start"
        off = -4 if rat < 1.0 else 4
        parts.append(f'<text x="{xr + off:.1f}" y="{yy + 11}" font-size="9" font-weight="600" text-anchor="{anc}" fill="{col}">{rat:.2f}×</text>')
    parts.append(f'<rect x="570" y="366" width="10" height="8" fill="{PAL["rose"]}"/><text x="584" y="374" font-size="10" fill="{PAL["text"]}">Warmth/Wine/Joy cues (all drop 51–82%)</text>')
    parts.append(f'<rect x="810" y="366" width="10" height="8" fill="{PAL["teal"]}"/><text x="824" y="374" font-size="10" fill="{PAL["text"]}">Commerce cues (rise up to 1.82×)</text>')

    # ---------------- PANEL C (Bottom Left): Probe 3 — L1H1 Split-Key Circuit Role ----------------
    parts.append(f'<rect x="28" y="406" width="504" height="330" rx="8" fill="{PAL["panel"]}" stroke="{PAL["grid"]}"/>')
    parts.append(f'<text x="46" y="430" font-size="13.5" font-weight="600" fill="{PAL["text"]}">C. Probe 3: L1H1 Is a Split-Key Clause-Opening &amp; Repeat Head</text>')
    parts.append(f'<text x="46" y="447" font-size="10.5" fill="{PAL["muted"]}">ΔNLL when disabling L1H1 split-key shift alone (positive = shift helps that token class)</text>')

    g3 = p3["generated_200"]["stratified_ablations"]
    c3 = p3["classical_200"]["stratified_ablations"]
    cls_list = [
        ("6_clause_opening_nonrep", "Clause openings (non-rep)"),
        ("4_bigram_induction_repeat", "Bigram repeats (A B..A→B)"),
        ("5_other_content_repeat_d>=2", "Content repeats (d ≥ 2)"),
        ("7_clause_ending_nonrep", "Clause endings (non-rep)"),
        ("8_mid_clause_nonrep", "Mid-clause (non-rep)"),
        ("1_punctuation", "Punctuation (。，？！)"),
    ]
    cx0 = 265
    sc_c = 780.0  # px per nat
    parts.append(f'<line x1="{cx0}" y1="464" x2="{cx0}" y2="672" stroke="{PAL["axis"]}" stroke-width="1.2"/>')
    for tv in [-0.05, 0.0, 0.1, 0.2, 0.3]:
        tx = cx0 + tv * sc_c
        parts.append(f'<line x1="{tx:.1f}" y1="464" x2="{tx:.1f}" y2="672" stroke="{PAL["grid"]}" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="686" font-size="9.5" text-anchor="middle" fill="{PAL["muted"]}">{tv:+.2f}</text>')
    for i, (ck, clbl) in enumerate(cls_list):
        yy = 472 + i * 33
        parts.append(f'<text x="208" y="{yy + 14}" font-size="10.2" text-anchor="end" fill="{PAL["text"]}">{html.escape(clbl)}</text>')
        for off, src, col in [(0, g3, PAL["indigo"]), (11, c3, PAL["orange"])]:
            val = src[ck]["delta_no_shift"]
            bx = cx0 if val >= 0 else cx0 + val * sc_c
            bw = max(1.5, abs(val) * sc_c)
            parts.append(f'<rect x="{bx:.1f}" y="{yy + off}" width="{bw:.1f}" height="9.5" rx="2" fill="{col}"/>')
            if abs(val) > 0.025:
                txl = cx0 + bw + 4 if val >= 0 else cx0 - bw - 4
                anc = "start" if val >= 0 else "end"
                parts.append(f'<text x="{txl:.1f}" y="{yy + off + 8.5}" font-size="8.5" font-weight="600" text-anchor="{anc}" fill="{col}">{val:+.3f}</text>')
    parts.append(f'<rect x="52" y="704" width="10" height="8" fill="{PAL["indigo"]}"/><text x="66" y="712" font-size="10" fill="{PAL["text"]}">Generated-200 (L1H1 no-shift ΔNLL)</text>')
    parts.append(f'<rect x="278" y="704" width="10" height="8" fill="{PAL["orange"]}"/><text x="292" y="712" font-size="10" fill="{PAL["text"]}">Classical-200 (L1H1 no-shift ΔNLL)</text>')
    parts.append(f'<text x="46" y="728" font-size="9.5" fill="{PAL["muted"]}">Note: On clause openings, zeroing shifted :64 costs +0.036/+0.053 vs unshifted 64: -0.002/-0.000.</text>')

    # ---------------- PANEL D (Bottom Right): Probe 4 — Clause Meter Kills Self-Repair at 0% <unk>! ----------------
    parts.append(f'<rect x="548" y="406" width="504" height="330" rx="8" fill="{PAL["panel"]}" stroke="{PAL["grid"]}"/>')
    parts.append(f'<text x="566" y="430" font-size="13.5" font-weight="600" fill="{PAL["text"]}">D. Probe 4: Clause Length (Not &lt;unk&gt;) Kills L0H0→L1H0 Self-Repair</text>')
    parts.append(f'<text x="566" y="447" font-size="10.5" fill="{PAL["muted"]}">Zero-&lt;unk&gt; Daughter text re-punctuated to 2/3/4/5/7-char clauses vs 40–100% &lt;unk&gt; corruption</text>')

    m4 = p4["exp4D_clause_meter_surgery_zero_oov"]
    u4 = p4["exp4C_unk_placement_geometry"]
    dx0, dy0, dw, dh = 612, 470, 412, 185
    # Plot AUROC lift across clause length 2, 3, 4, 5, 7 (zero <unk>, gen_ref) + overlay <unk> controls on right!
    y_min, y_max = -0.06, 0.11
    def dy(v):
        return dy0 + dh - (v - y_min) / (y_max - y_min) * dh
    for tv in [-0.05, 0.0, 0.05, 0.10]:
        yy = dy(tv)
        parts.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx0 + dw}" y2="{yy:.1f}" stroke="{PAL["grid"]}"/>')
        parts.append(f'<text x="{dx0 - 6}" y="{yy + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="{PAL["muted"]}">{tv:+.2f}</text>')
    parts.append(f'<line x1="{dx0}" y1="{dy(0.0):.1f}" x2="{dx0 + dw}" y2="{dy(0.0):.1f}" stroke="{PAL["axis"]}" stroke-width="1.2"/>')

    # Curve 1: Zero-<unk> clause length 2,3,4,5,7 (gen_ref)
    clens = [2, 3, 4, 5, 7]
    xs_m = [dx0 + (c - 1.5) / 6.2 * (dw * 0.68) for c in clens]
    pts_g = []
    pts_m = []
    for c, xx in zip(clens, xs_m):
        vg = m4[f"meter_{c}char_with_gen_ref"]["auroc_lift"]
        vm = m4[f"meter_{c}char_with_phase_jittered_ref"]["auroc_lift"]
        pts_g.append(f"{xx:.1f},{dy(vg):.1f}")
        pts_m.append(f"{xx:.1f},{dy(vm):.1f}")
        parts.append(f'<circle cx="{xx:.1f}" cy="{dy(vg):.1f}" r="4.5" fill="{PAL["rose"]}"/>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{dy(vm):.1f}" r="3.5" fill="{PAL["teal"]}"/>')
        parts.append(f'<text x="{xx:.1f}" y="{dy(vg) + (-9 if vg >= 0 else 14):.1f}" font-size="9" font-weight="600" text-anchor="middle" fill="{PAL["rose"]}">{vg:+.3f}</text>')
        lbl_c = f"{c}-ch" + (" (Tang)" if c in (5, 7) else "")
        parts.append(f'<text x="{xx:.1f}" y="{dy0 + dh + 15}" font-size="9" text-anchor="middle" fill="{PAL["text"]}">{lbl_c}</text>')
    parts.append(f'<polyline points="{" ".join(pts_g)}" fill="none" stroke="{PAL["rose"]}" stroke-width="2.3"/>')
    parts.append(f'<polyline points="{" ".join(pts_m)}" fill="none" stroke="{PAL["teal"]}" stroke-width="1.8" stroke-dasharray="4,3"/>')

    # Right sub-area inside Panel D: <unk> controls (still POSITIVE!)
    sep_x = dx0 + dw * 0.72
    parts.append(f'<line x1="{sep_x:.1f}" y1="{dy0}" x2="{sep_x:.1f}" y2="{dy0 + dh}" stroke="{PAL["grid"]}" stroke-dasharray="4,3"/>')
    unk_pts = [
        ("40% unif", u4["uniform_40pct"]["auroc_lift"]),
        ("40% d=1", u4["pre_punct_only_40pct"]["auroc_lift"]),
        ("100% d=1", u4["pre_punct_only_100pct"]["auroc_lift"]),
    ]
    for i, (ulbl, uv) in enumerate(unk_pts):
        ux = sep_x + 22 + i * 36
        uy = dy(uv)
        y0z = dy(0.0)
        parts.append(f'<rect x="{ux - 10:.1f}" y="{min(uy, y0z):.1f}" width="20" height="{abs(y0z - uy):.1f}" rx="2" fill="{PAL["blue"]}"/>')
        parts.append(f'<text x="{ux:.1f}" y="{uy - 5:.1f}" font-size="8.5" font-weight="600" text-anchor="middle" fill="{PAL["blue"]}">{uv:+.3f}</text>')
        parts.append(f'<text x="{ux:.1f}" y="{dy0 + dh + 15}" font-size="8.2" text-anchor="middle" fill="{PAL["muted"]}">{ulbl}</text>')
    parts.append(f'<text x="{sep_x + 56:.1f}" y="{dy0 + 12}" font-size="9" font-weight="600" text-anchor="middle" fill="{PAL["blue"]}">&lt;unk&gt; Controls</text>')
    parts.append(f'<text x="{dx0 - 42}" y="{dy0 + dh/2:.1f}" font-size="10" text-anchor="middle" transform="rotate(-90 {dx0 - 42} {dy0 + dh/2:.1f})" fill="{PAL["muted"]}">Punct AUROC Lift</text>')
    parts.append(f'<line x1="566" y1="696" x2="584" y2="696" stroke="{PAL["rose"]}" stroke-width="2.3"/><text x="589" y="700" font-size="9.5" fill="{PAL["text"]}">Zero-&lt;unk&gt; clause meter (gen ref): flips negative at 4–7 chars!</text>')
    parts.append(f'<line x1="566" y1="712" x2="584" y2="712" stroke="{PAL["teal"]}" stroke-width="1.8" stroke-dasharray="4,3"/><text x="589" y="716" font-size="9.5" fill="{PAL["text"]}">Zero-&lt;unk&gt; matched ref: d=1 shift vanishes (+0.45–1.43 pp)</text>')
    parts.append(f'<text x="566" y="730" font-size="9.5" fill="{PAL["muted"]}">High- vs low-rep gen poems identical (AUROC +0.0255 vs +0.0214).</text>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, \'Noto Sans CJK TC\', sans-serif; background:{PAL["bg"]};">\n'
        f"<title>Figure 7: Phase 2 Deep Probes</title>\n"
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{PAL["bg"]}"/>\n'
        + "\n".join(parts) + "\n</svg>\n"
    )
    (FIG / "fig07_phase2_deep_probes.svg").write_text(svg, encoding="utf-8")

    # Append Figure 7 to figures/index.html if not already present
    idx_path = FIG / "index.html"
    idx_html = idx_path.read_text(encoding="utf-8")
    if "fig07_phase2_deep_probes.svg" not in idx_html:
        card = '<section class="card"><h2>Figure 7: Phase 2 Deep Mechanistic Probes — dim 48, 債/dim 44, L1H1, and OOD Self-Repair</h2><img src="fig07_phase2_deep_probes.svg" alt="Figure 7"/></section>\n</body>'
        idx_html = idx_html.replace("</body>", card)
        idx_path.write_text(idx_html, encoding="utf-8")
    print(f"[Figure 7] Generated {FIG / 'fig07_phase2_deep_probes.svg'} and updated index.html")


if __name__ == "__main__":
    main()
