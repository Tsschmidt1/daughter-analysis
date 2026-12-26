#!/usr/bin/env python3
"""Update Figures 3, 9, 12 with peer-review statistical hardening and generate Figures 13–15 (Experiments A–D)."""
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"

p2 = json.loads((RES / "phase2_results.json").read_text(encoding="utf8"))
p5 = json.loads((RES / "phase5_results.json").read_text(encoding="utf8"))
p6a = json.loads((RES / "phase6a_stats_patching_shapley.json").read_text(encoding="utf8"))
p6b = json.loads((RES / "phase6b_experiments_abc.json").read_text(encoding="utf8"))
p6c = json.loads((RES / "phase6c_cdn_and_external_corpus.json").read_text(encoding="utf8"))

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
BLUE = "#1d4ed8"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
PINK = "#be185d"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT = "#e2e8f0"
BG = "#ffffff"
PANEL = "#f8fafc"

def esc(s): return html.escape(str(s), quote=True)

def svg_wrap(w, h, body, title=""):
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        f'<title>{esc(title)}</title>\n'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n'
        f'{body}\n</svg>\n'
    )

def header(w, fig_num, title, subtitle):
    return (
        f'<text x="28" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.8">FIGURE {fig_num}</text>\n'
        f'<text x="28" y="52" font-size="18" font-weight="700" fill="#0f172a">{esc(title)}</text>\n'
        f'<text x="28" y="70" font-size="11.5" fill="{MUTED}">{esc(subtitle)}</text>\n'
        f'<line x1="28" y1="80" x2="{w-28}" y2="80" stroke="{LIGHT}" stroke-width="1"/>\n'
    )

def div_color(val, vmin, vmax):
    if val >= 0:
        t = min(1.0, val / max(vmax, 1e-9))
        r, g, b = int(255 - t * 70), int(255 - t * 227), int(255 - t * 227)
    else:
        t = min(1.0, abs(val) / max(abs(vmin), 1e-9))
        r, g, b = int(255 - t * 226), int(255 - t * 177), int(255 - t * 39)
    return f"rgb({r},{g},{b})"

def text_on(rgb_str):
    nums = [int(x) for x in rgb_str[4:-1].split(",")]
    return "#ffffff" if (0.299 * nums[0] + 0.587 * nums[1] + 0.114 * nums[2]) < 145 else "#0f172a"

# ------------------------------------------------------------------------------
# UPDATE FIG 3: Remove invalid binomial p-value; state cautious descriptive finding
# ------------------------------------------------------------------------------
def update_fig03():
    w, h = 980, 460
    b = [header(w, 3, "Normalized Bias Distribution & Candidate Minimal Integer Count Profile",
                "Consistent within 1 float32 ULP with minimal coprime integer sum N = 57,714 (normalized softmax(bias) is scale-invariant)")]
    toks = sorted(p2["per_token_table"], key=lambda x: x["count"], reverse=True)
    px, py, pw, ph = 72, 108, 450, 290
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Rank-Frequency Distribution (Log-Log)</text>')
    def lx(rank): return px + (math.log10(rank) / math.log10(384)) * pw
    def ly(cnt): return py + ph - (math.log10(max(cnt, 1)) / math.log10(10000)) * ph
    for r in [1, 2, 5, 10, 20, 50, 100, 200, 384]:
        gx = lx(r)
        b.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{r}</text>')
    for c in [1, 10, 100, 1000, 10000]:
        gy = ly(c)
        b.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{px-8}" y="{gy+3:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{c:,}</text>')
    pts = " ".join(f"{lx(i+1):.1f},{ly(t['count']):.1f}" for i, t in enumerate(toks))
    b.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    for i, t in enumerate(toks):
        if i in (0, 1, 2, 5, 19, 99, 382):
            cx, cy = lx(i + 1), ly(t["count"])
            col = ORANGE if t["char"] in {"。", "＊", "~", "，", "\n"} else BLUE
            b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1"/>')
            lbl = f"{t['char']} ({t['count']:,})" if t["char"] != "\n" else f"\\n ({t['count']:,})"
            dx = 8 if i < 300 else -48
            dy = -8 if i in (0, 2, 19, 99) else 15
            if i == 1: dx, dy = -48, 16
            if i == 382: dx, dy = -48, -10
            b.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="9.5" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
    b.append(f'<text x="{px+pw/2}" y="{py+ph+34}" text-anchor="middle" font-size="10.5" fill="{SLATE}">Frequency Rank (1 to 384, log10 scale)</text>')
    b.append(f'<text x="20" y="{py+ph/2}" text-anchor="middle" font-size="10.5" fill="{SLATE}" transform="rotate(-90 20 {py+ph/2})">Minimal-Scale Integer Count (log10)</text>')

    rx, ry, rw = 575, 108, 375
    b.append(f'<text x="{rx}" y="{ry-10}" font-size="11.5" font-weight="700" fill="#0f172a">Top 10 Tokens &amp; Descriptive Lexicon Profile</text>')
    top10 = toks[:10]
    max_c = top10[0]["count"]
    for i, t in enumerate(top10):
        y = ry + i * 20
        ch_lbl = "\\n" if t["char"] == "\n" else t["char"]
        is_sp = t["char"] in {"。", "＊", "~", "，", "\n", " ", "？", "！"}
        col = ORANGE if is_sp else TEAL
        bw_i = 215 * (t["count"] / max_c)
        b.append(f'<text x="{rx+48}" y="{y+12}" text-anchor="end" font-size="10" font-weight="600" fill="#0f172a">{esc(ch_lbl)} {esc(t["en"][:8])}</text>')
        b.append(f'<rect x="{rx+56}" y="{y+2}" width="{bw_i:.1f}" height="13" rx="2" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{rx+56+bw_i+6:.1f}" y="{y+12}" font-size="9.5" fill="{SLATE}">{t["count"]:,} ({100*t["norm_freq"]:.1f}%)</text>')

    dy = ry + 216
    b.append(f'<rect x="{rx}" y="{dy}" width="{rw}" height="106" rx="6" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>')
    b.append(f'<text x="{rx+12}" y="{dy+19}" font-size="10.5" font-weight="700" fill="#0f172a">Descriptive Lexicon &amp; Pronoun Profile (No Null Test)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+37}" font-size="9.8" fill="#0f172a">Pronouns: 我 (3,568) · 你 (2,696) · 妳 (235) · 她 (91) vs 他 (14)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+53}" font-size="9.8" fill="{BLUE}" font-weight="600">  Descriptive 她/他 ratio = 6.50x (no equal-prior test assumed)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+70}" font-size="9.5" fill="#0f172a">Female/diminutive: 兒(544, mostly erhua), 娘(43), 女(34), 姊(20), 妹/姐</text>')
    b.append(f'<text x="{rx+12}" y="{dy+86}" font-size="9.5" fill="#0f172a">Modern male kinship (父爸兄哥弟男夫叔伯公爺): 0/11 (君/侯/子 present)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+100}" font-size="8.2" fill="{MUTED}">Laplace +1 (c-1): ~ = 1,689 &amp; 57,330 raw (~162.9 KB), matching CDN 1,689 excerpts / 163 KB.</text>')
    (FIG / "fig03_frequency_distribution.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 3: Bias Distribution"), encoding="utf8")

# ------------------------------------------------------------------------------
# UPDATE FIG 9: Exact Shapley with 1,000x Bootstrap 95% CIs + Sign Reversals
# ------------------------------------------------------------------------------
def update_fig09():
    w, h = 1060, 510
    b = [header(w, 9, "Exhaustive 2^7 = 128 Lattice: Exact Shapley 95% CIs, Baseline Sign Reversals & Interactions",
                "1,000x poem-level bootstrap CIs | Efficiency identity max err = 1.78e-15 | L1H0 drops to ~0 & L1H1 flips sign across baselines")]
    comps = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]
    sh_z = p6a["problem5_shapley_zero_ci"]["shapley_with_ci"]
    sh_m = p6a["problem5_shapley_mean_ci"]["shapley_with_ci"]

    # Left: Punctuation Shapley Mean vs Zero WITH 95% CIs (highlighting sign reversals!)
    lx, ly, lw, lh = 82, 130, 410, 304
    b.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{lx+lw/2}" y="{ly-12}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Punctuation Exact Shapley (95% CIs): Mean vs. Zero</text>')
    vmin, vmax = -0.14, 0.52
    def sx(v): return lx + (v - vmin) / (vmax - vmin) * lw
    xz = sx(0.0)
    b.append(f'<line x1="{xz:.1f}" y1="{ly}" x2="{xz:.1f}" y2="{ly+lh}" stroke="#475569" stroke-width="1.2"/>')
    for tick in [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        gx = sx(tick)
        b.append(f'<line x1="{gx:.1f}" y1="{ly}" x2="{gx:.1f}" y2="{ly+lh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="9" fill="{MUTED}">{tick:+.1f}</text>')

    row_h = (lh - 28) / len(comps)
    for i, c in enumerate(comps):
        yt = ly + 26 + i * row_h
        is_rev = c in ("L1H0", "L1H1")
        if is_rev:
            b.append(f'<rect x="{lx+2}" y="{yt-3}" width="{lw-4}" height="{row_h-2:.1f}" rx="4" fill="#fef3c7" opacity="0.55"/>')
        b.append(f'<text x="{lx-8}" y="{yt+17}" text-anchor="end" font-size="10.2" font-weight="700" fill="{"#b45309" if is_rev else "#0f172a"}">{esc(c)}</text>')
        for d_src, col, dy_b in [(sh_m["punct_neg_nll"][c], BLUE, 2), (sh_z["punct_neg_nll"][c], ORANGE, 16)]:
            pt, lo, hi = d_src["point"], d_src["ci95_lo"], d_src["ci95_hi"]
            x0, x1 = min(xz, sx(pt)), max(xz, sx(pt))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.5, x1-x0):.1f}" height="11" rx="2" fill="{col}" opacity="0.88"/>')
            b.append(f'<line x1="{sx(lo):.1f}" y1="{yt+dy_b+5.5}" x2="{sx(hi):.1f}" y2="{yt+dy_b+5.5}" stroke="#0f172a" stroke-width="1.6"/>')
            tx = sx(hi) + 4 if pt >= 0 else sx(lo) - 4
            anc = "start" if pt >= 0 else "end"
            b.append(f'<text x="{tx:.1f}" y="{yt+dy_b+9}" text-anchor="{anc}" font-size="8.2" font-weight="600" fill="#0f172a">{pt:+.3f}</text>')

    b.append(f'<rect x="{lx+175}" y="{ly+6}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{lx+188}" y="{ly+14}" font-size="8.8" fill="#0f172a">Mean Baseline (95% CI)</text>')
    b.append(f'<rect x="{lx+300}" y="{ly+6}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{lx+313}" y="{ly+14}" font-size="8.8" fill="#0f172a">Zero Baseline</text>')
    b.append(f'<text x="{lx+lw/2}" y="{ly+lh+33}" text-anchor="middle" font-size="10" fill="{SLATE}">Exact Shapley Value (nats; yellow = sign reversal across baselines)</text>')

    # Right: Pairwise Interaction Matrix (Mean Baseline)
    mx, my, cell = 585, 134, 46
    b.append(f'<text x="{mx+3.5*cell}" y="{my-24}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exact Pairwise Shapley Interaction Matrix (Mean Baseline)</text>')
    b.append(f'<text x="{mx+3.5*cell}" y="{my-9}" text-anchor="middle" font-size="9.3" fill="{MUTED}">Upper: Punctuation · Lower: Poem NLL (Blue = Redundancy, Red = Synergy)</text>')
    im_poem = p5["5_4_exhaustive_128_mean_baseline"]["exact_pairwise_interactions"]["poem_neg_nll"]
    im_punct = p5["5_4_exhaustive_128_mean_baseline"]["exact_pairwise_interactions"]["punct_neg_nll"]
    for i, ci in enumerate(comps):
        b.append(f'<text x="{mx-8}" y="{my+i*cell+27}" text-anchor="end" font-size="9.8" font-weight="700" fill="#0f172a">{esc(ci)}</text>')
        b.append(f'<text x="{mx+i*cell+cell/2}" y="{my+7*cell+16}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">{esc(ci)}</text>')
        for j, cj in enumerate(comps):
            if i == j:
                b.append(f'<rect x="{mx+j*cell}" y="{my+i*cell}" width="{cell-2}" height="{cell-2}" rx="3" fill="#e2e8f0"/>')
                b.append(f'<text x="{mx+j*cell+cell/2-1}" y="{my+i*cell+26}" text-anchor="middle" font-size="9" fill="{MUTED}">—</text>')
            elif j > i:
                v = im_punct[ci][cj]
                fill = div_color(v, -0.40, 0.20)
                b.append(f'<rect x="{mx+j*cell}" y="{my+i*cell}" width="{cell-2}" height="{cell-2}" rx="3" fill="{fill}" stroke="#fff"/>')
                b.append(f'<text x="{mx+j*cell+cell/2-1}" y="{my+i*cell+26}" text-anchor="middle" font-size="9.2" font-weight="600" fill="{text_on(fill)}">{v:+.2f}</text>')
            else:
                v = im_poem[ci][cj]
                fill = div_color(v, -0.12, 0.08)
                b.append(f'<rect x="{mx+j*cell}" y="{my+i*cell}" width="{cell-2}" height="{cell-2}" rx="3" fill="{fill}" stroke="#fff"/>')
                b.append(f'<text x="{mx+j*cell+cell/2-1}" y="{my+i*cell+26}" text-anchor="middle" font-size="9.2" font-weight="600" fill="{text_on(fill)}">{v:+.2f}</text>')

    b.append(f'<text x="32" y="{h-14}" font-size="9.5" fill="{SLATE}">L0H0+L1H0 punct interaction = -0.401 [-0.428, -0.374]; L0H0+L0MLP = +0.168 [+0.152, +0.184]. Efficiency err &lt;= 1.78e-15 across all games.</text>')
    (FIG / "fig09_lattice_interactions.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 9: Lattice & CIs"), encoding="utf8")

# ------------------------------------------------------------------------------
# UPDATE FIG 8: Phase 6A Unnormalized All-Pairs Activation Patching (BH-FDR q)
# ------------------------------------------------------------------------------
def update_fig08():
    w, h = 1040, 495
    b = [header(w, 8, "Causal Activation Patching Across 7 Categories (Unnormalized All-Pairs Δlog P, BH-FDR)",
                "Clean->Corrupt forward recovery (left) vs. Corrupt->Clean reverse disruption (right) in nats | * = BH-FDR q < 0.001 vs unrelated control")]
    cats = [
        ("punctuation", "Punctuation (n=400)"),
        ("reduplication", "Reduplication (n=400)"),
        ("idiom_completion", "Idiom Compl. (n=400)"),
        ("pronoun_selection", "Pronoun Sel. (n=400)"),
        ("semantic_assoc", "Semantic Assoc. (n=400)"),
        ("refrain_continuation", "Refrain Cont. (n=400)"),
        ("order_sensitivity", "Order Sensit. (n=200*)"),
    ]
    comps = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]
    patch = p6a["problem4_patching_sensitivity"]

    def draw_grid(gx, gy, title, field_key, vmax):
        cw, ch = 55, 40
        out = [f'<text x="{gx+3.5*cw}" y="{gy-22}" text-anchor="middle" font-size="11.3" font-weight="700" fill="#0f172a">{esc(title)}</text>']
        for j, comp in enumerate(comps):
            out.append(f'<text x="{gx+j*cw+cw/2}" y="{gy-6}" text-anchor="middle" font-size="9.4" font-weight="700" fill="{SLATE}">{esc(comp)}</text>')
        for i, (ck, clbl) in enumerate(cats):
            if gx < 300:
                out.append(f'<text x="{gx-10}" y="{gy+i*ch+24}" text-anchor="end" font-size="9.6" font-weight="600" fill="#0f172a">{esc(clbl)}</text>')
            for j, comp in enumerate(comps):
                cd = patch[ck]["unnormalized_all400"][comp]
                v = cd[field_key]["mean"]
                q = cd["q_bh_fdr"]
                star = "*" if (field_key == "fwd_delta_logp_all400" and q < 0.001 and v > 0.05) else ""
                fill = div_color(v, -0.5, vmax)
                out.append(f'<rect x="{gx+j*cw}" y="{gy+i*ch}" width="{cw-3}" height="{ch-3}" rx="4" fill="{fill}" stroke="#fff" stroke-width="1"/>')
                out.append(f'<text x="{gx+j*cw+cw/2-1.5}" y="{gy+i*ch+23}" text-anchor="middle" font-size="9.1" font-weight="600" fill="{text_on(fill)}">{v:+.2f}{star}</text>')
        return "".join(out)

    b.append(draw_grid(182, 130, "Forward Patching Δlog P (Clean -> Corrupt)", "fwd_delta_logp_all400", 1.60))
    b.append(draw_grid(612, 130, "Reverse Disruption Δlog P (Corrupt -> Clean)", "rev_delta_logp_all400", 2.50))

    b.append(f'<text x="32" y="{h-34}" font-size="9.4" fill="{SLATE}"><tspan font-weight="700">Post-Audit Patching Summary (nats):</tspan> L0MLP leads Punct (+0.61*), Pronoun (+1.60*), Idiom (+1.07*), Sem (+0.78*); L0H1 leads Redup (+0.91*);</text>')
    b.append(f'<text x="32" y="{h-17}" font-size="9.4" fill="{MUTED}">*Order Sensitivity uses n=200 unique confound-free real-poem permutations (fixed last token): L0H0 leads (+0.24*), ahead of L0MLP (+0.14*) and L1H0 (+0.08*). Pointer leads rev Refrain (+2.47).</text>')
    (FIG / "fig08_activation_patching.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 8: Activation Patching (All-Pairs)"), encoding="utf8")

# ------------------------------------------------------------------------------
# FIGURE 13: Experiment A — Isolating Split-Key Induction (2x2 + Per-Head)
# ------------------------------------------------------------------------------
def make_fig13():
    w, h = 1040, 470
    b = [header(w, 13, "Experiment A: Isolating Split-Key Induction (Transformer vs. Pointer & Per-Head Ablations)",
                "Disabling Pointer split-key shift alone collapses repetition (+1.93 nats) & bigram copy lift (27.7x -> 3.8x); transformer shift leaves repetition intact")]
    ea = p6b["experiment_A_split_key_isolation"]
    order = [
        ("baseline", "Baseline (All ON)", SLATE),
        ("A_no_tfm_shift", "A: No Tfm Shift (Ptr ON)", TEAL),
        ("B_no_ptr_shift", "B: No Ptr Shift (Tfm ON)", PINK),
        ("C_no_both_shift", "C: No Shift Anywhere", RED),
        ("head_no_L0H0", "No Shift: L0H0 only", BLUE),
        ("head_no_L0H1", "No Shift: L0H1 only", BLUE),
        ("head_no_L1H0", "No Shift: L1H0 only", BLUE),
        ("head_no_L1H1", "No Shift: L1H1 only", BLUE),
    ]

    # Left: Repetition NLL & Poem NLL
    lx, ly, lw, lh = 178, 114, 385, 295
    b.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{lx+lw/2}" y="{ly-10}" text-anchor="middle" font-size="11.1" font-weight="700" fill="#0f172a">Rep NLL (6-char x 2-rep) vs. Poem NLL (nats)</text>')
    vmax = 5.0
    for tick in [0, 1, 2, 3, 4, 5]:
        gx = lx + tick / vmax * lw
        b.append(f'<line x1="{gx:.1f}" y1="{ly}" x2="{gx:.1f}" y2="{ly+lh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="9" fill="{MUTED}">{tick}.0</text>')
    rh = lh / len(order)
    for i, (k, lbl, col) in enumerate(order):
        yt = ly + i * rh + 5
        rn, pn = ea[k]["rep_nll_mean"], ea[k]["poem_nll_mean"]
        b.append(f'<text x="{lx-8}" y="{yt+17}" text-anchor="end" font-size="9.3" font-weight="{"700" if k in ("A_no_tfm_shift","B_no_ptr_shift") else "500"}" fill="#0f172a">{esc(lbl)}</text>')
        b.append(f'<rect x="{lx}" y="{yt}" width="{rn/vmax*lw:.1f}" height="12" rx="2" fill="{ORANGE}" opacity="0.9"/>')
        b.append(f'<text x="{lx+rn/vmax*lw+4:.1f}" y="{yt+10}" font-size="8.5" font-weight="600" fill="#b45309">{rn:.2f}</text>')
        b.append(f'<rect x="{lx}" y="{yt+14}" width="{pn/vmax*lw:.1f}" height="10" rx="2" fill="{BLUE}" opacity="0.82"/>')
        b.append(f'<text x="{lx+pn/vmax*lw+4:.1f}" y="{yt+22}" font-size="8.3" fill="{BLUE}">{pn:.2f}</text>')
    b.append(f'<rect x="{lx+245}" y="{ly+8}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{lx+258}" y="{ly+16}" font-size="8.8" fill="#0f172a">Repetition NLL</text>')
    b.append(f'<rect x="{lx+245}" y="{ly+22}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{lx+258}" y="{ly+30}" font-size="8.8" fill="#0f172a">Held-Out Poem NLL</text>')
    b.append(f'<text x="{lx+lw/2}" y="{ly+lh+34}" text-anchor="middle" font-size="10" fill="{SLATE}">Negative Log-Likelihood (nats; lower = better)</text>')

    # Right: Bigram-Match Copy Lift across distances (d=2, 5, 16, 64) for the 2x2 configs
    rx, ry, rw, rh_p = 635, 114, 375, 295
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh_p}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-10}" text-anchor="middle" font-size="11.3" font-weight="700" fill="#0f172a">Bigram-Match Copy Lift Across Distance</text>')
    dists = [2, 5, 16, 64]
    def dx(idx): return rx + 42 + idx * 96
    def dy(v): return ry + rh_p - (v / 36.0) * rh_p
    for tick in [0, 5, 10, 20, 30]:
        gy = dy(tick)
        b.append(f'<line x1="{rx}" y1="{gy:.1f}" x2="{rx+rw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{rx-7}" y="{gy+3:.1f}" text-anchor="end" font-size="9" fill="{MUTED}">{tick}x</text>')
    for idx_d, d in enumerate(dists):
        b.append(f'<text x="{dx(idx_d)}" y="{ry+rh_p+15}" text-anchor="middle" font-size="9.5" fill="{SLATE}">d={d}</text>')
    for cfg_k, cfg_lbl, col, dash in [
        ("baseline", "Baseline (27.7x at d=2)", BLUE, ""),
        ("A_no_tfm_shift", "A: No Tfm Shift (31.7x at d=2)", TEAL, ' stroke-dasharray="5,3"'),
        ("B_no_ptr_shift", "B: No Ptr Shift (3.8x at d=2)", PINK, ""),
        ("C_no_both_shift", "C: No Both Shift (3.9x at d=2)", RED, ' stroke-dasharray="3,2"'),
    ]:
        pts = " ".join(f"{dx(i):.1f},{dy(ea[cfg_k]['bigram_copy_lifts'][f'd{d}']):.1f}" for i, d in enumerate(dists))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"{dash}/>')
        for i, d in enumerate(dists):
            v = ea[cfg_k]["bigram_copy_lifts"][f"d{d}"]
            b.append(f'<circle cx="{dx(i):.1f}" cy="{dy(v):.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="1"/>')
    for idx_l, (col, lbl) in enumerate([(BLUE, "Baseline (Ptr+Tfm ON)"), (TEAL, "A: Tfm Shift OFF, Ptr ON"), (PINK, "B: Ptr Shift OFF, Tfm ON"), (RED, "C: Both Shift OFF")]):
        ly_l = ry + 130 + idx_l * 17
        b.append(f'<line x1="{rx+165}" y1="{ly_l-3}" x2="{rx+185}" y2="{ly_l-3}" stroke="{col}" stroke-width="2.4"/>')
        b.append(f'<text x="{rx+191}" y="{ly_l}" font-size="9" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+rh_p+34}" text-anchor="middle" font-size="10" fill="{SLATE}">Distance to Repeated Bigram Source (tokens)</text>')
    b.append(f'<text x="32" y="{h-12}" font-size="9.5" fill="{MUTED}">Single-layer hardware induction originates overwhelmingly inside the Pointer head split-key shift (70.9% of poem shift gain; ~97% of repetition gain).</text>')
    (FIG / "fig13_split_key_isolation.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 13: Split-Key Isolation"), encoding="utf8")

# ------------------------------------------------------------------------------
# FIGURE 14: Experiments B & C — Conditional Punctuation Backup & L1H1 Diversity
# ------------------------------------------------------------------------------
def make_fig14():
    w, h = 1040, 470
    b = [header(w, 14, "Experiments B & C: Direct Conditional Backup (L0H0 <-> L1H0) & L1H1 Generation Diversity Test",
                "Left: Removing L1H0 hurts punctuation 2.9x–6.8x more when L0H0 is OFF | Right: L1H1 suppresses short idioms & raises entropy, but Distinct-n is baseline-dependent")]

    # Left: Experiment B across Zero, Mean, Replacement (Generated + External)
    lx, ly, lw, lh = 72, 120, 455, 285
    b.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{lx+lw/2}" y="{ly-12}" text-anchor="middle" font-size="11.3" font-weight="700" fill="#0f172a">Exp. B: Conditional Punctuation Damage of Removing L1H0</text>')
    eb = p6b["experiment_B_conditional_punct_redundancy"]
    ed2 = p6c["D2_external_conditional_punct_redundancy"]
    groups_b = [
        ("Gen: Zero", eb["zero"]["L1H0_damage_when_L0H0_ON"]["mean_nats"], eb["zero"]["L1H0_damage_when_L0H0_OFF"]["mean_nats"]),
        ("Gen: Mean", eb["mean"]["L1H0_damage_when_L0H0_ON"]["mean_nats"], eb["mean"]["L1H0_damage_when_L0H0_OFF"]["mean_nats"]),
        ("Gen: Repl.", eb["matched_replace"]["L1H0_damage_when_L0H0_ON"]["mean_nats"], eb["matched_replace"]["L1H0_damage_when_L0H0_OFF"]["mean_nats"]),
        ("Ext: Zero", ed2["zero"]["L1H0_dmg_when_L0H0_ON"], ed2["zero"]["L1H0_dmg_when_L0H0_OFF"]),
        ("Ext: Mean", ed2["mean"]["L1H0_dmg_when_L0H0_ON"], ed2["mean"]["L1H0_dmg_when_L0H0_OFF"]),
        ("Ext: Repl.", ed2["matched_replace"]["L1H0_dmg_when_L0H0_ON"], ed2["matched_replace"]["L1H0_dmg_when_L0H0_OFF"]),
    ]
    ymax_b = 0.68
    for tick in [0.0, 0.2, 0.4, 0.6]:
        gy = ly + lh - tick / ymax_b * lh
        b.append(f'<line x1="{lx}" y1="{gy:.1f}" x2="{lx+lw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{lx-7}" y="{gy+3:.1f}" text-anchor="end" font-size="9" fill="{MUTED}">+{tick:.1f}</text>')
    gw = lw / len(groups_b)
    for i, (glbl, v_on, v_off) in enumerate(groups_b):
        gx = lx + i * gw + 12
        h_on = v_on / ymax_b * lh
        h_off = v_off / ymax_b * lh
        b.append(f'<rect x="{gx:.1f}" y="{ly+lh-h_on:.1f}" width="22" height="{h_on:.1f}" rx="2" fill="{TEAL}" opacity="0.85"/>')
        b.append(f'<text x="{gx+11:.1f}" y="{ly+lh-h_on-4:.1f}" text-anchor="middle" font-size="8" font-weight="600" fill="{TEAL}">{v_on:.2f}</text>')
        b.append(f'<rect x="{gx+25:.1f}" y="{ly+lh-h_off:.1f}" width="22" height="{h_off:.1f}" rx="2" fill="{RED}" opacity="0.88"/>')
        b.append(f'<text x="{gx+36:.1f}" y="{ly+lh-h_off-4:.1f}" text-anchor="middle" font-size="8" font-weight="700" fill="#991b1b">{v_off:.2f}</text>')
        b.append(f'<text x="{gx+23:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="8.8" font-weight="600" fill="{SLATE}">{esc(glbl)}</text>')
    b.append(f'<line x1="{lx+3*gw:.1f}" y1="{ly}" x2="{lx+3*gw:.1f}" y2="{ly+lh}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>')
    b.append(f'<rect x="{lx+12}" y="{ly+10}" width="10" height="10" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{lx+26}" y="{ly+19}" font-size="8.8" fill="#0f172a">When L0H0 is ON</text>')
    b.append(f'<rect x="{lx+12}" y="{ly+24}" width="10" height="10" rx="2" fill="{RED}"/>')
    b.append(f'<text x="{lx+26}" y="{ly+33}" font-size="8.8" fill="#0f172a">When L0H0 is OFF (backup!)</text>')
    b.append(f'<text x="20" y="{ly+lh/2}" text-anchor="middle" font-size="10" fill="{SLATE}" transform="rotate(-90 20 {ly+lh/2})">Δ Punctuation NLL (nats)</text>')
    b.append(f'<text x="{lx+lw/2}" y="{ly+lh+34}" text-anchor="middle" font-size="9.8" fill="{SLATE}">Generated Poems (n=1,000, p &lt; 1e-72) | External Poetry (n=400)</text>')

    # Right: Experiment C (L1H1 matched generation, n=1,000 poems)
    rx, ry, rw, rh = 595, 120, 415, 285
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-12}" text-anchor="middle" font-size="11.3" font-weight="700" fill="#0f172a">Exp. C: Effect of Ablating L1H1 (Zero vs. Mean, n=1,000)</text>')
    ec = p6b["experiment_C_L1H1_generation_diversity"]
    dz, dm = ec["paired_diff_zero_minus_base"], ec["paired_diff_mean_minus_base"]
    id_z = ec["L1H1_zero_ablated"]["idiom_20_mean_prob"] - ec["baseline"]["idiom_20_mean_prob"]
    id_m = ec["L1H1_mean_ablated"]["idiom_20_mean_prob"] - ec["baseline"]["idiom_20_mean_prob"]
    rows_c = [
        ("20-Idiom Prob (Δ)", id_z, id_m, "Both +9–11%"),
        ("Entropy (bits/10)", dz["delta_ent"]["mean"]/10.0, dm["delta_ent"]["mean"]/10.0, "Both sig. ↓"),
        ("Distinct-1 (Δ)", dz["delta_d1"]["mean"], dm["delta_d1"]["mean"], "Zero only"),
        ("Distinct-2 (Δ)", dz["delta_d2"]["mean"], dm["delta_d2"]["mean"], "Zero only"),
        ("Distinct-3 (Δ)", dz["delta_d3"]["mean"], dm["delta_d3"]["mean"], "Zero only"),
        ("Idiom Hits/Poem (/10)", dz["delta_idiom_hits"]["mean"]/10.0, dm["delta_idiom_hits"]["mean"]/10.0, "Zero only"),
    ]
    vmin_c, vmax_c = -0.035, 0.12
    def scx(v): return rx + 115 + (v - vmin_c) / (vmax_c - vmin_c) * (rw - 185)
    xz_c = scx(0.0)
    b.append(f'<line x1="{xz_c:.1f}" y1="{ry}" x2="{xz_c:.1f}" y2="{ry+rh}" stroke="#475569" stroke-width="1.2"/>')
    rh_c = (rh - 26) / len(rows_c)
    for i, (rlbl, vz, vm, note) in enumerate(rows_c):
        yt = ry + 26 + i * rh_c
        b.append(f'<text x="{rx+108}" y="{yt+17}" text-anchor="end" font-size="9.2" font-weight="600" fill="#0f172a">{esc(rlbl)}</text>')
        for v, col, dy_b in [(vz, ORANGE, 2), (vm, BLUE, 14)]:
            x0, x1 = min(xz_c, scx(v)), max(xz_c, scx(v))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.8, x1-x0):.1f}" height="10" rx="2" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{rx+rw-6}" y="{yt+16}" text-anchor="end" font-size="8.4" font-weight="600" fill="{SLATE}">{esc(note)}</text>')
    b.append(f'<rect x="{rx+120}" y="{ry+7}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{rx+133}" y="{ry+15}" font-size="8.6" fill="#0f172a">Zero Ablation (Δ)</text>')
    b.append(f'<rect x="{rx+235}" y="{ry+7}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{rx+248}" y="{ry+15}" font-size="8.6" fill="#0f172a">Mean Ablation (Δ)</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+rh+34}" text-anchor="middle" font-size="9.8" fill="{SLATE}">L1H1 Mean Vector Drives Static Diversity Offset; Broad Claim Downgraded</text>')
    (FIG / "fig14_backup_and_l1h1.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 14: Backup & L1H1"), encoding="utf8")

# ------------------------------------------------------------------------------
# FIGURE 15: Experiment D — External Human Chinese Poetry Validation
# ------------------------------------------------------------------------------
def make_fig15():
    w, h = 1060, 470
    b = [header(w, 15, "Experiment D: External Human Chinese Poetry Validation (n=400 Poems; 10,706 In-Vocab Targets)",
                "MIT chinese-poetry (Tang native zh-Hant, Song Ci, Huajianji, Yuan Qu) | Exposes self-gen Pointer circularity while replicating backup, shift, word/desc split & rare-token copying")]

    # Panel A: Generated vs External Poem Shapley (Mean)
    ax, ay, aw, ah = 74, 118, 300, 285
    b.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">A. Overall Poem Shapley (Mean)</text>')
    comps = ["Pointer", "L0H0", "L1H0", "L0MLP", "L0H1", "L1MLP", "L1H1"]
    g_sh = p6a["problem5_shapley_mean_ci"]["shapley_with_ci"]["poem_neg_nll"]
    e_sh = p6c["D1_external_128_shapley_mean"]["ext_poem_neg_nll"]["shapley"]
    vmin_a, vmax_a = -0.06, 0.34
    def sax(v): return ax + (v - vmin_a) / (vmax_a - vmin_a) * aw
    xza = sax(0.0)
    b.append(f'<line x1="{xza:.1f}" y1="{ay}" x2="{xza:.1f}" y2="{ay+ah}" stroke="#475569" stroke-width="1"/>')
    rh_a = (ah - 24) / len(comps)
    for i, c in enumerate(comps):
        yt = ay + 24 + i * rh_a
        b.append(f'<text x="{ax-7}" y="{yt+16}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0f172a">{esc(c)}</text>')
        for val, col, dy_b in [(g_sh[c]["point"], BLUE, 2), (e_sh[c]["point"], TEAL, 14)]:
            x0, x1 = min(xza, sax(val)), max(xza, sax(val))
            b.append(f'<rect x="{x0:.1f}" y="{yt+dy_b}" width="{max(1.5, x1-x0):.1f}" height="10" rx="2" fill="{col}" opacity="0.88"/>')
            tx = x1 + 3 if val >= 0 else x0 - 3
            anc = "start" if val >= 0 else "end"
            b.append(f'<text x="{tx:.1f}" y="{yt+dy_b+8.5}" text-anchor="{anc}" font-size="7.8" fill="{SLATE}">{val:+.2f}</text>')
    b.append(f'<rect x="{ax+12}" y="{ay+6}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{ax+25}" y="{ay+14}" font-size="8.5" fill="#0f172a">Generated (NLL 2.52)</text>')
    b.append(f'<rect x="{ax+148}" y="{ay+6}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{ax+161}" y="{ay+14}" font-size="8.5" fill="#0f172a">External (NLL 4.96)</text>')
    b.append(f'<text x="{ax+aw/2}" y="{ay+ah+28}" text-anchor="middle" font-size="9.2" fill="{SLATE}">Pointer drops #1 -> #4 on external prose/verse</text>')

    # Panel B: External Punctuation Zero vs Mean + Desc vs Word split
    bx, by, bw, bh = 425, 118, 290, 285
    b.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{bx+bw/2}" y="{by-10}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">B. External Punct: Baselines &amp; Embeddings</text>')
    ep_m = p6c["D1_external_128_shapley_mean"]["ext_punct_neg_nll"]["shapley"]
    ep_z = p6c["D1_external_128_shapley_zero"]["ext_punct_neg_nll"]["shapley"]
    d4 = p6c["D4_external_descriptor_vs_word"]
    bars_b = [
        ("L1H0 (Mean)", ep_m["L1H0"]["point"], BLUE),
        ("L1H0 (Zero)", ep_z["L1H0"]["point"], ORANGE),
        ("L0MLP (Mean)", ep_m["L0MLP"]["point"], BLUE),
        ("L0MLP (Zero)", ep_z["L0MLP"]["point"], ORANGE),
        ("No Both Desc ΔPnc", d4["no_both_desc"]["delta_ext_punct_nll"], TEAL),
        ("No Both Word ΔPnc", d4["no_both_word"]["delta_ext_punct_nll"], RED),
    ]
    rh_b = (bh - 16) / len(bars_b)
    for i, (lbl, val, col) in enumerate(bars_b):
        yt = by + 12 + i * rh_b
        bw_i = max(2.0, (val / 1.35) * (bw - 125))
        b.append(f'<text x="{bx+108}" y="{yt+20}" text-anchor="end" font-size="8.7" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')
        b.append(f'<rect x="{bx+114}" y="{yt+9}" width="{bw_i:.1f}" height="15" rx="2" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{bx+118+bw_i:.1f}" y="{yt+20}" font-size="8.5" font-weight="700" fill="{SLATE}">{val:+.2f}</text>')
    b.append(f'<text x="{bx+bw/2}" y="{by+bh+28}" text-anchor="middle" font-size="9.0" fill="{SLATE}">L1H0 flips sign (+0.61 -&gt; -0.003); Word tables 88x Desc</text>')

    # Panel C: External Natural Rare-Character Copy Pathway (D5)
    cx0, cy0, cw0, ch0 = 762, 118, 270, 285
    b.append(f'<rect x="{cx0}" y="{cy0}" width="{cw0}" height="{ch0}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{cx0+cw0/2}" y="{cy0-10}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">C. External Natural Repeats (D5)</text>')
    d5 = p6c["D5_external_rare_char_copy"]
    tiers = [
        ("High\n(0-50)", d5["high_rank_0_50"]),
        ("Mid\n(51-200)", d5["mid_rank_51_200"]),
        ("Rare\n(201-383)", d5["rare_rank_201_383"]),
    ]
    for i, (tlbl, td) in enumerate(tiers):
        tx_i = cx0 + 22 + i * 82
        hc = (td["mean_copy_prob"] / 0.048) * (ch0 - 50)
        hv = (td["mean_vocab_prob"] / 0.048) * (ch0 - 50)
        b.append(f'<rect x="{tx_i}" y="{cy0+ch0-hc:.1f}" width="26" height="{hc:.1f}" rx="2" fill="{PINK}" opacity="0.9"/>')
        b.append(f'<rect x="{tx_i+29}" y="{cy0+ch0-hv:.1f}" width="26" height="{hv:.1f}" rx="2" fill="{ORANGE}" opacity="0.88"/>')
        b.append(f'<text x="{tx_i+27}" y="{cy0+ch0-max(hc,hv)-6:.1f}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0f172a">{td["copy_to_vocab_ratio"]:.2f}x</text>')
        b.append(f'<text x="{tx_i+27}" y="{cy0+ch0+15}" text-anchor="middle" font-size="8.6" fill="{SLATE}">{esc(tlbl.splitlines()[0])}</text>')
        b.append(f'<text x="{tx_i+27}" y="{cy0+ch0+26}" text-anchor="middle" font-size="7.8" fill="{MUTED}">n={td["n_natural_repeat_occurrences"]}</text>')
    b.append(f'<rect x="{cx0+14}" y="{cy0+10}" width="9" height="9" rx="2" fill="{PINK}"/>')
    b.append(f'<text x="{cx0+27}" y="{cy0+18}" font-size="8.6" fill="#0f172a">Copy Prob (flat 1.4–1.7%)</text>')
    b.append(f'<rect x="{cx0+14}" y="{cy0+24}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{cx0+27}" y="{cy0+32}" font-size="8.6" fill="#0f172a">Vocab Prob (4.2% -&gt; 0.1%)</text>')
    b.append(f'<text x="32" y="{h-10}" font-size="9.2" fill="{MUTED}">Overall vocab coverage before filtering: Tang native zh-Hant 55.4%, Song Ci 60.9%, Huajianji 59.4%, Yuan Qu 60.5%. On ext_copy_neg_nll, Pointer remains #1 (+0.604).</text>')
    (FIG / "fig15_external_poetry_validation.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 15: External Validation"), encoding="utf8")

def update_fig12():
    w, h = 1120, 560
    b = [header(w, 12, "Summary of Experimentally Supported Component Functions (After Peer-Review Verification)",
                "Triangulating Exact Shapley (95% CIs, Gen + Ext), Multi-Threshold/Unnormalized Patching, Direct Backup Tests & Split-Key Isolation")]
    rows = [
        ("Pointer",
         ("Split-Key Hardware Induction &", "Rare-Token Alternative Pathway"),
         ("Shapley: #1 Gen Poem (+0.29),", "#1 Ext Copy (+0.60), #4 Ext Poem (+0.06)"),
         ("Exp A: Ptr shift drives +1.93 rep NLL", "& 30.6x->3.9x (d=1); 14.7x rare ext lift"),
         "CONFIRMED", TEAL),
        ("L0MLP",
         ("Primary Punctuation, Idiom,", "Pronoun & Semantic Hub"),
         ("Shapley: #1 Ext Poem (+0.17), #1 Idiom", "(+0.35); Zero Punct inflates 2.7x-5.8x"),
         ("All-Pairs Patch: #1 Punct (+0.61),", "Pronoun (+1.60), Idiom (+1.07), Sem (+0.78)"),
         "EXPANDED", BLUE),
        ("L0H0",
         ("Short-Range Bigram, Order &", "Punctuation Anchor (d_mean=1.7)"),
         ("Shapley: #1 Gen Punct Mean (+0.44),", "#2 Ext Punct Mean (+0.36)"),
         ("Patch: #1 Confound-Free Order (+0.24);", "Exp B: backup pair w/ L1H0 (p < 1e-72)"),
         "CONFIRMED", TEAL),
        ("L1H0",
         ("L0H0 Punctuation Backup &", "Secondary Order Head (d_mean=2.1)"),
         ("Shapley: Flips sign on Punct", "(Gen +0.28 vs -0.03; Ext +0.61 vs -0.003)"),
         ("Exp B: 2.9x-6.8x backup when L0H0 off;", "Order Patch #3 (+0.08, q=8.1e-5)"),
         "REVISED", ORANGE),
        ("L0H1",
         ("Broad Semantic Context &", "Reduplication Feeder (d_mean=7.6)"),
         ("Shapley: +0.25 redup, +0.06 poem;", "pos.1 = -0.70 ln(d_eff)"),
         ("All-Pairs Patch: #1 fwd Reduplication", "(+0.91 nats), #2 Semantic Assoc (+0.43)"),
         "CONFIRMED", TEAL),
        ("L1MLP",
         ("Secondary Punctuation &", "Idiom Refiner"),
         ("Shapley: +0.14 idiom (#2),", "+0.04 Gen poem, ~0.00 Ext poem"),
         ("All-Pairs Patch: #2 fwd Punct (+0.22),", "#2 Idiom (+0.45 nats)"),
         "CONFIRMED", TEAL),
        ("L1H1",
         ("Short-Prompt Idiom Suppressor &", "Static Entropy Offset (d_mean=8.2)"),
         ("Shapley: Flips sign on Punct", "(Mean -0.05 vs Zero +0.18); -0.34 idiom"),
         ("Exp C: Ablating raises 20-idiom +9-11%", "& drops entropy; Distinct-n Zero-only"),
         "DOWNGRADED", PURPLE),
        ("Desc vs Word",
         ("Factored Split: Descriptors = Semantics;", "Word Tables = Punctuation Overrides"),
         ("Probes: Desc 65-73% vs Word 20-28%;", "V3 (H6) idiom-drift UNSUPPORTED (q=0.11)"),
         ("Exp D4: Removing Word hurts Ext Punct", "+1.15 nats vs +0.01 for Desc (88x gap)"),
         "CONFIRMED", TEAL),
    ]
    tx = [28, 126, 404, 690, 992]
    ty0 = 104
    b.append(f'<rect x="28" y="{ty0-14}" width="{w-56}" height="24" rx="4" fill="#0f172a"/>')
    for x, lbl in zip(tx, ["Component", "Verified Function", "Exact 128-Lattice & Probe Evidence", "Causal Patching & Exp. A–D Evidence", "Verdict"]):
        b.append(f'<text x="{x+6}" y="{ty0+2}" font-size="9.5" font-weight="700" fill="#ffffff">{esc(lbl)}</text>')
    rh = 51
    for i, (comp, func, ev1, ev2, verd, col) in enumerate(rows):
        y = ty0 + 16 + i * rh
        bg = "#f8fafc" if i % 2 == 0 else "#ffffff"
        b.append(f'<rect x="28" y="{y}" width="{w-56}" height="{rh-4}" rx="4" fill="{bg}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{tx[0]+8}" y="{y+27}" font-size="10.2" font-weight="700" fill="#0f172a">{esc(comp)}</text>')
        b.append(f'<text x="{tx[1]+6}" y="{y+19}" font-size="9.2" font-weight="600" fill="{SLATE}">{esc(func[0])}</text>')
        b.append(f'<text x="{tx[1]+6}" y="{y+34}" font-size="9.0" font-weight="500" fill="{SLATE}">{esc(func[1])}</text>')
        b.append(f'<text x="{tx[2]+6}" y="{y+19}" font-size="8.8" fill="{SLATE}">{esc(ev1[0])}</text>')
        b.append(f'<text x="{tx[2]+6}" y="{y+34}" font-size="8.8" fill="{MUTED}">{esc(ev1[1])}</text>')
        b.append(f'<text x="{tx[3]+6}" y="{y+19}" font-size="8.8" fill="{SLATE}">{esc(ev2[0])}</text>')
        b.append(f'<text x="{tx[3]+6}" y="{y+34}" font-size="8.8" fill="{MUTED}">{esc(ev2[1])}</text>')
        b.append(f'<rect x="{tx[4]+4}" y="{y+13}" width="84" height="21" rx="10" fill="{col}" opacity="0.15" stroke="{col}" stroke-width="1"/>')
        b.append(f'<text x="{tx[4]+46}" y="{y+27}" text-anchor="middle" font-size="8.3" font-weight="700" fill="{col}">{esc(verd)}</text>')
    b.append(f'<text x="32" y="{h-14}" font-size="9.3" fill="{MUTED}">All 638,976 float32 weights independently verified bit-for-bit against live OpenAI CDN sampler HTML (SHA-256 b64b573c...).</text>')
    (FIG / "fig12_component_summary.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 12: Verified Component Summary"), encoding="utf8")

if __name__ == "__main__":
    update_fig03()
    update_fig08()
    update_fig09()
    update_fig12()
    make_fig13()
    make_fig14()
    make_fig15()
    print("Updated fig03, fig08, fig09, fig12 and generated fig13, fig14, fig15.")
