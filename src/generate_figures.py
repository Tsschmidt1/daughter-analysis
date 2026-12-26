"""Generate all 12 publication-grade SVG figures for Paper I directly from verified JSON results."""
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

p1 = json.loads((RES / "phase1_results.json").read_text(encoding="utf8"))
p2 = json.loads((RES / "phase2_results.json").read_text(encoding="utf8"))
p3 = json.loads((RES / "phase3_results.json").read_text(encoding="utf8"))
p4 = json.loads((RES / "phase4_results.json").read_text(encoding="utf8"))
p5 = json.loads((RES / "phase5_results.json").read_text(encoding="utf8"))
p5s = json.loads((RES / "phase5_supplement.json").read_text(encoding="utf8"))

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
MONO = "'JetBrains Mono', 'Fira Code', ui-monospace, monospace"

# Okabe-Ito inspired academic palette
BLUE = "#1d4ed8"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT = "#e2e8f0"
BG = "#ffffff"
PANEL = "#f8fafc"

def esc(s):
    return html.escape(str(s), quote=True)

def svg_wrap(w, h, body, title=""):
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        f'<title>{esc(title)}</title>\n'
        f'<defs>\n'
        f'  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{SLATE}"/>\n'
        f'  </marker>\n'
        f'  <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{BLUE}"/>\n'
        f'  </marker>\n'
        f'  <marker id="arrow-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'    <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{ORANGE}"/>\n'
        f'  </marker>\n'
        f'</defs>\n'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )

def header(w, fig_num, title, subtitle):
    return (
        f'<text x="28" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.8">FIGURE {fig_num}</text>\n'
        f'<text x="28" y="52" font-size="18" font-weight="700" fill="#0f172a">{esc(title)}</text>\n'
        f'<text x="28" y="70" font-size="11.5" fill="{MUTED}">{esc(subtitle)}</text>\n'
        f'<line x1="28" y1="80" x2="{w-28}" y2="80" stroke="{LIGHT}" stroke-width="1"/>\n'
    )

def div_color(val, vmin, vmax):
    """Diverging blue (-) -> white (0) -> crimson (+) color map."""
    if val >= 0:
        t = min(1.0, val / max(vmax, 1e-9))
        r = int(255 - t * (255 - 185))
        g = int(255 - t * (255 - 28))
        b = int(255 - t * (255 - 28))
    else:
        t = min(1.0, abs(val) / max(abs(vmin), 1e-9))
        r = int(255 - t * (255 - 29))
        g = int(255 - t * (255 - 78))
        b = int(255 - t * (255 - 216))
    return f"rgb({r},{g},{b})"

def seq_color(val, vmin, vmax):
    """Sequential white -> teal/blue color map."""
    t = max(0.0, min(1.0, (val - vmin) / max(vmax - vmin, 1e-9)))
    r = int(248 - t * (248 - 15))
    g = int(250 - t * (250 - 118))
    b = int(252 - t * (252 - 110))
    return f"rgb({r},{g},{b})"

def text_on(rgb_str):
    nums = [int(x) for x in rgb_str[4:-1].split(",")]
    lum = 0.299 * nums[0] + 0.587 * nums[1] + 0.114 * nums[2]
    return "#ffffff" if lum < 145 else "#0f172a"

# ==============================================================================
# FIGURE 1: Complete Daughter Architecture
# ==============================================================================
def make_fig01():
    w, h = 1040, 560
    b = [header(w, 1, "Complete Daughter (EIM-1) Architecture & Data Flow",
                "638,976 float32 values (491,520 trainable + 147,456 frozen buffers) | V=384, D=128, T<=128, L=2, H=2, Split-Key Attention + Pointer-Copy")]

    def box(x, y, bw, bh, title, sub="", fill=PANEL, stroke=SLATE, title_col="#0f172a", dashed=False):
        ds = ' stroke-dasharray="5,3"' if dashed else ""
        s = (f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{ds}/>\n'
             f'<text x="{x+bw/2}" y="{y+bh/2-(5 if sub else -4)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{title_col}">{esc(title)}</text>\n')
        if sub:
            s += f'<text x="{x+bw/2}" y="{y+bh/2+11}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{esc(sub)}</text>\n'
        return s

    # Frozen vs trainable legend
    b.append(f'<rect x="740" y="92" width="12" height="12" rx="2" fill="#eff6ff" stroke="{BLUE}" stroke-width="1.5"/>')
    b.append(f'<text x="758" y="102" font-size="10" fill="{SLATE}">Trainable (491,520)</text>')
    b.append(f'<rect x="880" y="92" width="12" height="12" rx="2" fill="#fef3c7" stroke="{ORANGE}" stroke-width="1.5" stroke-dasharray="4,2"/>')
    b.append(f'<text x="898" y="102" font-size="10" fill="{SLATE}">Frozen Buffer (147,456)</text>')

    # Input tokens
    b.append(box(32, 240, 108, 62, "Input IDs", "x_1..T in [0, 383]", fill="#f1f5f9", stroke=SLATE))

    # Factored Embedding
    b.append(f'<rect x="166" y="128" width="188" height="205" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    b.append(f'<text x="260" y="146" text-anchor="middle" font-size="10.5" font-weight="700" fill="{SLATE}">Factored Embedding (E)</text>')
    b.append(box(180, 158, 160, 44, "input.word", "[128, 384] lexical override", fill="#eff6ff", stroke=BLUE))
    b.append(box(180, 214, 160, 44, "input.meaning", "[128, 128] learned proj.", fill="#eff6ff", stroke=BLUE))
    b.append(box(180, 272, 160, 44, "descriptors (frozen)", "[128, 384] fixed semantics", fill="#fef3c7", stroke=ORANGE, dashed=True))
    b.append(f'<line x1="260" y1="272" x2="260" y2="261" stroke="{ORANGE}" stroke-width="1.5" marker-end="url(#arrow-orange)"/>')
    b.append(f'<line x1="140" y1="271" x2="164" y2="271" stroke="{SLATE}" stroke-width="1.6" marker-end="url(#arrow)"/>')

    # Transformer Layers L0 & L1
    for li, lx in enumerate([384, 578]):
        b.append(f'<rect x="{lx}" y="114" width="166" height="270" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.2"/>')
        b.append(f'<text x="{lx+83}" y="133" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">Layer {li} Block (Residual)</text>')
        b.append(box(lx+14, 144, 138, 30, "RMSNorm (eps=1e-6)", "", fill="#f1f5f9", stroke="#94a3b8"))
        b.append(box(lx+14, 184, 138, 46, f"L{li}H0: Split-Key Attn", "pos.0: -2.5 ln(d_eff)", fill="#eff6ff", stroke=BLUE))
        b.append(box(lx+14, 238, 138, 46, f"L{li}H1: Split-Key Attn", "pos.1: -0.7 ln(d_eff)", fill="#eff6ff", stroke=BLUE))
        b.append(box(lx+14, 294, 138, 30, "Residual + RMSNorm", "", fill="#f1f5f9", stroke="#94a3b8"))
        b.append(box(lx+14, 332, 138, 42, f"L{li}MLP (ReLU)", "128 -> 128 -> 128", fill="#ecfdf5", stroke=TEAL))
        # Arrow into layer
        prev_x = 354 if li == 0 else 550
        b.append(f'<line x1="{prev_x}" y1="248" x2="{lx-3}" y2="248" stroke="{SLATE}" stroke-width="1.8" marker-end="url(#arrow)"/>')

    # Shared frozen position buffers note
    b.append(box(436, 405, 250, 44, "position.0 & position.1 (frozen)", "Exact Toeplitz log decay + -1e5 causal mask", fill="#fef3c7", stroke=ORANGE, dashed=True))
    b.append(f'<line x1="500" y1="405" x2="467" y2="386" stroke="{ORANGE}" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrow-orange)"/>')
    b.append(f'<line x1="620" y1="405" x2="660" y2="386" stroke="{ORANGE}" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrow-orange)"/>')

    # Split-key callout box at bottom left
    b.append(f'<rect x="32" y="405" width="372" height="122" rx="7" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.2"/>')
    b.append(f'<text x="46" y="425" font-size="11" font-weight="700" fill="#92400e">Split-Key Bigram Mechanism (Hardware Induction)</text>')
    b.append(f'<text x="46" y="445" font-size="10" fill="{SLATE}">For every head (L0H0, L0H1, L1H0, L1H1, Pointer):</text>')
    b.append(f'<text x="46" y="463" font-size="10" font-family="{MONO}" fill="#0f172a">k_shift[t] = [ k[t-1, 0:64] || k[t, 64:128] ]</text>')
    b.append(f'<text x="46" y="481" font-size="10" fill="{SLATE}">First 64 dims encode previous token (t-1); second 64 encode</text>')
    b.append(f'<text x="46" y="496" font-size="10" fill="{SLATE}">current token (t). Enables single-layer induction without K-comp.</text>')
    b.append(f'<text x="46" y="514" font-size="9.5" fill="#b45309">Pointer shift alone drives 97% of repetition gain (+1.93 nats, Exp. A).</text>')

    # Final RMSNorm -> Dual Head
    b.append(f'<line x1="744" y1="248" x2="770" y2="248" stroke="{SLATE}" stroke-width="1.8" marker-end="url(#arrow)"/>')
    b.append(box(773, 218, 66, 60, "Final", "RMSNorm", fill="#f1f5f9", stroke=SLATE))

    # Vocab head (top right)
    b.append(box(864, 114, 150, 96, "Vocab Head (384)", "x @ U^T + bias", fill="#eff6ff", stroke=BLUE))
    b.append(f'<text x="939" y="182" text-anchor="middle" font-size="9" fill="{SLATE}">U = out.word + out.mean @ desc</text>')
    b.append(f'<text x="939" y="196" text-anchor="middle" font-size="9" fill="#b45309">bias = frozen log-unigram</text>')

    # Pointer head (middle right)
    b.append(f'<rect x="864" y="240" width="150" height="92" rx="7" fill="#fdf2f8" stroke="#be185d" stroke-width="1.5"/>')
    b.append(f'<text x="939" y="261" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Pointer Head (T)</text>')
    b.append(f'<text x="939" y="278" text-anchor="middle" font-size="9.5" fill="{MUTED}">Split-Key Q,K + pos.2</text>')
    b.append(f'<text x="939" y="298" text-anchor="middle" font-size="9" fill="{SLATE}">pos.2: 0.7 - 0.45 ln(d_eff)</text>')
    b.append(f'<text x="939" y="315" text-anchor="middle" font-size="9" fill="#9d174d">Copy mass ~19.4-20.0% on poems</text>')

    b.append(f'<path d="M 839 235 L 861 172" stroke="{BLUE}" stroke-width="1.6" fill="none" marker-end="url(#arrow-blue)"/>')
    b.append(f'<path d="M 839 262 L 861 286" stroke="#be185d" stroke-width="1.6" fill="none" marker-end="url(#arrow)"/>')

    # Joint Softmax + Scatter-Add
    b.append(f'<rect x="730" y="388" width="284" height="142" rx="7" fill="#f0fdf4" stroke="{TEAL}" stroke-width="1.5"/>')
    b.append(f'<text x="872" y="409" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">Joint Softmax + Scatter-Add</text>')
    b.append(f'<text x="872" y="432" text-anchor="middle" font-size="10.2" font-family="{MONO}" fill="#0f172a">both = softmax([z_vocab(384), s_ptr(T)])</text>')
    b.append(f'<text x="872" y="452" text-anchor="middle" font-size="10.2" font-family="{MONO}" fill="#0f172a">P(v) = P_vocab(v) + sum_{{i: x_i=v}} P_copy(i)</text>')
    b.append(f'<text x="872" y="476" text-anchor="middle" font-size="9.5" fill="{SLATE}">Output log P(x_t+1 | x_1..t) over 384 chars</text>')
    b.append(f'<text x="872" y="496" text-anchor="middle" font-size="9.5" fill="{TEAL}" font-weight="600">JS f64 vs PyTorch f64 max diff = 7.11e-15 (100% Top-1)</text>')
    b.append(f'<text x="872" y="514" text-anchor="middle" font-size="9.5" fill="{SLATE}">Context sliding window: at T=128 keep last 64</text>')

    b.append(f'<path d="M 1014 162 L 1028 162 L 1028 452 L 1017 452" stroke="{BLUE}" stroke-width="1.5" fill="none" marker-end="url(#arrow-blue)"/>')
    b.append(f'<line x1="939" y1="332" x2="939" y2="385" stroke="#be185d" stroke-width="1.5" marker-end="url(#arrow)"/>')

    (FIG / "fig01_architecture.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 1: Daughter Architecture"), encoding="utf8")

# ==============================================================================
# FIGURE 2: Parameter and Buffer Composition
# ==============================================================================
def make_fig02():
    w, h = 980, 440
    b = [header(w, 2, "Checkpoint Parameter & Buffer Composition (31 Tensors, 638,976 float32)",
                "Exact partition into 491,520 trainable weights (76.92%) and 147,456 frozen buffers (23.08%); 0 NaNs/Infs")]

    groups = [
        ("Attention Q,K,V,O (4 heads)", 4 * 4 * 16384, BLUE, "Trainable (16 tensors, 128x128)"),
        ("Word Embed/Unembed (word)", 2 * 49152, "#2563eb", "Trainable (input.word + output.word)"),
        ("MLP Layers (L0 + L1)", 4 * 16384, TEAL, "Trainable (4 tensors, 128x128)"),
        ("Meaning Proj. (meaning)", 2 * 16384, "#0d9488", "Trainable (input.meaning + output.meaning)"),
        ("Pointer Head (Q, K)", 2 * 16384, "#be185d", "Trainable (pointer.q + pointer.k)"),
        ("Frozen: bias (log-unigram)", 49152, ORANGE, "Frozen Buffer (128x384, rank-1 tiled)"),
        ("Frozen: descriptors", 49152, "#f59e0b", "Frozen Buffer (128x384, fixed semantics)"),
        ("Frozen: position.{0,1,2}", 3 * 16384, "#d97706", "Frozen Buffer (3x 128x128 Toeplitz log)"),
    ]
    total = 638976
    # Top stacked proportion bar
    bx, by, bw, bh = 40, 102, 900, 34
    cur = bx
    train_w = bw * (491520 / total)
    b.append(f'<rect x="{bx}" y="{by}" width="{train_w:.1f}" height="{bh}" rx="4" fill="{BLUE}" opacity="0.88"/>')
    b.append(f'<text x="{bx+train_w/2:.1f}" y="{by+21}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fff">Trainable Weights: 491,520 (76.92%)</text>')
    b.append(f'<rect x="{bx+train_w:.1f}" y="{by}" width="{bw-train_w:.1f}" height="{bh}" rx="4" fill="{ORANGE}" opacity="0.9"/>')
    b.append(f'<text x="{bx+train_w+(bw-train_w)/2:.1f}" y="{by+21}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">Frozen: 147,456 (23.08%)</text>')

    # Horizontal bar chart by component
    max_v = max(g[1] for g in groups)
    x0, bar_max = 260, 360
    y0, row_h = 162, 32
    for i, (label, cnt, col, desc) in enumerate(groups):
        y = y0 + i * row_h
        pct = 100.0 * cnt / total
        lw = bar_max * (cnt / max_v)
        b.append(f'<text x="{x0-10}" y="{y+16}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{esc(label)}</text>')
        b.append(f'<rect x="{x0}" y="{y+3}" width="{lw:.1f}" height="19" rx="3" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{x0+lw+8:.1f}" y="{y+16}" font-size="10.5" font-weight="700" fill="{SLATE}">{cnt:,} ({pct:.1f}%)</text>')
        b.append(f'<text x="{x0+lw+118:.1f}" y="{y+16}" font-size="9.5" fill="{MUTED}">{esc(desc)}</text>')

    b.append(f'<text x="40" y="{h-16}" font-size="10" fill="{MUTED}">Source: phase1_results.json | Raw float32 payload: 2,555,904 bytes (638,976 x 4) | Primary CDN HTML: 3,436,677 bytes (SHA-256 b64b573c...).</text>')
    (FIG / "fig02_param_composition.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 2: Parameter Composition"), encoding="utf8")

# ==============================================================================
# FIGURE 3: Reconstructed Frequency Distribution (Zipf Curve + Top Tokens + Demographics)
# ==============================================================================
def make_fig03():
    w, h = 980, 460
    b = [header(w, 3, "Reconstructed Training Corpus Frequency Distribution from Frozen Bias",
                "Minimal exact integer solution: N = 57,714 tokens (41,167 content + 16,547 special/punct) | 384/384 within 1 float32 ULP")]

    toks = sorted(p2["per_token_table"], key=lambda x: x["count"], reverse=True)
    # Left panel: Log-log Zipf rank-frequency curve
    px, py, pw, ph = 72, 108, 450, 290
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Rank-Frequency Distribution (Log-Log)</text>')

    def lx(rank):
        return px + (math.log10(rank) / math.log10(384)) * pw
    def ly(cnt):
        return py + ph - (math.log10(max(cnt, 1)) / math.log10(10000)) * ph

    # Gridlines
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

    # Annotate key points
    special_chars = {"。", "我", "你", "＊", "~", "愛", "，", "來", "\n", "的"}
    for i, t in enumerate(toks):
        if i in (0, 1, 2, 5, 19, 99, 382):
            cx, cy = lx(i + 1), ly(t["count"])
            col = ORANGE if t["char"] in {"。", "＊", "~", "，", "\n"} else BLUE
            b.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1"/>')
            lbl = f"{t['char']} ({t['count']:,})" if t["char"] != "\n" else f"\\n ({t['count']:,})"
            dx = 8 if i < 300 else -58
            dy = -6 if i % 2 == 0 else 13
            b.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="9.5" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')

    b.append(f'<text x="{px+pw/2}" y="{py+ph+34}" text-anchor="middle" font-size="10.5" fill="{SLATE}">Frequency Rank (1 to 384, log10 scale)</text>')
    b.append(f'<text x="20" y="{py+ph/2}" text-anchor="middle" font-size="10.5" fill="{SLATE}" transform="rotate(-90 20 {py+ph/2})">Reconstructed Count (log10)</text>')

    # Right panel: Top 12 tokens bar chart + Feminine vs Masculine pronoun/kinship callout
    rx, ry, rw = 575, 108, 375
    b.append(f'<text x="{rx}" y="{ry-10}" font-size="11.5" font-weight="700" fill="#0f172a">Top 10 Tokens &amp; Gender/Kinship Skew</text>')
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

    # Demographics box
    dy = ry + 216
    b.append(f'<rect x="{rx}" y="{dy}" width="{rw}" height="106" rx="6" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>')
    b.append(f'<text x="{rx+12}" y="{dy+19}" font-size="10.5" font-weight="700" fill="#991b1b">Vocabulary Demographic Signature (Phase 2.3)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+37}" font-size="9.8" fill="#0f172a">Pronouns: 我 (3,568) · 你 (2,696) · 妳 (235) · 她 (91) vs 他 (14)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+53}" font-size="9.8" fill="#991b1b" font-weight="600">  她/他 ratio = 6.50x (exact binomial p = 5.32e-15)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+70}" font-size="9.8" fill="#0f172a">Female kinship present: 兒(544), 娘(43), 女(34), 姊(20), 妹(9), 姐(5)</text>')
    b.append(f'<text x="{rx+12}" y="{dy+86}" font-size="9.8" fill="#0f172a">Male kinship (父爸兄哥弟男夫叔伯公爺): 0 / 11 in vocab</text>')
    b.append(f'<text x="{rx+12}" y="{dy+100}" font-size="9" fill="{MUTED}">Scale invariance: normalized p_i = softmax(b)_i is exact; GCD({{5,6,7,8,9}})=1.</text>')

    (FIG / "fig03_frequency_distribution.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 3: Corpus Frequencies"), encoding="utf8")

# ==============================================================================
# FIGURE 4: Integer Reconstruction Errors vs 10,000 Monte Carlo Controls
# ==============================================================================
def make_fig04():
    w, h = 1010, 440
    b = [header(w, 4, "Integer Reconstruction Error Against Monte Carlo Negative (10k) & Positive (2k) Controls",
                "Log10 median absolute integer distance |exp(b_i - min b) - round(.)| across 384 tokens (10k neg., 2k pos./perturbed; Phase 2.2)")]

    mc = p2["monte_carlo_controls_10000"]
    obs = p2["observed_reconstruction"]["median_abs_err"]
    rows = [
        ("Daughter (Observed)", obs, obs, obs, RED, "Observed (384/384 within 1 ULP)"),
        ("Exact Integer + fp32 (Pos. Ctrl)", mc["known_exact_integer_positive_control"]["median_abs_err"]["median"],
         mc["known_exact_integer_positive_control"]["median_abs_err"]["ci95_lo"],
         mc["known_exact_integer_positive_control"]["median_abs_err"]["ci95_hi"], TEAL, "p = 0.562 (indistinguishable)"),
        ("Perturbed log-freq (sigma=1e-6)", mc["perturbed_log_freq_sensitivity"]["sigma_1e-06"]["median_abs_err"]["median"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-06"]["median_abs_err"]["ci95_lo"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-06"]["median_abs_err"]["ci95_hi"], "#6366f1", "p = 5.0e-4"),
        ("Perturbed log-freq (sigma=1e-5)", mc["perturbed_log_freq_sensitivity"]["sigma_1e-05"]["median_abs_err"]["median"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-05"]["median_abs_err"]["ci95_lo"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-05"]["median_abs_err"]["ci95_hi"], "#6366f1", "p = 5.0e-4"),
        ("Perturbed log-freq (sigma=1e-4)", mc["perturbed_log_freq_sensitivity"]["sigma_1e-04"]["median_abs_err"]["median"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-04"]["median_abs_err"]["ci95_lo"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-04"]["median_abs_err"]["ci95_hi"], "#6366f1", "p = 5.0e-4"),
        ("Perturbed log-freq (sigma=1e-3)", mc["perturbed_log_freq_sensitivity"]["sigma_1e-03"]["median_abs_err"]["median"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-03"]["median_abs_err"]["ci95_lo"],
         mc["perturbed_log_freq_sensitivity"]["sigma_1e-03"]["median_abs_err"]["ci95_hi"], "#6366f1", "p = 5.0e-4"),
        ("Continuous Quantile-Matched", mc["continuous_quantile_matched"]["median_abs_err"]["median"],
         mc["continuous_quantile_matched"]["median_abs_err"]["ci95_lo"],
         mc["continuous_quantile_matched"]["median_abs_err"]["ci95_hi"], ORANGE, "p = 1.0e-4 (0/10,000)"),
        ("Uniform Random Biases", mc["uniform_random"]["median_abs_err"]["median"],
         mc["uniform_random"]["median_abs_err"]["ci95_lo"],
         mc["uniform_random"]["median_abs_err"]["ci95_hi"], SLATE, "p = 1.0e-4 (0/10,000)"),
        ("Gaussian Matched Biases", mc["gaussian_matched"]["median_abs_err"]["median"],
         mc["gaussian_matched"]["median_abs_err"]["ci95_lo"],
         mc["gaussian_matched"]["median_abs_err"]["ci95_hi"], SLATE, "p = 1.0e-4 (0/10,000)"),
    ]

    px, py, pw, ph = 245, 108, 495, 278
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>')
    log_min, log_max = -6.5, 0.0
    def sx(v):
        lv = max(log_min, min(log_max, math.log10(max(v, 1e-7))))
        return px + (lv - log_min) / (log_max - log_min) * pw

    for e in [-6, -5, -4, -3, -2, -1, 0]:
        gx = sx(10 ** e)
        b.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="{LIGHT}" stroke-width="0.9"/>')
        b.append(f'<text x="{gx:.1f}" y="{py+ph+16}" text-anchor="middle" font-size="9.5" fill="{MUTED}">10^{e}</text>')

    # Vertical reference line at observed Daughter error
    ox = sx(obs)
    b.append(f'<line x1="{ox:.1f}" y1="{py}" x2="{ox:.1f}" y2="{py+ph}" stroke="{RED}" stroke-width="1.4" stroke-dasharray="4,3"/>')

    row_h = ph / len(rows)
    for i, (lbl, med, lo, hi, col, note) in enumerate(rows):
        cy = py + (i + 0.5) * row_h
        b.append(f'<text x="{px-10}" y="{cy+4:.1f}" text-anchor="end" font-size="10.2" font-weight="{"700" if i==0 else "500"}" fill="{"#b91c1c" if i==0 else "#0f172a"}">{esc(lbl)}</text>')
        x_lo, x_hi, x_m = sx(lo), sx(hi), sx(med)
        if x_hi > x_lo + 1:
            b.append(f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="4" stroke-linecap="round" opacity="0.45"/>')
        b.append(f'<circle cx="{x_m:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        b.append(f'<text x="{px+pw+10}" y="{cy+4:.1f}" font-size="9.5" fill="{SLATE}">{med:.2e} · {esc(note)}</text>')

    b.append(f'<text x="{px+pw/2}" y="{py+ph+36}" text-anchor="middle" font-size="10.5" fill="{SLATE}">Median Absolute Distance to Nearest Integer (log10 scale; 95% Monte Carlo intervals)</text>')
    (FIG / "fig04_integer_controls.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 4: Integer Controls"), encoding="utf8")

# ==============================================================================
# FIGURE 5: Recovered Positional Decay Curves + Behavioral Interventions (Phase 3)
# ==============================================================================
def make_fig05():
    w, h = 1060, 480
    b = [header(w, 5, "Recovered Logarithmic Positional Decay Functions & Controlled Behavioral Interventions",
                "Fit on d=1..64, evaluated held-out on d=65..127 (max err <= 9.53e-7); split-key shift is critical for repetition")]

    # Left: Decay curves d=0..32
    px, py, pw, ph = 64, 114, 415, 295
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exact Positional Bias Curves (d = 0..32)</text>')

    ymin, ymax = -9.2, 1.2
    def cx(d): return px + (d / 32.0) * pw
    def cy(v): return py + ph - (v - ymin) / (ymax - ymin) * ph

    for d in range(0, 33, 4):
        gx = cx(d)
        b.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py+ph}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{py+ph+15}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{d}</text>')
    for v in [-8, -6, -4, -2, 0, 1]:
        gy = cy(v)
        b.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px+pw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{px-7}" y="{gy+3:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{v}</text>')
    # Zero axis
    b.append(f'<line x1="{px}" y1="{cy(0):.1f}" x2="{px+pw}" y2="{cy(0):.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>')

    curves = [
        ("position.0", BLUE, "pos.0 (H0 local): -2.50 ln(d_eff) [err=9.5e-7]"),
        ("position.1", TEAL, "pos.1 (H1 broad): -0.70 ln(d_eff) [err=2.2e-7]"),
        ("position.2", "#be185d", "pos.2 (Pointer): +0.70 - 0.45 ln(d_eff) [err=2.3e-7]"),
    ]
    for idx_c, (k, col, lbl) in enumerate(curves):
        vals = p3["position_function_fits"][k]["curve_d0_to_32"]
        pts = " ".join(f"{cx(d):.1f},{cy(v):.1f}" for d, v in enumerate(vals))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        b.append(f'<circle cx="{cx(0):.1f}" cy="{cy(vals[0]):.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="1"/>')
        b.append(f'<circle cx="{cx(1):.1f}" cy="{cy(vals[1]):.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="1"/>')
        ly_leg = py + 128 + idx_c * 18
        b.append(f'<line x1="{px+112}" y1="{ly_leg-3}" x2="{px+130}" y2="{ly_leg-3}" stroke="{col}" stroke-width="2.5"/>')
        b.append(f'<text x="{px+135}" y="{ly_leg}" font-size="9.2" font-weight="600" fill="#0f172a">{esc(lbl)}</text>')

    b.append(f'<text x="{px+18}" y="{cy(-2.3):.1f}" font-size="8.8" fill="{ORANGE}" font-weight="600">d=0 notch (d_eff=2)</text>')
    b.append(f'<text x="{px+pw/2}" y="{py+ph+34}" text-anchor="middle" font-size="10.5" fill="{SLATE}">Relative Distance d = i - j (tokens)</text>')
    b.append(f'<text x="18" y="{py+ph/2}" text-anchor="middle" font-size="10.5" fill="{SLATE}" transform="rotate(-90 18 {py+ph/2})">Additive Attention Bias (nats)</text>')

    # Right: Controlled Interventions A-F (Poem NLL & Repetitive NLL)
    rx, ry, rw, rh = 610, 114, 415, 295
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-10}" text-anchor="middle" font-size="11.3" font-weight="700" fill="#0f172a">Controlled Interventions: Poem vs. Rep NLL (5-char x 5-rep)</text>')

    vars_order = [
        ("baseline", "Baseline"),
        ("F_no_ptr_pos", "F: No Ptr Pos"),
        ("E_equalize_heads", "E: Equalize H0/H1"),
        ("A_no_pos", "A: No Attn Pos"),
        ("D_swap_heads", "D: Swap H0/H1"),
        ("B_no_shift", "B: No Split-Key"),
        ("C_no_pos_no_shift", "C: No Pos & Shift"),
    ]
    vmax_x = 4.9
    def bx_v(val): return rx + (val / vmax_x) * rw
    for tick in [0, 1, 2, 3, 4]:
        gx = bx_v(tick)
        b.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry+rh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ry+rh+15}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{tick}.0</text>')

    bv = p3["behavioral_variants"]
    row_h = (rh - 24) / len(vars_order)
    for i, (vk, vlbl) in enumerate(vars_order):
        y_top = ry + 24 + i * row_h + 4
        pn = bv[vk]["poem_nll_mean"]
        rn = bv[vk]["repetitive_completion_nll_mean"]
        b.append(f'<text x="{rx-8}" y="{y_top+16}" text-anchor="end" font-size="9.4" font-weight="{"700" if vk in ("baseline","B_no_shift","C_no_pos_no_shift") else "500"}" fill="#0f172a">{esc(vlbl)}</text>')
        b.append(f'<rect x="{rx}" y="{y_top}" width="{(pn/vmax_x)*rw:.1f}" height="11" rx="2" fill="{BLUE}" opacity="0.86"/>')
        b.append(f'<text x="{bx_v(pn)+4:.1f}" y="{y_top+9.5}" font-size="8.6" fill="{BLUE}" font-weight="600">{pn:.2f}</text>')
        b.append(f'<rect x="{rx}" y="{y_top+13}" width="{(rn/vmax_x)*rw:.1f}" height="11" rx="2" fill="{ORANGE}" opacity="0.9"/>')
        b.append(f'<text x="{bx_v(rn)+4:.1f}" y="{y_top+22.5}" font-size="8.6" fill="#b45309" font-weight="600">{rn:.2f}</text>')

    # Legend cleanly in dedicated top strip above bars
    b.append(f'<rect x="{rx+14}" y="{ry+7}" width="10" height="10" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{rx+28}" y="{ry+16}" font-size="9" fill="#0f172a">Held-out Poem NLL</text>')
    b.append(f'<rect x="{rx+155}" y="{ry+7}" width="10" height="10" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{rx+169}" y="{ry+16}" font-size="9" fill="#0f172a">Repetition NLL</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+rh+34}" text-anchor="middle" font-size="10.5" fill="{SLATE}">Negative Log-Likelihood (nats; lower is better)</text>')

    (FIG / "fig05_positional_mechanisms.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 5: Positional Mechanisms"), encoding="utf8")

# ==============================================================================
# FIGURE 6: Representation Space Comparison (7x7 CKA + Linear Probes)
# ==============================================================================
def make_fig06():
    w, h = 1030, 515
    b = [header(w, 6, "Representation Space Geometry: 7x7 Linear CKA & Cross-Validated Linguistic Probes",
                "Frozen descriptors & projected descriptors carry ~65-73% categorical accuracy; word residuals sit at chance (~20-28%)")]

    spaces = [
        ("1_descriptors", "1. Descriptors"),
        ("2_input_word", "2. In Word"),
        ("3_input_proj_desc", "3. In Proj Desc"),
        ("4_embed_combined", "4. Embed Comb."),
        ("5_output_word", "5. Out Word"),
        ("6_output_proj_desc", "6. Out Proj Desc"),
        ("7_unembed_combined", "7. Unembed Comb."),
    ]
    # Left: 7x7 CKA heatmap
    mx, my, cell = 135, 118, 44
    b.append(f'<text x="{mx+3.5*cell}" y="{my-14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Linear CKA Similarity Matrix</text>')
    cka = p4["cka_matrix"]
    col_short = ["1. Desc", "2. In Word", "3. In Proj", "4. Embed", "5. Out Word", "6. Out Proj", "7. Unembed"]
    for i, (ki, li) in enumerate(spaces):
        b.append(f'<text x="{mx-8}" y="{my+i*cell+26}" text-anchor="end" font-size="9.5" fill="#0f172a">{esc(li)}</text>')
        b.append(f'<text x="{mx+i*cell+25}" y="{my+7*cell+14}" text-anchor="end" font-size="8.6" fill="#0f172a" transform="rotate(-45 {mx+i*cell+25} {my+7*cell+14})">{esc(col_short[i])}</text>')
        for j, (kj, lj) in enumerate(spaces):
            v = cka[ki][kj]
            fill = seq_color(v, 0.0, 1.0)
            b.append(f'<rect x="{mx+j*cell}" y="{my+i*cell}" width="{cell-2}" height="{cell-2}" rx="3" fill="{fill}" stroke="#fff" stroke-width="1"/>')
            b.append(f'<text x="{mx+j*cell+cell/2-1}" y="{my+i*cell+25}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{text_on(fill)}">{v:.2f}</text>')

    # Right: Linear Probes (POS + SEM) with 95% CI & controls
    rx, ry, rw, rh = 550, 118, 435, 305
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">5-Fold CV Linear Probe Accuracy (n=376 content chars)</text>')

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8]:
        gx = rx + tick / 0.85 * rw
        b.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry+rh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ry+rh+15}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{int(tick*100)}%</text>')

    # Reference lines: shuffled control & freq-only baseline
    shuf = p4["linear_probes"]["shuffled_label_control_pos"]["mean_acc"]
    freq_pos = p4["linear_probes"]["freq_only_baseline"]["pos_acc"]
    sx_shuf = rx + shuf / 0.85 * rw
    sx_freq = rx + freq_pos / 0.85 * rw
    b.append(f'<line x1="{sx_shuf:.1f}" y1="{ry}" x2="{sx_shuf:.1f}" y2="{ry+rh}" stroke="{RED}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    b.append(f'<text x="{sx_shuf+3:.1f}" y="{ry+12}" font-size="8.3" fill="{RED}">Shuffled ({shuf*100:.0f}%)</text>')
    b.append(f'<line x1="{sx_freq:.1f}" y1="{ry}" x2="{sx_freq:.1f}" y2="{ry+rh}" stroke="{ORANGE}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    b.append(f'<text x="{sx_freq+3:.1f}" y="{ry+23}" font-size="8.3" fill="#b45309">Freq-only POS ({freq_pos*100:.0f}%)</text>')

    probes = p4["linear_probes"]["by_space"]
    row_h = (rh - 38) / len(spaces)
    for i, (k, lbl) in enumerate(spaces):
        y_top = ry + 38 + i * row_h
        d = probes[k]
        pa, sa = d["pos_acc"], d["sem_acc"]
        pci, sci = d["pos_ci"]["acc_ci95"], d["sem_ci"]["acc_ci95"]
        b.append(f'<text x="{rx-8}" y="{y_top+17}" text-anchor="end" font-size="9.5" fill="#0f172a">{esc(lbl)}</text>')
        # POS bar
        pw_i = pa / 0.85 * rw
        b.append(f'<rect x="{rx}" y="{y_top+2}" width="{pw_i:.1f}" height="12" rx="2" fill="{BLUE}" opacity="0.88"/>')
        b.append(f'<line x1="{rx+pci[0]/0.85*rw:.1f}" y1="{y_top+8}" x2="{rx+pci[1]/0.85*rw:.1f}" y2="{y_top+8}" stroke="#0f172a" stroke-width="1.5"/>')
        b.append(f'<text x="{rx+pci[1]/0.85*rw+5:.1f}" y="{y_top+11}" font-size="8.8" fill="{BLUE}" font-weight="600">{pa*100:.1f}%</text>')
        # SEM bar
        sw_i = sa / 0.85 * rw
        b.append(f'<rect x="{rx}" y="{y_top+16}" width="{sw_i:.1f}" height="12" rx="2" fill="{TEAL}" opacity="0.88"/>')
        b.append(f'<line x1="{rx+sci[0]/0.85*rw:.1f}" y1="{y_top+22}" x2="{rx+sci[1]/0.85*rw:.1f}" y2="{y_top+22}" stroke="#0f172a" stroke-width="1.5"/>')
        b.append(f'<text x="{rx+sci[1]/0.85*rw+5:.1f}" y="{y_top+25}" font-size="8.8" fill="{TEAL}" font-weight="600">{sa*100:.1f}%</text>')

    b.append(f'<rect x="{rx+285}" y="{ry+6}" width="10" height="10" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{rx+300}" y="{ry+15}" font-size="9" fill="#0f172a">POS (6 classes)</text>')
    b.append(f'<rect x="{rx+285}" y="{ry+20}" width="10" height="10" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{rx+300}" y="{ry+29}" font-size="9" fill="#0f172a">Semantic (6 classes)</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+rh+34}" text-anchor="middle" font-size="10.5" fill="{SLATE}">5-Fold CV Accuracy with 95% Bootstrap CIs (n=1,000)</text>')

    (FIG / "fig06_representation_spaces.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 6: Representation Spaces"), encoding="utf8")

# ==============================================================================
# FIGURE 7: Component Ablation Heatmap (Zero / Mean / Replacement + Descriptors)
# ==============================================================================
def make_fig07():
    w, h = 1035, 480
    b = [header(w, 7, "Systematic Component, Descriptor & Lexical-Override Ablation Heatmap",
                "Delta NLL (nats) on 1,000 held-out poems (Baseline: Poem=2.522, Punct=1.248, Copy-in-Ctx=1.665) | Phase 5.2")]

    # Left: 7 primary components x 5 metrics
    comps = ["Pointer", "L0H0", "L0MLP", "L1H0", "L0H1", "L1MLP", "L1H1"]
    cols = [
        ("Zero ΔPoem", lambda d: d["zero"]["delta_nll"]["mean"]),
        ("Mean ΔPoem", lambda d: d["mean"]["delta_nll"]["mean"]),
        ("Repl. ΔPoem", lambda d: d["matched_replace"]["delta_nll"]["mean"]),
        ("Zero ΔPunct", lambda d: d["zero"]["delta_punct_nll"]),
        ("Zero ΔCopy", lambda d: d["zero"]["delta_copy_nll"]),
    ]
    mx, my, cw, ch = 105, 130, 82, 36
    b.append(f'<text x="{mx+2.5*cw}" y="{my-26}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">7 Computational Components (ΔNLL nats)</text>')
    for j, (clbl, _) in enumerate(cols):
        b.append(f'<text x="{mx+j*cw+cw/2}" y="{my-8}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{SLATE}">{esc(clbl)}</text>')

    s_abl = p5["5_2_single_ablations"]
    for i, c in enumerate(comps):
        b.append(f'<text x="{mx-10}" y="{my+i*ch+22}" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">{esc(c)}</text>')
        for j, (_, fn) in enumerate(cols):
            val = fn(s_abl[c])
            fill = div_color(val, -0.15, 0.60)
            b.append(f'<rect x="{mx+j*cw}" y="{my+i*ch}" width="{cw-3}" height="{ch-3}" rx="4" fill="{fill}" stroke="#fff" stroke-width="1"/>')
            b.append(f'<text x="{mx+j*cw+cw/2-1.5}" y="{my+i*ch+22}" text-anchor="middle" font-size="10" font-weight="600" fill="{text_on(fill)}">{val:+.3f}</text>')

    # Right: Selective Descriptor vs Word Ablation bars
    rx, ry, rw, rh = 625, 130, 375, 252
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-26}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Descriptors vs. Lexical Overrides (ΔNLL)</text>')
    b.append(f'<text x="{rx+rw/2}" y="{ry-10}" text-anchor="middle" font-size="9.5" fill="{MUTED}">Descriptors carry global semantics; word tables carry punctuation</text>')

    da = p5s["descriptor_and_word_ablations"]
    d_rows = [
        ("no_both_desc", "No Both Desc.", ORANGE),
        ("no_input_desc", "No Input Desc.", ORANGE),
        ("no_output_desc", "No Output Desc.", ORANGE),
        ("no_both_word", "No Both Word", BLUE),
        ("no_output_word", "No Output Word", BLUE),
        ("no_input_word", "No Input Word", BLUE),
    ]
    x_zero = rx + 50
    scale_x = (rw - 70) / 1.15
    b.append(f'<line x1="{x_zero}" y1="{ry}" x2="{x_zero}" y2="{ry+rh}" stroke="#64748b" stroke-width="1"/>')
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gx = x_zero + tick * scale_x
        b.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry+rh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ry+rh+15}" text-anchor="middle" font-size="9" fill="{MUTED}">+{tick:.2f}</text>')

    row_h = rh / len(d_rows)
    for i, (dk, dlbl, col) in enumerate(d_rows):
        yt = ry + i * row_h + 6
        dn = da[dk]["delta_nll"]["mean"]
        dp = da[dk]["delta_punct_nll"]
        b.append(f'<text x="{rx-8}" y="{yt+17}" text-anchor="end" font-size="9.3" font-weight="600" fill="#0f172a">{esc(dlbl)}</text>')
        b.append(f'<rect x="{x_zero}" y="{yt}" width="{dn*scale_x:.1f}" height="12" rx="2" fill="{col}" opacity="0.88"/>')
        b.append(f'<text x="{x_zero+dn*scale_x+4:.1f}" y="{yt+10}" font-size="8.8" font-weight="600" fill="{SLATE}">{dn:+.2f}</text>')
        if dp >= 0:
            b.append(f'<rect x="{x_zero}" y="{yt+14}" width="{dp*scale_x:.1f}" height="10" rx="2" fill="{RED}" opacity="0.72"/>')
            b.append(f'<text x="{x_zero+dp*scale_x+4:.1f}" y="{yt+22}" font-size="8.4" fill="#991b1b">{dp:+.2f}</text>')
        else:
            bw_neg = abs(dp) * scale_x
            b.append(f'<rect x="{x_zero-bw_neg:.1f}" y="{yt+14}" width="{bw_neg:.1f}" height="10" rx="2" fill="{TEAL}" opacity="0.85"/>')
            b.append(f'<text x="{x_zero-bw_neg-3:.1f}" y="{yt+22}" text-anchor="end" font-size="8.4" fill="{TEAL}">{dp:+.2f}</text>')

    b.append(f'<rect x="{rx+220}" y="{ry+rh+26}" width="10" height="10" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{rx+234}" y="{ry+rh+35}" font-size="9" fill="#0f172a">ΔPoem NLL</text>')
    b.append(f'<rect x="{rx+298}" y="{ry+rh+26}" width="10" height="10" rx="2" fill="{RED}" opacity="0.75"/>')
    b.append(f'<text x="{rx+312}" y="{ry+rh+35}" font-size="9" fill="#0f172a">ΔPunct NLL</text>')
    b.append(f'<text x="40" y="{h-16}" font-size="9.5" fill="{MUTED}">Unified 4-char punct mask; CIs tight (width &lt;= 0.041 nats). Removing output descriptors improves punct NLL ({da["no_output_desc"]["delta_punct_nll"]:+.3f}); removing word tables hurts ({da["no_both_word"]["delta_punct_nll"]:+.3f}).</text>')

    (FIG / "fig07_ablation_heatmap.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 7: Ablation Heatmap"), encoding="utf8")

# ==============================================================================
# FIGURE 8: Activation Patching Results (7 Behavioral Categories x 7 Components)
# ==============================================================================
def make_fig08():
    w, h = 1020, 490
    b = [header(w, 8, "Causal Activation Patching Across 7 Behavioral Categories (Forward Recovery & Reverse Disruption)",
                "Clean->Corrupt forward recovery (left) vs. Corrupt->Clean reverse disruption (right); * denotes p < 0.001 vs unrelated control")]

    cats = [
        ("punctuation", "Punctuation (n=220)"),
        ("reduplication", "Reduplication (n=398)"),
        ("idiom_completion", "Idiom Compl. (n=390)"),
        ("pronoun_selection", "Pronoun Sel. (n=400)"),
        ("semantic_assoc", "Semantic Assoc. (n=342)"),
        ("refrain_continuation", "Refrain Cont. (n=399)"),
        ("order_sensitivity", "Order Sensit. (n=160)"),
    ]
    comps = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]
    patch = p5["5_3_activation_patching"]

    def draw_grid(gx, gy, title, field_key):
        cw, ch = 54, 40
        out = [f'<text x="{gx+3.5*cw}" y="{gy-22}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{esc(title)}</text>']
        for j, comp in enumerate(comps):
            out.append(f'<text x="{gx+j*cw+cw/2}" y="{gy-6}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{SLATE}">{esc(comp)}</text>')
        for i, (ck, clbl) in enumerate(cats):
            if gx < 300:
                out.append(f'<text x="{gx-10}" y="{gy+i*ch+24}" text-anchor="end" font-size="9.8" font-weight="600" fill="#0f172a">{esc(clbl)}</text>')
            for j, comp in enumerate(comps):
                cd = patch[ck]["components"][comp]
                v = cd[field_key]["mean"]
                p = cd["wilcoxon_p_vs_ctrl"]
                star = "*" if (field_key == "fwd_recovery" and p < 0.001 and v > cd["unrelated_ctrl_recovery"] + 0.02) else ""
                fill = div_color(v, -0.35, 0.75)
                out.append(f'<rect x="{gx+j*cw}" y="{gy+i*ch}" width="{cw-3}" height="{ch-3}" rx="4" fill="{fill}" stroke="#fff" stroke-width="1"/>')
                out.append(f'<text x="{gx+j*cw+cw/2-1.5}" y="{gy+i*ch+23}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{text_on(fill)}">{v*100:+.0f}%{star}</text>')
        return "".join(out)

    b.append(draw_grid(175, 130, "Forward Patching Recovery (Clean -> Corrupt)", "fwd_recovery"))
    b.append(draw_grid(600, 130, "Reverse Disruption (Corrupt -> Clean)", "rev_disruption"))

    b.append(f'<text x="32" y="{h-34}" font-size="9.5" fill="{SLATE}"><tspan font-weight="700">Key Causal Discoveries:</tspan> L0MLP drives Punctuation (+73%*), Pronoun (+47%*), Semantic (+33%*), Idiom (+32%*); L1H0 drives Order Sensitivity (+59%*);</text>')
    b.append(f'<text x="32" y="{h-18}" font-size="9.5" fill="{MUTED}">L0H1 drives Semantic Assoc. (+21%*) &amp; Reduplication (+16%*); Pointer dominates Refrain (+53% rev) &amp; Reduplication (+21% rev; fwd score patch scatters onto corrupt token IDs).</text>')

    (FIG / "fig08_activation_patching.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 8: Activation Patching"), encoding="utf8")

# ==============================================================================
# FIGURE 9: Exhaustive 2^7=128 Circuit Lattice — Exact Shapley & Interaction Matrix
# ==============================================================================
def make_fig09():
    w, h = 1040, 500
    b = [header(w, 9, "Exhaustive 2^7 = 128 Circuit Lattice: Exact Shapley Values & Pairwise Interaction Matrix",
                "Exact Shapley values (Zero vs. Mean baselines) and symmetric pairwise synergy (+) / redundancy (-) on held-out poems (Phase 5.4)")]

    comps = ["L0H0", "L0H1", "L1H0", "L1H1", "L0MLP", "L1MLP", "Pointer"]
    sh_z = p5["5_4_exhaustive_128_zero_baseline"]["exact_shapley"]
    sh_m = p5["5_4_exhaustive_128_mean_baseline"]["exact_shapley"]

    # Left: Exact Shapley comparison for Poem NLL & Punct NLL (Zero vs Mean)
    lx, ly, lw, lh = 80, 128, 390, 300
    b.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{lx+lw/2}" y="{ly-12}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exact Shapley Values: Poem &amp; Punctuation (Mean vs. Zero)</text>')

    xz = lx + 62
    sx_s = (lw - 84) / 0.48
    b.append(f'<line x1="{xz}" y1="{ly}" x2="{xz}" y2="{ly+lh}" stroke="#64748b" stroke-width="1"/>')
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4]:
        gx = xz + tick * sx_s
        b.append(f'<line x1="{gx:.1f}" y1="{ly}" x2="{gx:.1f}" y2="{ly+lh}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="9" fill="{MUTED}">+{tick:.1f}</text>')

    row_h = (lh - 26) / len(comps)
    for i, c in enumerate(comps):
        yt = ly + 24 + i * row_h
        b.append(f'<text x="{lx-8}" y="{yt+18}" text-anchor="end" font-size="10" font-weight="700" fill="#0f172a">{esc(c)}</text>')
        bars = [
            (sh_m["poem_neg_nll"][c], BLUE, 0),
            (sh_m["punct_neg_nll"][c], ORANGE, 11),
            (sh_z["punct_neg_nll"][c], "#94a3b8", 22),
        ]
        for val, col, dy_b in bars:
            bw_i = abs(val) * sx_s
            bx_i = xz if val >= 0 else xz - bw_i
            b.append(f'<rect x="{bx_i:.1f}" y="{yt+dy_b}" width="{bw_i:.1f}" height="9" rx="2" fill="{col}" opacity="0.9"/>')
            if dy_b in (0, 11) and abs(val) > 0.05:
                tx = bx_i + bw_i + 3 if val >= 0 else bx_i - 3
                anc = "start" if val >= 0 else "end"
                b.append(f'<text x="{tx:.1f}" y="{yt+dy_b+8}" text-anchor="{anc}" font-size="8.2" fill="{SLATE}">{val:+.2f}</text>')

    b.append(f'<rect x="{lx+12}" y="{ly+6}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{lx+25}" y="{ly+14}" font-size="8.8" fill="#0f172a">Poem (Mean)</text>')
    b.append(f'<rect x="{lx+108}" y="{ly+6}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{lx+121}" y="{ly+14}" font-size="8.8" fill="#0f172a">Punct (Mean)</text>')
    b.append(f'<rect x="{lx+206}" y="{ly+6}" width="9" height="9" rx="2" fill="#94a3b8"/>')
    b.append(f'<text x="{lx+219}" y="{ly+14}" font-size="8.8" fill="#0f172a">Punct (Zero)</text>')
    b.append(f'<text x="{lx+lw/2}" y="{ly+lh+33}" text-anchor="middle" font-size="10" fill="{SLATE}">Exact Shapley Contribution (nats gained toward -NLL)</text>')

    # Right: 7x7 Pairwise Interaction Matrix (Mean Baseline: lower tri = Poem, upper tri = Punct)
    mx, my, cell = 565, 134, 46
    b.append(f'<text x="{mx+3.5*cell}" y="{my-24}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Exact Pairwise Shapley Interaction Matrix (Mean Baseline)</text>')
    b.append(f'<text x="{mx+3.5*cell}" y="{my-9}" text-anchor="middle" font-size="9.3" fill="{MUTED}">Upper triangle: Punctuation · Lower triangle: Poem NLL (Blue = Redundancy, Red = Synergy)</text>')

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

    b.append(f'<text x="32" y="{h-14}" font-size="9.5" fill="{SLATE}"><tspan font-weight="700">Discovery:</tspan> L0H0 &amp; L1H0 exhibit massive redundancy (-0.40 punct / -0.11 poem), while L0H0 &amp; L0MLP exhibit strong synergy (+0.17 punct / +0.05 poem).</text>')
    (FIG / "fig09_lattice_interactions.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 9: Lattice & Interactions"), encoding="utf8")

# ==============================================================================
# FIGURE 10: Pointer-Copy Distance, Bigram Match, Multiplicity & Frequency Tiers
# ==============================================================================
def make_fig10():
    w, h = 1040, 460
    pc = p5["5_5_pointer_copy_factorial"]
    dists = pc["distance_and_bigram_match"]
    peak_r_hdr = max(dists, key=lambda r: r["copy_prob_bigram_match"])
    peak_lift_hdr = peak_r_hdr["copy_prob_bigram_match"] / max(peak_r_hdr["copy_prob_bigram_mismatch"], 1e-9)
    b = [header(w, 10, "Factorial Pointer-Copy Mechanism: Distance, Bigram Trigger, Multiplicity & Rare-Token Pathway",
                f"Controlled single-factor perturbations (Phase 5.5, seed=10500) | Preceding-char match boosts copy prob {peak_lift_hdr:.1f}x at d={peak_r_hdr['distance']} (d=0 is self-copy)")]
    # Panel A: Distance & Bigram Match (log x)
    ax, ay, aw, ah = 64, 114, 420, 275
    b.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">A. Target Copy Prob vs. Source Distance</text>')

    dists = pc["distance_and_bigram_match"]
    max_p_val = max(max(r["copy_prob_bigram_match"], r["copy_prob_bigram_mismatch"]) for r in dists)
    ymax_p = max(0.020, math.ceil(max_p_val * 200) / 200 + 0.004)
    def dx_fn(d): return ax + (math.log10(d + 1) / math.log10(121)) * aw
    def dy_fn(p): return ay + ah - (p / ymax_p) * ah

    for d in [0, 1, 2, 5, 12, 32, 118]:
        gx = dx_fn(d)
        b.append(f'<line x1="{gx:.1f}" y1="{ay}" x2="{gx:.1f}" y2="{ay+ah}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{gx:.1f}" y="{ay+ah+15}" text-anchor="middle" font-size="9" fill="{MUTED}">{d}</text>')
    n_ticks = 4
    for ti_y in range(n_ticks + 1):
        pval = ymax_p * ti_y / n_ticks
        gy = dy_fn(pval)
        b.append(f'<line x1="{ax}" y1="{gy:.1f}" x2="{ax+aw}" y2="{gy:.1f}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{ax-6}" y="{gy+3:.1f}" text-anchor="end" font-size="9" fill="{MUTED}">{pval*100:.1f}%</text>')

    pts_m = " ".join(f"{dx_fn(r['distance']):.1f},{dy_fn(r['copy_prob_bigram_match']):.1f}" for r in dists)
    pts_u = " ".join(f"{dx_fn(r['distance']):.1f},{dy_fn(r['copy_prob_bigram_mismatch']):.1f}" for r in dists)
    b.append(f'<polyline points="{pts_m}" fill="none" stroke="#be185d" stroke-width="2.4"/>')
    b.append(f'<polyline points="{pts_u}" fill="none" stroke="{SLATE}" stroke-width="2" stroke-dasharray="5,3"/>')
    for r in dists:
        b.append(f'<circle cx="{dx_fn(r["distance"]):.1f}" cy="{dy_fn(r["copy_prob_bigram_match"]):.1f}" r="3.4" fill="#be185d"/>')
        b.append(f'<circle cx="{dx_fn(r["distance"]):.1f}" cy="{dy_fn(r["copy_prob_bigram_mismatch"]):.1f}" r="2.8" fill="{SLATE}"/>')

    # Annotate dynamic peak cleanly without colliding with legend
    peak_r = max(dists, key=lambda r: r["copy_prob_bigram_match"])
    peak_lift = peak_r["copy_prob_bigram_match"] / max(peak_r["copy_prob_bigram_mismatch"], 1e-9)
    b.append(f'<text x="{dx_fn(peak_r["distance"])+10:.1f}" y="{dy_fn(peak_r["copy_prob_bigram_match"])+4:.1f}" font-size="8.8" font-weight="700" fill="#be185d">d={peak_r["distance"]} peak: {peak_r["copy_prob_bigram_match"]*100:.2f}% ({peak_lift:.1f}x)</text>')
    b.append(f'<line x1="{ax+210}" y1="{ay+22}" x2="{ax+230}" y2="{ay+22}" stroke="#be185d" stroke-width="2.4"/>')
    b.append(f'<text x="{ax+236}" y="{ay+25}" font-size="8.8" fill="#0f172a">Bigram Match (prev matches)</text>')
    b.append(f'<line x1="{ax+210}" y1="{ay+39}" x2="{ax+230}" y2="{ay+39}" stroke="{SLATE}" stroke-width="2" stroke-dasharray="4,2"/>')
    b.append(f'<text x="{ax+236}" y="{ay+42}" font-size="8.8" fill="#0f172a">Bigram Mismatch</text>')
    b.append(f'<text x="{ax+aw/2}" y="{ay+ah+33}" text-anchor="middle" font-size="10" fill="{SLATE}">Distance to Copy Source d (log10(d+1) scale)</text>')
    b.append(f'<text x="18" y="{ay+ah/2}" text-anchor="middle" font-size="10" fill="{SLATE}" transform="rotate(-90 18 {ay+ah/2})">Target Copy Probability</text>')

    # Panel B: Multiplicity (1..5)
    bx, by, bw, bh = 540, 114, 210, 275
    b.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{bx+bw/2}" y="{by-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">B. Multiplicity Effect</text>')
    mult = pc["multiplicity"]
    for i, r in enumerate(mult):
        mx_i = bx + 18 + i * 38
        h_on = (r["total_prob_pointer_on"] / 0.095) * (bh - 30)
        h_off = (r["total_prob_pointer_off"] / 0.095) * (bh - 30)
        b.append(f'<rect x="{mx_i}" y="{by+bh-h_on:.1f}" width="24" height="{h_on:.1f}" rx="3" fill="{BLUE}" opacity="0.88"/>')
        b.append(f'<rect x="{mx_i}" y="{by+bh-h_off:.1f}" width="24" height="{h_off:.1f}" rx="1" fill="{ORANGE}"/>')
        b.append(f'<text x="{mx_i+12}" y="{by+bh-h_on-5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{BLUE}">{r["total_prob_pointer_on"]*100:.1f}%</text>')
        b.append(f'<text x="{mx_i+12}" y="{by+bh+15}" text-anchor="middle" font-size="9.5" fill="{SLATE}">{r["multiplicity"]}x</text>')
    b.append(f'<text x="{bx+bw/2}" y="{by+bh+33}" text-anchor="middle" font-size="10" fill="{SLATE}">Occurrences in Context</text>')
    b.append(f'<rect x="{bx+12}" y="{by+10}" width="9" height="9" rx="2" fill="{BLUE}"/>')
    b.append(f'<text x="{bx+25}" y="{by+18}" font-size="8.8" fill="#0f172a">Pointer ON (total P)</text>')
    b.append(f'<rect x="{bx+12}" y="{by+24}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{bx+25}" y="{by+32}" font-size="8.8" fill="#0f172a">Pointer OFF (~0.18%)</text>')

    # Panel C: Frequency Tiers (Rare-Token Equalizer)
    cx0, cy0, cw0, ch0 = 790, 114, 220, 275
    b.append(f'<rect x="{cx0}" y="{cy0}" width="{cw0}" height="{ch0}" fill="{PANEL}" stroke="{LIGHT}"/>')
    b.append(f'<text x="{cx0+cw0/2}" y="{cy0-10}" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0f172a">C. Freq Tiers (true d=5)</text>')
    tiers = [
        ("High (Top 20)", pc["frequency_tiers"]["high_top20"]),
        ("Mid (150-190)", pc["frequency_tiers"]["mid_rank150_190"]),
        ("Rare (Bot 50)", pc["frequency_tiers"]["rare_bottom50"]),
    ]
    max_tier_p = max(max(td["mean_copy_prob_at_d5"], td["mean_vocab_prob_at_d5"]) for _, td in tiers)
    tier_scale = max(0.011, max_tier_p * 1.25)
    for i, (tlbl, td) in enumerate(tiers):
        tx_i = cx0 + 18 + i * 68
        hc = (td["mean_copy_prob_at_d5"] / tier_scale) * (ch0 - 45)
        hv = (td["mean_vocab_prob_at_d5"] / tier_scale) * (ch0 - 45)
        b.append(f'<rect x="{tx_i}" y="{cy0+ch0-hc:.1f}" width="22" height="{hc:.1f}" rx="2" fill="{TEAL}" opacity="0.9"/>')
        b.append(f'<rect x="{tx_i+25}" y="{cy0+ch0-hv:.1f}" width="22" height="{hv:.1f}" rx="2" fill="{ORANGE}" opacity="0.9"/>')
        ratio = td["mean_copy_prob_at_d5"] / max(td["mean_vocab_prob_at_d5"], 1e-9)
        b.append(f'<text x="{tx_i+23}" y="{cy0+ch0-max(hc,hv)-6:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a">{ratio:.1f}x</text>')
        b.append(f'<text x="{tx_i+23}" y="{cy0+ch0+15}" text-anchor="middle" font-size="8.8" fill="{SLATE}">{esc(tlbl)}</text>')

    b.append(f'<rect x="{cx0+12}" y="{cy0+10}" width="9" height="9" rx="2" fill="{TEAL}"/>')
    b.append(f'<text x="{cx0+25}" y="{cy0+18}" font-size="8.8" fill="#0f172a">Copy Prob</text>')
    b.append(f'<rect x="{cx0+100}" y="{cy0+10}" width="9" height="9" rx="2" fill="{ORANGE}"/>')
    b.append(f'<text x="{cx0+113}" y="{cy0+18}" font-size="8.8" fill="#0f172a">Vocab Prob</text>')
    b.append(f'<text x="{cx0+cw0/2}" y="{cy0+ch0+33}" text-anchor="middle" font-size="10" fill="{SLATE}">Copy/Vocab Lift Ratio</text>')

    b.append(f'<text x="32" y="{h-12}" font-size="9.5" fill="{MUTED}">Natural poems (n=250 slice): mean total copy mass = 20.0%; ground-truth copy prob = 14.5% when token is in context (12.0% punct vs 6.9% content).</text>')
    (FIG / "fig10_pointer_copy.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 10: Pointer-Copy Mechanism"), encoding="utf8")

# ==============================================================================
# FIGURE 11: Annotated Token-by-Token Poem Generation (Held-out Poem #27)
# ==============================================================================
def make_fig11():
    w, h = 1120, 500
    trace = p5s["figure11_trace"][:36]
    b = [header(w, 11, "Annotated Token-by-Token Attribution & Pointer-Copy X-Ray (Held-Out Poem #27)",
                "Exact RMSNorm-scaled logit decomposition (max err 1.24e-14) + Pointer copy mass across idioms (歲月, 女兒, 記得) and refrains (歲月, 一年)")]

    comps = ["bias", "embed", "L0H0", "L0H1", "L0MLP", "L1H0", "L1H1", "L1MLP"]
    gx, gy = 76, 124
    cw, ch = 28, 26

    # Top strip: P_total split into P_vocab (blue) and P_copy_target (magenta)
    py_bar, ph_bar = 102, 72
    b.append(f'<text x="{gx-8}" y="{py_bar+28}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0f172a">P(target)</text>')
    b.append(f'<text x="{gx-8}" y="{py_bar+42}" text-anchor="end" font-size="8.5" fill="{BLUE}">Vocab</text>')
    b.append(f'<text x="{gx-8}" y="{py_bar+54}" text-anchor="end" font-size="8.5" fill="#be185d">+ Copy</text>')
    b.append(f'<rect x="{gx}" y="{py_bar}" width="{len(trace)*cw}" height="{ph_bar}" fill="{PANEL}" stroke="{LIGHT}"/>')

    for t, row in enumerate(trace):
        tx = gx + t * cw
        pv = row["p_vocab"]
        pc = row["p_copy_target"]
        hv = pv * ph_bar
        hc = pc * ph_bar
        b.append(f'<rect x="{tx+4}" y="{py_bar+ph_bar-hv:.1f}" width="{cw-8}" height="{hv:.1f}" fill="{BLUE}" opacity="0.85"/>')
        if hc > 0.3:
            b.append(f'<rect x="{tx+4}" y="{py_bar+ph_bar-hv-hc:.1f}" width="{cw-8}" height="{hc:.1f}" fill="#be185d" opacity="0.92"/>')
        if pc > 0.12:
            b.append(f'<text x="{tx+cw/2}" y="{py_bar+ph_bar-hv-hc-3:.1f}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#be185d">d={row["best_src_dist"]}</text>')

    # Middle: Target token row
    ty_tok = py_bar + ph_bar + 18
    for t, row in enumerate(trace):
        tx = gx + t * cw + cw / 2
        ch_s = "↵" if row["target_char"] == "\n" else row["target_char"]
        col = "#be185d" if row["p_copy_target"] > 0.10 else ("#b45309" if ch_s in {"。", "↵"} else "#0f172a")
        b.append(f'<text x="{tx:.1f}" y="{ty_tok}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{col}">{esc(ch_s)}</text>')

    # Bottom: 8 x 36 exact component logit heatmap
    hy = ty_tok + 12
    for r_idx, comp in enumerate(comps):
        b.append(f'<text x="{gx-8}" y="{hy+r_idx*ch+17}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0f172a">{esc(comp)}</text>')
        for t, row in enumerate(trace):
            val = row["contrib"][comp]
            vmax = 3.5 if comp == "bias" else 1.6
            fill = div_color(val, -vmax, vmax)
            b.append(f'<rect x="{gx+t*cw}" y="{hy+r_idx*ch}" width="{cw-2}" height="{ch-2}" rx="2" fill="{fill}" stroke="#fff" stroke-width="0.6"/>')
            if abs(val) >= 0.45:
                b.append(f'<text x="{gx+t*cw+cw/2-1}" y="{hy+r_idx*ch+16}" text-anchor="middle" font-size="7.3" font-weight="600" fill="{text_on(fill)}">{val:+.1f}</text>')

    # Position numbers + callout annotations
    by_note = hy + len(comps) * ch + 18
    for t in range(0, len(trace), 5):
        b.append(f'<text x="{gx+t*cw+cw/2}" y="{by_note}" text-anchor="middle" font-size="8.5" fill="{MUTED}">t={t}</text>')

    b.append(f'<text x="32" y="{h-34}" font-size="9.5" fill="{SLATE}"><tspan font-weight="700">Reading the X-Ray:</tspan> Magenta bars show direct Pointer-Copy spikes (e.g., 一 at t=7 from d=1; 歲月 at t=16..17 from d=14; 。/↵ at t=18..19 from d=14/d=8).</text>')
    b.append(f'<text x="32" y="{h-17}" font-size="9.5" fill="{MUTED}">Red heatmap cells = positive logit push toward the target token; Blue = suppression. Notice strong embed/L0MLP push on fixed idioms (歲-&gt;月, 女-&gt;兒, 記-&gt;得) and bias/L0MLP/L1H0 on 。.</text>')

    (FIG / "fig11_poem_xray.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 11: Token-by-Token Poem X-Ray"), encoding="utf8")

# ==============================================================================
# FIGURE 12: Summary of Experimentally Supported Component Functions
# ==============================================================================
def make_fig12():
    w, h = 1040, 500
    b = [header(w, 12, "Summary of Experimentally Supported Component Functions & Revised Hypotheses",
                "Triangulating Exact Shapley (2^7=128), Causal Activation Patching (7 categories), & Ablations (Phase 5)")]

    rows = [
        ("Pointer", "Refrain & Repetition Engine + Rare-Token Equalizer",
         "Shapley: +4.60 refrain, +4.01 redup, +0.29 poem (#1 overall)",
         "Patching: +52.8% rev refrain; 26.6x bigram-match copy lift; 33.7x rare lift",
         "CONFIRMED", TEAL),
        ("L0MLP", "Primary Punctuation, Idiom, Pronoun & Semantic Hub",
         "Shapley: +0.35 idiom (#1), +0.22 punct (zero); +0.17 synergy w/ L0H0",
         "Patching: #1 fwd in Punct (+73%), Pronoun (+47%), Semantic (+33%), Idiom (+32%)",
         "EXPANDED", BLUE),
        ("L0H0", "Short-Range Bigram & Clause-Boundary Anchor (d_mean=1.7)",
         "Shapley: +0.43 punct (mean #1), +0.17 poem (#2); -0.40 redund. w/ L1H0",
         "Patching: +21.7% fwd pronoun; +16.0% rev refrain; pos.0 = -2.5 ln(d_eff)",
         "CONFIRMED", TEAL),
        ("L1H0", "Sequence-Order Specialist & L0H0 Punctuation Backup (d_mean=2.1)",
         "Shapley: +0.27 punct (mean #2), +0.36 redup; strong backup when L0H0 off",
         "Patching: #1 fwd Order Sensitivity (+58.5%*, p=5e-28); -3.9% punct alone",
         "REVISED", ORANGE),
        ("L0H1", "Broad Semantic Context & Reduplication Feeder (d_mean=7.6)",
         "Shapley: +0.25 redup, +0.06 poem; pos.1 = -0.7 ln(d_eff)",
         "Patching: +20.9% fwd Semantic Assoc. (#2), +16.1% fwd Reduplication (#1)",
         "CONFIRMED", TEAL),
        ("L1MLP", "Secondary Punctuation & Idiom Refiner",
         "Shapley: +0.14 idiom (#2), +0.04 poem; redundant with L0MLP (-0.04)",
         "Patching: +29.9% fwd Punctuation (#2), +11.9% fwd Idiom (#2), +10.4% Pronoun",
         "CONFIRMED", TEAL),
        ("L1H1", "Long-Range Anti-Idiom / Diversity Modulator (d_mean=8.2)",
         "Shapley: -0.34 to -0.60 idiom (actively suppresses fixed bigrams!), +0.03 poem",
         "Ablation: smallest overall ΔNLL (+0.015); balances memorized clichés",
         "REVISED", ORANGE),
        ("Descriptors", "Frozen Semantic & Grammatical Backbone (128x384)",
         "Probes: 65-73% POS/SEM accuracy vs 20-28% in word-specific residuals",
         "Ablation: removing both hurts +1.047 nats (Top-1 34.5%); word tables carry punct",
         "REVISED", PURPLE),
    ]

    # Table header
    tx = [28, 118, 415, 705, 940]
    ty0 = 104
    b.append(f'<rect x="28" y="{ty0-14}" width="{w-56}" height="24" rx="4" fill="#0f172a"/>')
    for x, lbl in zip(tx, ["Component", "Experimentally Supported Function", "Exhaustive 128-Lattice / Probe Evidence", "Causal Patching / Ablation Evidence", "Verdict"]):
        b.append(f'<text x="{x+6}" y="{ty0+2}" font-size="9.5" font-weight="700" fill="#ffffff">{esc(lbl)}</text>')

    rh = 44
    for i, (comp, func, ev1, ev2, verd, col) in enumerate(rows):
        y = ty0 + 16 + i * rh
        bg = "#f8fafc" if i % 2 == 0 else "#ffffff"
        b.append(f'<rect x="28" y="{y}" width="{w-56}" height="{rh-3}" rx="4" fill="{bg}" stroke="{LIGHT}" stroke-width="0.8"/>')
        b.append(f'<text x="{tx[0]+8}" y="{y+24}" font-size="10.5" font-weight="700" fill="#0f172a">{esc(comp)}</text>')
        b.append(f'<text x="{tx[1]+6}" y="{y+24}" font-size="9.6" font-weight="600" fill="{SLATE}">{esc(func)}</text>')
        b.append(f'<text x="{tx[2]+6}" y="{y+24}" font-size="8.8" fill="{SLATE}">{esc(ev1)}</text>')
        b.append(f'<text x="{tx[3]+6}" y="{y+24}" font-size="8.8" fill="{SLATE}">{esc(ev2)}</text>')
        b.append(f'<rect x="{tx[4]+4}" y="{y+10}" width="66" height="20" rx="10" fill="{col}" opacity="0.16" stroke="{col}" stroke-width="1"/>')
        b.append(f'<text x="{tx[4]+37}" y="{y+23}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{col}">{esc(verd)}</text>')

    b.append(f'<text x="32" y="{h-14}" font-size="9.5" fill="{MUTED}">Note: Minimal 90% circuits (Mean baseline): Refrain = {{L0H0, Pointer}} (92.4%); Reduplication = {{L1H0, Pointer}} (104.8%); Punct = {{L0H0, L0MLP, Pointer}} (99.1%); Full Poem = 5/7 components (91.6%).</text>')
    (FIG / "fig12_component_summary.svg").write_text(svg_wrap(w, h, "".join(b), "Figure 12: Component Summary"), encoding="utf8")

if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04, make_fig05, make_fig06,
               make_fig07, make_fig08, make_fig09, make_fig10, make_fig11, make_fig12]:
        fn()
    svgs = sorted(FIG.glob("*.svg"))
    print(f"Generated {len(svgs)} SVG figures in {FIG}:")
    for s in svgs:
        print(f"  {s.name} ({s.stat().st_size:,} bytes)")
