# Daughter — Final Mechanistic Investigation: Pre-Softmax Attention Redistribution and Descriptor Interactions

This is a bounded, zero-training final mechanistic pass unifying earlier findings on `L0H0 -> L1H0` punctuation compensation in Daughter (OpenAI EIM-1, `638,976` float32 parameters & buffers; Step 400). All experiments run in `float64` on the identical held-out generated split (`200` eval sequences, `400` disjoint reference sequences from `results/heldout_poems_1000.json`), external classical `200`-poem split (for `<unk>` coverage), and Jianing's `~你XY` prompt suite.

- Scripts: [run_exp1_presoftmax.py](run_exp1_presoftmax.py), [run_exp2_descriptors.py](run_exp2_descriptors.py), [generate_figures.py](generate_figures.py)
- Raw results: [exp1_presoftmax_results.json](results/exp1_presoftmax_results.json), [exp2_descriptors_results.json](results/exp2_descriptors_results.json), [vocab384_context_x.csv](results/vocab384_context_x.csv)

---

## 1. Plain-Language Explanation

When `L0H0` (the short-range head in Layer 0) is replaced with its position-matched average output, Layer 1's short-range head (`L1H0`) partially recovers punctuation accuracy (`+0.225` nats on punctuation, `40.9%` of the initial `+0.550`-nat damage, `+0.0223` punctuation AUROC lift). Earlier experiments suggested `L1H0` accomplished this by snapping attention onto the immediately preceding character (`d = 1`).

Pre-softmax instrumentation and stage-level patching show a cleaner underlying mechanism:

1. **What actually changes inside `L1H0` is a relative boundary-versus-Han preference driven by both passive QK score contraction and Query direction.** Intact `L1H0` strongly favors non-Han boundaries (`-1.504`); after `L0H0` position-mean ablation, raw QK score std shrinks by `31.9%` (`0.922 -> 0.628`) and the gap relaxes halfway toward zero (`-0.633`, still favoring non-Han), shifting `+0.87` logit units at punctuation targets versus `+0.08` at non-punctuation targets (driven `99.7%` by `ΔQ` in `[64:]`). Pure rowwise std contraction against fixed `-2.5 ln(d)` reproduces **`64.4%` (Gen-200) / `69.4%` (Fresh-200)** of `C_A_p` alongside fixed-std directional rotation (`78.9%` / `69.9%`). Historical Key vectors barely change at all.
2. **That single relative score gap is necessary and sufficient for QK compensation — with a key `d = 1` caveat in `A_original`.** Injecting *only* the scalar Han-vs-nonHan gap recovers `95%–106%` of QK compensation and virtually `100%` of AUROC lift. In `A_original`, `d = 1`-conditioned mass-matched random token groups also carry `37.4%` necessity / `46.3%` sufficiency / `50.8%` equal-dose scalar shifts because `d = 1` dominates mass under `-2.5 ln(d)`; once `L1H0`'s positional bias is neutralized (`L1H0_neutral_only`, `A_D`), matched random controls drop cleanly to `10.5%–14.5%` versus `98%–106%` for Han-vs-nonHan.
3. **Why it looked like a `d = 1` spotlight—and why it works even without positional biases.** `L1H0`'s fixed `-2.5 ln(d)` positional bias is *not* needed for compensation: removing it from `L1H0` alone actually *increases* QK compensation (`+0.244 -> +0.334` nats) and AUROC lift (`+0.022 -> +0.050`). Instead, `-2.5 ln(d)` acts as a spatial funnel: when `L1H0` sheds weight off prior boundaries, `-2.5 ln(d)` dumps that freed weight onto the nearest Han character (`d = 1`), producing both the `+9.4 pp` `d = 1` jump and the brittle 5- and 7-character Tang cadence failure. Without `-2.5 ln(d)`, the exact same boundary-shedding spreads diffusely across earlier Han characters.
4. **How the frozen descriptors (`d0`, `d1`, `d127`) enter the circuit.** Removing `{0, 1, 127}` from input embeddings collapses QK compensation (`+0.244 -> +0.034`)—not through a `d0 × d127` synergy, but almost purely **additively**, led by `d0` (pauses/exclamations, `67%`) and `d1` (strong boundaries, `26%`), with `d127` (non-Han flag) contributing only `~7%`. A full `2×2` baseline×delta crossing (`Exp 2.4`) shows static clean `{0,1,127}` representations (`BaseOnly C_A_p = +0.1454`) and baseline×delta interaction (`+0.0660`) dominate over dynamic ablation delta alone (`DeltaOnly = +0.0535`, retiring the earlier `57.7%` dynamic `L1H0_QKV` interpretation).
5. **Two important refinements from the independent release audit.** First, under **zero ablation** of `L0H0`, although `C_A_punct` is near zero (`+0.0023`) and `ΔGap_punct = -0.2795`, `ΔGap_nonpunct = -0.7161` leaves a strong positive between-class contrast (`+0.4366`), lifting all-token NLL (`+0.0258`) and punctuation AUROC (`+0.0241` Gen / `+0.0253` Fresh, `89%–99%` reproduced by gap-only injection via false-positive suppression)—so the earlier "Contradicted" verdict is reversed while noting distinct calibration/NLL behavior. Second, in Jianing's `~你XY` contrast, the `+18.6 / +22.2 pp` jump onto `，/。` matches natural `Gen-200` **clause openings** (`+20.14 pp` onto `，/。`, `n = 1,083`), reconciling the opposite sign from punctuation-target clause endings (`-8.32 pp`); swapping `{0, 1, 127}` at `X` moves only `8%–14%` of the gap, while learned `W_word` carries `50%–65%`. All results characterize conditional punctuation coupling on this `N = 1` Step-400 checkpoint.

---

## 2. Technical Explanation and Pathway Diagram

![Figure 3: Best-Supported Computational Pathway](figures/fig3_computational_pathway.svg)

### Equations

For Layer 1 head 0 (`L1H0`) at query position $t$ and historical key position $j \le t$, let $h_1 = \text{RMSNorm}(x_{\text{in},1})$, $q_t = W_Q h_{1,t}$, and $k^{\text{shift}}_j = [k_{j-1, :64},\; k_{j, 64:}]$ with $k_j = W_K h_{1,j}$. The raw scaled QK score and pre-softmax attention logit are:

$$S_{\text{raw}}(t, j) = \frac{1}{\sqrt{d}} q_t^\top k^{\text{shift}}_j, \qquad S_{\text{pre}}(t, j) = S_{\text{raw}}(t, j) + P_0(t, j)$$

Because softmax is invariant to row-wise additive shifts $S_{\text{pre}}(t, j) \mapsto S_{\text{pre}}(t, j) + c_t$, we analyze row-centered scores $\tilde{S}_{\text{raw}}(t, j) = S_{\text{raw}}(t, j) - \frac{1}{t+1}\sum_{r \le t} S_{\text{raw}}(t, r)$ and the between-category mean score gap:

$$G_{\text{H-NH}}(t) = \frac{1}{|H_t|}\sum_{j \in H_t} S_{\text{raw}}(t, j) - \frac{1}{|B_t|}\sum_{j \in B_t} S_{\text{raw}}(t, j)$$

where $H_t$ and $B_t$ are the causal Han and non-Han position sets at query $t$. Under `L0H0` ablation ($\Delta q_t = q^{\text{abl}}_t - q^{\text{cln}}_t$, $\Delta k_j = k^{\text{shift,abl}}_j - k^{\text{shift,cln}}_j$), the change in raw score obeys the exact bilinear identity (verified numerically to $\le 10^{-15}$):

$$\Delta S_{\text{raw}}(t, j) = \underbrace{\frac{1}{\sqrt{d}} (\Delta q_t)^\top k^{\text{shift,cln}}_j}_{\Delta S_Q} + \underbrace{\frac{1}{\sqrt{d}} (q^{\text{cln}}_t)^\top \Delta k_j}_{\Delta S_K} + \underbrace{\frac{1}{\sqrt{d}} (\Delta q_t)^\top \Delta k_j}_{\Delta S_{QK}}$$

Each term further splits orthogonally across the split-key halves $[:64]$ (previous-token key) and $[64:]$ (current-token key), and $\Delta q_t$ splits into direction-only ($\hat{q}^{\text{abl}}_t \|q^{\text{cln}}_t\| - q^{\text{cln}}_t$) and magnitude-only ($\hat{q}^{\text{cln}}_t \|q^{\text{abl}}_t\| - q^{\text{cln}}_t$) components.

For the $2^3$ descriptor factorial over $x_0, x_1, x_{127} \in \{-1, +1\}$ (off vs. on), exact Yates main and interaction contrasts are computed as $E_S = \frac{1}{4}\sum_{x \in \{-1,+1\}^3} \big(\prod_{i \in S} x_i\big) y(x)$.

---

## 3. Experiment 1 — Pre-Softmax Decomposition Results

![Figure 1: Pre-Softmax Logit Decomposition and Causal Interventions](figures/fig1_presoftmax_vs_postsoftmax.svg)

### 3.1 Pre-softmax score gaps and exact bilinear decomposition (position-matched mean ablation)

| Config (`pos_mean`) | `C_A` punct | ΔGap(H−NH) punct `[95% CI]` | ΔGap(H−NH) non-punct | $\Delta S_Q$ | $\Delta S_K$ | $\Delta S_{QK}$ | `[64:]` half | `[:64]` half | $Q_{\text{dir}}$ | $Q_{\text{mag}}$ | $Q_{\text{RMS-frz}}$ | Zero-abl ΔGap |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_original` | +0.2440 | **+0.8715** `[+0.845, +0.952]` | +0.0808 | +0.8691 | -0.0108 | +0.0132 | +0.7620 | +0.1094 | +0.7795 | +0.2263 | +1.0507 | -0.2795 |
| `L1H0_neutral_only` | +0.3344 | **+0.8715** `[+0.845, +0.952]` | +0.0808 | +0.8691 | -0.0108 | +0.0132 | +0.7620 | +0.1094 | +0.7795 | +0.2263 | +1.0507 | -0.2795 |
| `L0H0_neutral_only` | +0.0628 | +0.4109 `[+0.383, +0.480]` | +0.2853 | +0.4861 | -0.0618 | -0.0134 | +0.3988 | +0.0120 | +0.4790 | +0.0465 | +0.5171 | -0.9207 |
| `A_D_all_neutral` | +0.1731 | +0.4201 `[+0.393, +0.490]` | +0.2903 | +0.4945 | -0.0603 | -0.0140 | +0.4076 | +0.0126 | +0.4886 | +0.0449 | +0.5238 | -0.9304 |
| `H1` random `L1H0` (n=10) | -0.0001 | -0.0021 `± 0.0181` | — | — | — | — | — | — | — | — | — | — |

Key pre-softmax observations:
- **Category preference vs. position count:** At punctuation targets in `A`, row-centered raw logits shift `+0.2323` on Han (mean `17.3` positions/query) and `-0.6392` on non-Han (mean `6.0` positions/query: PrevPunct `-0.6916`, BOS `-0.6045`). Per-position attention weights rise on Han and fall sharply on PrevPunct (`-8.32 pp` total mass) and BOS (`-0.84 pp`), independent of position counts.
- **Selectivity:** In `A` and `L1H0_neutral_only`, $\Delta G_{\text{H-NH}}$ is **10.8× larger** at punctuation targets (`+0.8715`) than at non-punctuation targets (`+0.0808`). Removing `position.0` from `L0H0` (`L0H0_neutral_only`, `A_D`) collapses that selectivity (`+0.41–0.42` punct vs. `+0.29` non-punct), explaining why `A_D` had lower `ΔAUROC = +0.0078` while `L1H0_neutral_only` jumped to `+0.0499`.
- **Query direction & unshifted `[64:]` half dominate:** `99.7%` of $\Delta G_{\text{H-NH}}$ comes from $\Delta S_Q$, `87.4%` lives in the unshifted `[64:]` half (unlike `L1H1` and `Pointer`, which rely on `[:64]`), and freezing `RMSNorm1` actually *increases* $\Delta S_Q$ (`+1.0507`), ruling out RMSNorm1 amplification as the driver.
- **Unknown tokens (`＊`) on external classical poetry (`200` shuffled S→T poems, `ext_ref`):** Once evaluated properly with `ext_ref` on shuffled S→T poetry (fixing an earlier bug that passed `gen_ref` onto unconverted Song Ci), `<unk>` shifts slightly **negative** (**`-0.0318` logits, `-0.11 pp` attention**, with `C_A_p = +0.0615`), while punctuation shifts strongly negative and Han shifts positive. This retires the earlier `"<unk> behaves like Han"` claim.
- **Zero-ablation robustness check (corrected):** Under zero ablation of `L0H0` in `A`, although `ΔGap(punct) = -0.2795` and `C_A_punct = +0.0023`, `ΔGap(nonpunct) = -0.7161` produces a **`+0.4366` positive between-class contrast**, improving all-token NLL (`+0.0258`) and punctuation AUROC (`+0.0241` reused / `+0.0253` fresh), with gap-only injection reproducing `98.6%` (reused) / `89.2%` (fresh) of that AUROC lift via false-positive suppression. Thus zero ablation is **not** contradicted on discrimination, though its calibration and true-punct NLL differ sharply from pos-mean.
- **Rowwise scale contraction vs. directional shape (audit addition):** Intact `L1H0` has raw QK std `0.922` (favoring non-Han `-1.504`), contracting `31.9%` to `0.628` (`-0.633`) under pos-mean ablation. Applying *only* that rowwise std contraction to clean scores (holding `-2.5 ln(d)` fixed) reproduces **`64.4%` (`+0.1571`, reused) / `69.4%` (`+0.1677`, fresh)** of `C_A_p` (`d1 = +4.23 / +4.01 pp`), nearly matching fixed-std directional rotation (`78.9%` / `69.9%`).
- **Bootstrap CI fix:** All confidence intervals in the updated JSON use proper pooled-token poem-level bootstrapping (fixing an earlier unweighted per-sequence average bug that shifted CI midpoints by `+0.014` to `+0.034`).

### 3.2 Causal interventions vs. 20 matched random token-group controls

| Causal Intervention | `A` (`C_A` ret % / ΔAUC) | `L1H0` neut (`C_A` ret % / ΔAUC) | `A_D` (`C_A` ret % / ΔAUC) |
|---|---:|---:|---:|
| Free baseline | `100.0%` / `+0.0223` | `100.0%` / `+0.0499` | `100.0%` / `+0.0078` |
| **Inject ONLY scalar Han−nonHan logit gap** | **`94.8%`** / `+0.0221` | **`104.8%`** / `+0.0515` | **`106.3%`** / `+0.0080` |
| **Clean within-cat + altered Han/nonHan mass** | **`100.2%`** / `+0.0224` | **`102.4%`** / `+0.0508` | **`104.9%`** / `+0.0080` |
| Restore all Keys (keep free `Q`) | `94.1%` / `+0.0224` | `96.0%` / `+0.0500` | `110.4%` / `+0.0085` |
| Restore `Q` magnitude (keep free `Q` dir) | **`93.7%`** / `+0.0225` | **`91.4%`** / `+0.0470` | **`97.3%`** / `+0.0078` |
| Restore `Q` direction (keep free `Q` mag) | `36.2%` / `+0.0041` | `20.1%` / `+0.0009` | `1.1%` / `-0.0001` |
| **Restore scalar Han−nonHan logit gap** | **`12.4%`** / `+0.0018` | **`-1.6%`** / `-0.0063` | **`-4.7%`** / `-0.0005` |
| **Clean Han/nonHan mass + altered within-cat** | **`0.1%`** / `-0.0019` | **`-0.1%`** / `-0.0057` | **`-3.3%`** / `-0.0004` |
| Matched random groups (`n=50`, `d=1`-cond. mass/equal-dose) | `37.4%` nec / `46.3%` suf / `50.8%` equal-dose | `12.1%` nec / `14.5%` suf / `10.5%` equal-dose | `13.2%` nec / `11.7%` suf / `10.5%` equal-dose |

*Interpretation (1.5):* Softmax invariance makes "boosting Han logits by `+c`" and "suppressing boundary logits by `-c`" mathematically equivalent as a row-wise shift; what is causally established is a **relative Han-versus-boundary pre-softmax logit shift driven jointly by passive rowwise QK score contraction (`64%–69%`) and `Q` directional rotation (`70%–79%`, `[64:]`)**, expressed spatially through `position.0`. Note that the earlier `4.7%–7.5%` random-group logit-gap figure applied a near-zero random shift (`E[dg_r] ≈ 0`); under proper `d=1`-conditioned mass-matched and equal-dose scalar controls (`n=50`), specificity is moderate in `A_original` (`50.8%` random vs `95%` real) and sharp once `L1H0` positional bias is neutralized (`10.5%–14.5%` random vs `98%–106%` real).

---

## 4. Experiment 2 — Descriptor Interactions, Transplantation & Pathway Trace

![Figure 2: Descriptor Factorial, Transplantation, and Stage Patching](figures/fig2_descriptor_interactions_transplantation.svg)

### 4.1 Reproduction of Jianing's `~你XY` contrast and vocabulary-wide extension
- **Exact clean parity (`0.00 pp` error across all 6 `X` tokens):** `呀` `64.37%`, `啊` `68.37%`, `，` `57.09%`, `。` `55.79%`, `＊` `53.08%`, `我` `66.18%`. Under our 400-poem generated reference mean, ablated `d = 1` shifts reproduce the exact qualitative split: particles `呀`/`啊` (`+0.11 / -1.02 pp`) and `＊` (`-2.10 pp`) stay flat or drop, whereas `，` (`+18.62 pp`) and `。` (`+22.21 pp`) jump strongly (`ΔP(。)` = `+1.14 / +5.39 pp`). The same sharp gap holds across three alternative prefixes (`~我XY`, `~今夜XY`, `~花XY`) and across all 384 vocabulary tokens exported in [vocab384_context_x.csv](results/vocab384_context_x.csv) (subgroup mean `Δd1`: `d0=1,d1=0,d127=0` [`呀啊`] = `-0.46 pp`; `d0=1,d1=0,d127=1` [`，␣`] = `+10.61 pp`; `d0=1,d1=1,d127=1` [`~。\n？！`] = `+15.43 pp`; `d0=0,d1=0,d127=1` [`＊`] = `-2.10 pp`; remaining 374 Han = `+2.70 ± 6.26 pp`).

### 4.2 Full `2³` factorial ablation of `{d0, d1, d127}` (input vs. output + 30 matched controls)

| Input Config (`d0,d1,d127`) | Base NLL | `D_init_p` | `C_AV_p` | `C_A_p` | Recov `C_A/D` | `Δd1` (pp) | `ΔAUROC` | `ΔGap(H−NH)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Orig_111` (On, On, On) | 2.451 | +0.5503 | +0.2248 | +0.2440 | `44.3%` | +9.39 | +0.0223 | +0.8715 |
| `C_110` (On, On, Off) | 2.448 | +0.5510 | +0.2127 | +0.2257 | `41.0%` | +9.10 | +0.0211 | +0.8531 |
| `B_101` (On, Off, On) | 2.478 | +0.4987 | +0.1769 | +0.1880 | `37.7%` | +7.69 | +0.0176 | +0.7072 |
| `F_100` (On, Off, Off) | 2.476 | +0.4971 | +0.1635 | +0.1657 | `33.3%` | +7.25 | +0.0166 | +0.6738 |
| `A_011` (Off, On, On) | 2.508 | +0.4274 | +0.0940 | +0.0947 | `22.2%` | +6.67 | +0.0113 | +0.4789 |
| `E_010` (Off, On, Off) | 2.514 | +0.4222 | +0.0877 | +0.0805 | `19.1%` | +6.38 | +0.0112 | +0.4323 |
| `D_001` (Off, Off, On) | 2.603 | +0.3358 | +0.0629 | +0.0388 | `11.5%` | +4.01 | +0.0086 | +0.1881 |
| `G_000` (Off, Off, Off) | 2.623 | +0.3340 | +0.0685 | +0.0335 | `10.0%` | +3.86 | +0.0101 | +0.1324 |
| *30 matched-norm random triplets* | *2.460* | *+0.5529* | *+0.230* | *+0.2487 ± 0.0073* | *`45.0%`* | *+9.48* | *+0.0226* | *+0.8800* |

Exact Yates effects (input-side) show **strong additivity, not `d0 × d127` synergy**:
- On `C_A_punct`: `main_d0 = +0.1440`, `main_d1 = +0.0547`, `main_d127 = +0.0150`; all 2-way and 3-way interactions are `≤ 0.0053` (`int_d0_d127 = +0.0053`, `int_d0_d1 = +0.0033`, `3-way = -0.0032`).
- Controlling for reduced initial damage (`D_init_p: +0.550 -> +0.334`), **recovery ratio `C_A_p / D_init_p` still drops from `44.3%` to `10.0%`** (`main_d0 = +23.4 pp`, `main_d1 = +8.5 pp`, `main_d127 = +3.1 pp`).
- Output-side ablation (`G_000`) leaves `d1 = +9.39 pp` and `ΔGap = +0.8715` bit-exact invariant and preserves `ΔAUROC = +0.0236`, while lowering `C_A_p` (`+0.244 -> +0.125`, `recov = 29.6%`) via unembedding logit scaling.

### 4.3 Counterfactual descriptor transplantation (`呀`/`啊` ↔ `，`/`。`)
- Self-transplantation (`呀 -> 呀`) gives exact `0.000000 pp` error; 10 unrelated 3-dim substitutions stay at baseline (`-0.56 ± 0.33 pp` and `+20.47 ± 0.16 pp` vs. `-0.46` and `+20.41 pp`).
- **Transplanting `d127` alone has zero (or wrong-sign) effect** (`呀/啊`: `-0.46 -> -1.01 pp`; `，/。`: `+20.41 -> +20.40 pp`). Transplanting **all three `{d0, d1, d127}`** at `X` moves only `+2.98 pp` (`14%` of the `20.87 pp` gap) on `呀/啊` and `-1.68 pp` (`8%`) on `，/。` (vocabulary-wide with recomputed ref means: `+3.95 pp` / `+18.22 pp`).
- **Natural-context reconciliation of `~你XY` sign:** In `~你，Y` and `~你。Y`, `L0H0` ablation pushes `L1H0` attention onto punctuation (`X`) **up** (`+18.6 / +22.2 pp`), the opposite sign from Exp 1's `-8.32 pp` off punctuation. Inspecting natural `Gen-200` sequences resolves this cleanly: at **clause-opening** non-punctuation positions immediately following `，/。` (`n = 1,083`), `L0H0` ablation shifts `d = 1` attention **onto `，/。` by `+20.14 pp`**, matching `~你XY` in both sign and magnitude, whereas at **clause-ending** punctuation targets (`n = 1,784`), `L0H0` ablation shifts `d = 1` attention `+10.94 pp` onto Han (and `-8.32 pp` off earlier punctuation). On-manifold renormalized swaps of `{d0, d1, Block 2}` still fail to close the `呀/啊` vs. `，/。` gap (`-0.46 pp -> -0.38 pp`), confirming `W_word` dominates.

### 4.4 Stage-by-stage activation patching trace of `{0, 1, 127}`

| Stage Patching Condition | `D_init_p` | `C_AV_p` | `C_A_p` | Recov `C_A/D` | `ΔGap(H−NH)` | `Δd1` (pp) | `ΔAUROC` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M_orig` baseline | +0.5503 | +0.2248 | +0.2440 | `44.3%` | +0.8715 | +9.39 | +0.0223 |
| `M_no3` baseline (input `{0,1,127}` = 0) | +0.3340 | +0.0685 | +0.0335 | `10.0%` | +0.1324 | +3.86 | +0.0101 |
| Restore into `M_no3`: `L0H0` only | +0.4605 | +0.0320 | +0.0488 | `10.6%` | +0.4413 | +5.10 | +0.0045 |
| Restore into `M_no3`: `L0MLP` only | +0.3936 | +0.0804 | +0.0692 | `17.6%` | +0.3389 | +4.97 | +0.0090 |
| Restore into `M_no3`: `L1H0 Q` only | +0.3332 | +0.0747 | +0.0431 | `12.9%` | +0.3612 | +3.50 | +0.0103 |
| Restore into `M_no3`: `L1H0 K` only | +0.3580 | +0.0769 | +0.0919 | `25.7%` | +0.4629 | +8.86 | +0.0137 |
| Restore into `M_no3`: `L1H0 QK` | +0.3570 | +0.1047 | +0.1215 | `34.0%` | +0.8715 | +9.39 | +0.0148 |
| Restore into `M_no3`: `L1H0 V` only | +0.3439 | +0.0490 | +0.0595 | `17.3%` | +0.1324 | +3.86 | +0.0060 |
| **Restore into `M_no3`: `L1H0 QKV` (Full transfer — teleported)** | +0.4014 | **+0.2081** | **+0.2314** | *(retires 57.7%)* | **+0.8715** | **+9.39** | **+0.0206** |
| **2×2 `L1H0 QKV`: Clean Baseline Only (`BaseOnly`)** | +0.5469 | +0.3387 | **+0.1454** | `26.6%` | +0.3408 | +4.23 | +0.0176 |
| **2×2 `L1H0 QKV`: Ablation Delta Only (`DeltaOnly`)** | +0.3547 | +0.0882 | **+0.0535** | `15.1%` | +0.5307 | +5.16 | +0.0044 |
| Corrupt in `M_orig`: `L1H0 Q` only | +0.5502 | +0.1539 | +0.1733 | `31.5%` | +0.4629 | +8.86 | +0.0195 |
| Corrupt in `M_orig`: `L1H0 K` only | +0.4689 | +0.0835 | +0.0855 | `18.2%` | +0.3612 | +3.50 | +0.0066 |
| Corrupt in `M_orig`: `L1H0 V` only | +0.4799 | +0.1155 | +0.1306 | `27.2%` | +0.8715 | +9.39 | +0.0176 |

*Correction on Exp 2.4 (`57.7%` dynamic pathway retired):* The original `restore_into_no3__L1H0_QKV` row copied *both* clean and ablated `Q/K/V` from `M_orig` into `M_no3` (teleporting the entire upstream Layer-0 state) and divided by `M_no3`'s smaller `D_init_p` (`0.401`), inflating recovery (`57.7%`) above intact `M_orig` (`44.3%`). A clean `2×2` crossing of donor vs. recipient clean baseline and ablation delta (`RR = +0.0335`, `BaseOnly = +0.1454`, `DeltaOnly = +0.0535`, `Full = +0.2314`, `Interaction = +0.0660` on `C_A_p`; `+0.0987` interaction on `C_AV_p`) shows that static clean `{0,1,127}` representations and their interaction with `ΔQ` dominate over dynamic delta transfer alone. Static `K` (`-65%` when corrupted) and static `V` (`-46%`) remain jointly necessary.

---

## 5. Assessment of Alternative Explanations & Corrections to Previous Conclusions

### Alternative explanations evaluated
1. **Competitive softmax normalization:** Real for spatial expression (softmax turns a scalar logit gap into redistributed probabilities), but the underlying shift is a genuine pre-softmax gap (`ΔGap = +0.8715`, `95% CI [+0.845, +0.952]`) rather than a pure normalization illusion; injecting the scalar gap alone reproduces `95%–106%` of `C_A_p`.
2. **RMSNorm rescaling:** Ruled out as the cause of the pre-softmax shift—freezing `RMSNorm1` actually *increases* $\Delta S_Q$ from `+0.869` to `+1.051`, and restoring `Q` magnitude while keeping `Q` direction retains `91%–97%` of `C_A_p`.
3. **Ablation distributional artifacts & Zero ablation:** Under zero ablation of `L0H0`, `ΔGap_punct` is `-0.2795` and `C_A_p = +0.0023`, but `ΔGap_nonpunct = -0.7161` preserves a `+0.4366` between-class contrast, improving all-token NLL (`+0.0258`) and punctuation AUROC (`+0.0241` reused / `+0.0253` fresh, `89%–99%` reproduced by gap-only injection via false-positive suppression). Calibration differs from pos-mean, but discrimination survives.
4. **Descriptor magnitude / embedding scale:** Ruled out by 30 input-Frobenius-norm-matched random triplets (`C_A_p = +0.2487 ± 0.0073`, `ΔGap = +0.8800`, vs. `+0.0335` and `+0.1324` for `{0,1,127}`).
5. **Changes in baseline predictive ability & initial damage differences:** Removing `{0,1,127}` does cut `D_init_p` by `39%` (`+0.550 -> +0.334`), so raw `C_A_p` overstates the drop—but recovery ratio `C_A_p / D_init_p` still falls `4.4×` (`44.3% -> 10.0%`), and randomization control `H1` (`D_init_p = +0.679` with random `L1H0`) recovers only `0.2%`.
6. **Generic attention redistribution & passive scale contraction:** Under proper `d = 1`-conditioned mass-matched and equal-dose scalar controls (`n = 50`), random groups carry `37.4%` nec / `46.3%` suf / `50.8%` equal-dose shifts in `A_original`, dropping to `10.5%–14.5%` once `L1H0`'s positional bias is neutralized (vs. `98%–106%` for Han-vs-nonHan). Meanwhile, pure rowwise QK std contraction reproduces `64.4%–69.4%` of `C_A_p` alongside directional rotation (`70%–79%`), framing the effect as passive relaxation + directional shift rather than active Han-seeking self-repair.

### Corrections and refinements to earlier conclusions
1. **"`d = 1` spotlight" -> "Boundary-vs-Han pre-softmax relaxation + rotation funneled by `position.0`":** Earlier notes treated `d = 1` concentration as the core mechanism. It is the spatial expression of a pre-softmax boundary-vs-Han logit shift (`64%–69%` rowwise std contraction + `70%–79%` directional rotation) when `L1H0` has `-2.5 ln(d)`.
2. **"`{0, 1, 127}` non-Han synergy" -> "Additive `d0` + `d1` boundary markers (`d127` minor; `<unk>` slightly negative under clean `ext_ref`)":** `d0` (`67%`) and `d1` (`26%`) act additively; `d127` contributes `~7%`, and once evaluated on shuffled S→T poetry with `ext_ref`, `<unk>` shifts slightly negative (`-0.032` logits, `-0.11 pp`), retiring the earlier `"<unk> behaves like Han"` claim.
3. **"`d127` / `{0,1,127}` explains `呀/啊` vs. `，/。` in `~你XY`" -> "Contradicted; `W_word` carries `50%–65%`, and sign reconciles with natural clause openings":** Swapping `{0,1,127}` moves `8%–14%` of the gap while `W_word` carries `50%–65%`; the `+18.6 / +22.2 pp` upward shift onto `，/。` matches natural `Gen-200` clause openings (`+20.14 pp`, `n = 1,083`).
4. **Zero ablation & Exp 2.4 (`57.7%`):** Zero ablation is **not** contradicted on punctuation discrimination (`+0.4366` between-class contrast, `+0.0241/+0.0253` AUROC lift, `89%–99%` gap-only AUROC recovery), though its calibration differs from pos-mean. Exp 2.4's `57.7%` dynamic `L1H0_QKV` claim is retired in favor of the clean `2×2` crossing (`BaseOnly +0.1454`, `DeltaOnly +0.0535`, `Interaction +0.0660`).

---

## 6. Claim–Evidence Table

| Claim | Classification | Evidence Summary |
|---|---|---|
| Under pos-mean `L0H0` ablation, `L1H0` increases the pre-softmax Han-vs-boundary logit gap (`+0.872` punct vs. `+0.081` non-punct) | **Established** | Direct instrumentation across `A`, `L1H0_neutral`, `A_D`; `95% CI [+0.845, +0.952]`; `H1` control `-0.002`. |
| The pre-softmax gap shift is driven by Query direction (`[64:]` half), not Key changes or RMSNorm1 rescaling | **Established** | Exact bilinear identity (`ΔS_Q = 99.7%`, `[64:] = 87.4%`, `RMS-frz = +1.051`); restoring `Q` mag retains `91%–97%` of `C_A_p`, restoring `Q` dir drops to `1%–36%`. |
| That single scalar Han-vs-boundary gap is necessary and sufficient for QK compensation | **Supported (with `d=1` & contraction caveats)** | Injecting gap alone retains `95%–106%` of `C_A_p` and `~100%` of `ΔAUROC`; `d=1`-cond. random controls carry `50.8%` equal-dose shift in `A_original`, dropping to `10.5%–14.5%` in `L1H0_neutral_only`/`A_D`. Pure rowwise std contraction reproduces `64%–69%` of `C_A_p`. |
| `L1H0`'s `-2.5 ln(d)` prior is unnecessary for compensation but funnels it onto `d = 1` and drives Tang-meter collapse | **Established (Step 400 inference-time)** | Head-split `L1H0_neutral_only` raises `C_A_p` (`+0.334`) and `ΔAUROC` (`+0.050`) while collapsing `d1` (`+1.55 pp`) and meter contrast (`+0.049`). |
| `{d0, d1, d127}` act additively (`d0 > d1 >> d127`) across upstream `Q`, static `K`, and static `V` | **Established (retiring `57.7%` dynamic claim)** | Exact `2³` Yates decomposition (interactions `≤ 0.005`); clean `2×2` crossing shows static `BaseOnly` (`+0.145`) + interaction (`+0.066`) dominate `DeltaOnly` (`+0.054`); static `K` (`-65%`) and `V` (`-46%`) are jointly required. |
| Trained `L1H0` weights are required at Step 400 under measured initial damage | **Established** | Randomization control `H1` (`D_init_p = +0.679`) recovers `0.2%` vs. `40.9%` in `A`. |
| Training actively selected for `L0H0 -> L1H0` backup (vs. emergent overlap of trained punctuation heads) | **Tentative** | Single Step-400 checkpoint (`N = 1`) cannot separate explicit backup selection from overlapping task features without training trajectories. |
| The `d0 × d127` interaction or `d127` alone explains why `呀/啊` diverge from `，/。` in `~你XY` | **Contradicted** | `d127` swap gives `-1.01 / +20.40 pp` (zero/wrong sign); `{0,1,127}` explains `8%–14%`, while `W_word` alone carries `50%–65%` (and upward shift onto `，/。` matches natural clause openings `+20.14 pp`). |
| Zero ablation retains boundary-vs-Han punctuation discrimination despite distinct NLL calibration | **Supported (reversing earlier "Contradicted")** | `ΔGap(p) = -0.2795` vs. `ΔGap(np) = -0.7161` yields `+0.4366` contrast, `+0.0258` all-token NLL, and `+0.0241/+0.0253` AUROC lift (`89%–99%` gap-only AUROC recovery via FP suppression), even though `C_A_p = +0.0023`. |

---

## 7. Shareable Summaries

### Short summary for Jianing
> Hi Jianing — we ran a final zero-training pass tying together your `~你XY` and `{0, 1, 127}` findings with pre-softmax decomposition and head-level positional ablations:
> 1. **Exact clean parity on `~你XY`** (`64.37%`–`68.37%` particles vs. `55.79%`–`57.09%` punct, replicated across 3 extra prefixes and all 384 vocab tokens), **plus a sharp negative result on `{0, 1, 127}` transplantation:** swapping `d127` alone moves `呀/啊` and `，/。` by `≤ 0.6 pp`, and swapping all three `{0, 1, 127}` moves only `8%–14%` of the `20.9 pp` gap. Learned `W_word` alone carries `50%–65%` of that contrast, with the remaining 125 descriptor dims carrying `35%–50%`.
> 2. **In the `2³` factorial on natural sequences, `{0, 1, 127}` are additive (`d0` 67%, `d1` 26%, `d127` ~7%, negligible interactions)**—and stage patching shows they act simultaneously through `L1H0`'s static Keys (`-65%` when corrupted), static Values (`-46%`), and upstream `Q` (`-29%`), even after controlling for the `39%` drop in initial `L0H0` damage (`recovery: 44.3% -> 10.0%`).
> 3. **Underlying computation:** `L1H0` isn't fundamentally a `d = 1` spotlight—it's a pre-softmax boundary-vs-Han shift combining passive rowwise QK score contraction (`64%–69%` of `C_A_p`) with `Q` directional rotation (`70%–79%`, `[64:]` half, `ΔGap = +0.872` at punct vs. `+0.081` non-punct). Neutralizing `-2.5 ln(d)` on `L1H0` alone actually raises `C_A` (`+0.334`) and `ΔAUROC` (`+0.050`) while shedding weight diffusely off prior punctuation (`-13.25 pp`) onto Han characters, and cleanly separates real Han-vs-nonHan swaps from `d=1`-conditioned random controls (`10.5%–14.5%` random vs `98%–106%` real). Note two audit updates: on shuffled S→T classical poetry with `ext_ref`, `<unk>` shifts slightly negative (`-0.032` logits, `-0.11 pp`), and under zero ablation of `L0H0`, a `+0.437` between-class contrast still preserves `+0.024–+0.025` AUROC lift via false-positive suppression even though `C_A_p = +0.002`.

### Short summary for the mechanistic interpretability community
> In a 639K-parameter, 2-layer Traditional Chinese poetry transformer trained by OpenAI's EIM-1 agents ("Daughter", Step 400, `N = 1` checkpoint), position-matched mean ablation of `L0H0` induces conditional punctuation coupling in `L1H0` (`C_AV = +0.225` nats Gen-200 / `+0.193` Fresh-200, `C_A = +0.244 / +0.242`, `+0.022 / +0.024` binary punctuation AUROC). A pre-softmax decomposition, head-level positional split, `2³` descriptor factorial, `2×2` baseline×delta crossing, and randomization controls characterize the circuit:
> - **Mechanism:** Intact `L1H0` favors non-Han (`-1.504`); ablating `L0H0` contracts raw QK std by `31.9%` and rotates `L1H0`'s Query direction in the unshifted `[64:]` half (`99.7%` Q-term; `RMSNorm1`-only freezing increases rather than reduces it), opening a `+0.872` pre-softmax gap at punctuation targets (`+0.081` non-punct). Pure rowwise std contraction reproduces `64%–69%` of `C_A_p` alongside directional rotation (`70%–79%`). Injecting the scalar per-row gap reproduces `95%–106%` of QK compensation and `~100%` of AUROC lift (`d=1`-cond. random controls carry `50.8%` equal-dose shift in `A_original`, dropping to `10.5%–14.5%` once `L1H0` positional bias is neutralized).
> - **Role of priors:** Neutralizing `L1H0`'s frozen `-2.5 ln(d)` positional bias *increases* QK compensation (`+0.334` nats, `ΔAUROC = +0.050`) while removing the `d = 1` spike (`+1.55 pp`)—showing `position.0` acts as a spatial funnel rather than the core mechanism. Frozen descriptor dims `d0` and `d1` act additively (`d0 > d1 >> d127`) primarily through static baseline representations (`BaseOnly +0.145`) and baseline×delta interaction (`+0.066`) across static `K` (`-65%`) and `V` (`-46%`).
> - **Controls & boundary conditions:** Randomizing only `L1H0` in the intact trained model preserves large initial damage (`D_init = +0.679`) yet drops recovery from `40.9%` to `0.2%`. Under zero ablation of `L0H0`, `C_A_p` is near zero (`+0.002`) yet a `+0.437` between-class contrast still drives `+0.024–+0.025` AUROC lift via false-positive suppression. Synthetic `~你XY` contrasts match natural clause openings (`+20.14 pp` onto `，/。`) and are driven primarily by learned `W_word` (`50%–65%`), not `{0, 1, 127}` (`8%–14%`).

---

## 8. Documented Future Opportunities (Not Pursued Here)

- **From-scratch architecture-matched replicas** (with/without descriptors and with trainable vs. frozen positional slopes) to measure training-time emergence of `L0H0`/`L1H0` overlap and separate Step-400 reliance from sample efficiency.
- **Per-neuron decomposition of `L0MLP` and `L1MLP`** (`256` ReLU units, `0` dead) to trace how `L0MLP` amplifies `{d0, d1}` into `L1H0`'s Query direction.
- **Four-way matched external evaluation** on Jianing's 96 archived 64-char sequences and 20 matched quadruplets (EIM-1 / Daughter / Tang / Modern) once shared under a common split.
- **Blind fluent Chinese linguist annotation** of the 96 recovered binary semantic tags and idiosyncratic entries (`dim 48`, `dim 94`, `債` in `dim 44`, zero-count `貓`/`幸`).
