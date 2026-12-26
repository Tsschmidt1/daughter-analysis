# Workstream 3: Cross-Artifact Consistency Audit & Discrepancy Resolution

**Target Repository:** `./`  
**Audit Date:** December 25, 2026  
**Audit Invariants Verified:**
1. `checkpoint/` untouched (strictly read-only).
2. **Zero existing files modified** in `./` (`PAPER_I_REPORT.md`, `src/*`, `results/*`, `figures/*`, `manifest/*`, `data/*`, `archive/*` all preserved intact).
3. Programmatic verification script: [ws3_consistency_audit.py](audit/ws3_consistency_audit.py)  
4. Machine-readable claim manifest (`136` claims, `16` figure/gallery audits): [claim_evidence_manifest.json](audit/claim_evidence_manifest.json)

---

## 1. Executive Summary Scorecard

Every quantitative claim, table cell, sample size, confidence interval, $p$-/$q$-value, threshold, mathematical formula, hypothesis verdict, and embedded SVG figure label across [PAPER_I_REPORT.md](PAPER_I_REPORT.md), both `manifest/*.json` files, all `11` `results/*.json` files, all `16` scripts in `src/`, [archive/cdn_sampler_index.html](archive/cdn_sampler_index.html), [figures/index.html](figures/index.html), and all `15` SVG figures (`fig01`–`fig15`) was cross-checked programmatically and manually.

### 1.1 Claim-Level Scorecard (`N = 136` Structured Claims)

| Audit Status | Count | Share | Interpretation |
|---|---:|---:|---|
| **`VERIFIED_EXACT`** | **96** | `70.6%` | Matches authoritative JSON / checkpoint / code to reported precision |
| **`ROUNDING_ONLY`** | **6** | `4.4%` | Harmless tie-breaking or weighting differences (`68.3%` vs `68.4%`, `.xxx5` half-to-even, `1.04e-15` vs `1.05e-15`, `.143` vs `.144`) |
| **`DESIGN_DIFFERENCE_UNEXPLAINED`** | **7** | `5.1%` | Both values are genuine for their own scripts, but methodological differences go undisclosed (`1.796` vs `2.5702` repetition NLL, `26.6×` vs `27.7×` bigram lift, 4-char vs 6-char punct mask, global vs positional Mean ablation, `19.4%`/`19.7%`/`20.0%` copy mass) |
| **`AMBIGUOUS`** | **5** | `3.7%` | Accurate as narrowly stated, but omits crucial context (`57,714` vs `57,330` Laplace `+1` matching CDN `1,689 excerpts / 163 KB`; `th=0.0` blow-up omitted; `-0.013` single-ablation ΔNLL on mixed Tang placed inline with Shapley ranks; `SIMP_TO_TRAD_DAUGHTER` duplicate keys) |
| **`STALE_FIGURE`** | **6** | `4.4%` | Manuscript updated for Phase 6, but pre-Phase-6 SVG (`generate_figures.py`) or stale ID (`H6` in `fig12`) not harmonized (`fig01`, `fig08`, `fig10`, `fig12`, `index.html`) |
| **`DISCREPANCY`** | **16** | `11.8%` | Genuine factual, transcription, statistical, sample-size, or indexing error requiring correction before submission |
| **TOTAL CLAIMS AUDITED** | **136** | **`100.0%`** | Full machine-readable traceability in [claim_evidence_manifest.json](audit/claim_evidence_manifest.json) |

### 1.2 Figure & Gallery Scorecard (`N = 16` Artifacts: `fig01`–`fig15` + `index.html`)

| Figure Generation Batch | Generator Script | Fully Consistent | With Issues | Affected Artifacts |
|---|---|---:|---:|---|
| **Original Phase 1–5 SVGs** (`03:26 UTC`) | [generate_figures.py](src/generate_figures.py) | **1** (`fig02`) | **8** | `fig01`, `fig04`, `fig05`, `fig06`, `fig07`, `fig08`, `fig10`, `fig11` |
| **Peer-Review Hardened v2 SVGs** (`03:58 UTC`) | [generate_figures_v2.py](src/generate_figures_v2.py) | **5** (`fig03`, `fig09`, `fig13`, `fig14`, `fig15`) | **1** | `fig12` (minor stale `H6` ID) |
| **HTML Figure Gallery** (`04:00 UTC`) | Manual / v2 | **0** | **1** | `figures/index.html` (`fig08`/`fig10` captions mismatch stale SVGs) |
| **TOTAL** | — | **6 / 16 (`37.5%`)** | **10 / 16 (`62.5%`)** | See Section 6 for complete figure-by-figure breakdown |

> **Bottom Line:** The paper's core scientific findings—exact numerical reconstruction, logarithmic positional laws, baseline-induced Shapley sign reversals, `L0H0↔L1H0` Hydra backup, `L1H0` sequence-order specialization, Pointer split-key induction localization, and external poetry replication—**all hold robustly in the underlying JSON data**. However, the audit uncovered **several high-severity reporting/transcription errors** (especially in Section 4.1's `Refrain Copy Prob` column, Section 3.4's Exp C Wilcoxon $p$-values, Section 3.2's Exp B super-additivity CIs, Section 2.2's greedy rollout length, Section 4.2's `d=5`/`d=1` distance labels, Section 7's `<25s` runtime, and `fig08`/`fig10`/`fig11`) plus **important unexplained design differences** that must be corrected before peer-review submission.

---

## 2. Deep-Dive Resolution 1: Activation Patching Threshold (`0.3` vs `0.5` nats)

### 2.1 Exact Provenance Trace Across Code, JSONs, Figures, and Manuscript

1. **Authoritative Phase 5 Filter (`> 0.5 nats`):** In [phase5_mechanistic.py](src/phase5_mechanistic.py#L482), the initial patching evaluation strictly filtered on `valid = gap > 0.5` (`n = 400` pairs per category, RNG seed `10500` after advancing past `1000 × 31` random integers on line 153). That exact `0.5`-nat threshold produced [phase5_results.json](results/phase5_results.json) (`5_3_activation_patching`) and [fig08_activation_patching.svg](figures/fig08_activation_patching.svg) (`generate_figures.py`). Notably, **`0.3` never existed in Phase 5** (neither in `phase5_mechanistic.py`, `phase5_results.json`, nor `archive/exploratory/`).
2. **Exact Prompt & Seed Identity in Phase 6A:** In [phase6a_stats_patching_shapley.py](src/phase6a_stats_patching_shapley.py#L77-L79), `build_exact_patching_datasets()` explicitly initializes `np.random.default_rng(10500)` and consumes `_ = rng.integers(0, 384, size=(1000, 31))` to replicate `phase5_mechanistic.py`'s **exact prompt tensors**. Programmatic cross-checking confirms **100% identical `n_retained`** across all 7 categories at `th_0.5` and **`max_mean_diff = 0.000050`** (pure 4-decimal vs 5-decimal JSON rounding) between `phase5_results.json` and `phase6a_stats_patching_shapley.json["problem4_patching_sensitivity"][cat]["normalized_by_threshold"]["th_0.5"]`.
3. **Origin of `0.3` nats:** `0.3` nats was introduced solely in Phase 6A ([phase6a_stats_patching_shapley.py](src/phase6a_stats_patching_shapley.py#L218)) as one of five sensitivity thresholds **`{0.0, 0.1, 0.3, 0.5, 1.0}` nats** alongside the **unnormalized all-400 $\Delta \log P$** primary table (`PAPER_I_REPORT.md` Section 3.3).

### 2.2 Complete Retention & Recovery Table Across All Five Thresholds (`phase6a_stats_patching_shapley.json`)

| Category (`n_total = 400`) | `th=0.0` (`>1e-6`) | `th=0.1` | `th=0.3` | **`th=0.5` (= Phase 5)** | `th=1.0` | `P5 == P6A(0.5)` | Primary Unnorm. All-400 Top Fwd ($\Delta \log P$, $q$) |
|---|---:|---:|---:|---:|---:|---|---|
| **Punctuation** | `326` (`81.5%`) | `310` (`77.5%`) | `262` (`65.5%`) | **`220` (`55.0%`)** | `130` (`32.5%`) | Exact (`Δ≤5e-5`) | `L0MLP` (`+0.6123`, $q=6.6\times10^{-29}$) |
| **Reduplication** | `399` (`99.8%`) | `399` (`99.8%`) | `399` (`99.8%`) | **`398` (`99.5%`)** | `397` (`99.2%`) | Exact (`Δ≤5e-5`) | `L0H1` (`+0.9097`, $q=0$) |
| **Idiom Completion** | `395` (`98.8%`) | `394` (`98.5%`) | `392` (`98.0%`) | **`390` (`97.5%`)** | `377` (`94.2%`) | Exact (`Δ≤5e-5`) | `L0MLP` (`+1.0690`, $q=0$) |
| **Pronoun Selection** | `400` (`100.0%`) | `400` (`100.0%`) | `400` (`100.0%`) | **`400` (`100.0%`)** | `399` (`99.8%`) | Exact (`Δ≤4e-5`) | `L0MLP` (`+1.5982`, $q=0$) |
| **Semantic Assoc.** | `350` (`87.5%`) | `350` (`87.5%`) | `348` (`87.0%`) | **`342` (`85.5%`)** | `323` (`80.8%`) | Exact (`Δ≤5e-5`) | `L0MLP` (`+0.7760`, $q=0$) |
| **Refrain Cont.** | `400` (`100.0%`) | `400` (`100.0%`) | `399` (`99.8%`) | **`399` (`99.8%`)** | `396` (`99.0%`) | Exact (`Δ≤5e-5`) | `L0H1` (`+0.0949`, $q=0.46$ n.s.); Rev `Pointer` (`+2.4691`) |
| **Order Sensitivity** | `320` (`80.0%`) | `200` (`50.0%`) | `200` (`50.0%`) | **`160` (`40.0%`)** | `80` (`20.0%`) | Exact (`Δ≤5e-5`) | `L1H0` (`+0.5716`, $q=0$) |

### 2.3 Three Hidden Patching Issues Discovered

1. **Omission of `th=0.0` Denominator Blow-Up (`CLM-067`):** `PAPER_I_REPORT.md` Section 3.3 (L155) says five thresholds `{0.0, 0.1, 0.3, 0.5, 1.0}` were evaluated and (L167) claims "`L1H0` dominates every single threshold", then lists only `th=0.1, 0.3, 0.5, 1.0`. At **`th=0.0`** (`n = 320`), dividing by near-zero `gap ∈ (1e-6, 0.1]` causes normalized means to blow up (`L1H0 = +425.7%`, `L0MLP = -421.0%`, `Pointer = +95.3%`; median `L1H0 = +78.6%`). Including `th=0.0` explicitly actually *strengthens* the methodological argument for unnormalized all-400 reporting.
2. **Stale `fig08_activation_patching.svg` (`CLM-011`, `CLM-059`, `CLM-106`):** `fig08` was NOT updated by `generate_figures_v2.py`. It still displays **only** Phase 5's `gap > 0.5` filtered normalized percentages (without even mentioning the `0.5`-nat threshold on the graphic) and uses uncorrected `p < 0.001` instead of Phase 6A's BH-FDR $q$-values and unnormalized all-400 $\Delta \log P$.
3. **Internal Contradiction Inside `fig08_activation_patching.svg`:** On Order Sensitivity (`n=160`), `phase5_results.json` gives `L1H0 fwd_recovery.mean = 0.58498` (`58.498%`). In `generate_figures.py`, the heatmap cell formats `f"{v*100:+.0f}%"` → **`+58%*`**, while the hardcoded footer text two inches below prints **`L1H0 drives Order Sensitivity (+59%*)`**! Meanwhile, `PAPER_I_REPORT.md` Section 3.3 reports `+58.5%`.

**Authoritative Resolution:** [phase6a_stats_patching_shapley.json](results/phase6a_stats_patching_shapley.json) (`unnormalized_all400` as primary + `normalized_by_threshold` across `{0.0, 0.1, 0.3, 0.5, 1.0}` as sensitivity check) is authoritative. Regenerate `fig08` from `phase6a` and report `th=0.0` transparently.

---

## 3. Deep-Dive Resolution 2: Repetition NLL Baseline (`1.796` vs `2.5702`)

### 3.1 Exact Side-by-Side Experimental Comparison

Both `1.796` (Section 2.4, L98; `fig05`) and `2.5702` (Section 4.1, L195; `fig13`) are **100% mathematically faithful** to their respective JSON files—they differ by **`+0.774` nats** because Phase 3 and Phase 6B constructed **two legitimately different synthetic repetition benchmarks**:

| Benchmark Parameter | Phase 3 (`1.796`) — [phase3_positional.py](src/phase3_positional.py#L204-L273) | Phase 6B Exp A (`2.5702`) — [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py#L176-L236) | Why Phase 6B NLL Is Higher (`+0.774` nats) |
|---|---|---|---|
| **RNG Seed** | `10300` | `10800` | Independent prompt draws |
| **Sample Size (`N`)** | `1,000` sequences | `500` sequences | Different corpus size |
| **Sequence Template** | `([0] + (5 chars + [2]) * 6)[:32]` (`T = 32`) | `[0] + 6 chars + [2] + 6 chars + [2] + 6 chars + [2]` (`T = 22`) | Shorter period (`6` vs `7`), **~5 occurrences vs 3 occurrences** |
| **Vocab Sampling Pool** | `rng.integers(3, 180)` (top-180 frequent tokens!) | `rng.integers(10, 320)` (excludes ultra-common IDs `3..9` and extends into rare IDs `180..319`!) | Much steeper negative unigram biases in Phase 6B |
| **Scored Positions** | `t = 16..31` (second half: **3rd, 4th, & 5th** repeats) | `t = 8..21` (**1st & 2nd** repeats only) | Higher multiplicity (`3–5×` vs `1–2×`) boosts Pointer copy mass |
| **Baseline Rep NLL** | **`1.7962`** (`fig05`: `1.80`) | **`2.5702`** (`fig13`: `2.57`) | Harder motifs + lower multiplicity = `+0.774` nats higher baseline |
| **All-Shift-OFF Rep NLL** | `B_no_shift` = **`3.9585`** (`Δ = +2.1623`) | `C_no_both_shift` = **`4.5637`** (`Δ = +1.9935`) | Both show ~`+2.0–2.2` nat collapse when split-key shift is removed |
| **Associated Figure** | [fig05_positional_mechanisms.svg](figures/fig05_positional_mechanisms.svg) | [fig13_split_key_isolation.svg](figures/fig13_split_key_isolation.svg) | Neither figure labels its benchmark construction! |

### 3.2 Classification & Proposed Clarifying Wording

- **Classification:** `DESIGN_DIFFERENCE_UNEXPLAINED` (legitimate experimental design difference, NOT a numerical bug, but currently a reporting ambiguity—especially on L191 where Section 4.1 cites Phase 3's `+2.16` nats in the sentence immediately preceding a table whose total shift collapse is `+1.994` nats from baseline `2.5702`).
- **Proposed Clarifying Wording:**
  - **Section 2.4 (L98):** Change `improves synthetic repetition (1.796 → 1.231)` to `improves synthetic repetition on our Phase 3 high-multiplicity benchmark (1,000 sequences of 5-char frequent motifs repeated ~5×, scored on the second half: 1.796 → 1.231 nats)`.
  - **Section 4.1 (L191):** Change `degraded synthetic repetition NLL by +2.16 nats (Phase 3), leaving open...` to `degraded synthetic repetition NLL by +2.16 nats on Phase 3's 5-char×5-repeat benchmark (baseline 1.796). To isolate the mechanism on a stricter, lower-multiplicity repetition suite (500 sequences of 6-char motifs sampled from broader vocabulary IDs 10–319 repeated twice, baseline NLL = 2.5702), we ran the full 2 × 2 factorization...`
  - **Figures 5 & 13:** Add compact benchmark subtitles (`Phase 3: 5-char×5-repeat` on `fig05`; `Exp A: 6-char×2-repeat` on `fig13`).

---

## 4. High-Severity Genuine Discrepancies Discovered (`DISCREPANCY`)

### 4.1 Experiment A "Refrain Copy Prob" Column Completely Mismatched (`CLM-083` — CRITICAL)

In [PAPER_I_REPORT.md](PAPER_I_REPORT.md#L195-L204) (Section 4.1), **every single cell** in the `Refrain Copy Prob` column AND the prose summary below the table contradict [phase6b_experiments_abc.json](results/phase6b_experiments_abc.json) by nearly **2×** (and invert the sign of the `L0H0` effect!):

| Configuration | Manuscript (`PAPER_I_REPORT.md` L195–L202) | Authoritative JSON (`phase6b_experiments_abc.json`) | Error |
|---|---:|---:|---|
| **Baseline (All Shift ON)** | `13.8%` | **`7.44%` (`7.4%`)** | Overstated by `+6.4 pp` (`1.85×`) |
| **A: No Transformer Shift** | `12.6%` | **`6.58%` (`6.6%`)** | Overstated by `+6.0 pp` (`1.91×`) |
| **B: No Pointer Shift** | `1.4%` | **`0.88%` (`0.9%`)** | Overstated by `+0.5 pp` (`1.59×`) |
| **C: No Shift Anywhere** | `1.3%` | **`0.72%` (`0.7%`)** | Overstated by `+0.6 pp` (`1.81×`) |
| **Per-head: `L0H0` shift OFF** | `13.4%` *(down vs base!)* | **`7.86%` (`7.9%`)** *(UP vs base!)* | Wrong value AND wrong direction! |
| **Per-head: `L0H1` shift OFF** | `13.6%` | **`7.30%` (`7.3%`)** | Overstated by `+6.3 pp` |
| **Per-head: `L1H0` shift OFF** | `12.7%` | **`6.86%` (`6.9%`)** | Overstated by `+5.8 pp` |
| **Per-head: `L1H1` shift OFF** | `13.1%` | **`7.08%` (`7.1%`)** | Overstated by `+6.0 pp` |
| **Prose Drop Ratio (L204)** | `10×` (`13.8% → 1.4%`) | **`8.5×`** (`7.44% → 0.88%`) | Should be `8.5× (7.4% → 0.9%)` |

*(Grep across the entire repository confirms `13.8` appears ONLY in `PAPER_I_REPORT.md`, nowhere in any JSON or script.)*

### 4.2 Experiment C Wilcoxon $p$-Values Overstated by 3–92 Orders of Magnitude (`CLM-071`, `CLM-073` — CRITICAL)

In [PAPER_I_REPORT.md](PAPER_I_REPORT.md#L178-L179) (Section 3.4), five significant Wilcoxon $p$-values are drastically overstated relative to [phase6b_experiments_abc.json](results/phase6b_experiments_abc.json) (`experiment_C_L1H1_generation_diversity.paired_diff_*`):

| Condition & Metric | Manuscript Claim | Exact JSON `wilcoxon_p` | Order-of-Magnitude Error |
|---|---|---|---|
| **Zero-Ablated: `Distinct-1`** | `$p < 10^{-9}$` | **`1.314 × 10⁻⁵`** | Overstated by **4 orders** |
| **Zero-Ablated: `Distinct-2`** | `$p < 10^{-9}$` | **`1.650 × 10⁻⁶`** | Overstated by **3 orders** |
| **Zero-Ablated: `Cond. Entropy`** | `$p < 10^{-100}$` | **`2.051 × 10⁻³⁵`** | Overstated by **65 orders** |
| **Zero-Ablated: `Idiom Hits / Poem`** | `$p < 10^{-9}$` | **`3.352 × 10⁻⁵`** | Overstated by **4 orders** |
| **Mean-Ablated: `Cond. Entropy`** | `$p < 10^{-100}$` | **`4.696 × 10⁻⁸`** | Overstated by **92 orders** |

*(Qualitative significance conclusions are unchanged—all 5 remain strongly significant, and the 4 non-significant Mean-ablation metrics `p = .86, .83, .25, .61` are accurately reported—but the printed $p$-value bounds are factually incorrect.)*

### 4.3 Experiment B Backup Super-Additivity 95% CIs Mis-Transcribed (`CLM-053`–`CLM-055` — HIGH)

In [PAPER_I_REPORT.md](PAPER_I_REPORT.md#L144-L146) (Section 3.2), two of the three generated-poem backup super-additivity 95% CIs do not match [phase6b_experiments_abc.json](results/phase6b_experiments_abc.json):

- **Gen Zero:** Manuscript `[.118, .143]` vs JSON `[0.1180, 0.1438]` → should be **`[.118, .144]`** (minor rounding).
- **Gen Mean:** Manuscript `[.327, .365]` vs JSON **`[0.3326, 0.3590]`** → should be **`[.333, .359]`** (`±0.006` error on both ends!).
- **Gen Replacement:** Manuscript `[.189, .229]` vs JSON **`[0.1964, 0.2203]`** → should be **`[.196, .220]`** (`±0.008` error on both ends!).

### 4.4 Phase 1 Greedy Rollout Length & Verification Protocol Overstated (`CLM-004`, `CLM-034` — HIGH)

In [PAPER_I_REPORT.md](PAPER_I_REPORT.md#L54) & L63, the manuscript claims **`20` 48-token greedy trajectories (JS vs PyTorch): `20 / 20`**. Auditing [phase1_provenance.py](src/phase1_provenance.py#L245-L256) reveals:
1. The comment on line 245 says `20 held-out seeds × 40 steps`, while the loop on line 251 runs `for _ in range(30):` starting from a 2-token seed → **total length = `32` tokens**, NOT `48` tokens (and NOT `40` steps)!
2. `seq_js = list(gs)` is initialized on line 250 and **never used**: the code rolls out `seq_py` in PyTorch and then invokes `eval_js_vs_py(m64_cpu, [seq_py])` once on the final 32-token sequence (verifying final-step logit/Top-1 agreement, NOT an autoregressive step-by-step JS rollout).

### 4.5 Phase 5.5 Distance Indexing Bugs (`d=5`→`d=4`, `d=1`→`d=0`) & `fig10` Sample Size Error (`CLM-085`, `CLM-087`, `CLM-100`, `CLM-107` — HIGH)

Auditing [phase5_mechanistic.py](src/phase5_mechanistic.py#L609-L665) reveals three code-to-text mismatches:
1. **Frequency-Tier Distance Off-By-One (`d=4`, NOT `d=5`):** Line 654 constructs `seqs = [[0, a_trigger, tid, 2, fillers[0], fillers[1], a_trigger] for tid in t_ids]` (length `7`, `tid` at index `2`, query at index `6` → **`d = 6 - 2 = 4`**). Yet the JSON keys (`mean_copy_prob_at_d5`), `fig10` Panel C (`C. Freq Tiers (d=5)`), and `PAPER_I_REPORT.md` (L214, L246) all call it **`d = 5`**.
2. **`d = 1` Curve Entry Is Actually Self-Attention at `d = 0`:** On line 612 (and identically in `phase6b_experiments_abc.py` line 198), `if dist == 1: seqs_match.append([0, a_trigger, tgt])` omits the trailing `[a_trigger]`! Thus the query sits at index `2` (`tgt` itself) and `p_copy[:, -1, 2]` measures **self-copy at `d = 0`** (`t - j = 2 - 2 = 0`, where `d_eff = 2`) for reduplication (`tgt → tgt`), NOT bigram-triggered copy at `d = 1`.
3. **`fig10` Footer Sample Size Error (`n = 250`, NOT `n = 1,000`):** `fig10_pointer_copy.svg` footer prints `Natural poems (n=1,000): mean total copy mass = 20.0%...`, whereas `phase5_mechanistic.py` line 662 ran `out_p250 = m.forward_full(p250)` on **`n = 250`** poems!

### 4.6 Figure 11 Poem #27 X-Ray Footer Citations Factually Wrong (`CLM-108` — MEDIUM-HIGH)

`fig11_poem_xray.svg` plots `trace = p5s["figure11_trace"][:36]` (`t = 0..35`), yet its hardcoded footer claims: `歲月 at t=15..16 from d=13; 一年 at t=35.. from d=28`. Direct inspection of [phase5_supplement.json](results/phase5_supplement.json) (`figure11_trace`) proves:
- `歲月` actually occurs at **`t = 16`** (`來→歲`, `p_copy=0.025`, `d = 14`) and **`t = 17`** (`歲→月`, `p_copy=0.093`, `d = 14`) — at `t=15` (`\n→來`), `p_copy = 0.0`.
- `一年` does **not even appear in the plotted `t = 0..35` window**! At `t = 35` (`說→。`), `p_copy = 0.018`, `d = 10`; the `一年` refrain actually occurs later at **`t = 39..42`** (`t=39: 年→一, p_copy=0.335, d=31`; `t=42: 一→年, p_copy=0.152, d=3`). The actual large magenta copy spikes inside `t = 0..35` are `t=7` (`一`, `0.481, d=1`), `t=10` (`\n`, `0.381, d=5`), `t=14` (`\n`, `0.662, d=3`), `t=18` (`。`, `0.424, d=14`), `t=19` (`\n`, `0.711, d=8`), and `t=24` (`。`, `0.214, d=10`).

### 4.7 Phase 2 Monte Carlo Trial Count (`2,000` vs `10,000`) & Section 7 Runtime (`41.46s` vs `< 25s`) (`CLM-036`, `CLM-102`, `CLM-104`)

1. **Monte Carlo Trial Counts (`CLM-036`, `CLM-104`):** `PAPER_I_REPORT.md` L84 states `Across 10,000 Monte Carlo trials each...` (and `fig04` title says `10,000-Trial Negative & Positive Controls`). In [phase2_corpus_freq.py](src/phase2_corpus_freq.py#L161-L167), the three negative controls ran `10,000` trials (`p = 1/10001 = 1.0e-4`), whereas `known_exact_integer_positive_control` and `perturbed_log_freq_sensitivity` ran **`2,000` trials** (which is why `sigma = 1e-6` gives `p = 1/2001 = 5.0e-4`!).
2. **End-to-End GPU Runtime (`CLM-102`):** `PAPER_I_REPORT.md` L281 claims all scripts `execute end-to-end in < 25s on a single GPU`. Summing `elapsed_sec` across all 9 phase JSONs yields **`41.46s`** (`phase1: 12.74s`, `phase2: 0.75s`, `phase3: 1.13s`, `phase4: 16.33s`, `phase5: 2.52s`, `phase5_supp: 1.33s`, `phase6a: 2.02s`, `phase6b: 1.74s`, `phase6c: 2.90s`; even Phases 1–5 alone take `34.80s`). Only individual scripts run in `< 17s`.

---

## 5. Subtle Design Differences, Provenance Ambiguities & Hypothesis Harmonization

### 5.1 Vocabulary Bias Provenance: `57,714` vs `57,330` (Laplace `+1`) vs Live CDN `1,689 Excerpts / 163 KB` (`CLM-006`)

Inspecting the archived live OpenAI sampler HTML ([archive/cdn_sampler_index.html](archive/cdn_sampler_index.html)) reveals two explicit primary-source facts omitted from `PAPER_I_REPORT.md`:
> `"This small language model was trained to predict the next character from 163 KB of Chinese poetry."`  
> `"491,520 trainable parameters / 1,689 excerpts"`

Cross-checking against [phase2_results.json](results/phase2_results.json) yields a striking exact reconciliation:
- Minimal `c_min = 1` integer sum = **`57,714`**, with `<start>` token `~` (`id=0`) = **`1,690`** and exactly two tokens (`貓`, `幸`) at count **`1`** followed by a gap straight to `5` (`[1, 1, 5, 5, 6, 7, 8...]`).
- Under **Laplace `+1` smoothing (`c_raw + 1`, with `c_min = 0`)**:
  - `~` raw count = `1,690 - 1` = **`1,689`** — an **exact integer match** to OpenAI's live CDN header **`1,689 excerpts`**!
  - `貓` and `幸` had raw training count `0` (in-vocabulary but 0 training occurrences).
  - Total raw tokens = `57,714 - 384` = **`57,330`** (`55,641` excluding `~` markers), whose UTF-8 byte length is **`162.91 KB` (`162,905` bytes)** — matching OpenAI's **`163 KB`** header!
- Why Phase 2 missed this: [phase2_corpus_freq.py](src/phase2_corpus_freq.py#L105) tested `laplace_alpha_1.0` via `est * (1.0 + alpha) - alpha` (assuming `c_min = 1`), rather than `est - 1` (`c_min = 0`).
- **Broader Kinship Nuance:** `0 / 11` applies strictly to the 11 listed modern/common male kinship characters (`父爸兄哥弟男夫叔伯公爺`); classical poetic male/honorific characters such as **`君` (`202`, "lord/you")**, **`侯` (`16`, "marquis")**, and **`子` (`16`, "son/master/child")** *are* present in the 384-character vocabulary.

### 5.2 Punctuation Mask Split (`4`-char vs `6`-char) Across Phase 5, Phase 5-Supplement, `fig07`, and Phase 6C (`CLM-041`, `CLM-099`, `CLM-105`)

- **4-character mask `{。，？！}`** (`ids {2, 8, 18, 90}`): used in `phase5_mechanistic.py` (5.2, 5.4), `phase6a`, `phase6b` (Exp B), `phase6c` (Exp D1/D2/D4), and **`fig07` left panel**.
- **6-character mask `{。，？！\n }`** (adding newline `\n` and space `' '`): used in `phase5_supplement.py` and **`fig07` right panel**.
- **Impact:** On the exact same 1,000 held-out poems, zeroing `output.meaning` gives `ΔPunct = -0.0820` under the 4-char mask (`phase5_results.json`) vs **`-0.1181`** under the 6-char mask (`phase5_supplement.json`); zeroing `input.meaning` gives `+0.2394` (4-char) vs **`+0.3131`** (6-char). Both `PAPER_I_REPORT.md` (Section 2.4 L103, Section 5.2 L245) and `fig07` compare 6-char generated numbers (`+0.649`, `-0.118`) directly alongside 4-char external/component numbers (`+1.193`, `+0.054`) without disclosing the mask difference.

### 5.3 Three Different Baseline Poem Copy Mass Values (`19.43%`, `19.65%`, `19.99%`) (`CLM-039`, `CLM-103`, `CLM-107`)

| Value | Where Cited | Exact Definition in Source Code |
|---:|---|---|
| **`19.65%` (`19.7%`)** | `PAPER_I_REPORT.md` Sec 2.4 (`19.7% → 32.6%`) | `phase3_positional.py`: `n = 1,000` poems, mean over **all 48 positions** (`out["copy"].sum(-1).mean()`) |
| **`19.43%` (`19.4%`)** | `phase6b_experiments_abc.json` (`baseline.poem_copy_mass`) | `phase6b_experiments_abc.py`: `n = 1,000` poems, mean over **47 next-token positions** (`[:, :-1, :]`) |
| **`19.99%` (`20.0%`)** | `fig01_architecture.svg`; `fig10_pointer_copy.svg` *(mislabeled `n=1,000`!)* | `phase5_mechanistic.py`: **`n = 250` poems (`p250`)**, mean over **47 next-token positions** (`[:, :-1, :]`) |

### 5.4 Other Cross-Artifact Design Differences & Minor Notes

1. **`26.6×` vs `27.7×` Bigram Copy Lift at `d = 2` (`CLM-012`, `CLM-025`, `CLM-085`):** `fig10` shows `26.6x` (`0.01674 / 0.00063 = 26.57×` from `phase5_mechanistic.py`, seed `10500`, 80 sampled targets); Abstract, V6, Section 4.1, and `fig13` show `27.7×` (`27.67×` from `phase6b_experiments_abc.py`, seed `10800`, a different 80-target sample). Both are valid; the two draws should be distinguished explicitly.
2. **Global vs Positional Mean-Ablation (`CLM-109`):** `phase5` 5.4, `phase6a`, `phase6b` Exp C, and `phase6c` D1 use a **position-independent global mean** `[1, 1, 128]`, whereas `phase5` 5.2, `phase6b` Exp B, and `phase6c` D2 use a **position-specific mean** `[48, 128]`. Both are standard, but `PAPER_I_REPORT.md` refers to both simply as "Mean ablation".
3. **Native Tang `-0.013` Metric Conflation & Table 5.2 Header (`CLM-013`, `CLM-094`):** `-0.0126` (`-0.013`) in Abstract (L16) and Section 5.2 (L240) is a **single-component zero-ablation ΔNLL** (`nll_no_ptr - nll_base`) on `n = 200` mixed native Tang poems (`tang300 + poet.tang.0 + poet.tang.1000`, containing *jueju*, *gushi*, *yuefu*, and *lüshi*—not strictly *lüshi*), NOT a Shapley value. Also, Table 5.2's column header says `Generated Poems (n = 1,000)`, even though rows 1, 1b, and 2 report 128-lattice Shapley values computed on **`n = 250`** generated poems!
4. **Hypothesis Naming & Verdict Evolution (`CLM-022`, `CLM-023`):** `manifest/preregistered_hypotheses.json` defines `H1..H10` under `RQ1..RQ5`; `PAPER_I_REPORT.md` transparently remaps them to Replication checks `R1..R4` (`H1,H2,H3,H7`) and Empirical hypotheses `V1..V6` (`H4,H5,H6,H8,H9,H10`), softens "preregistered" to "prospectively specified", and updates verdicts after Phase 6 (`V3/H6`→UNSUPPORTED via BH-FDR, `V4/H8`→REVISED with `L1H1` downgraded). Only `fig12_component_summary.svg` lags by still writing `H6 idiom-drift` instead of `V3 (H6)`.
5. **Minor Code Hygiene Notes:** (a) `phase6c_cdn_and_external_corpus.py` `SIMP_TO_TRAD_DAUGHTER` dict literal contains duplicate keys (`发`, `只`, `还`, `应`, `该`, `声`, `泪`, `远`, `边`, `影`, `清`, `静`, `步`, `解`, `开`, `关`, `曲`, `银`, `轻`, `苦`, `喜`, `乐`, `独`, `孤`, `寂`, `凄`, `凉`, `幽`, `落`, `穷`, `盛`, `少`, `无`, `异`, `别`, `单`, `双`, `难`, `欢`, `畅`, `韵`, `情`, `心`, `气`, `风`, `姿`, `怀`, `咽`, `晓`, `愿`, `来`, `去`, `后`, `对`, `为`, `让`, `向`, `离`, `怜`, `恋`, `惊`, `暖`, `温`, `湿`, `干`, `净`, `动`, `买`, `债`, `价`, `贵`, `贫`, `点`, `溪`, `桥`, `雪`, `露`, `雨`, `夜`, `春`, `夏`, `秋`, `冬`, `年`, `月`, `日`, `节`, `终`, `近`, `慢`, `谁`, `女`, `娘`, `姊`, `姐`, `妹`, `童`, `老`, `人`, `歌`, `树`, `花`, `蝶`, `玉`, `金`, `石`, `山`, `舟`, `天`, `星`, `明`, `青`, `白`, `唤`, `笑`, `哭`, `眠`, `坐`, `立`, `行`, `走`, `望`, `看`, `思`, `想`, `念`, `忘`, `知`, `信`, `送`, `藏`, `出`, `入`, `生`, `死`, `在`, `留`, `回`, `转`, `结`, `合`, `分`, `破`, `碎`, `裂`, `折`, `直`, `高`, `低`, `上`, `下`, `前`, `内`, `外`, `中`, `面`, `身`, `手`, `眼`, `口`, `耳`, `实`, `真`, `错`, `是`, `好`, `美`, `淡`, `冷`, `空`, `满`, `新`, `旧`, `浅`, `深`, `长`, `大`, `小`, `多`, `轻`, `重`, `香`, `甜`, `悲`, `闲`, `愁`, `恨`, `怒`, `怕`, `安`, `平`, `和`, `亲`, `爱`, `惜`, `纯`, `柔`, `静`, `幸`, `福`, `命`, `缘`, `成`, `得`, `失`, `余`, `足`, `有`, `全`, `同`, `杂`, `简`, `易`, `味`, `意`, `志`, `性`, `度`, `神`—crucially including polysemous conflicts `发→髮/發` and `只→只/隻` where last-defined wins in Python); (b) `phase4_geometry.py` L258 comment says `100 permutations / draws` while the loop runs `range(60)` (`60` draws).
6. **Minor Rounding Differences (`ROUNDING_ONLY`):** `3_input_proj_desc` POS accuracy `0.6835` → `68.4%` in `PAPER_I_REPORT.md` vs `68.3%` in `fig06`; JS-vs-PyTorch mean `|\Delta \log P|` = `1.05e-15` (unweighted mean of 6 strata = `1.0547e-15`) vs `1.04e-15` (prompt-weighted across `1,100` prompts = `1.0444e-15`); half-to-even `.xxx5` tie-breaks in Section 3.1 table (`+0.00750→+0.007`, `-0.3035→-0.303`, `+0.4305→+0.430`, `+1.0485→+1.048`); Exp C Mean NLL `2.53895→2.5389`; `fig07` footer `CI width <= 0.04` vs `Pointer.zero` width `0.04075`.

---

## 6. Figure-by-Figure Consistency Audit (`fig01`–`fig15` + `figures/index.html`)

| Artifact | Generator | Status | Exact Findings & Required Action |
|---|---|---|---|
| **fig01_architecture.svg** | `generate_figures.py` (`03:26`) | `STALE_FIGURE` | Callout still cites pre-Exp-A `+2.16 nats (Phase 3)` without Pointer-shift localization; cites `Copy mass ~20.0%` (from `n=250` Phase 5.5 slice vs `19.4%–19.7%` on `n=1,000`). |
| **fig02_param_composition.svg** | `generate_figures.py` (`03:26`) | `VERIFIED_EXACT` | All 8 parameter/buffer counts, percentages, `638,976` total, and `2,558,952` bytes match `phase1_results.json`. |
| **fig03_frequency_distribution.svg** | `generate_figures_v2.py` (`03:58`) | `VERIFIED_EXACT` | Cleanly hardened (removed invalid `p = 5.32e-15` binomial test); all Top-10 counts and `57,714` exact. Optional: note CDN `1,689 excerpts / 163 KB` Laplace `+1` match (`57,330`). |
| **fig04_integer_controls.svg** | `generate_figures.py` (`03:26`) | `AMBIGUOUS` | Medians and $p$-values match `phase2_results.json`, but title says `10,000-Trial Negative & Positive Controls` while exact-int positive & perturbed rows used `2,000` trials (`p = 5.0e-4`). |
| **fig05_positional_mechanisms.svg** | `generate_figures.py` (`03:26`) | `DESIGN_DIFFERENCE_UNEXPLAINED` | All curves & bars exact to `phase3_results.json`, but right panel plots `Repetition NLL` (`1.80 → 3.96`) without labeling the Phase 3 5-char×5-repeat benchmark (creating visual friction with `fig13`'s `2.57 → 4.56`). |
| **fig06_representation_spaces.svg** | `generate_figures.py` (`03:26`) | `ROUNDING_ONLY` | `3. In Proj Desc` POS bar prints `68.3%` (`0.6835`) vs `68.4%` in `PAPER_I_REPORT.md` Section 2.4. All CKA & remaining probe values exact. |
| **fig07_ablation_heatmap.svg** | `generate_figures.py` (`03:26`) | `DESIGN_DIFFERENCE_UNEXPLAINED` | Mixes 4-char punct mask (left panel, `phase5_results.json`) with 6-char punct mask (right panel, `phase5_supplement.json`) without disclosure; footer `width <= 0.04 nats` slightly exceeded by `Pointer.zero` (`0.04075`). |
| **fig08_activation_patching.svg** | `generate_figures.py` (`03:26`) | `STALE_FIGURE` | **Major stale figure:** Never updated for Phase 6A (omits all-400 unnormalized $\Delta \log P$, BH-FDR $q$, and `{0.0..1.0}` thresholds); omits the `0.5`-nat filter label; **internal contradiction** (`+58%*` cell vs `+59%*` footer for `L1H0` Order Sensitivity, exact `58.498%`). |
| **fig09_lattice_interactions.svg** | `generate_figures_v2.py` (`03:58`) | `VERIFIED_EXACT` | Cleanly hardened with 1,000× bootstrap 95% CIs, sign-reversal highlights (`L1H0`, `L1H1`), interaction matrix, and `3.55e-15` efficiency error. |
| **fig10_pointer_copy.svg** | `generate_figures.py` (`03:26`) | `STALE_FIGURE` | **4 issues:** (1) Stale title `Rare-Token Equalization` (vs `alternative pathway`); (2) Footer misstates sample size `n=1,000` for `20.0%` copy mass (actual `n=250` in `phase5_mechanistic.py`); (3) Panel C says `d=5` (actual `d=4`); (4) Panel A says `26.6x` (Phase 5.5) vs `27.7x` in text/`fig13` (Phase 6B). |
| **fig11_poem_xray.svg** | `generate_figures.py` (`03:26`) | `DISCREPANCY` | Plotted trace (`t=0..35`) matches `phase5_supplement.json`, **but footer is factually wrong**: cites `歲月 at t=15..16 from d=13` (actual `t=16..17, d=14`) and `一年 at t=35.. from d=28` (outside plotted `t=0..35` window; actual `t=39..42, d=31/3`). |
| **fig12_component_summary.svg** | `generate_figures_v2.py` (`03:58`) | `STALE_FIGURE` | Nearly completely consistent with Phase 6A–D (`All-400 Patch`, `DOWNGRADED` L1H1, `Ext` Shapley), except `Desc vs Word` row still says `H6 idiom-drift` instead of `V3 (H6)`. |
| **fig13_split_key_isolation.svg** | `generate_figures_v2.py` (`03:58`) | `VERIFIED_EXACT` | All bars, lifts, and `70.9%` / `~97%` localization stats match `phase6b_experiments_abc.json` identically. Optional: add benchmark subtitle distinguishing from `fig05`. |
| **fig14_backup_and_l1h1.svg** | `generate_figures_v2.py` (`03:58`) | `VERIFIED_EXACT` | All Exp B (`Gen + Ext`) bars and Exp C bars/verdicts match `phase6b` and `phase6c` identically. |
| **fig15_external_poetry_validation.svg** | `generate_figures_v2.py` (`03:58`) | `VERIFIED_EXACT` | All three panels (Poem Shapley, Punct/Embedding split, D5 Natural Repeats) and footer coverages match `phase6c_cdn_and_external_corpus.json` identically. |
| **figures/index.html** | Manual / v2 (`04:00`) | `STALE_FIGURE` | `fig10` caption (`rare-token alternative pathway`) contradicts `fig10_pointer_copy.svg`'s own stale title (`Rare-Token Equalization`); `fig08` caption omits that `fig08` is still Phase 5 `th=0.5` rather than Phase 6A all-400. |

---

## 7. Exact Line-by-Line Table of Proposed Corrections

*(Per audit invariants, NO existing files were modified. Apply the following surgical edits in a subsequent revision pass.)*

| Priority | File & Line(s) | Claim ID | Current Text / Value | Proposed Exact Correction |
|---|---|---|---|---|
| **P0 (Critical)** | `PAPER_I_REPORT.md` L195–L202 | `CLM-083` | `Refrain Copy Prob` column: `13.8%`, `12.6%`, `1.4%`, `1.3%`, `13.4%`, `13.6%`, `12.7%`, `13.1%` | Replace with exact `phase6b_experiments_abc.json` values: **`7.4%`, `6.6%`, `0.9%`, `0.7%`, `7.9%`, `7.3%`, `6.9%`, `7.1%`** |
| **P0 (Critical)** | `PAPER_I_REPORT.md` L204 | `CLM-083` | `slashes refrain copy probability 10× (13.8% → 1.4%)` | `slashes refrain copy probability 8.5× (7.4% → 0.9%)` |
| **P0 (Critical)** | `PAPER_I_REPORT.md` L178 | `CLM-071` | Zero-Ablated Wilcoxon $p$-values: `D1 p<10^-9`, `D2 p<10^-9`, `Ent p<10^-100`, `Idiom Hits p<10^-9` | Replace with exact `phase6b_experiments_abc.json` values: **`D1 p=1.3×10⁻⁵`, `D2 p=1.7×10⁻⁶`, `D3 p=1.2×10⁻⁴`, `Ent p=2.1×10⁻³⁵`, `Idiom Hits p=3.4×10⁻⁵`** |
| **P0 (Critical)** | `PAPER_I_REPORT.md` L179 | `CLM-073` | Mean-Ablated Cond. Entropy: `p<10^-100` | Replace with exact JSON value: **`p=4.7×10⁻⁸`** |
| **P0 (Critical)** | `PAPER_I_REPORT.md` L144–L146 | `CLM-053`–`055` | Backup super-additivity 95% CIs: Zero `[.118,.143]`, Mean `[.327,.365]`, Repl `[.189,.229]` | Replace with exact JSON CIs: Zero **`[.118,.144]`**, Mean **`[.333,.359]`**, Repl **`[.196,.220]`** |
| **P1 (High)** | `PAPER_I_REPORT.md` L14, L54, L63 | `CLM-004`, `034` | `20 48-token greedy rollouts` / `Greedy 48-token Trajectories (JS vs PyTorch)` | Correct to **`20` 32-token (30-step) PyTorch greedy trajectories verified at the final step against Node.js** (or re-run true 48-token step-by-step JS rollouts) |
| **P1 (High)** | `PAPER_I_REPORT.md` L214, L246; `fig10` | `CLM-087`, `100` | `at d=5` / `Controlled d=5` / `C. Freq Tiers (d=5)` | Correct to **`at d=4`** (index `6 - 2 = 4` in `phase5_mechanistic.py` L654) |
| **P1 (High)** | `PAPER_I_REPORT.md` L212 | `CLM-085` | `At d=1 only, the split-key shift + d=0 notch inverts the ratio (0.488% vs 1.307%)` | Clarify that the `dist=1` prompt template `[0, A, TGT]` omits the trailing trigger `A` and thus probes **`d = 0` self-copy (reduplication)** rather than a `d = 1` bigram trigger |
| **P1 (High)** | `PAPER_I_REPORT.md` L84; `fig04` | `CLM-036`, `104` | `Across 10,000 Monte Carlo trials each... exact-int pos ctrl... sigma=1e-6 (p=5.0e-4)` | Specify **`10,000` trials each for the 3 negative controls (`p=1.0e-4`) and `2,000` trials each for the exact-integer positive control (`p=0.562`) and perturbation curve (`p=5.0e-4`)** |
| **P1 (High)** | `PAPER_I_REPORT.md` L281 | `CLM-102` | `execute end-to-end in < 25s on a single GPU` | Correct to **`execute end-to-end in ~42s (`41.5s` summed across Phases 1–6C; each individual script `< 17s`) on a single GPU`** |
| **P1 (High)** | `figures/fig08_activation_patching.svg` | `CLM-011`, `106` | Stale Phase 5 `th=0.5`-only grid; cell `+58%*` vs footer `+59%*`; omits `0.5`-nat filter label | Regenerate `fig08` from `phase6a_stats_patching_shapley.json` (all-400 unnormalized $\Delta \log P$ + BH-FDR $q$ + multi-threshold panel) and eliminate `+58%` vs `+59%` mismatch |
| **P1 (High)** | `figures/fig10_pointer_copy.svg` | `CLM-107` | Title `Rare-Token Equalization`; footer `Natural poems (n=1,000): ... 20.0%`; Panel C `d=5` | Update title to `Rare-Token Alternative Pathway`, footer to **`n=250`** (or recompute on `n=1,000`), Panel C to **`d=4`**, and note `26.6×` (`seed=10500`) vs `27.7×` (`seed=10800`) |
| **P1 (High)** | `figures/fig11_poem_xray.svg` | `CLM-108` | Footer `歲月 at t=15..16 from d=13; 一年 at t=35.. from d=28` | Correct footer to actual plotted indices (**`歲月` at `t=16..17` from `d=14`; `。/\n` at `t=18..19` from `d=14/d=8`; `一` at `t=7` from `d=1`**), or extend plot to `t=46` so `一年` (`t=39..42`) is shown |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L98, L191; `fig05`, `fig13` | `CLM-039`, `074` | Unexplained repetition baselines `1.796` (Sec 2.4/`fig05`) vs `2.5702` (Sec 4.1/`fig13`) | Add parenthetical benchmark specs in L98, L191, `fig05`, and `fig13` (5-char×5-repeat frequent vs 6-char×2-repeat broader vocab) |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L14, L84–L86 | `CLM-006` | `57,714` minimal integer vector without referencing CDN `1,689 excerpts / 163 KB` | Add note reconciling **Laplace `+1` (`c_min=0`)**: raw sum `57,330` (`55,641` non-`~` = `162.9 KB`), `~` = `1,690 - 1 = 1,689` matching CDN `1,689 excerpts` identically; note classical `君/侯/子` are present |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L103, L245; `fig07` | `CLM-041`, `099`, `105` | Unexplained 4-char vs 6-char punct mask split; `fig07` footer `CI width <= 0.04` | Disclose 6-char (`phase5_supplement` / `fig07` right) vs 4-char (`phase5` / `phase6c` / `fig07` left) punct masks; change `<= 0.04` to `<= 0.041` |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L16, L238, L240 | `CLM-013`, `094` | `-0.013 on strict Tang lüshi` inline with Shapley values; Table 5.2 header `n = 1,000` | Clarify `-0.013` is single-ablation `ΔNLL` on `n=200` mixed native Tang poems; update Table 5.2 header to `Generated Poems (n=250 lattice / n=1,000 Exp A–B)` |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L167 | `CLM-067` | Lists `th=0.1, 0.3, 0.5, 1.0` after saying `every single threshold` over `{0.0..1.0}` | Explicitly include `th=0.0` (`n=320`, mean `+425.7%` vs `L0MLP -421.0%` from near-zero denominators; median `L1H0 = +78.6%`) |
| **P2 (Medium)** | `PAPER_I_REPORT.md` L118 | `CLM-109` | Single label `Mean-ablation` for two distinct implementations | Note global mean `[1,1,128]` (128-lattice, Exp C, D1) vs position-specific mean `[48,128]` (Phase 5.2, Exp B, D2) |
| **P3 (Minor)** | `figures/fig01`, `fig06`, `fig12`, `index.html`; `PAPER_I_REPORT.md` L62, L126–128 | `CLM-022`, `033`, `040`, `103` | `fig01` pre-Exp-A `+2.16` & `20.0%`; `fig06` `68.3%` vs `68.4%`; `fig12` `H6` vs `V3 (H6)`; L62 `1.05e-15` unweighted vs `1.04e-15` weighted; `.xxx5` ties | Harmonize `fig01`/`fig06`/`fig12`/`index.html` wording & rounding; note `1.04e-15` prompt-weighted mean (or label `1.05e-15` unweighted stratum mean) |
