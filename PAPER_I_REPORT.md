# Analysis of Daughter: Exhaustive Component Attribution and Copying Mechanisms in an Agent-Designed Language Model

**Repository:** `analysis-of-daughter`  
**Target Checkpoint:** Daughter (OpenAI EIM-1 Poetry Sampler, Step 400; `638,976` `float32` parameters & buffers; verified bit-for-bit against live CDN SHA-256 `b64b573c6baa...`)  
**Audit Invariant:** Read-only checkpoint weights; all interventions executed via in-memory runtime hooks on disposable copies.  
**Revision:** Consistency-Synced & Audit-Remediated Edition (December 25, 2026)

---

## Abstract

We present a comprehensive mechanistic analysis of **Daughter** (OpenAI's EIM-1 poetry sampler), a `638,976`-value (`491,520` trainable weights, `147,456` frozen buffers) character-level Traditional Chinese language model built from an unusual combination of factored semantic embeddings, split-key bigram attention, exact logarithmic positional biases, and a joint vocabulary–pointer copy head. Because Daughter contains exactly seven primary computational components—four attention heads (`L0H0`, `L0H1`, `L1H0`, `L1H1`), two MLPs (`L0MLP`, `L1MLP`), and a `Pointer` head—it serves as an ideal testbed for **exact, exhaustive circuit attribution** without coalition-sampling error. We organize our work around **three primary contributions**:

1. **Contribution I — Independent Architectural & Numerical Reconstruction:** We extract all 31 tensors directly from OpenAI's live public sampler HTML (`SHA-256: b64b573c...`), confirming **bit-for-bit identity across all `638,976 / 638,976` `float32` values** (`max diff = 0.0`). An independent Node.js `Float64Array` implementation matches PyTorch `float64` to **`7.11 × 10⁻¹⁵`** (`100.0%` Top-1/Top-5 agreement across `1,100` prompts and **`20/20` true 48-token autoregressive greedy rollouts** to `8.88 × 10⁻¹⁵`; `160,840` exhaustive GPU `fp32/64` prompts agree `100.000%` on Top-1). We recover the exact logarithmic positional laws ($c - \alpha \ln d_{\text{eff}}$; held-out error $\le 9.53 \times 10^{-7}$), show all `384` vocabulary biases are consistent within 1 `float32` ULP with a minimal-scale integer count vector summing to `57,714` (and note a Laplace `+1` reconciliation yielding `1,689` poem-start markers and `162.9 KB`, matching the live CDN header `1,689 excerpts / 163 KB` without overclaiming historical training mechanics), and demonstrate via linear probes and selective ablations that frozen descriptors carry categorical semantics while learned word tables serve as punctuation/lexical overrides.
2. **Contribution II — Exhaustive Component Attribution & Intervention Sensitivity:** We evaluate **all $2^7 = 128$ component coalitions** under both Zero-ablation and Mean-ablation baselines (`256` coalition configurations per dataset, plus symmetric all-7 mean controls), computing exact Shapley values and pairwise Shapley interaction indices with **1,000× poem-level bootstrap 95% CIs** and verifying the Shapley efficiency identity to **`1.78 × 10⁻¹⁵`** (`2.44 × 10⁻¹⁵` external). Crucially, **estimated component attributions shift dramatically across ablation baselines**: on punctuation, `L1H0` drops from strongly positive under Mean ablation to near zero under Zero ablation (`+0.275 [+0.242, +0.306] → -0.026 [-0.059, +0.007]` generated; `+0.607 [+0.585, +0.625] → -0.003 [-0.027, +0.021]` external—point estimates cross zero with CIs spanning zero), while `L1H1` exhibits a statistically well-separated sign reversal on generated text (**`-0.053 [-0.074, -0.030]` → `+0.176 [+0.153, +0.202]`**) and `L0MLP` surges `2.7×–5.8×`. Direct $2 \times 2$ conditional ablations across Zero, Mean, and Matched-Replacement verify a strong **Hydra-like punctuation backup** between `L0H0` and `L1H0` (`2.9×–6.8×` larger `L1H0` damage when `L0H0` is absent, $p < 10^{-72}$), while multi-threshold and unnormalized all-pair activation patching maps causal specialization across seven behavioral categories (with a confound-free fixed-last-token order benchmark isolating general sequence-order sensitivity primarily to `L0H0` `+0.242` and `L0MLP` `+0.137`, ahead of `L1H0` `+0.083`).
3. **Contribution III — Mechanisms of Sequence Reproduction & Rare-Token Copying:** Through a $2 \times 2$ and per-head split-key factorization (**Experiment A**), we show that Daughter's single-layer hardware induction originates **overwhelmingly inside the Pointer head's split-key shift** (`+1.93` nats repetition collapse, `8.5×` refrain copy-prob drop `7.4% → 0.9%`, and `7.2×` bigram copy-lift collapse `27.7× → 3.8×` when disabled alone), whereas disabling split-key shifting across all four transformer heads leaves synthetic repetition intact (`2.57 → 2.54` nats). Factorial sweeps and external validation across `400` human Chinese poems (Tang, Song Ci, Huajianji, Yuan Qu; `10,706` in-vocab targets, pinned MIT corpus commit `b8594f81a8`) show that while self-generated evaluations overstate Pointer's overall dominance (`#1` on generated poems vs. `#4` on external poetry, and `-0.013` single-ablation / `-0.014` Mean Shapley on mixed native Tang verse), Pointer remains decisively `#1` on repeated tokens—especially **content-only repeated characters (`+1.170 [+1.065, +1.283]` Mean Shapley across `n = 563` non-structural repeats)**—and maintains **relatively stable absolute copying probability** across frequency tiers (`1.44%–1.74%` external natural repeats vs. a `42×` drop in vocab probability, yielding a **`14.74×` natural external copy/vocab ratio** and **`13.81×` collision-free controlled `d=5` ratio** for rare characters).

---

## 1. Study Design, Provenance & Validation Framework

To distinguish discoveries made during earlier exploratory inspection (seeds `{0, 3, 7, 11}`) from subsequent confirmatory testing, we recorded local seed checksums in Phase 0 ([phase0_manifest.json](manifest/phase0_manifest.json)) and wrote down **prospectively specified validation hypotheses informed by prior exploratory analysis** ([preregistered_hypotheses.json](manifest/preregistered_hypotheses.json)) before running fresh validation seeds (`≥ 10000`) and external-corpus experiments. *(Note: because public git history begins at the initial release rather than prior to local execution, these manifests document our internal exploratory-to-confirmatory separation rather than a third-party timestamped pre-registration.)* Following an independent 5-workstream adversarial audit ([AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md)), we repaired all identified code, precision, and indexing defects and re-ran the affected phases. We explicitly separate **deterministic replication checks** from **empirical validation hypotheses**:

| ID | Type | Statement | Outcome & Post-Audit Verified Summary | Verdict |
|---|---|---|---|---|
| **R1** (H1) | Replication | Exact `491,520 + 147,456` partition; JS vs. PyTorch `< 1e-5` | Live CDN bit-exact match (`638,976/638,976`); JS `f64` vs. PyTorch `f64` max diff `7.11e-15`; `20/20` true 48-token autoregressive JS rollouts (`8.88e-15`); GPU `fp32/64` max diff `6.28e-6` (`160,840` prompts) | **VERIFIED** |
| **R2** (H2) | Replication | `bias[0]` matches integer ratios vs. null controls | `384/384` within 1 `float32` ULP (`med_err = 5.11e-6`); `0/10,000` on 3 negative controls (`p = 1e-4`); 2,000-trial exact-int pos. ctrl `p = 0.562` | **VERIFIED** |
| **R3** (H3) | Replication | `position.{0,1,2}` exact log curves generalizing `1–64 → 65–127` | Held-out max errors `9.53e-7`, `2.24e-7`, `2.25e-7`; beats linear/exp/inv/power-law by 5–7 orders of magnitude | **VERIFIED** |
| **R4** (H7) | Replication | RMSNorm-scaled logit + pointer attribution matches `< 1e-5` | `fp64` max logit err = `1.24e-14` (`1,000` poems); `fp32` max err = `5.25e-6` (`147,456` 2-char contexts) | **VERIFIED** |
| **V1** (H4) | Empirical | Removing pos decay or split-key shift degrades NLL & order sensitivity | Confirmed (`p < 1e-100`); **Exp. A** isolates `+1.93` nats repetition collapse specifically to **Pointer split-key shift** | **CONFIRMED (Localized)** |
| **V2** (H5) | Empirical | Combined `unembed` beats descriptors & `embed` on POS probes | Overlapping 95% CIs (`68.9%` vs `68.6%` vs `64.9%`; inside-CV freq-controlled `64.10%` descriptors vs `66.22%–67.82%` projected/combined); category signal lives in **projected descriptors**, word tables are at chance (`20.5%–26.3%`) | **REVISED** |
| **V3** (H6) | Empirical | Descriptor→unembed divergence correlates positively with idiom PMI | Across all 376 content chars: nominal $\rho = -0.105$ (`p = 0.042`), **BH-FDR $q = 0.111$** across 8 correlation tests (none survive $q < 0.05$) | **UNSUPPORTED** |
| **V4** (H8) | Empirical | `L0H0` = local bigram, `L1H0` = punct, `Pointer` = repetition | `Pointer` confirmed on repeats; **`L0MLP`** drives single-patch punct/idiom/pronoun; **`L0H0`** drives confound-free order sensitivity (`+0.242`, #1) & punct anchor; **`L1H0`** is **`L0H0`'s punct backup** (`2.9×–6.8×`); `L1H1` diversity claim **downgraded** (Exp. C) | **REVISED** |
| **V5** (H9) | Empirical | Non-additive pairwise interactions across $2^7 = 128$ lattice | `L0H0↔L1H0` redundancy (`-0.401 [-0.428, -0.374]` punct) & `L0H0↔L0MLP` synergy (`+0.168 [+0.152, +0.184]`); confirmed directly in **Exp. B** & **Exp. D** | **CONFIRMED** |
| **V6** (H10) | Empirical | Pointer copy rises with recency, multiplicity, & bigram match | Strictly monotonic across all $d \ge 1$ (single-cue `的/不` `d=1` peak `2.98%–3.35%`, `24.4×–30.6×` lift; counterbalanced 376-char lift `4.89×–6.59×`; `d=0` self-copy separate at `0.50×–0.52×`) and multiplicity (`2.76% → 8.20%`); `14.74×` natural rare-char lift on external poetry | **CONFIRMED** |

---

## 2. Contribution I — Independent Architectural & Numerical Reconstruction

### 2.1 Live Primary-Source Provenance & Bit-Exact Weight Verification

We fetch OpenAI's public sampler HTML directly from `https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html` (`3,436,677` bytes; downloaded & SHA-256 verified on demand via [fetch_assets.py](src/fetch_assets.py) and [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py)):

- **SHA-256 Match:** `b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982` (exact match to reported hash).
- **Direct Weight Extraction:** Decoding the embedded base64 `Float32Array` payload (`2,555,904` bytes) and metadata (`31` tensors, `384` UTF-8 characters, hyperparameters `vocab=384, width=128, period=128, heads=2, layers=2, dropout=0.03, batch=8`) yields **`638,976 / 638,976` exact bit-level `uint32` matches (`max_abs_diff = 0.0`)** against the unpacked `model.safetensors` checkpoint, with `0` NaNs/Infs and identical vocabulary/config ordering (`491,520` trainable parameters + `147,456` frozen buffers).
- **Resolution of Forensic Scanner Alerts:** Earlier scanner alerts (`RANK1_COLLAPSE` in `bias` and `18.3%–23.2%` mantissa LSB ones in `position.{0,1,2}`) are benign architectural structures: `bias` (`[128, 384]`) tiles a single 1D vector across 128 positions (`max_row_diff = 0.0`), and half of `position.{0,1,2}` stores the exact causal mask constant `-100000.0` (`float32` LSB = `0`).

![Figure 1: Complete Daughter Architecture](figures/fig01_architecture.svg)
![Figure 2: Parameter and Buffer Composition](figures/fig02_param_composition.svg)

### 2.2 Forward-Pass Numerical Equivalence

Comparing an independent pure-JavaScript `Float64Array` implementation ([daughter_js_ref.mjs](src/daughter_js_ref.mjs)) against PyTorch `float64` across `1,100` stratified prompts and `20` true 48-token autoregressive greedy rollouts (2-token seed + 46 autoregressive steps in both JS and PyTorch), plus exhaustive GPU `fp32` vs. `fp64` across **`160,840` prompts** ([phase1_results.json](results/phase1_results.json)):

| Comparison Suite | $N$ | Max $|\Delta \log P|$ | Mean $|\Delta \log P|$ | Max KL | Top-1 Agree | Top-5 Exact | Max $|\Delta P_{\text{copy}}|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU `fp32` vs `fp64`: Single-char | 384 | `3.22e-06` | `3.83e-07` | `2.31e-07` | `100.000%` | `100.000%` | `8.56e-09` |
| GPU `fp32` vs `fp64`: All two-char | 147,456 | `4.93e-06` | `4.01e-07` | `3.55e-07` | `100.000%` | `99.9993%` | `5.08e-07` |
| GPU `fp32` vs `fp64`: Random var-len | 10,000 | `5.68e-06` | `4.13e-07` | `3.11e-07` | `100.000%` | `100.000%` | `6.68e-07` |
| GPU `fp32` vs `fp64`: Repetitive / Max-128 / Poems | 3,000 | `6.28e-06` | `4.30e-07` | `3.35e-07` | `100.000%` | `100.000%` | `1.42e-06` |
| **Node.js `f64` vs PyTorch `f64` (6 strata)** | **1,100** | **`7.11e-15`** | **`1.04e-15`** *(prompt-weighted; `1.05e-15` stratum mean)* | **`2.72e-15`** | **`100.000%`** | **`100.000%`** | **`9.99e-16`** |
| **Autoregressive 48-token Greedy Rollouts (JS vs PyTorch)** | **20** | **`8.88e-15`** *(final step)* | — | — | **`20 / 20`** | — | — |

### 2.3 Complete Self-Contained Mathematical Specification

Let $V = 384$, $D = 128$, $T_{\max} = 128$, $L = 2$, $H = 2$, and input IDs $\mathbf{x} = (x_1,\dots,x_T) \in \{0,\dots,V-1\}^T$ ($1 \le T \le 128$).

1. **Factored Input & Output Embeddings:**
   $$E = \big(W_{\text{in.word}} + W_{\text{in.meaning}}\, D_{\text{desc}}\big)^{\!\top} \in \mathbb{R}^{V \times D}, \qquad U = \big(W_{\text{out.word}} + W_{\text{out.meaning}}\, D_{\text{desc}}\big)^{\!\top} \in \mathbb{R}^{V \times D}, \qquad X^{(0)}_t = E_{x_t}.$$
2. **Parameter-Free RMSNorm:** $\operatorname{RMSNorm}(v) = v \big(\frac{1}{D}\sum_{d=1}^D v_d^2 + 10^{-6}\big)^{-1/2}$.
3. **Split-Key Attention Scores:** For head $m$ with $W_m^Q, W_m^K \in \mathbb{R}^{D\times D}$ and buffer $P^{(r)}$ ($r \in \{0,1,2\}$), compute $Q = H(W_m^Q)^\top$, $K = H(W_m^K)^\top$, and form the shifted key:
   $$\tilde{K}_{t,\, 1:64} = \begin{cases}\mathbf{0}_{64} & t = 1 \\ K_{t-1,\, 1:64} & t > 1\end{cases}, \qquad \tilde{K}_{t,\, 65:128} = K_{t,\, 65:128}, \qquad S^{(m)}_{t,j} = \begin{cases}\frac{Q_t \cdot \tilde{K}_j}{\sqrt{D}} + P^{(r)}_{t,j} & j \le t \\ -\infty & j > t.\end{cases}$$
4. **Residual Blocks ($l \in \{0, 1\}$):**
   $$H^{(l)} = \operatorname{RMSNorm}(X^{(l)}), \qquad X^{(l+\frac{1}{2})} = X^{(l)} + \sum_{h=0}^{1} \operatorname{softmax}(S^{(l,h)})\big(H^{(l)}(W_{l,h}^V)^\top\big)(W_{l,h}^O)^\top$$
   $$X^{(l+1)} = X^{(l+\frac{1}{2})} + \operatorname{ReLU}\!\big(\operatorname{RMSNorm}(X^{(l+\frac{1}{2})})(W_{l,\text{first}})^\top\big)(W_{l,\text{second}})^\top.$$
5. **Joint Vocabulary + Pointer-Copy Softmax:** With $\hat{X} = \operatorname{RMSNorm}(X^{(2)})$, $Z^{\text{vocab}} = \hat{X} U^\top + B_{1:T}$, and $S^{\text{ptr}}$ computed from `pointer.{q,k}` and $P^{(2)}$:
   $$\big[\, P^{\text{vocab}}_t \;\big\|\; P^{\text{copy}}_t \,\big] = \operatorname{softmax}\!\Big(\big[\, Z^{\text{vocab}}_t \;\big\|\; S^{\text{ptr}}_t \,\big]\Big), \qquad P(v \mid x_{1:t}) = P^{\text{vocab}}_{t,v} + \sum_{j \le t:\, x_j = v} P^{\text{copy}}_{t,j}.$$
   During sampling, `<unk>` (`id = 1`) is masked to $-\infty$, and at $T = 128$ the window retains the last `64` tokens.

### 2.4 Fixed Bias Priors, Logarithmic Positional Buffers & Factored Geometry (Supporting Analysis)

**Vocabulary Bias Distribution (Cautious Provenance Framing & CDN Reconciliation):**  
All `384` vocabulary biases are consistent, within **1 IEEE-754 `float32` ULP** (`median_abs_err = 5.11 × 10⁻⁶`, `max_abs_err = 9.85 × 10⁻⁴`, `max_rel_err = 3.22 × 10⁻⁷`), with a log-frequency representation derived from an integer count vector summing to **`57,714`** (`41,167` content + `16,547` special/punctuation) under minimum-count normalization ([phase2_results.json](results/phase2_results.json)). Because the lowest ratios include coprime integers `{5, 6, 7, 8, 9}` ($\gcd = 1$), `57,714` is the unique minimal exact integer sum; non-integer scales (`0.5, 1.5`) and fractional Laplace smoothing (`α = 0.25, 0.5`) destroy integer alignment (`max_err = 0.500`). Across **10,000 Monte Carlo trials each** for the three negative controls, Uniform (`med_err = 0.248`, `p = 1.0e-4`), Gaussian (`0.249`, `p = 1.0e-4`), and Continuous Quantile-Matched (`0.164`, `p = 1.0e-4`) nulls are cleanly rejected; across **2,000 trials each** for the positive/sensitivity controls, an exact-integer `float32` positive control (`4.36 × 10⁻⁶`, `95% CI [7.63e-7, 1.23e-5]`, `p = 0.562`) is indistinguishable from Daughter, whereas even $\sigma = 10^{-6}$ Gaussian noise on log-frequencies is rejected (`p = 5.0 × 10⁻⁴`).

Crucially, **we distinguish exact numerical recovery of the model's normalized bias distribution $p_v = \operatorname{softmax}(b)_v$ from recovery of its actual training history**: the absolute corpus size (up to integer multiples $k \ge 1$ or integer Laplace shifts) cannot be established from the bias vector alone. Notably, however, OpenAI's live sampler HTML header explicitly states *"trained to predict the next character from 163 KB of Chinese poetry"* and *"1,689 excerpts"*. Under **Laplace `+1` smoothing** ($c_{\text{raw}} = c_{\min=1} - 1$), `<start>` token `~` drops from `1,690 → 1,689` (matching **`1,689 excerpts`** exactly), the two count-1 tokens (`貓`, `幸`) have raw count `0`, and the `57,330` raw tokens (`55,641` excluding `~`) encode to **`162.91 KB` UTF-8**—reconciling the reconstructed counts with the live CDN metadata! Descriptively, the vocabulary bias profile is strongly first/second-person (`我: 3,568`, `你: 2,696`, `妳: 235`), exhibits a **`6.50×` descriptive ratio of `她` (`91`) to `他` (`14`)**, and includes female/child kinship characters (`兒, 娘, 女, 姊, 妹, 姐`) while omitting `0 / 11` common modern male kinship characters (`父, 爸, 兄, 哥, 弟, 男, 夫, 叔, 伯, 公, 爺`; classical poetic honorifics/terms `君: 202`, `侯: 16`, and `子: 16` are present). *(We intentionally omit an equal-prior independent binomial test for `她/他`, as neither a 50/50 prior nor token independence across refrains is justified without a matched reference corpus.)*

![Figure 3: Bias Distribution & Descriptive Lexicon](figures/fig03_frequency_distribution.svg)
![Figure 4: Integer Reconstruction Against Monte Carlo Controls](figures/fig04_integer_controls.svg)

**Exact Logarithmic Positional Buffers:**  
All three `position.{0,1,2}` lower triangles are exact Toeplitz matrices (`max_diag_spread = 0.0`). Fitting five competing functional families on $d \in [1, 64]$ and evaluating extrapolation on held-out $d \in [65, 127]$ ([phase3_results.json](results/phase3_results.json)) confirms exact logarithmic laws $c_r - \alpha_r \ln d_{\text{eff}}$ with $d_{\text{eff}} = 2$ at $d=0$ (`|P[t,t] - P[t,t-2]| = 0.0` in all three buffers):

- `position.0` (H0 local): $0.0 - 2.50 \ln d_{\text{eff}}$ (held-out max err **`9.53 × 10⁻⁷`** vs. Power-law `1.17e-1`, Inverse `1.51`, Exponential `1.97`, Linear `6.28`).
- `position.1` (H1 broad): $0.0 - 0.70 \ln d_{\text{eff}}$ (held-out max err **`2.24 × 10⁻⁷`** vs. Power-law `9.60e-3`, Linear `1.76`).
- `position.2` (Pointer): $+0.70 - 0.45 \ln d_{\text{eff}}$ (held-out max err **`2.25 × 10⁻⁷`** vs. Power-law `4.02e-3`, Linear `1.13`).

Removing attention positional decay (`A_no_pos`) increases held-out poem NLL by `+0.267` nats (`[0.260, 0.273]`) and pushes mean attention distance from `1.72–8.16 → 11.57–12.23`, whereas removing pointer positional decay (`F_no_ptr_pos`) *improves* synthetic repetition on Phase 3's high-multiplicity benchmark (`1,000` sequences of 5-char frequent motifs repeated ~5×, scored on the second half: `1.796 → 1.231` nats) while inflating natural poem copy mass (`19.7% → 32.6%`, averaged over all 48 positions) and hurting poem NLL (`+0.007`, $p = 2.4 \times 10^{-10}$), showing `position.2` restrains over-copying.

![Figure 5: Positional Mechanisms & Controlled Variants](figures/fig05_positional_mechanisms.svg)

**Factored Embedding Geometry & Unsupportability of the Idiom-Drift Hypothesis (V2 & V3):**  
Comparing all 7 representation spaces via PCA, RSA, Linear CKA, and 5-fold stratified CV linear probes over `376` content characters ([phase4_results.json](results/phase4_results.json)) reveals a stark architectural separation: **frozen `descriptors` (`64.9%` POS / `71.0%` SEM) and their learned linear projections (`3_input_proj_desc`: `68.4% / 73.1%`; `6_output_proj_desc`: `67.3% / 71.0%`, effective rank compressed `76.4 → 35.1`) carry virtually all categorical structure** (robust to inside-CV log-frequency residualization: `64.10%` descriptors and `66.22%–67.82%` projected/combined POS), whereas `input.word` (`20.5% / 26.1%`, CKA vs. desc `0.093`) and `output.word` (`26.3% / 27.7%`, CKA `0.071`) sit at shuffled/random controls (`26.1%` / `24.3%`). Selective ablations using a unified 4-character punctuation mask `{。，？！}` ([phase5_supplement.json](results/phase5_supplement.json), [phase6c_cdn_and_external_corpus.json](results/phase6c_cdn_and_external_corpus.json)) confirm this causally: zeroing both descriptor projections degrades generated poem NLL by **`+1.047` nats** (`34.5%` Top-1 agreement with the intact model; ground-truth Top-1 accuracy `23.37%`) while zeroing `output.meaning` actually *improves* punctuation NLL (`-0.082` nats); conversely, zeroing both `word` tables degrades punctuation NLL by **`+0.416` nats on generated poems** (vs. `+0.190` for descriptors) and **`+1.150` nats on external human poetry** (vs. `+0.013` for descriptors — an `88×` gap under the 4-char mask; `+1.679` vs. `+0.332` under the 6-char mask adding `\n` and space!).

During early exploratory inspection, several salient idiom starters (`記→得`, `cond=0.752`, `div=0.824`; `沒→有`, `0.598`, `div=0.750`; `真→的`, `0.662`, `div=0.750`) exhibited high descriptor-to-unembed neighborhood divergence, motivating **V3 (H6)**. However, evaluating all `376` content characters with Benjamini-Hochberg FDR correction across all 8 correlation tests ([phase6a_stats_patching_shapley.json](results/phase6a_stats_patching_shapley.json)) leaves **V3 UNSUPPORTED**: `div_desc_to_unembed` vs. `max_pmi` yields nominal $\rho = -0.1051$ (`p = 0.0416`, **BH-FDR $q = 0.111$**; freq-partial $r = -0.1101$, `p = 0.0328`, **$q = 0.111$**), and `div_embed_to_unembed` vs. `max_cond_prob` yields nominal $\rho = +0.1353$ (`p = 0.0086`, **$q = 0.0689$**; freq-partial $r = +0.0981$, `p = 0.0574`, **$q = 0.115$**). No test survives FDR at $q < 0.05$: we have clear evidence against the proposed positive idiom-drift association and no FDR-supported evidence of a meaningful negative association either.

![Figure 6: Representation Space Comparison](figures/fig06_representation_spaces.svg)
![Figure 7: Component & Descriptor Ablation Heatmap](figures/fig07_ablation_heatmap.svg)

---

## 3. Contribution II — Exhaustive Component Attribution & Intervention Sensitivity

### 3.1 Exact Attribution Decomposition & $2^7 = 128$ Shapley Lattice with Bootstrap CIs

Accounting for final RMSNorm scaling $\gamma_t = (\frac{1}{D}\|X^{(2)}_t\|_2^2 + 10^{-6})^{-1/2}$, vocabulary logits decompose additively with exact numerical fidelity (`max_abs_logit_err = 1.24 × 10⁻¹⁴` on `1,000` held-out poems in `fp64`; `5.25 × 10⁻⁶` across all `147,456` two-character contexts in `fp32`).

To go beyond single-component ablation, we evaluate **all $2^7 = 128$ enabled/disabled coalitions** of `{L0H0, L0H1, L1H0, L1H1, L0MLP, L1MLP, Pointer}` under both **Zero-ablation** and **Mean-ablation** baselines (`256` configurations on `250` held-out poems + `200` task prompts each; replicated on `400` unpadded external human poems with out-of-sample cross-fitted means in Section 5). *(Implementation note: the 128-lattice Mean baseline and Exp. C use a global position-independent mean `[1, 1, 128]` with Pointer disabled via `-inf`; we also computed a **symmetric all-7 Mean lattice** replacing Pointer scores with their mean, which scales Pointer down smoothly from `+0.288 → +0.205` on poems and `+0.651 → +0.459` on copy while leaving all sign reversals unchanged. Single-component ablations in Phase 5.2 and Exp. B/D2 use position-specific means `[48, 128]`.)* We compute exact Shapley values $\phi_i$ and symmetric pairwise Shapley interaction indices $I_{ij}$ in `float64` with **1,000× poem/prompt-level cluster bootstrap 95% CIs** ([phase6a_stats_patching_shapley.json](results/phase6a_stats_patching_shapley.json)). Across all generated-poem games, the **Shapley efficiency identity** $\sum_{i=1}^7 \phi_i = v(N) - v(\varnothing)$ holds to a maximum numerical residual of **`1.78 × 10⁻¹⁵`** (and **`2.44 × 10⁻¹⁵`** on external poetry; note this confirms exact game-theoretic implementation rather than establishing that any single intervention game uniquely identifies "the true circuit").

#### Headline Finding: Dramatic Baseline Sensitivity & Sign Changes Across Zero vs. Mean Baselines

| Component | Poem Shapley (Mean) `[95% CI]` | Poem Shapley (Zero) `[95% CI]` | **Punct Shapley (Mean) `[95% CI]`** | **Punct Shapley (Zero) `[95% CI]`** | **Ext. Punct (Mean) `[95% CI]`** | **Ext. Punct (Zero) `[95% CI]`** |
|---|---:|---:|---:|---:|---:|---:|
| **`L0H0`** | `+0.169 [+0.158,+0.181]` | `+0.170 [+0.158,+0.182]` | **`+0.438 [+0.414,+0.464]`** | `+0.193 [+0.170,+0.218]` | `+0.355 [+0.341,+0.369]` | `+0.236 [+0.217,+0.255]` |
| **`L0H1`** | `+0.058 [+0.050,+0.065]` | `+0.070 [+0.062,+0.078]` | `+0.021 [+0.004,+0.038]` | `+0.016 [-0.002,+0.034]` | `+0.043 [+0.033,+0.052]` | `+0.159 [+0.145,+0.174]` |
| **`L1H0`** | `+0.091 [+0.083,+0.099]` | `+0.058 [+0.048,+0.067]` | **`+0.275 [+0.242,+0.306]`** | **`-0.026 [-0.059,+0.007]`** | **`+0.607 [+0.585,+0.625]`** | **`-0.003 [-0.027,+0.021]`** |
| **`L1H1`** | `+0.025 [+0.016,+0.034]` | `+0.037 [+0.027,+0.048]` | **`-0.053 [-0.074,-0.030]`** | **`+0.176 [+0.153,+0.202]`** | `-0.274 [-0.282,-0.267]` | `-0.106 [-0.118,-0.094]` |
| **`L0MLP`** | `+0.071 [+0.064,+0.078]` | `+0.054 [+0.045,+0.063]` | **`+0.038 [+0.026,+0.050]`** | **`+0.222 [+0.205,+0.239]`** | `+0.394 [+0.376,+0.412]` | **`+1.048 [+1.026,+1.072]`** |
| **`L1MLP`** | `+0.036 [+0.031,+0.040]` | `+0.024 [+0.018,+0.030]` | `-0.005 [-0.016,+0.007]` | `+0.086 [+0.072,+0.101]` | `+0.024 [+0.020,+0.028]` | `+0.192 [+0.184,+0.200]` |
| **`Pointer`** | **`+0.288 [+0.245,+0.342]`** | **`+0.275 [+0.232,+0.322]`** | `+0.183 [+0.159,+0.207]` | `+0.124 [+0.103,+0.148]` | `+0.083 [+0.072,+0.096]` | `+0.055 [+0.043,+0.068]` |

**Even in a network small enough for exact 128-coalition enumeration, mechanistic attribution is acutely sensitive to intervention baselines:**
- On generated punctuation, **`L1H0` collapses from strongly positive (`+0.275 [+0.242, +0.306]`) to approximately zero (`-0.026 [-0.059, +0.007]`)** under Zero ablation (a `0.301`-nat shift with completely non-overlapping CIs, though the Zero CI includes zero so we do not claim a strictly negative Zero population effect), **`L1H1` exhibits a statistically well-separated sign reversal** (`-0.053 [-0.074, -0.030]` Mean vs. `+0.176 [+0.153, +0.202]` Zero), and `L0MLP` shifts `5.8×` (`+0.038 → +0.222`).
- On external human Chinese poetry (using strictly unpadded, 2-fold out-of-sample means), the same pattern amplifies: **`L1H0` plunges by `0.610` nats (`+0.607 [+0.585, +0.625] → -0.003 [-0.027, +0.021]`)** while `L0MLP` surges **`2.7×`** (`+0.394 → +1.048`; `L1H1` remains negative under both baselines on external text). Because zeroing residual-stream components pushes RMSNorm and ReLU gates far off-manifold (shifting static mean offsets), Zero-ablation systematically over-credits MLPs/mean-offsets and obscures context-dependent attention heads (`L1H0`).

![Figure 9: Exhaustive 128-Coalition Shapley CIs & Interaction Matrix](figures/fig09_lattice_interactions.svg)

### 3.2 Experiment B: Direct Verification of Conditional Punctuation Redundancy (`L0H0 ↔ L1H0`)

The exhaustive lattice revealed the strongest pairwise redundancy in Daughter between **`L0H0` and `L1H0`** (`I = -0.401 [-0.428, -0.374]` nats on punctuation Mean; `-0.111 [-0.119, -0.103]` on poems), paired with strong synergy between `L0H0` and `L0MLP` (`+0.168 [+0.152, +0.184]` punct). To verify directly that `L1H0` serves as an active backup to `L0H0`—without relying solely on game-theoretic subadditivity—we held all 5 other components active and evaluated the $2 \times 2$ conditional table across **Zero**, **Mean**, and **Matched-Replacement** interventions on all `1,000` held-out poems and `400` external human poems ([phase6b_experiments_abc.json](results/phase6b_experiments_abc.json), [phase6c_cdn_and_external_corpus.json](results/phase6c_cdn_and_external_corpus.json)):

| Dataset & Intervention | `(On, On)` | `(L0H0 Off)` | `(L1H0 Off)` | `(Both Off)` | `L1H0` Damage w/ `L0H0` ON | `L1H0` Damage w/ `L0H0` OFF | **Backup Super-Additivity `[95% CI]`** | Wilcoxon $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen (n=1,000): Zero** | `1.2475` | `1.4576` | `1.2902` | `1.6309` | `+0.0426` `[.032,.054]` | **`+0.1733`** (`4.1×`) | **`+0.1306`** `[.118,.144]` | `6.0 × 10⁻⁷³` |
| **Gen (n=1,000): Mean** | `1.2475` | `1.5668` | `1.3072` | `1.9728` | `+0.0597` `[.049,.071]` | **`+0.4061`** (`6.8×`) | **`+0.3464`** `[.333,.359]` | `1.5 × 10⁻¹⁶⁰` |
| **Gen (n=1,000): Replacement** | `1.2475` | `1.6707` | `1.3569` | `1.9887` | `+0.1094` `[.095,.124]` | **`+0.3181`** (`2.9×`) | **`+0.2086`** `[.196,.220]` | `7.6 × 10⁻¹²⁵` |
| **External (n=400): Zero** | `1.9471` | `2.1215` | `2.1261` | `2.4993` | `+0.1790` | **`+0.3778`** (`2.1×`) | **`+0.1988`** | — |
| **External (n=400): Mean** | `1.9471` | `2.1657` | `2.2871` | `2.6448` | `+0.3400` | **`+0.4791`** (`1.4×`) | **`+0.1391`** | — |
| **External (n=400): Repl.** | `1.9471` | `2.2989` | `2.3589` | `2.8006` | `+0.4118` | **`+0.5018`** (`1.2×`) | **`+0.0900`** | — |

Across every intervention family and both datasets, removing `L1H0` inflicts substantially greater punctuation loss when `L0H0` is absent than when `L0H0` is present (`2.9×–6.8×` on generated poems). *(Follow-up clamping controls in [HYDRA_EFFECT.md](HYDRA_EFFECT.md) and the standalone [Self-Repair Study](self_repair_study/SELF_REPAIR_REPORT.md) further separate static softmax convexity from genuine downstream compensation, showing that Zero super-additivity is largely convexity while Mean and Matched-Replacement super-additivity reflect active learned QK attention re-routing in `L1H0`.)*

### 3.3 Multi-Threshold & Unnormalized Activation Patching Across 7 Categories

To eliminate selection-bias concerns from thresholded normalized recovery, we report (a) **unnormalized $\Delta \log P$ across all pairs** with BH-FDR $q$-values vs. unrelated activation controls, and (b) normalized recovery across five thresholds **`{0.0, 0.1, 0.3, 0.5, 1.0}` nats** ([phase6a_stats_patching_shapley.json](results/phase6a_stats_patching_shapley.json)). Importantly, during our independent audit ([INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md)), we discovered that an initial synthetic `order_sensitivity` template was pseudoreplicated across only 10 unique 5-char prompts and confounded final-token identity; replacing it with a **confound-free `n = 200` real-poem interior-permutation benchmark** (holding both position 0 `'~'` and the final token identical) cleanly shifts order attribution from `L1H0` to `L0H0`:

| Behavioral Category (`n=400`; Order `n=200` unique) | Mean Gap | Top Forward Unnorm. $\Delta \log P$ (All Pairs, `float64` BH-FDR $q$) | Runner-Up Fwd (All Pairs) | Top Reverse Disruption $\Delta \log P$ |
|---|---:|---|---|---|
| **Punctuation** | `+0.68` | **`L0MLP` (`+0.612`, $q=7.9\times 10^{-29}$)** | `L1MLP` (`+0.216`), `Pointer` (`+0.210`) | **`L0MLP` (`+0.213`)** |
| **Reduplication** | `+6.14` | **`L0H1` (`+0.910`, $q=6.5\times 10^{-55}$)** | `L0MLP` (`+0.567`), `L1MLP` (`+0.246`) | **`Pointer` (`+1.352`)** |
| **Idiom Completion** *(12 lexical pairs)* | `+3.55` | **`L0MLP` (`+1.069`, $q=4.5\times 10^{-57}$)** | `L1MLP` (`+0.454`), `L0H1` (`+0.284`) | **`L0MLP` (`+0.538`)** |
| **Pronoun Selection** | `+3.45` | **`L0MLP` (`+1.600`, $q=6.7\times 10^{-66}$)** | `L0H0` (`+0.768`), `L0H1` (`+0.446`) | **`L0MLP` (`+0.384`)** |
| **Semantic Assoc.** *(8 triples)* | `+2.15` | **`L0MLP` (`+0.776`, $q=1.2\times 10^{-51}$)** | **`L0H1` (`+0.430`, $q=4.9\times 10^{-41}$)** | **`L0H1` (`+0.161`)** |
| **Refrain Cont.** | `+4.85` | `L0H1` (`+0.095`, $q=.46$ n.s.), `L1H1` (`+0.059`) | `L1H0` (`+0.034`) | **`Pointer` (`+2.469`)**, `L0H0` (`+0.713`) |
| **Order Sensitivity (`n=200` confound-free)** | `+0.39` | **`L0H0` (`+0.242`, $q=7.4\times 10^{-10}$)** | `L0MLP` (`+0.137`, $q=3.8\times 10^{-13}$), `L1H0` (`+0.083`, $q=8.1\times 10^{-5}$) | **`L0H0` (`+0.154`)**, `Pointer` (`+0.088`) |

*(Note on stimulus diversity: while `Punctuation` and `Order Sensitivity` draw unique prefixes from distinct held-out poems, the synthetic `Idiom Completion` [12 disyllabic pairs], `Semantic Association` [8 triples], and `Reduplication` benchmarks sample randomized context frames around fixed lexical sets; their Wilcoxon tests therefore characterize effects over those prompt-generating distributions rather than 400 independent lexical types.)*

**Threshold Stability Check on Confound-Free Order Sensitivity (`n = 200`):** `L0H0` leads **every single threshold**: `th=0.0` (`n=131`, `L0H0 = +126.1%` inflated by near-zero denominators vs. `L0MLP -5.7%`, `L1H0 +12.9%` — illustrating why unnormalized all-pair reporting is indispensable), `th=0.1` (`n=125`, `L0H0 = +68.3%` vs. `L0MLP +34.0%`, `L1H0 +21.9%`), `th=0.3` (`n=98`, `+59.6%`), `th=0.5` (`n=75`, `+58.2%`), and `th=1.0` (`n=37`, `+61.7%`). On *Refrain Continuation* and *Reduplication*, forward patching of `Pointer` scores onto corrupted token IDs scatters mass onto the wrong characters, whereas reverse patching destroys `+2.469` and `+1.352` nats respectively.

![Figure 8: Causal Activation Patching Results](figures/fig08_activation_patching.svg)

### 3.4 Experiment C: Testing the `L1H1` Diversity / Anti-Idiom Interpretation

Because `L1H1` showed a strongly negative Shapley value on fixed idioms (`-0.341` Mean / `-0.597` Zero), we directly tested whether `L1H1` acts as a general generation-diversity mechanism by generating **`1,000` matched poems** (`T=48`, temperature `0.85`, paired RNG seed `20000`) with `L1H1` ON vs. Zero-ablated vs. Mean-ablated ([phase6b_experiments_abc.json](results/phase6b_experiments_abc.json)):

| Condition (`n = 1,000` Matched Poems) | `Distinct-1` | `Distinct-2` | `Distinct-3` | Cond. Entropy (bits) | Idiom Hits / Poem | 20-Idiom Prob | Held-Out NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`L1H1` ON)** | `0.4760` | `0.7725` | `0.9011` | `4.425` | `1.815` | `36.64%` | `2.5222` |
| **`L1H1` Zero-Ablated** ($\Delta$, Wilcoxon $p$) | `0.4619` (`-0.014`, $p=1.3\times 10^{-5}$) | `0.7539` (`-0.019`, $p=1.7\times 10^{-6}$) | `0.8903` (`-0.011`, $p=1.2\times 10^{-4}$) | `4.263` (`-0.162`, $p=2.1\times 10^{-35}$) | `2.031` (`+0.216`, $p=3.4\times 10^{-5}$) | **`47.16%`** (`+10.5%`) | `2.5371` (`+0.015`) |
| **`L1H1` Mean-Ablated** ($\Delta$, Wilcoxon $p$) | `0.4754` (`-0.001`, $p=.86$ n.s.) | `0.7742` (`+0.002`, $p=.83$ n.s.) | `0.9069` (`+0.006`, $p=.25$ n.s.) | `4.364` (`-0.061`, $p=4.7\times 10^{-8}$) | `1.849` (`+0.034`, $p=.61$ n.s.) | **`45.66%`** (`+9.0%`) | `2.5390` (`+0.017`) |

**Honest Interpretation:** Ablating `L1H1` reliably increases short-prompt 20-idiom completion probability (`+9.0%–10.5%`) and lowers next-token entropy (`-0.061` to `-0.162` bits) under **both** baselines. However, surface `Distinct-1/2/3` and free-generation idiom incidence change **only under Zero ablation** and vanish completely under Mean ablation ($p > 0.25$). This indicates that `L1H1`'s surface diversity effect is driven predominantly by a **static mean-vector logit offset** rather than context-sensitive diversity modulation; accordingly, we **downgrade** our earlier "diversity modulator" label and leave broader context-dependent roles of `L1H1` unresolved.

![Figure 14: Conditional Punctuation Backup & L1H1 Diversity Test](figures/fig14_backup_and_l1h1.svg)

---

## 4. Contribution III — Mechanisms of Sequence Reproduction & Low-Frequency Copying

### 4.1 Experiment A: Isolating Split-Key Induction (Transformer vs. Pointer & Per-Head)

Removing split-key shifting across the entire network degraded synthetic repetition NLL by `+2.16` nats on Phase 3's 5-char×5-repeat benchmark (baseline `1.796`), leaving open whether induction arises in the transformer attention heads or in the pointer head itself. To isolate the mechanism on a stricter, lower-multiplicity repetition suite (`500` sequences of 6-char motifs sampled from broader vocabulary IDs `10–319` repeated twice, baseline NLL = `2.5702`), we ran the full $2 \times 2$ factorization (`Transformer shift` × `Pointer shift`) plus individual per-head shift ablations ([phase6b_experiments_abc.json](results/phase6b_experiments_abc.json)):

| Split-Key Configuration | Held-Out Poem NLL ($\Delta$) | Repetition NLL | Refrain $\log P$ | Refrain Copy Prob | Bigram Copy Lift ($d=1 / 2 / 5 / 16 / 64$) |
|---|---:|---:|---:|---:|---|
| **Baseline (All Shift ON)** | `2.5222` (`+0.0000`) | `2.5702` | `-2.966` | `7.4%` | **`30.6× / 27.7× / 27.9× / 25.8× / 25.5×`** |
| **A: No Transformer Shift (Ptr ON)** | `2.6052` (`+0.0830`) | **`2.5417`** *(no collapse!)* | `-3.133` | `6.6%` | **`29.9× / 31.7× / 26.7× / 24.6× / 22.8×`** |
| **B: No Pointer Shift (Tfm ON)** | `2.7308` (`+0.2086`) | **`4.5024`** (**`+1.932`!**) | **`-5.077`** | **`0.9%`** | **`3.9× / 3.8× / 3.6× / 3.1× / 3.1×`** |
| **C: No Shift Anywhere** | `2.8167` (`+0.2944`) | `4.5637` (`+1.994`) | `-5.274` | `0.7%` | `4.2× / 3.9× / 3.7× / 3.2× / 3.1×` |
| Per-head: `L0H0` shift OFF only | `2.5502` (`+0.0279`) | `2.5173` | `-2.898` | `7.9%` | `23.9× / 25.9× / 24.4× / 23.1× / 21.9×` |
| Per-head: `L0H1` shift OFF only | `2.5339` (`+0.0117`) | `2.5617` | `-2.979` | `7.3%` | `38.2× / 33.2× / 28.0× / 25.0× / 24.2×` |
| Per-head: `L1H0` shift OFF only | `2.5553` (`+0.0331`) | `2.5796` | `-3.091` | `6.9%` | `38.5× / 32.5× / 32.0× / 29.9× / 29.8×` |
| Per-head: `L1H1` shift OFF only | `2.5486` (`+0.0264`) | `2.6157` | `-3.025` | `7.1%` | `22.1× / 22.5× / 24.5× / 22.8× / 22.3×` |

**This cleanly localizes Daughter's induction mechanism:** disabling split-key shifting in **the Pointer head alone (`B_no_ptr_shift`)** causes **`97%` of the repetition collapse (`+1.932` of `+1.994` nats)**, slashes refrain copy probability **`8.5×` (`7.4% → 0.9%`)**, collapses bigram-match copy lift `7.2×–7.9×` across all distances (`30.6× → 3.9×` at $d=1$; `27.7× → 3.8×` at $d=2$; `25.5× → 3.1×` at $d=64$), and accounts for **`70.9%`** of the shift contribution to held-out poem NLL (`+0.2086` of `+0.2944`). Disabling shifting across all four transformer heads (`A_no_tfm_shift`) leaves repetition and bigram copy lift completely intact! Daughter therefore implements single-layer induction directly in `pointer.{q,k}`: the query at current token $A$ matches the shifted first half ($K_{j-1,\,1:64}$) of the key at position $j$ (where $x_{j-1}=A$) and immediately scatters copy mass onto $x_j = B$.

![Figure 13: Experiment A — Split-Key Induction Isolation](figures/fig13_split_key_isolation.svg)

### 4.2 Factorial Pointer-Copy Mechanics & The Rare-Character Alternative Pathway

Controlled single-factor perturbations ([phase5_results.json](results/phase5_results.json), Section `5_5`, seed `10500`) and the token-by-token X-ray of held-out Poem #27 (Figure 11) reveal three interlocking properties:

1. **Bigram Trigger & Monotonic Distance Scaling:** Across **every bigram distance $d \ge 1$** on the single high-frequency cue pair (`的` vs. `不`), matching the preceding token multiplies copy probability `24×–30×`, peaking at true **$d=1$** (`2.984%` vs. `0.122%`, **`24.4×`** lift; `3.350%` vs. `0.109%`, **`30.6×`** in Phase 6B seed `10800`) and decaying smoothly along `position.2` (`+0.70 - 0.45 ln d`): `d=2` (`1.660%` vs `0.064%`, `25.8×`), `d=5` (`0.885%` vs `0.033%`, `26.8×`), `d=64` (`0.239%` vs `0.010%`, `25.1×`). Counterbalanced across all `376` content characters (`6,016` cues), the vocabulary-wide bigram copy lift is **`4.89×–6.59×`** (still substantial, ~4–5× smaller than the single `的/不` cue). Only pure **`d = 0` self-copy** (reduplication `[0, A, TGT]` querying `TGT → TGT`, where `position.2` applies the $d_{\text{eff}} = 2$ notch) shows an inverted ratio (`0.570%` vs `1.152%`, `0.50×`).
2. **Monotonic Multiplicity Scaling:** Increasing context occurrences from `1 → 5` monotonically raises target copy probability (`2.76% → 4.71% → 6.29% → 7.64% → 8.20%`; total `Pointer ON` `2.91% → 8.36%`), while `Pointer OFF` stays flat (`0.17%–0.19%`).
3. **Frequency-Invariant Alternative Pathway for Rare Characters:** Across collision-free frequency tiers at true **$d = 5$**, **absolute copy probability stays remarkably flat** (`0.627%` High Top-20, `0.853%` Mid 150–190, `0.858%` Rare Bottom-50), whereas **vocabulary probability collapses `7.4×`** (`0.460% → 0.135% → 0.062%`). Consequently, the relative copy-to-vocab ratio expands `10.2×`, from **`1.36×` (common) → `6.31×` (mid) → `13.81×` (rare)**! Rather than boosting rare characters in absolute terms, the pointer provides a **frequency-insensitive bypass around steep negative unigram biases**, keeping low-frequency poetic imagery accessible once introduced in context. *(Natural held-out poem copy mass is `19.43%` over 47 next-token positions on `n=1,000`, `19.65%` over all 48 positions, and `19.99%` on the `n=250` Phase 5.5 slice.)*

![Figure 10: Factorial Pointer-Copy Mechanism](figures/fig10_pointer_copy.svg)
![Figure 11: Annotated Token-by-Token Poem X-Ray](figures/fig11_poem_xray.svg)

---

## 5. Experiment D — External Human Chinese Poetry Corpus Validation

Evaluating a language model exclusively on its own generated text introduces circularity: self-generated poems inherit the model's own repetition rate and stylistic quirks. We therefore validated our central findings on **`5,394` public-domain Chinese poems** from the MIT-licensed `chinese-poetry/chinese-poetry` repository across four genres using a strictly audited, collision-free S→T vocabulary converter ([phase6c_cdn_and_external_corpus.json](results/phase6c_cdn_and_external_corpus.json)):

### 5.1 Vocabulary Coverage, Preprocessing & Selection Transparency

| External Sub-Corpus (MIT `chinese-poetry`) | Conversion | Scanned Poems | Total Chars | Overall Vocab Cov. | Content-Only Cov. | OOV (`＊`) Rate | Eligible ($\ge 50\%$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Classical Tang** (Tang 300 + Complete Tang 0–1) | None (native `zh-Hant`) | `2,366` | `135,531` | `55.42%` | `43.94%` | `44.58%` | `1,645` (`819` $\ge 60\%$) |
| **Romantic Song Ci** (Song Ci 300 + vol. 0) | Audited S→T vocab map | `1,280` | `106,759` | `60.91%` | `49.86%` | `39.09%` | `1,212` (`753` $\ge 60\%$) |
| **Romantic Huajianji** (Five Dynasties vols 1–5) | Audited S→T vocab map | `248` | `12,972` | `59.44%` | `49.23%` | `40.56%` | `218` (`118` $\ge 60\%$) |
| **Vernacular Yuan Qu** (first 1,500; stage dir. stripped) | Audited S→T vocab map | `1,500` | `105,991` | `60.50%` | `53.05%` | `39.50%` | `1,265` (`769` $\ge 60\%$) |

We sampled `400` eligible poems ($\ge 50\%$ coverage, length $\ge 24$, clipped to $T \le 48$: `132` native Tang, `113` Song Ci, `33` Huajianji, `122` Yuan Qu; fetched from pinned commit `b8594f81a8` with per-file SHA-256 verification) and evaluated NLL strictly on the **`10,706` in-vocabulary (non-`<unk>`) targets** (`2,288` 4-char punctuation, `2,625` in-context repeated targets—of which **`563` are non-structural content repeats** excluding `{。，？！\n }`; baseline external NLL = `4.9598`, copy mass = `14.04%`), masking all padding tokens strictly out of 2-fold out-of-sample component means. We also verified a pure zero-conversion native Tang subset (`n = 200`, mixing *lüshi*, *jueju*, *gushi*, and *yuefu*).

### 5.2 What Replicates—and What Changes—on Real Human Poetry

| Central Finding | Generated Poems (`n = 250` lattice / `n = 1,000` Exp A–B) | External Human Poetry (`n = 400`, `10,706` targets) | External Verdict |
|---|---|---|---|
| **1. Pointer Overall Dominance** | **#1** (`+0.288` Mean Shapley; `+0.205` symmetric all-7) | **#4** (`+0.059`, behind `L0MLP +0.166`, `L1H0 +0.122`, `L0H0 +0.077`; native Tang single-ablation `ΔNLL = -0.013`, Mean Shapley `-0.014` / Zero `-0.035`) | **CIRCULARITY EXPOSED** |
| **1b. Pointer on Repeated Tokens (All vs. Content-Only)** | **#1** (`+0.651` `copy_neg_nll`; `+0.459` sym. all-7) | **#1** (`+0.604 [+0.573, +0.634]` all repeats; **`+1.170 [+1.065, +1.283]` Mean / `+0.170 [+0.110, +0.231]` sym. all-7 / `+1.310` Zero** on **`n = 563` content-only repeats**!) | **REPLICATES (Strengthened)** |
| **2. Zero-vs-Mean Baseline Sensitivity** | `L1H0`: `+0.275 → -0.026` (CI crosses 0); `L1H1`: `-0.053 → +0.176`; `L0MLP`: `+0.038 → +0.222` | **`L1H0`: `+0.607 → -0.003` (CI crosses 0)**; **`L0MLP`: `+0.394 → +1.048` (`2.7×` jump)** | **REPLICATES (Stronger)** |
| **3. `L0H0 ↔ L1H0` Punct Backup** | Super-additivity `+0.131 / +0.346 / +0.209` (Zero/Mean/Repl) | Super-additivity **`+0.199 / +0.139 / +0.090`** (Zero/Mean/Repl) | **REPLICATES** |
| **4. Pointer Split-Key Copy Dominance** | `B_no_ptr_shift` = `+1.93` rep NLL (`97%`) | On `ext_copy_nll`: **`B_no_ptr_shift = +0.286` (vs `+0.042` Tfm)**; attenuates to `51%–76%` share on zero-`<unk>` spans (§5.3) | **REPLICATES (Attenuated w/o `<unk>`)** |
| **5. Word vs. Descriptor Punct Split** | 4-char: Word `+0.416` vs Desc `+0.190` (`no_out_desc = -0.082`) | **4-char: Word `+1.150` vs Desc `+0.013` (`88×` gap)** *(6-char: `+1.679` vs `+0.332`)*; attenuates to `~2.2×` on full clean prefixes (§5.3) | **QUALIFIED (§5.3)** |
| **6. Rare-Char Stable Copy Pathway** | Controlled collision-free $d=5$: `0.63% → 0.86%` copy; ratio `1.36× → 13.81×` | Natural repeats (`n = 126` rare): **High `1.74% / 4.16% (0.42×)` → Mid `1.58% / 0.70% (2.25×)` → Rare `1.44% / 0.098% (14.74×)`** | **REPLICATES** |

### 5.3 External `<unk>`-Sensitivity & Robustness Qualifications

Because Daughter's 384-character vocabulary leaves `~40%` of external poetry context tokens as `<unk>` (`id = 1`, rank `#4` unigram bias), we conducted a dedicated `<unk>`-distortion audit across coverage sweeps (`50%–90%`), zero-`<unk>` contiguous poetry spans (`≥8` to `≥24` characters), and clean-prefix target strata ([EXTERNAL_ROBUSTNESS.md](EXTERNAL_ROBUSTNESS.md), [ws2_external_robustness.json](audit/ws2_external_robustness.json)). Four qualifications are essential:
1. **What Strengthens Without `<unk>`:** Pointer's dominance on content-only repeats (`+1.170 → +1.63` on zero-`<unk>` contiguous spans), `L0H0 ↔ L1H0` punctuation backup (growing `3×–5×` from `k=0` to `k≥16` clean prefixes), and rare-character copy/vocab ratios (`14.7× → 20×–27×`) all become **stronger** once `<unk>` placeholders are eliminated.
2. **`L0MLP`'s `#1` Overall External Rank Is Largely an `<unk>`-Suppression Artifact:** Because `L0MLP` strongly suppresses `<unk>` logits, masking `<unk>` at output drops `L0MLP`'s overall Mean Shapley sharply (`+0.176 → +0.065`), and on zero-`<unk>` contiguous spans `L0MLP` falls below `L0H0`, `L1H0`, and `Pointer`.
3. **Pointer Split-Key Share Attenuates Without `<unk>`:** On `≥50%` external poems, spurious `<unk> → X` triggers depress Transformer shift at `k = 0`, inflating Pointer's apparent share of repeat copy shift (`>95%`); on zero-`<unk>` contiguous spans and clean prefixes (`k ≥ 8`), Pointer remains `#1` on $d \ge 2$ repeats but its share moderates to **`51%–76%`**.
4. **Word-vs.-Descriptor Punctuation Gap Is Amplified by `<unk>`:** The extreme `88×` (`4`-char) external gap shrinks to `~2.2×` on full clean prefixes (matching the `2.2×` generated-poem ratio) and `~1.0×` at `k ≥ 8`. We therefore treat the directional word-table punctuation role as genuine, without treating the `<unk>`-inflated ratio as a clean estimate.

![Figure 15: External Chinese Poetry Corpus Validation](figures/fig15_external_poetry_validation.svg)
![Figure 12: Verified Component Function Summary](figures/fig12_component_summary.svg)

---

## 6. Related Work

Our investigation connects three active research lines corresponding directly to our three primary contributions.

### 6.1 Mechanistic Interpretability, Circuits & Induction Mechanisms
Elhage et al. (2021) established the residual-stream and QK/OV path-expansion framework for reverse-engineering small transformers, and Olsson et al. (2022) identified two-layer K-composition **induction heads** (`previous-token head → induction head`) as a primary driver of in-context copying and pattern completion. Subsequent end-to-end circuit studies mapped complex algorithmic tasks in GPT-2 Small—including Indirect Object Identification (Wang et al., 2023)—and automated circuit pruning via iterative activation patching (ACDC; Conmy et al., 2023), while Meng et al. (2022) localized factual recall in mid-layer MLPs via causal tracing. Our **Contribution III (Experiment A)** shows how architectural inductive biases alter this picture: Daughter's split-key shift collapses two-layer induction into a **single-layer primitive located specifically inside the pointer head**, echoing token-shift mixing in recurrent-transformer hybrids such as RWKV (Peng et al., 2023).

### 6.2 Attention Redundancy, Intervention Sensitivity & Cooperative Game Attribution
Early pruning studies showed that multi-head transformers contain substantial redundancy alongside specialized heads (Voita et al., 2019; Michel et al., 2019), and McGrath et al. (2023) formalized emergent self-repair as the **Hydra Effect**, where parallel or downstream components compensate for ablated units. Concurrently, methodological critiques have shown that mechanistic claims can depend critically on intervention baselines, corruption distributions, and evaluation metrics: Chan et al. (2022) proposed Causal Scrubbing to test circuit sufficiency under in-distribution resampling; Hase et al. (2023) documented mismatches between causal localization and model editing; and Zhang & Nanda (2024) together with Heimersheim & Nanda (2024) demonstrated how Gaussian noise, zero-ablation, and denoising/noising asymmetries distort circuit attribution.

Cooperative game theory provides an axiomatic framework for quantifying both marginal attributions (Shapley values; Lundberg & Lee, 2017) and higher-order synergy/redundancy (Grabisch & Roubens, 1999; Sundararajan et al., 2020). In large models, coalition enumeration is exponential and requires noisy Monte Carlo sampling. **Contribution II** exploits Daughter's compact 7-component topology to compute **exact 128-coalition Shapley values and pairwise interactions** across two baselines with bootstrap CIs—providing clean empirical proof of **baseline-induced sign reversals** (`L1H0`, `L1H1`) and **Hydra backup** (`L0H0 ↔ L1H0`) without coalition-approximation noise.

### 6.3 Pointer-Generator Copying, Relative Positional Biases, Factored Embeddings & Chinese Poetry LMs
Pointer networks (Vinyals et al., 2015) and hybrid copy-generator models—CopyNet (Gu et al., 2016), Pointer Sentinel Mixture Models (Merity et al., 2017), and Pointer-Generator Networks (See et al., 2017)—introduced joint vocabulary-and-copy distributions to reproduce rare or out-of-vocabulary tokens from context. Our **Contribution III** reveals a sharp mechanistic property of Daughter's CopyNet-style joint softmax: absolute copy probability remains nearly invariant across token frequency tiers, creating a **rare-token bypass** around steep negative unigram biases. For sequence order, whereas Shaw et al. (2018) learned clipped relative embeddings and Press et al. (2022, ALiBi) imposed fixed linear distance penalties ($-m\cdot d$), Daughter uses **exact frozen logarithmic penalties** ($c - \alpha \ln d_{\text{eff}}$) with a $d=0 \mapsto d_{\text{eff}}=2$ notch, preserving heavier tails for multi-line poetic refrains.

Finally, our representation analysis builds on RSA (Kriegeskorte et al., 2008), Linear CKA (Kornblith et al., 2019), linear probes (Alain & Bengio, 2017), and control-task selectivity (Hewitt & Liang, 2019), alongside factored/tied embedding designs (Press & Wolf, 2017; Baevski & Auli, 2019). Neural Chinese poetry models (Zhang & Lapata, 2014; Wang et al., 2016; Yi et al., 2018) emphasize tonal/structural cadence and thematic planning; evaluating Daughter on MIT-licensed classical and vernacular Chinese poetry shows how its 384-character factored vocabulary and pointer-copy bias diverge from repetition-averse classical verse while preserving internal circuit mechanics.

---

## 7. Limitations & Reproducibility

1. **Off-Distribution Coalition States:** Coalitions in the $2^7 = 128$ lattice with 5–7 disabled components operate far from the training activation manifold; this is precisely why we pair Zero and Mean lattice baselines with on-manifold single/pairwise ablations (Experiment B), multi-threshold activation patching, and clamping controls ([self_repair_study/SELF_REPAIR_REPORT.md](self_repair_study/SELF_REPAIR_REPORT.md)).
2. **Annotation Dependence & Vocabulary Coverage:** Our Phase 4 POS/semantic labels ([vocab_384_annotated.json](results/vocab_384_annotated.json)) underwent automated linguistic review ([LINGUISTIC_REVIEW.md](LINGUISTIC_REVIEW.md)), and blinded CSV/XLSX worksheets are included under `audit/` for independent fluent-speaker review. On external Chinese poetry, Daughter's 384-character vocabulary covers `55%–61%` of characters overall, introducing unavoidable selection bias when restricting to $\ge 50\%$-coverage poems.
3. **Static Single-Checkpoint Scope:** Without intermediate training checkpoints prior to Step 400, we do not make claims about training dynamics or the historical construction of frozen buffers.

### Reproducibility Index
All scripts live in `src/` (using our clean-room PyTorch implementation [daughter.py](src/daughter.py) and immutable evaluation fixture `results/heldout_poems_1000.json`) and execute end-to-end in `~79s` on a single GPU (each individual phase `< 18s`) via `./reproduce.sh`:
- **Asset Fetch & Verification:** [fetch_assets.py](src/fetch_assets.py) (live CDN HTML + pinned MIT poetry commit `b8594f81a8`, SHA-256 verified), [verify_reproducibility.py](src/verify_reproducibility.py), [reproduce.sh](reproduce.sh), [AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md)
- **Phase 0–1 (Provenance & Equivalence):** [phase0_freeze.py](src/phase0_freeze.py), [phase1_provenance.py](src/phase1_provenance.py), [daughter_js_ref.mjs](src/daughter_js_ref.mjs), [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py)
- **Phase 2–4 (Bias, Position, Geometry):** [phase2_corpus_freq.py](src/phase2_corpus_freq.py), [phase3_positional.py](src/phase3_positional.py), [phase4_geometry.py](src/phase4_geometry.py)
- **Phase 5–6 (Mechanistic, Patching Sensitivity, Shapley CIs, Exp. A–D):** [phase5_mechanistic.py](src/phase5_mechanistic.py), [phase5_supplement.py](src/phase5_supplement.py), [phase6a_stats_patching_shapley.py](src/phase6a_stats_patching_shapley.py), [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py), [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py)
- **Figures 1–15:** [generate_figures.py](src/generate_figures.py), [generate_figures_v2.py](src/generate_figures_v2.py), gallery at [figures/index.html](figures/index.html)

---

## References

1. Alain, G., & Bengio, Y. (2017). Understanding intermediate layers using linear classifier probes. *ICLR 2017 Workshop Track* (arXiv:1610.01644).
2. Baevski, A., & Auli, M. (2019). Adaptive input representations for neural language modeling. *ICLR 2019*.
3. Chan, L., Garriga-Alonso, A., Goldowsky-Dill, N., Greenblatt, R., Nitishinskaya, J., Radhakrishnan, A., Shlegeris, B., & Thomas, N. (2022). Causal scrubbing: A method for rigorously testing interpretability hypotheses. *Alignment Forum / Redwood Research Technical Report*.
4. Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., & Garriga-Alonso, A. (2023). Towards automated circuit discovery for mechanistic interpretability. *NeurIPS 2023* (Spotlight).
5. Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., DasSarma, N., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C. (2021). A mathematical framework for transformer circuits. *Transformer Circuits Thread*.
6. Grabisch, M., & Roubens, M. (1999). An axiomatic approach to the concept of interaction among players in cooperative games. *International Journal of Game Theory*, 28(4), 547–565.
7. Gu, J., Lu, Z., Li, H., & Li, V. O. K. (2016). Incorporating copying mechanism in sequence-to-sequence learning. *Proceedings of ACL 2016*, 1631–1640.
8. Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). Does localization inform editing? Surprising differences in causality-based localization vs. knowledge editing in language models. *NeurIPS 2023*.
9. Heimersheim, S., & Nanda, N. (2024). How to use and interpret activation patching. *arXiv:2404.15255*.
10. Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *Proceedings of EMNLP-IJCNLP 2019*, 2733–2743.
11. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of neural network representations revisited. *Proceedings of ICML 2019*, 3519–3529.
12. Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity analysis — connecting the branches of systems neuroscience. *Frontiers in Systems Neuroscience*, 2, 4.
13. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30.
14. McGrath, T., Rahtz, M., Kramar, J., Mikulik, V., & Legg, S. (2023). The Hydra Effect: Emergent self-repair in language model computations. *arXiv:2307.15771*.
15. Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35.
16. Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models. *ICLR 2017*.
17. Michel, P., Levy, O., & Neubig, G. (2019). Are sixteen heads really better than one? *Advances in Neural Information Processing Systems (NeurIPS 2019)*, 32.
18. Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C. (2022). In-context learning and induction heads. *Transformer Circuits Thread* (arXiv:2209.11895).
19. Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., Cao, H., Cheng, X., Chung, M., Grella, M., GV, K. K., He, X., Hou, H., Lin, J., Kazienko, P., Kocon, J., Kong, J., Koptyra, B., Lau, H., Mantri, K. S. I., Mom, F., Saito, A., Song, G., Tang, X., Wang, B., Wind, J. S., Wozniak, S., Zhang, R., Zhang, Z., Zhao, Q., Zhou, P., Zhou, Q., Zhu, J., & Zhu, R.-J. (2023). RWKV: Reinventing RNNs for the Transformer era. *Findings of EMNLP 2023*, 14048–14077.
20. Press, O., Smith, N. A., & Lewis, M. (2022). Train short, test long: Attention with linear biases enables input length extrapolation. *ICLR 2022*.
21. Press, O., & Wolf, L. (2017). Using the output embedding to improve language models. *Proceedings of EACL 2017*, 157–163.
22. See, A., Liu, P. J., & Manning, C. D. (2017). Get to the point: Summarization with pointer-generator networks. *Proceedings of ACL 2017*, 1073–1083.
23. Shaw, P., Uszkoreit, J., & Vaswani, A. (2018). Self-attention with relative position representations. *Proceedings of NAACL-HLT 2018*, 464–468.
24. Sundararajan, M., Dhamdhere, K., & Agarwal, A. (2020). The Shapley Taylor interaction index. *Proceedings of ICML 2020*, 9259–9268.
25. Vinyals, O., Fortunato, M., & Jaitly, N. (2015). Pointer networks. *Advances in Neural Information Processing Systems (NeurIPS 2015)*, 28.
26. Voita, E., Talbot, D., Moiseev, F., Sennrich, R., & Titov, I. (2019). Analyzing multi-head self-attention: Specialized heads do the heavy lifting, the rest can be pruned. *Proceedings of ACL 2019*, 5797–5808.
27. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023). Interpretability in the wild: A circuit for indirect object identification in GPT-2 Small. *ICLR 2023*.
28. Wang, Z., He, W., Wu, H., Wu, H., Li, W., Wang, H., & Chen, E. (2016). Chinese poetry generation with planning based neural network. *Proceedings of COLING 2016*, 1051–1060.
29. Yi, X., Sun, M., Li, R., & Li, W. (2018). Automatic poetry generation with mutual reinforcement learning. *Proceedings of EMNLP 2018*, 3143–3153.
30. Zhang, F., & Nanda, N. (2024). Towards best practices of activation patching in language models: Metrics and methods. *ICLR 2024*.
31. Zhang, X., & Lapata, M. (2014). Chinese poetry generation with recurrent neural networks. *Proceedings of EMNLP 2014*, 670–680.
