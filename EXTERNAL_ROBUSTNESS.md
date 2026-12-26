# Workstream 2: External Corpus Unknown-Token (`<unk>` / `＊`) Robustness Analysis

**Target Repository:** `./`  
**Audited Experiment:** Experiment D — External Human Chinese Poetry Validation ([phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py), Section 5 of [PAPER_I_REPORT.md](PAPER_I_REPORT.md))  
**Audit Deliverables:** [ws2_external_robustness.py](audit/ws2_external_robustness.py), [ws2_external_robustness.json](audit/ws2_external_robustness.json), and 3 SVG figures under `audit/figures/fig_ext_robustness_*.svg`  
**Hard Invariants Verified:** `checkpoint/` strictly read-only; zero existing files in `daughter-paper1` modified.

---

## Executive Summary & Finding-by-Finding Robustness Verdicts

In `PAPER_I_REPORT.md` Section 5, Daughter (`384`-character Traditional Chinese vocabulary) was evaluated on `400` public-domain human Chinese poems (MIT `chinese-poetry`, $\ge 50\%$ vocabulary coverage), mapping out-of-vocabulary characters (`~40.8%` of context tokens) to `<unk>` (`id = 1`, `＊`) while restricting NLL scoring to in-vocabulary targets (`10,512` targets). Because `<unk>` is the **#4 highest-bias token** in Daughter's vocabulary (`bias = 2.5184`, `softmax = 3.23%`, minimal integer count `1,865 / 57,714`) and occurs at **>12× its training density** in external poetry, `<unk>` placeholders could plausibly corrupt Pointer copying, split-key bigram matching, attention routing, and component attributions.

We tested this systematically across **four complementary experimental designs** on all `5,394` scanned external poems (`5,302` with length $\ge 16$), with **1,000× poem/sequence-level cluster bootstrap 95% CIs** throughout:
1. **Direct `<unk>` Distortion Mechanics:** Quantifying `P_copy` leakage onto `<unk>`, spurious `<unk> → X` / `<unk> → <unk>` split-key bigram triggers (empirical and controlled synthetic probes), head attention leakage, and target/prefix stratification.
2. **Treatment 1 — Coverage Threshold Sweep (`50%, 60%, 70%, 80%, 90%, 100%`):** Tracking sample attrition, selection bias (genre/length/frequency shifts), and mechanistic stability as `<unk>` density drops from `40.8% → 8.5%`.
3. **Treatment 2 — Zero-`<unk>` Contiguous Sequences (`≥8, ≥12, ≥16, ≥24` chars) & Causal Controls:** Extracting all maximal contiguous fully in-vocabulary human poetry spans (`2,736` spans `≥8`, `495` spans `≥12`, `99` spans `≥16`, **zero `<unk>` anywhere**), alongside matched causal interventions on the exact `phase6c` 400 poems (`output-<unk>-masked` and `OOV-stripped`) and zero-conversion native Tang checks.
4. **Treatment 3 — Clean-Prefix Target Scoring (`5,394` poems):** Stratifying all `128,397` in-vocabulary targets (`t ≥ 1`) by the exact length $k$ of the clean (zero-`<unk>`) preceding suffix (`k = 0`, `k ≥ 1`, `k ≥ 2`, `k ≥ 4`, `k ≥ 8`, `k ≥ 16`, and `full_prefix_clean`, plus disjoint bins).

### Verdict Table Across All Central Claims in `PAPER_I_REPORT.md`

| # | Central Finding (`PAPER_I_REPORT.md` §5.2) | `phase6c` (`≥50%`, `40.8%` `<unk>`) | Strict (`≥80%`, `17.7%` `<unk>`) | Zero-`<unk>` Contiguous (`≥8` / `≥12`) | Clean-Prefix (`k ≥ 8` / `Full`) | **Robustness Verdict** |
|---|---|---|---|---|---|---|
| **1a** | **Pointer `#1` on Repeated Tokens** (Mean Shapley `copy_neg_nll` / `content_copy_neg_nll`) | **`#1`** (`+0.594` `[+.563,+.629]`; content **`+1.174`**) | **`#1`** (`+0.724` `[+.570,+.870]`; content **`+1.280`**) | **`#1`** (`+1.139` / `+1.040`; content **`+1.629` / `+1.462`**) | **`#1`** (`+0.686` / **`+1.557`**) | **STRENGTHENED** (`<unk>` *underestimated* Pointer's true copy lift by ~45%!) |
| **1b** | **Self-Gen Circularity on Pointer Overall Dominance** (Generated `#1 +0.288` vs External non-dominant) | `#4` (`+0.056`; Tang `-0.009` `#6`) | `#2` (`+0.077` behind `L1H0 +0.128`) | **`#3`** (`+0.013` / `+0.046` behind `L0H0`, `L1H0`; Tang `+0.002`) | `#2` (`+0.119`) / `#3` (`+0.029`) | **ROBUST** (Still never `#1` on intact human poetry, though `<unk>` pushed it down from `#2/#3` to `#4`) |
| **1c** | **`L0MLP` as `#1` Overall External Driver** (Mean Shapley `poem_neg_nll`) | **`#1`** (`+0.176` / `+0.183`) | `#3` (`+0.064`, behind `L1H0`, `Ptr`) | **`#7` NEGATIVE** (`-0.024` / `-0.034` Mean; Zero stays `+0.095/+0.101`) | `#3` (`+0.079`) / `#1` (`+0.054`) | **REVERSED / ARTIFACT** (Mean `#1` on `phase6c` is heavily inflated by `<unk>` suppression: masking output `<unk>` drops `L0MLP` `+0.176 → +0.065`!) |
| **2** | **Zero-vs-Mean Baseline Sensitivity on Punctuation** (`L1H0` collapse & `L0MLP` surge; `L1H1` sign flip) | `L1H0`: `+0.633 → +0.032` (`20×`); `L0MLP`: `+0.411 → +1.072` (`2.6×`); `L1H1`: `-0.270 → -0.106` | `L1H0`: `+0.745 → +0.303` (`2.5×`); `L0MLP`: `+0.282 → +0.741` (`2.6×`) | **`L1H0`: `+0.371 → -0.003` (SIGN FLIP!) / `+0.488 → +0.187`**; **`L1H1`: `-0.071 → +0.496` (SIGN FLIP!)**; `L0MLP` **`6×` surge** | `L1H0`: `+0.828 → +0.454` / `+0.784 → +0.378`; `L0MLP` **`15×` surge** | **ROBUST** (`22×` ratio was amplified by `k=0` `<unk>`, but `0.25–0.44` nat `L1H0` drops, `6–15×` `L0MLP` jumps, AND exact opposite-sign `L1H0`+`L1H1` reversals match generated poems even more cleanly at zero `<unk>`!) |
| **3** | **`L0H0 ↔ L1H0` Conditional Punctuation Backup** (Exp. B super-additivity across Zero / Mean / Repl.) | Zero `+0.195`, Mean `+0.128` (`+0.169` unm.), Repl `+0.069` | Zero `+0.252`, Mean `+0.126`, Repl `+0.082` | `≥12`: **Zero `+0.100`, Mean `+0.234`, Repl `+0.084`** (`≥16`: `+0.198/+0.248/+0.133`); `≥8`: Mean **`+0.206`**, Repl `+0.069` (Zero `-0.052`) | `k≥8`: **`+0.363/+0.282/+0.081`**; `Full`: **`+0.324/+0.211/+0.101`** | **STRENGTHENED** (Super-additivity grows `3×–5×` from `k=0 → k≥16` as clean rhythm is restored; Shapley redundancy `-0.134` to `-0.430` in all regimes) |
| **4** | **Pointer Split-Key Shift Dominance on Repeats** (Exp. A `B_no_ptr_shift` vs `A_no_tfm_shift`) | `Ptr +0.280` vs `Tfm +0.064` (`Ptr share = 95.8%`) | `Ptr +0.272` vs `Tfm +0.062` (`Ptr share = 91.0%`) | `Ptr +0.106/+0.152` vs `Tfm +0.100/+0.117` (**`Ptr share = 50.6%–58.0%`**) | `k≥8`: `Ptr +0.244` vs `Tfm +0.158` (`68.2%`); `k≥16`: `76.2%` | **WEAKENED / ATTENUATED** (Pointer shift remains `#1` driver on `d≥2` repeats, but the **`95.8%` share was inflated by `<unk>`**, because at `k=0` Tfm shift is `-0.194`, canceling its genuine `+0.207` contribution at `k≥1`!) |
| **5** | **Word-Table vs. Descriptor Punctuation Ablation Split** (Exp. D4 `ΔPunct` no-word vs no-desc) | Word `+1.193` vs Desc `+0.054` (**`22.1×`** gap, `+1.139` nats) | Word `+0.710` vs Desc `+0.092` (`7.8×`, `+0.618` nats) | Word `-0.072/+0.123` vs Desc `-0.724/-0.366` (Word still `+0.49–0.65` worse!) | `k≥8`: **`+0.317` vs `+0.313` (`1.01×`)**; `k≥16`: `+0.346` vs `+0.439`; `Full`: `+0.542` vs `+0.248` (`2.2×`) | **WEAKENED / ATTENUATED** (Directional split holds on `≥50–80%`, `contig`, and `Full` `2.2×`, matching generated `2.5×`, but the headline **`22×` external amplification is a `<unk>` artifact** driven by `k=0/1` and vanishes at `k≥8`!) |
| **6** | **Rare-Character Frequency-Invariant Copy Lift** (Exp. D5 rare copy/vocab ratio) | `1.17% / 0.11%` = **`10.21×`** `[5.99, 17.53]` | `2.16% / 0.14%` = **`15.82×`** `[5.51, 41.03]` | **`3.71% / 0.15% = 24.98×`** `[15.81, 42.07]` (`≥12`: **`20.08×`**; Tang zero-conv **`15.35×`**) | `k≥8`: `8.93×`; `Full`: **`27.45×`** | **STRENGTHENED** (Removing `<unk>` triples rare copy prob `1.17% → 3.71%` and **more than doubles** rare lift `10.2× → 20–27×`, approaching controlled synthetic `33.7×`!) |

**Bottom Line:** `<unk>` placeholders **do cause real, quantifiable distortions** in `phase6c`—stealing `29.5%` of Pointer copy mass, triggering `8.68%` spurious `<unk> → X` copy mass whenever `x_t = <unk>`, inflating `L0MLP` to `#1` overall via `<unk>` output suppression, inflating Pointer's split-key share from `51%–76%` to `95.8%`, and inflating the Word-vs-Descriptor punctuation ratio from `~2.2×` (or `1.0×` at `k≥8`) to `22×`. Crucially, however, **every core mechanistic circuit of Daughter survives completely intact—and three central effects (Pointer `#1` on repeats, `L0H0↔L1H0` punctuation backup, and rare-character copy lift) grow substantially *stronger* once `<unk>` is eliminated.**

---

## 1. Direct Diagnostic of `<unk>` (`id = 1`, `＊`) Distortion Mechanics

### 1.1 Static Prior, Exact `phase6c` Reproduction & Probability Leakage

First, reconstructing `phase6c`'s exact `400`-poem sample (`rng = default_rng(10950)`) reproduces `phase6c_cdn_and_external_corpus.json` **exactly**: `N = 400` poems (`149` native Tang, `120` Song Ci, `118` Yuan Qu, `13` Huajianji), `10,512` in-vocab targets, `2,262` punctuation targets, `2,576` in-context repeat targets (`522` non-punctuation content repeats), baseline NLL = `4.9459`, punctuation NLL = `1.9044`, repeat NLL = `2.1487`, copy mass = `0.1414`. *(Minor audit note on Mean baselines: `phase6c` averaged component activations over padded positions when computing `ext_pos_means`; strictly masking padding shifts `L1H0` Punct Mean Shapley slightly from `+0.699 → +0.633` and Exp. B Mean super-additivity from `+0.1693 → +0.1283`, with zero qualitative change. All tables below use strictly padding-masked means unless labeled `unmasked`.)*

Static weight diagnostics confirm why `<unk>` is not a neutral placeholder in Daughter:
- **High Unigram Bias:** `<unk>` (`id = 1`, `＊`) has `bias[0, 1] = +2.5184`, `softmax(bias)[1] = 3.231%` — **rank `#4` out of 384 tokens** (`1,865 / 57,714` minimal integer count).
- **Compact Embedding Norm:** `||embed[1]|| = 0.5382` vs vocab mean `0.8431` (`||in_word[1]|| = 0.4108`, `||in_desc[1]|| = 0.2862`; `||unembed[1]|| = 0.4189` vs mean `0.7439`). Note that `<unk>` leans more heavily on its learned `input.word` table (`0.411`) than on projected descriptors (`0.286`), which directly interacts with Experiment D4!
- **Severe Probability Theft on External Poetry (`40.8%` `<unk>` context rate):** At in-vocabulary targets, Daughter leaks **`16.61%` of total probability mass onto `<unk>`** (`12.79%` from `P_vocab(<unk>)` + **`3.82%`** from `P_copy` landing on `<unk>` context positions). Thus **`29.5%` of Pointer's total copy mass** (per-position mean share) is wasted copying `<unk>` tokens! Masking `<unk>` at the output distribution (`unk_masked_output_400`, matching sampling behavior) immediately lowers external NLL by **`-0.1877` nats** (`4.9459 → 4.7582`).

### 1.2 Proof of Spurious `<unk> → X` and `<unk> → <unk>` Split-Key Bigram Triggers

Because Daughter's Pointer head uses split-key shifting (`K_{j-1, 1:64} || K_{j, 65:128}`), when the current token is `<unk>` (`x_t = 1`), **every earlier position $j$ preceded by `<unk>` (`x_{j-1} = 1`) forms a spurious split-key bigram match**, even though the two `<unk>` tokens represent completely unrelated out-of-vocabulary Chinese characters! Both empirical poem measurements and controlled synthetic probes prove this mechanism causally:

| Empirical `d = t − j ≥ 2` Trigger Class (`phase6c` 400 poems) | Pairs (`n`) | Mean Dist. | Mean `P_copy` (Base) | Mean `P_copy` (No Ptr Shift) | Shift Ratio | Mean Ptr Logit | True Target Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Genuine In-Vocab Bigram Match → Valid** (`x_t = x_{j-1} ≠ 1`, `x_j ≠ 1`) | `1,980` | `12.6` | **`0.11597`** | `0.06193` | `1.87×` | **`+3.692`** | **`57.53%`** |
| Genuine In-Vocab Bigram Match → `<unk>` (`x_t = x_{j-1} ≠ 1`, `x_j = 1`) | `720` | `15.4` | `0.02199` | `0.00423` | `5.20×` | `+1.845` | `0.00%` |
| **Spurious `<unk> → X` Match** (`x_t = x_{j-1} = 1`, `x_j ≠ 1`) | **`17,712`** | `15.6` | **`0.01326`** | `0.00291` | **`4.56×`** | **`+1.260`** | **`6.26%`** |
| **Spurious `<unk> → <unk>` Match** (`x_t = x_{j-1} = 1`, `x_j = 1`) | **`14,914`** | `15.9` | **`0.00673`** | `0.00644` | `1.04×` | **`+0.929`** | **`0.00%`** |
| Mismatch Valid Query → Valid (`x_t ≠ x_{j-1}`, `x_t ≠ 1`, `x_j ≠ 1`) | `76,368` | `14.9` | `0.00424` | `0.00297` | `1.43×` | `-0.128` | `1.82%` |
| Mismatch `<unk>` Query → Valid (`x_t = 1`, `x_{j-1} ≠ 1`, `x_j ≠ 1`) | `29,121` | `15.3` | `0.00458` | `0.00326` | `1.41×` | `-0.014` | `2.26%` |
| Mismatch `<unk>` Query → `<unk>` (`x_t = 1`, `x_{j-1} ≠ 1`, `x_j = 1`) | `19,262` | `15.8` | `0.00270` | `0.00716` | `0.38×` | `-0.193` | `0.00%` |

- **Aggregate Damage at `x_t = <unk>` (`n = 3,861` positions, `t ≥ 2`):** Although a single spurious `<unk> → X` slot (`0.0133`) is `8.7×` weaker than a genuine in-vocab bigram (`0.1160`), there are **`16×` more spurious `<unk>`-bigram pairs (`32,626` vs `1,980`)**! Consequently, whenever `x_t = <unk>`, total copy mass jumps from `13.22% → 17.03%`, copy mass onto `<unk>` doubles (`2.82% → 5.83%`), and **`8.68%` of total output probability mass (over half of all copy mass!) comes from spurious `d ≥ 2` `<unk>`-bigram matches—of which `7.73%` lands on WRONG characters!**
- **Controlled Synthetic `<unk>`-Bigram Probe (`80` target characters, exact distance control):**
  - At `d = 2`: Genuine `A → B` lift = **`27.1×`** (`1.729%` vs `0.064%`); Spurious `<unk> → B` lift = **`2.54×`** (`0.879%` vs `0.346%`, dropping to `1.40×` without Pointer shift); Spurious `<unk> → <unk>` lift = **`2.31×`** (`0.799%`).
  - At `d = 5`: Genuine `A → B` lift = **`28.7×`**; Spurious `<unk> → B` lift = **`3.13×`** (`0.533%` vs `0.170%`, dropping to **`1.60×`** without Pointer shift); Spurious `<unk> → <unk>` lift = **`3.02×`** (`0.514%`).
  - At `d = 16`: Genuine `A → B` lift = **`25.4×`**; Spurious `<unk> → B` lift = **`3.54×`** (`0.316%` vs `0.089%`, dropping to **`1.98×`** without Pointer shift); Spurious `<unk> → <unk>` lift = **`3.30×`** (`0.294%`).

### 1.3 Head Attention Leakage & Target/Prefix Stratification

| Stratum (`phase6c` 400 poems) | `N_tgt` | Punct % | Base NLL | `P_copy` Tot (`on <unk>`) | `P(<unk>)` Tot | Attn on `<unk>` (`L0H0 / L0H1 / L1H0 / L1H1`) | Single-Ablation `ΔNLL` Mean (`L0H0 / L1H0 / L0MLP / Ptr`) |
|---|---:|---:|---:|---:|---:|---|---|
| **Valid target after `<unk>` (`x_t = 1`)** | `3,954` | **`33.7%`** | `5.0123` | `16.71%` (`5.73%`) | **`21.81%`** | `39.0% / 43.6% / 36.9% / 42.8%` | `+0.094 / +0.136 / +0.162` / **`-0.035`** |
| **Valid target after in-vocab (`x_t ≠ 1`)** | `6,345` | `14.7%` | `4.8648` | `13.00%` (`2.76%`) | `13.49%` | `31.7% / 30.7% / 30.1% / 32.8%` | `+0.019 / +0.082 / +0.188` / **`+0.123`** |
| **`<unk>` targets (`y = 1`, excluded in `phase6c`)** | `7,236` | `0.0%` | `1.7566` | `12.84%` (`4.47%`) | `19.84%` | `31.5% / 35.8% / 28.8% / 36.2%` | `-0.142 / -0.034` / **`-0.353`** / `+0.129` |
| **All valid targets (`phase6c` baseline)** | `10,512` | `21.5%` | `4.9459` | `14.14%` (`3.82%`) | `16.61%` | `33.8% / 34.9% / 32.0% / 35.9%` | `+0.044 / +0.102 / +0.176 / +0.061` |

Two structural effects stand out immediately:
1. **Pointer reverses sign after `<unk>`:** When `x_t = <unk>`, Pointer **hurts** NLL (`ΔNLL = -0.0354`) because spurious `<unk> → X` and `<unk> → <unk>` triggers hijack copy mass; immediately after an in-vocab token, Pointer **helps** (`+0.1228`).
2. **`L0MLP` strongly suppresses `<unk>` targets (`-0.3533` Mean):** Mean-ablating `L0MLP` lowers NLL on `<unk>` targets by `-0.353` nats (raising `P(<unk>)`), which gives `L0MLP` artificial credit on in-vocab targets whenever `<unk>` is competing in the output softmax!
3. **Attention routing:** Overall, the four transformer heads allocate `32.0%–35.9%` of attention mass to `<unk>` vs `40.8%` context density (mild depletion `0.78×–0.88×`). However, at `disjoint_k=1` (where `<unk>` sits directly at `t − 1`), local heads `L0H0` (`67.3%`) and `L1H0` (`57.6%`) dump the majority of their attention directly onto the `t − 1` `<unk>` token.

![Robustness Figure 2: <unk> Distortion Mechanics & Clean-Prefix Stratification](audit/figures/fig_ext_robustness_unk_mechanics.svg)

---

## 2. Treatment 1 — Coverage Threshold Sweep (`50%–100%`) & Selection Effects

Scanning all `5,394` external poems (`5,302` with length $\ge 16$; `cov120` matching `phase6c`, plus `cov48` on the evaluated 48-token window) exposes a **hard attrition wall** and **strong selection bias** as the poem-level vocabulary threshold tightens:

| Coverage Threshold | `N_poems` (`len≥16`) | Native Tang (`len≥16`) | Converted (Song / Hua / Yuan) | `N_poems` (`len≥24`) | Eval `N_poems` | Eval `N_targets` | `N_punct` (Ratio) | `N_repeats` (Rate) | Mean Len | Ctx `<unk>` | Mean Content Bias Rank (Rare %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`≥ 50%` (`phase6c`)** | `4,225` | `1,645` (`38.9%`) | `2,580` (`1198/214/1168`) | `4,183` | `400` | `10,512` | `2,262` (`21.5%`) | `2,576` (`24.5%`) | `45.4` | `40.8%` | `144.7` (`30.8%`) |
| **`≥ 60%`** | `2,121` | `819` (`38.6%`) | `1,302` (`702/113/487`) | `2,097` | `500` | `14,180` | `2,849` (`20.1%`) | `3,439` (`24.2%`) | `44.7` | `35.1%` | `146.3` (`31.3%`) |
| **`≥ 70%`** | `436` | `197` (`45.2%`) | `239` (`148/22/69`) | `427` | `427` | `13,159` | `2,444` (`18.6%`) | `3,121` (`23.7%`) | `43.0` | `26.6%` | `140.8` (`29.6%`) |
| **`≥ 80%`** | `50` | `36` (`72.0%`) | `14` (`11/1/2`) | `47` | `50` | `1,295` | `237` (`18.3%`) | `273` (`21.1%`) | `32.5` | `17.7%` | `140.8` (`28.9%`) |
| **`≥ 80%` (`cov48` win)** | — | — | — | `57` | `57` | `1,648` | `282` (`17.1%`) | `358` (`21.7%`) | `36.0` | `17.3%` | `136.1` (`27.4%`) |
| **`≥ 90%`** | `3` | `3` (`100.0%`) | `0` (`0/0/0`) | `1` | `3` | `54` | `11` (`20.4%`) | `13` (`24.1%`) | `20.7` | `8.5%` | `108.5` (`16.7%`) |
| **`100%`** | **`0`** | **`0`** | **`0`** | **`0`** | `0` | `0` | — | — | — | — | — |

**Key Selection-Effect Diagnostics:**
1. **Zero 100%-covered poems exist** anywhere in the `5,394`-poem external corpus (`cov120` or `cov48`), and only `3` poems reach `≥90%`. Thus, poem-level threshold filtering alone can at best cut `<unk>` density to `17.7%` (`≥80%`, `N = 50`).
2. **Genre & Length Shift:** Tightening `50% → 80% → 90%` doubles the native Tang share (`38.9% → 72.0% → 100.0%`) and cuts mean evaluated length in half (`45.4 → 32.5 → 20.7`) because short 20-character Tang quatrains have higher coverage variance than long Song Ci / Yuan Qu lyrics.
3. **Lexical Frequency Shift:** Mean content bias rank shifts toward higher-frequency characters (`144.7 → 140.8 → 108.5`; rare-tier share drops `30.8% → 28.9% → 16.7%`).

---

## 3. Treatment 2 — Zero-`<unk>` Contiguous Sequences & Causal Controls

To evaluate Daughter on genuine human Chinese poetry with **strictly zero `<unk>` tokens anywhere in context** without suffering Tang-only attrition, we extracted all maximal contiguous fully in-vocabulary substrings (`~` prefix + clean span), and contrasted them against causal ablations of `<unk>` on the exact same `phase6c` 400 poems (`unk_masked_output_400` and `oov_stripped_400`) as well as zero-conversion native Tang controls:

| Treatment | `N_seq` | Tang % | Len | Ctx `<unk>` | `N_tgt` | `N_punct` (%) | `N_rep` (%) | `N_crep` | Content Bias Rank (Rare %) | Base NLL `[95% CI]` | `P_copy` (on `<unk>`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cov_ge50_phase6c400`** | `400` | `37.2%` | `45.4` | `40.8%` | `10,512` | `2,262` (`21.5%`) | `2,576` (`24.5%`) | `522` | `144.7` (`30.8%`) | `4.9459` `[4.901,4.987]` | `14.1%` (`3.8%`) |
| **`unk_masked_output_400`** | `400` | `37.2%` | `45.4` | `40.8%` | `10,512` | `2,262` (`21.5%`) | `2,576` (`24.5%`) | `522` | `144.7` (`30.8%`) | `4.7582` `[4.715,4.807]` | `14.1%` (`3.8%`) |
| **`oov_stripped_400`** | `400` | `37.2%` | `38.7` | **`0.0%`** | `15,068` | `3,317` (`22.0%`) | `4,565` (`30.3%`) | `1,055` | `144.9` (`30.5%`) | `5.1803` `[5.143,5.222]` | `16.9%` (`0.0%`) |
| **`contig_ge8` (Zero `<unk>`)** | **`2,736`** | `32.1%` | `10.9` | **`0.0%`** | `27,115` | `4,411` (`16.3%`) | `1,538` (`5.7%`) | `894` | `132.1` (`26.8%`) | `5.3394` `[5.313,5.366]` | `5.8%` (`0.0%`) |
| **`contig_ge12` (Zero `<unk>`)** | **`495`** | `32.5%` | `15.1` | **`0.0%`** | `6,968` | `1,061` (`15.2%`) | `721` (`10.3%`) | `409` | `129.2` (`25.4%`) | `5.2101` `[5.154,5.265]` | `7.4%` (`0.0%`) |
| **`contig_ge16` (Zero `<unk>`)** | `99` | `33.3%` | `19.2` | **`0.0%`** | `1,806` | `267` (`14.8%`) | `286` (`15.8%`) | `154` | `121.5` (`23.2%`) | `5.0708` `[4.965,5.169]` | `9.0%` (`0.0%`) |
| **`contig_ge24` (Zero `<unk>`)** | `7` | `42.9%` | `26.3` | **`0.0%`** | `177` | `24` (`13.6%`) | `49` (`27.7%`) | `31` | `110.4` (`19.4%`) | `4.8527` `[4.401,5.342]` | `13.1%` (`0.0%`) |
| **`tang_native_ge50`** (0 conv.) | `400` | `100.0%` | `42.4` | `39.0%` | `10,092` | `2,239` (`22.2%`) | `2,070` (`20.5%`) | `190` | `154.4` (`33.9%`) | `5.0127` `[4.977,5.048]` | `13.0%` (`3.5%`) |
| **`tang_native_ge70`** (0 conv.) | `195` | `100.0%` | `39.0` | `25.6%` | `5,511` | `1,064` (`19.3%`) | `1,179` (`21.4%`) | `328` | `143.2` (`30.1%`) | `4.9683` `[4.919,5.018]` | `12.3%` (`2.3%`) |
| **`tang_native_contig_ge8`** | `879` | `100.0%` | `10.9` | **`0.0%`** | `8,706` | `1,433` (`16.5%`) | `374` (`4.3%`) | `313` | `142.2` (`29.9%`) | `5.3668` `[5.322,5.409]` | `6.0%` (`0.0%`) |

Notice why `oov_stripped_400` raises NLL (`4.95 → 5.18`) despite having zero `<unk>`: deleting OOV characters breaks local syntax and meter (juxtaposing characters from different clauses), whereas `contig_ge8/12/16/24` preserves intact human verse and shows NLL dropping smoothly (`5.34 → 5.21 → 5.07 → 4.85`) as clean context length grows from `10.9 → 26.3` tokens!

![Robustness Figure 1: Coverage Threshold Sweep & Zero-<unk> Contiguous Sequences](audit/figures/fig_ext_robustness_thresholds.svg)

---

## 4. Treatment 3 — Clean-Prefix Target Scoring Across All 5,394 Poems

Keeping `<unk>` in place across all `5,302` poems (`len ≥ 16`, first 48 tokens), we stratified every in-vocabulary target at `t ≥ 1` by the exact length $k$ of the clean (zero-`<unk>`) suffix immediately preceding it (running all 128 coalitions under both Zero & Mean baselines plus Experiments A, B, D4, D5):

| Clean-Prefix Bin (`5,302` poems) | `N_tgt` (Poems) | Punct % | Rep % | Base NLL `[95% CI]` | `P_copy` (`on <unk>`) | `P(<unk>)` | `L1H0` Punct Shapley (Mean vs Zero) | `Pointer` Shapley (All / Repeats, Mean) | Exp. B Backup (Zero / Mean / Repl.) | Exp. D4 Punct (`Word` / `Desc`) | Rare Lift |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|
| **`k = 0`** (`x_t = <unk>`) | `51,967` (`5,302`) | **`36.0%`** | `27.1%` | `4.929` `[4.909,4.951]` | `16.7%` (`5.9%`) | `22.3%` | **`+0.614` vs `-0.116`** | `-0.015 (#6)` / `+0.362 (#3)` | `+0.151 / +0.093 / +0.036` | **`+1.425` / `-0.087`** | `11.15×` |
| **`k ≥ 1`** (`x_t ≠ <unk>`) | `76,430` (`5,302`) | `15.8%` | `25.4%` | `4.796` `[4.779,4.814]` | `12.9%` (`2.8%`) | `13.7%` | `+0.617` vs `+0.103` | `+0.105 (#2)` / **`+0.698 (#1)`** | `+0.237 / +0.157 / +0.067` | `+0.917` / `+0.163` | `7.37×` |
| **`k ≥ 2`** | `44,200` (`5,196`) | `15.0%` | `22.5%` | `5.010` `[4.986,5.035]` | `12.3%` (`2.8%`) | `12.3%` | `+0.733` vs `+0.316` | `+0.074 (#3)` / **`+0.673 (#1)`** | `+0.258 / +0.181 / +0.069` | `+0.576` / `+0.224` | `6.94×` |
| **`k ≥ 4`** | `15,592` (`3,697`) | `13.4%` | `22.5%` | `5.064` `[5.025,5.104]` | `12.4%` (`2.4%`) | `10.7%` | `+0.788` vs `+0.403` | `+0.084 (#3)` / **`+0.732 (#1)`** | `+0.323 / +0.244 / +0.096` | `+0.325` / `+0.264` | `6.40×` |
| **`k ≥ 8`** | `2,512` (`735`) | `16.6%` | `29.1%` | `4.885` `[4.784,4.986]` | `14.1%` (`1.6%`) | `8.6%` | `+0.828` vs `+0.454` | `+0.119 (#2)` / **`+0.686 (#1)`** | **`+0.363 / +0.282 / +0.081`** | **`+0.317` / `+0.313`** | `8.93×` |
| **`k ≥ 16`** | `103` (`37`) | `15.5%` | `34.0%` | `4.761` `[4.249,5.339]` | `17.0%` (`1.4%`) | `7.4%` | `+0.953` vs `+0.597` | `+0.138 (#2)` / **`+0.663 (#1)`** | **`+0.499 / +0.458 / +0.136`** | **`+0.346` / `+0.439`** | `8.55×` |
| **`full_prefix_clean`** | `3,773` (`1,451`) | `6.3%` | `3.8%` | `5.716` `[5.644,5.790]` | `4.1%` (`0.0%`) | `8.1%` | **`+0.784` vs `+0.378`** | `+0.029 (#3)` / **`+1.557 (#1)`** | **`+0.324 / +0.211 / +0.101`** | `+0.542` / `+0.248` | **`27.45×`** |
| *Disjoint `k = 1`* | `32,230` (`5,302`) | `16.8%` | `29.5%` | `4.503` `[4.473,4.533]` | `13.7%` (`2.8%`) | `15.7%` | — | — | `+0.211 / +0.129 / +0.064` | `+1.335` / `+0.088` | `9.03×` |
| *Disjoint `k = 2–3`* | `28,608` (`5,196`) | `15.9%` | `22.5%` | `4.981` `[4.948,5.014]` | `12.2%` (`3.1%`) | `13.2%` | — | — | `+0.228 / +0.152 / +0.057` | `+0.691` / `+0.206` | `7.54×` |
| *Disjoint `k = 4–7`* | `13,080` (`3,697`) | `12.8%` | `21.2%` | `5.099` `[5.053,5.143]` | `12.1%` (`2.5%`) | `11.1%` | — | — | `+0.313 / +0.235 / +0.099` | `+0.327` / `+0.251` | `5.94×` |
| *Disjoint `k = 8–15`* | `2,409` (`735`) | `16.6%` | `28.8%` | `4.890` `[4.788,4.991]` | `14.0%` (`1.6%`) | `8.7%` | — | — | `+0.358 / +0.275 / +0.078` | `+0.316` / `+0.308` | `8.93×` |

**Two Subtle Structural Confounds Uncovered by Clean-Prefix Stratification:**
1. **Why Punctuation Concentrates at `k = 0` (`36.0%` vs `15.8%` at `k ≥ 1`):** Clause-ending punctuation (`，`, `。`) is `100%` in-vocabulary, whereas content characters are `~55%` OOV. Whenever a line ends on an OOV character, the immediately following comma/period lands in `k = 0`.
2. **Why `B_no_ptr_shift` Turns Negative (`-0.428`) on `full_prefix_clean` Repeats (`n = 145`):** Directly measuring repeat distances reveals that **`37.2%` (`54 / 145`) of `full_prefix_clean` repeats are adjacent `d = 1` AA reduplications** (e.g., `青青`, `悠悠` at poem openings), versus only `2.1%` (`54 / 2,576`) on `phase6c` 400 and `10.8%–14.6%` on `contig_ge12/ge8`. As shown in `PAPER_I_REPORT.md` §4.2, Daughter's split-key shift *suppresses* `d = 1` copying while boosting `d ≥ 2` by `27×`; disabling Pointer shift therefore helps `d = 1` reduplications and hurts `d ≥ 2` repeats.

---

## 5. Comprehensive Re-Evaluation of All Central Mechanistic Findings

### 5.1 Exact $2^7 = 128$ Shapley Values (Zero vs. Mean Baselines)

All 128-coalition evaluations satisfy the exact Shapley efficiency identity to `< 5 × 10⁻¹⁵`. Below are the exact Shapley point estimates and 1,000× bootstrap 95% CIs across key treatments (comparing `≥50%` placeholder, `output-<unk>-masked`, `≥70%`, `≥80%`, `oov_stripped`, and zero-`<unk>` `contig_ge8` / `contig_ge12` / `contig_ge16`):

| Treatment | Metric | `L0H0` | `L0H1` | `L1H0` | `L1H1` | `L0MLP` | `L1MLP` | `Pointer` | `L0H0↔L1H0` Int. |
|---|---|---|---|---|---|---|---|---|---|
| **`≥50%` (`phase6c` 400)** | Overall (Mean) | `+0.079` (`#3`) | `+0.021` (`#5`) | `+0.128` (`#2`) | `-0.030` (`#7`) | **`+0.176` (`#1`)** | `+0.001` (`#6`) | `+0.056` (`#4`) | `-0.043` |
| **`unk_masked_out_400`** | Overall (Mean) | `+0.034` (`#4`) | `+0.002` (`#5`) | **`+0.112` (`#1`)** | `-0.015` (`#7`) | `+0.065` (`#3`) | `-0.008` (`#6`) | `+0.075` (`#2`) | `-0.043` |
| **`≥70%` (`n=427`)** | Overall (Mean) | `+0.076` (`#4`) | `+0.012` (`#5`) | **`+0.119` (`#1`)** | `-0.025` (`#7`) | `+0.117` (`#2`) | `+0.002` (`#6`) | `+0.076` (`#3`) | `-0.054` |
| **`≥80%` (`n=50`)** | Overall (Mean) | `+0.059` (`#4`) | `-0.005` (`#6`) | **`+0.128` (`#1`)** | `-0.047` (`#7`) | `+0.064` (`#3`) | `+0.004` (`#5`) | `+0.077` (`#2`) | `-0.049` |
| **`contig_ge8` (0 `<unk>`)** | Overall (Mean) | **`+0.062` (`#1`)** | `-0.012` (`#5`) | `+0.024` (`#2`) | `+0.011` (`#4`) | **`-0.024` (`#7`)** | `-0.016` (`#6`) | `+0.013` (`#3`) | `-0.027` |
| **`contig_ge12` (0 `<unk>`)** | Overall (Mean) | **`+0.073` (`#1`)** | `-0.014` (`#5`) | `+0.050` (`#2`) | `+0.003` (`#4`) | **`-0.034` (`#7`)** | `-0.018` (`#6`) | `+0.046` (`#3`) | `-0.042` |
| **`contig_ge16` (0 `<unk>`)** | Overall (Mean) | **`+0.081` (`#1`)** | `-0.013` (`#5`) | `+0.067` (`#2`) | `+0.010` (`#4`) | **`-0.046` (`#7`)** | `-0.017` (`#6`) | `+0.067` (`#3`) | `-0.051` |
| | | | | | | | | | |
| **`≥50%` (`phase6c` 400)** | **Punct (Mean)** | `+0.363` (`#3`) | `+0.039` (`#5`) | **`+0.633` (`#1`)** | `-0.270` (`#7`) | `+0.411` (`#2`) | `+0.024` (`#6`) | `+0.072` (`#4`) | **`-0.186`** |
| **`≥50%` (`phase6c` 400)** | **Punct (Zero)** | `+0.253` (`#2`) | `+0.142` (`#4`) | **`+0.032` (`#6`)** | `-0.106` (`#7`) | **`+1.072` (`#1`)** | `+0.188` (`#3`) | `+0.049` (`#5`) | `-0.167` |
| **`≥80%` (`n=50`)** | **Punct (Mean)** | `+0.379` (`#2`) | `+0.042` (`#6`) | **`+0.745` (`#1`)** | `-0.312` (`#7`) | `+0.282` (`#3`) | `+0.044` (`#5`) | `+0.062` (`#4`) | **`-0.289`** |
| **`≥80%` (`n=50`)** | **Punct (Zero)** | `+0.196` (`#3`) | `-0.049` (`#7`) | **`+0.303` (`#2`)** | `-0.046` (`#6`) | **`+0.741` (`#1`)** | `+0.135` (`#4`) | `+0.033` (`#5`) | `-0.214` |
| **`contig_ge8` (0 `<unk>`)** | **Punct (Mean)** | `+0.386` (`#1`) | `-0.018` (`#5`) | **`+0.371` (`#2`)** | **`-0.071` (`#7`)** | `+0.045` (`#3`) | `+0.002` (`#4`) | `-0.019` (`#6`) | **`-0.134`** |
| **`contig_ge8` (0 `<unk>`)** | **Punct (Zero)** | `+0.013` (`#4`) | `-0.278` (`#7`) | **`-0.003` (`#5`)** | **`+0.496` (`#1`)** | **`+0.273` (`#2`)** | `+0.124` (`#3`) | `-0.015` (`#6`) | `-0.032` |
| **`contig_ge12` (0 `<unk>`)** | **Punct (Mean)** | `+0.400` (`#2`) | `-0.019` (`#6`) | **`+0.488` (`#1`)** | **`-0.136` (`#7`)** | `+0.059` (`#3`) | `+0.005` (`#4`) | `-0.008` (`#5`) | **`-0.230`** |
| **`contig_ge12` (0 `<unk>`)** | **Punct (Zero)** | `+0.087` (`#5`) | `-0.267` (`#7`) | **`+0.187` (`#3`)** | **`+0.345` (`#2`)** | **`+0.346` (`#1`)** | `+0.115` (`#4`) | `-0.007` (`#6`) | `-0.088` |
| **`oov_stripped_400`** | **Punct (Mean)** | `+0.370` (`#1`) | `+0.021` (`#5`) | **`+0.347` (`#2`)** | **`-0.085` (`#7`)** | `+0.034` (`#4`) | `-0.009` (`#6`) | `+0.300` (`#3`) | **`-0.347`** |
| **`oov_stripped_400`** | **Punct (Zero)** | `+0.009` (`#5`) | `-0.174` (`#7`) | **`-0.052` (`#6`)** | **`+0.396` (`#1`)** | `+0.125` (`#3`) | `+0.082` (`#4`) | `+0.171` (`#2`) | `-0.135` |
| | | | | | | | | | |
| **`≥50%` (`phase6c` 400)** | Repeats (Mean) | `+0.207` (`#4`) | `+0.051` (`#5`) | `+0.372` (`#3`) | `-0.032` (`#7`) | `+0.476` (`#2`) | `+0.006` (`#6`) | **`+0.594` (`#1`)** | `-0.114` |
| **`≥80%` (`n=50`)** | Repeats (Mean) | `+0.156` (`#4`) | `+0.059` (`#5`) | `+0.367` (`#2`) | `-0.051` (`#7`) | `+0.248` (`#3`) | `+0.023` (`#6`) | **`+0.724` (`#1`)** | `-0.165` |
| **`contig_ge8` (0 `<unk>`)** | Repeats (Mean) | `+0.206` (`#3`) | `+0.087` (`#4`) | `+0.282` (`#2`) | `+0.007` (`#6`) | `+0.052` (`#5`) | `+0.001` (`#7`) | **`+1.139` (`#1`)** | `-0.095` |
| **`contig_ge8` (0 `<unk>`)** | Content Rep (Mean) | `+0.028` (`#4`) | `+0.140` (`#2`) | `-0.014` (`#6`) | `+0.127` (`#3`) | `-0.095` (`#7`) | `+0.016` (`#5`) | **`+1.629` (`#1`)** | `-0.019` |

**Three Critical Mechanistic Insights from the Shapley Comparison:**
1. **Zero-`<unk>` external poetry reproduces BOTH the `L1H0` and `L1H1` opposite-sign reversals seen on generated poems:** On `phase6c` (`≥50%`), `L1H1` stayed negative under both baselines (`-0.270 → -0.106`). Once `<unk>` is completely removed (`contig_ge8`, `contig_ge12`, `contig_ge16`, `oov_stripped_400`), **`L1H1` reverses sharply from negative Mean (`-0.071` to `-0.161`) to strongly positive Zero (`+0.268` to `+0.496`, `#1–#3`)**, while **`L1H0` collapses or flips in the opposite direction** (`+0.371 → -0.003` on `contig_ge8`; `+0.347 → -0.052` on `oov_stripped`), and `L0MLP` jumps `6×–10×` (`+0.045 → +0.273` on `contig_ge8`)!
2. **`L0MLP`'s `#1` Overall Mean Shapley on `phase6c` is a `<unk>` artifact:** Simply masking `<unk>` at output (`unk_masked_output_400`) slashes `L0MLP` from `+0.176 (#1) → +0.065 (#3)`, and on all zero-`<unk>` contiguous spans (`contig_ge8/12/16`) `L0MLP` becomes **negative on Mean (`-0.024` to `-0.046`, `#7`)** while staying positive on Zero (`+0.095` to `+0.102`), proving its external overall contribution is driven by its static mean offset + `<unk>` suppression rather than context-sensitive routing.
3. **Pointer is overwhelmingly `#1` on content repetitions (`10×–15×` runner-up):** In `phase6c`, `79.7%` of `copy_tgt` were repeated commas/periods. Isolating non-punctuation **content repeats (`content_copy_neg_nll`)**, Pointer achieves **`+1.174` (`≥50%`) → `+1.280` (`≥80%`) → `+1.462` (`contig_ge12`) → `+1.629` (`contig_ge8`)** under Mean (and `+1.282` to `+1.702` under Zero), dwarfing every other component (`≤ +0.18`).

![Robustness Figure 3: Exact 128-Coalition Shapley Comparison Across Treatments](audit/figures/fig_ext_robustness_shapley_comparison.svg)

### 5.2 Experiments A, B, D4, and D5 Side-by-Side (with 1,000× Bootstrap 95% CIs)

| Treatment | Exp. A Split-Key `ΔCopy NLL`: `Tfm` / `Ptr [95% CI]` (`Ptr Share`) | Exp. B Backup Super-Additivity `[95% CI]` (Zero / Mean / Repl.) | Exp. D4 Punct `ΔNLL` (`No Desc` vs `No Word` `[95% CI]`) | Exp. D5 Rare-Char Lift (`High` → `Mid` → `Rare [95% CI]`) |
|---|---|---|---|---|
| **`≥50%` (`phase6c` 400)** | `+0.064` / **`+0.280`** `[+.259,+.303]` (`95.8%`) | `+0.195` `[+.182,+.208]` / `+0.128` `[+.115,+.142]` / `+0.069` `[+.051,+.086]` | `+0.054` `[+.031,+.078]` vs **`+1.193`** `[+1.157,+1.229]` | `0.63×` → `2.05×` → **`10.21×`** `[5.99, 17.53]` |
| **`unk_masked_out_400`** | `+0.079` / **`+0.249`** `[+.228,+.270]` (`84.9%`) | `+0.184` `[+.172,+.197]` / `+0.118` `[+.106,+.131]` / `+0.073` `[+.057,+.089]` | `+0.106` `[+.083,+.125]` vs **`+1.230`** `[+1.195,+1.264]` | `0.63×` → `2.05×` → **`10.21×`** `[6.03, 17.75]` |
| **`oov_stripped_400`** | `+0.084` / **`+0.282`** `[+.256,+.312]` (`80.9%`) | `+0.098` `[+.070,+.125]` / **`+0.262`** `[+.236,+.288]` / `+0.108` `[+.083,+.131]` | `-0.614` `[-.656,-.572]` vs `-0.060` `[-.087,-.033]` | `0.65×` → `2.00×` → **`16.16×`** `[8.50, 36.63]` |
| **`≥60%` (`n=500`)** | `+0.083` / **`+0.254`** `[+.232,+.274]` (`89.2%`) | `+0.225` `[+.213,+.237]` / `+0.145` `[+.132,+.158]` / `+0.070` `[+.055,+.087]` | `+0.062` `[+.039,+.086]` vs **`+1.055`** `[+1.026,+1.085]` | `0.42×` → `1.57×` → **`9.01×`** `[5.37, 16.43]` |
| **`≥70%` (`n=427`)** | `+0.100` / **`+0.260`** `[+.236,+.285]` (`81.9%`) | `+0.272` `[+.257,+.287]` / `+0.178` `[+.163,+.192]` / `+0.079` `[+.059,+.097]` | `+0.095` `[+.068,+.121]` vs **`+0.876`** `[+.846,+.905]` | `0.74×` → `1.38×` → **`4.90×`** `[2.86, 10.85]` |
| **`≥80%` (`n=50`)** | `+0.062` / **`+0.272`** `[+.164,+.381]` (`91.0%`) | `+0.252` `[+.203,+.296]` / `+0.126` `[+.066,+.184]` / `+0.082` `[+.018,+.145]` | `+0.092` `[+.019,+.165]` vs **`+0.710`** `[+.637,+.791]` | `0.23×` → `1.31×` → **`15.82×`** `[5.51, 41.03]` |
| **`contig_ge8` (0 `<unk>`)** | `+0.100` / **`+0.106`** `[+.041,+.170]` (`50.6%`) | `-0.052` `[-.070,-.031]` / **`+0.206`** `[+.194,+.218]` / `+0.069` `[+.056,+.083]` | `-0.724` `[-.764,-.683]` vs `-0.072` `[-.101,-.043]` | `0.63×` → `2.67×` → **`24.98×`** `[15.81, 42.07]` |
| **`contig_ge12` (0 `<unk>`)** | `+0.117` / **`+0.152`** `[+.069,+.235]` (`58.0%`) | **`+0.100`** `[+.060,+.140]` / **`+0.234`** `[+.208,+.260]` / `+0.084` `[+.053,+.114]` | `-0.366` `[-.443,-.286]` vs **`+0.123`** `[+.069,+.175]` | `0.58×` → `2.61×` → **`20.08×`** `[8.99, 44.35]` |
| **`contig_ge16` (0 `<unk>`)** | `+0.134` / **`+0.148`** `[+.047,+.253]` (`54.1%`) | **`+0.198`** `[+.129,+.276]` / **`+0.248`** `[+.196,+.302]` / **`+0.133`** `[+.060,+.200]` | `-0.258` `[-.409,-.112]` vs **`+0.168`** `[+.053,+.278]` | `0.45×` → `3.19×` → **`22.22×`** `[5.99, 63.13]` |
| **`tang_native_contig_ge8`** | `+0.148` / `+0.057` `[-.089,+.217]` (`28.8%`) | `+0.000` `[-.032,+.031]` / **`+0.197`** `[+.177,+.216]` / `+0.072` `[+.049,+.099]` | `-0.620` `[-.691,-.549]` vs `+0.030` `[-.016,+.078]` | `0.76×` → `1.36×` → **`15.35×`** `[7.91, 31.67]` |

**Mechanistic Explanations of the Two Attenuated Findings:**
1. **Why Exp. A Pointer Split-Key Share Drops from `95.8%` → `51%–76%` without `<unk>`:** On `phase6c` (`≥50%`), `A_no_tfm_shift` averaged `-0.1935` at `k = 0` (`x_t = <unk>`, where disabling transformer shift *helped* because it stopped routing `<unk>` into keys) with `+0.2065` at `k ≥ 1`, canceling out to `+0.0639` overall! Once `x_t` is clean (`k ≥ 1..16` or `contig_ge8/12/16`), Transformer split-key shift contributes genuinely (`+0.100` to `+0.207` nats) alongside Pointer shift (`+0.106` to `+0.270` nats; all 95% CIs strictly `> 0`). Pointer shift remains the `#1` induction contributor on `d ≥ 2` repeats, just not `96%` exclusive.
2. **Why Exp. D4's `22×` Word-vs-Descriptor Punctuation Ratio Shrinks as `<unk>` Vanishes:** Because `<unk>` has a larger `input.word` norm (`0.411`) than `input.desc` norm (`0.286`) and `36.0%` of `k = 0` targets are punctuation, removing `word` tables hits `k = 0` and `k = 1` punctuation enormously (`+1.425` and `+1.335` nats vs `-0.087` and `+0.088` for descriptors). As clean prefix grows (`k = 2–3 → 4–7 → 8–15`), `no_both_word` drops `4.5×` (`+1.425 → +0.316`) while `no_both_desc` rises (`-0.087 → +0.308`), eliminating the gap at `k ≥ 8` (`+0.317` vs `+0.313`) and inverting slightly at `k ≥ 16` (`+0.346` vs `+0.439`). On `full_prefix_clean` (`+0.542` vs `+0.248`, `2.2×`) and `contig_ge8/12/16` (where zeroing descriptors *improves* punctuation NLL by `-0.26` to `-0.72` while zeroing word tables hurts by `+0.43` to `+0.65` nats *more* than descriptors), the directional word-table advantage still holds—consistent with generated poems (`2.5×`), NOT `22×`.

---

## 6. Recommended Paper Revisions & Exact Reproduction

For a camera-ready revision of `PAPER_I_REPORT.md` Section 5, we recommend:
1. **Report `contig_ge12` (`N = 495`, zero `<unk>`) and `cov_ge80` (`N = 50`) alongside `phase6c` (`≥50%`)** as primary zero-`<unk>` / low-`<unk>` robustness checks.
2. **Qualify three claims in Table 5.2:**
   - Replace "`22×` stronger external Word-vs-Descriptor punctuation gap" with the clean-context range (`2.2×` on `full_prefix_clean`, `+0.43–+0.65` nats gap on zero-`<unk>` contiguous spans, converging at `k ≥ 8`).
   - Replace "`95.8%` external Pointer split-key share" with "`51%–76%` on clean contexts (`95.8%` inflated by `k = 0` `<unk>` cancellation of Transformer shift)".
   - Remove any implication that `L0MLP` is the `#1` context-sensitive driver of external poetry (`L0MLP`'s Mean `#1` rank is an artifact of `<unk>` output suppression; on zero-`<unk>` contiguous spans `L0H0` and `L1H0` rank `#1/#2`).
3. **Highlight the three findings that *strengthen* at zero `<unk>`:** Pointer `#1` on repeats (`+0.59 → +1.14`, content repeats `+1.63`), `L0H0 ↔ L1H0` punctuation backup (`+0.13 → +0.23–0.28` Mean, `3×–5×` stronger at `k ≥ 8/16`), and the frequency-invariant rare-character copy lift (`10.2× → 20.1×–27.5×`), plus the exact `L1H0` + `L1H1` opposite-sign reversals on zero-`<unk>` external punctuation!

### Exact Reproduction Commands

```bash
# Run full Workstream 2 analysis (GPU ~35s) + generate all 3 SVG figures:
python3 \
  ./audit/ws2_external_robustness.py

# Regenerate only the 3 SVG figures from saved JSON (<1s):
python3 \
  ./audit/ws2_external_robustness.py --figures-only
```
