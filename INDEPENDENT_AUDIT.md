# Independent Adversarial Code & Results Audit — Daughter (Paper I)

**Audited Target:** `./` ([PAPER_I_REPORT.md](PAPER_I_REPORT.md) and `src/phase0`–`phase6c`, `daughter_js_ref.mjs`, `phase5_supplement.py`)  
**Read-Only Checkpoint:** `checkpoint/` (`model.safetensors`, `config.json`)  
**Independent Verification Engine:** [ws1_independent_audit.py](audit/ws1_independent_audit.py) (zero imports from `daughter-paper1/src/` or `daughter.py`; PyTorch `fp64`/`fp32`, pure NumPy `fp64`, and live extracted OpenAI CDN WebWorker JS)  
**Machine-Readable Audit Outputs:** [ws1_audit_results.json](audit/ws1_audit_results.json)  
**Audit Date:** December 25, 2026

---

## 1. Executive Summary & Overall Audit Verdict

**Overall Verdict: MAJOR REVISIONS REQUIRED BEFORE SUBMISSION (Core Mechanistic Architecture Verified, but 2 Critical Experimental Bugs, 5 High-Severity Code/Reporting Flaws, and 6 Medium Methodological Issues Must Be Corrected).**

An adversarial, line-by-line code audit of all 11 analysis scripts combined with an independent from-scratch re-implementation of Daughter's forward pass (in PyTorch, pure NumPy, and OpenAI's raw CDN WebWorker JavaScript) reveals a sharply bifurcated picture:

- **What Holds Up Solidly:** The architectural and mathematical reconstruction (Contribution I: bit-exact `638,976/638,976` CDN weight identity, `fp64` numerical equivalence, exact logarithmic `position.{0,1,2}` laws, bias integer alignment, descriptor-vs-word embedding geometry), the headline **Zero-vs-Mean Shapley sign reversals** (`L1H0` and `L1H1`), the **Experiment A localization of single-layer induction to the Pointer head's split-key shift**, the **Experiment C downgrade of `L1H1` surface diversity**, the **BH-FDR rejection of V3**, and the **external-corpus exposure of Pointer's self-generation circularity** are all empirically genuine and survive clean out-of-sample re-implementation.
- **What Breaks Under Adversarial Audit:**
  1. **Critical Bug (`C1`) — Overturned Headline Claim on `L1H0` as "Sequence-Order Specialist":** The `order_sensitivity` activation-patching benchmark (`n = 400`, `q < 10⁻¹⁰`) is **40× pseudoreplicated over only 10 unique 5-character prompts** (only 4 unique prompts survive `th=0.5`, and only 2 survive `th=1.0`), AND it changes the final token while always predicting `。`. Under a confound-free `n = 200` real-poem order-scrambling test holding the final token identical, **`L0H0` (`+0.242` nats) and `L0MLP` (`+0.137`) dominate while `L1H0` drops to #3 (`+0.083`)**.
  2. **Critical Bug (`C2`) — Off-by-One Pointer Distance Bug Falsifies the "$d=1$ Inversion":** The distance sweep's `dist == 1` branch constructs `[0, A, tgt]` (length 3, query = `tgt` at index 2, target = index 2), measuring **`d = 0` self-copy**, NOT `d = 1` bigram match! Corrected true `d = 1` (`[0, A, tgt, A]` vs. `[0, B, tgt, A]`) shows **no inversion at all**: it produces the **highest copy probability (`3.35%`) and highest bigram lift (`30.62×`)** of any distance. Similarly, the frequency-tier sweep labeled "$d = 5$" (`33.7×` controlled rare-char lift) actually runs at **`d = 4`** with trigger/filler collisions (`的`, `雲`); true collision-free `d = 5` preserves the flat-copy bypass qualitatively (`0.63%–0.86%`) but reduces the controlled rare-char ratio to **`13.8×`**.
  3. **High-Severity Reporting & Code Errors (`H1–H5`):**
     - **Report-vs-JSON mismatches (`H1`):** All 8 rows of Table 4.1's `Refrain Copy Prob` column are off by ~2× (`13.8% → 1.4%` reported vs. **`7.4% → 0.9%`** in the repo's own `phase6b_experiments_abc.json` and our audit); Table 3.4's Experiment C Wilcoxon $p$-values are exaggerated by **3 to 92 orders of magnitude** (e.g., `p < 10⁻¹⁰⁰` reported for Mean entropy vs. actual **`p = 4.70 × 10⁻⁸`**); Table 3.2's Experiment B super-additivity CIs are mis-transcribed.
     - **External-poetry padding contamination (`H2`):** `74/400` external poems (`5.48%` of positions) are right-padded with `'~'` (`id = 0`), contaminating `ext_global_means`, `ext_pos_means`, and `matched_replace` and inflating external `L0H0` Mean Shapley by **22–25%** (`+0.4667 → +0.3628` punct).
     - **Asymmetric "Mean" Shapley lattice (`H3`):** Across all 128-coalition "Mean-ablation" lattices (`phase5`, `phase6a`, `phase6c`), `Pointer` is never mean-ablated—it is hard-disabled (`-inf`), inflating `Pointer` Shapley by **~29–30%** (`+0.288 → +0.205` poem; `+0.651 → +0.459` copy) relative to consistent mean ablation of all 7 components.
     - **Unproven Hydra self-repair claim (`H4`):** The paper infers "Hydra-like adaptive backup" from $2 \times 2$ NLL super-additivity without controlling for static softmax convexity. Our frozen-`L1H0` audit proves that under **Zero-ablation**, **`78.2%` of super-additivity is static convexity** and `L1H0`'s punctuation logit actually *drops* (`+0.080 → +0.013`); conversely, under **Mean and Matched-Replacement**, **genuine Hydra adaptive self-repair IS real** (`59.9%–65.5%` of super-additivity; `L1H0` scaled punctuation logit surges **`4.2×–5.4×`**).
     - **Dead-code JS greedy rollouts (`H5`):** `phase1_provenance.py` never ran autoregressive JS rollouts (`seq_js` is unused) and only rolled PyTorch out to 32 tokens (not 48). Our audit ran true 48-token autoregressive rollouts on OpenAI's extracted CDN WebWorker JS and verified **`20/20`** genuinely passes.

---

## 2. Severity-Ranked Findings

### CRITICAL Findings

#### [CRITICAL-1] `order_sensitivity` Activation Patching is 40× Pseudoreplicated (`10` Unique Pairs) & Confounded by Final-Token Identity, Overturning the Headline Claim on `L1H0`
- **Locations:** [phase5_mechanistic.py](src/phase5_mechanistic.py#L488-L497), [phase6a_stats_patching_shapley.py](src/phase6a_stats_patching_shapley.py#L165-L174); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract, Table V4, Section 3.3.
- **Defect in Source Code:**
  ```python
  nouns_ord = [ch2id[c] for c in "月花風雪夢歌夜春玉影" if c in ch2id]  # len = 10 (even!)
  for idx in range(400):
      n_id = nouns_ord[idx % len(nouns_ord)]
      a1, a2 = (ch2id["去"], ch2id["年"]) if idx % 2 == 0 else (ch2id["今"], ch2id["夜"])
      c_o.append([0, a1, a2, ch2id["的"], n_id])
      k_o.append([0, ch2id["的"], a1, n_id, a2])
      t_o.append(2)  # always '。'
  ```
  1. **40× Pseudoreplication:** Because `len(nouns_ord) == 10` is even, `idx % 10` and `idx % 2` are perfectly coupled, generating **exactly 10 unique `(clean, corrupt)` pairs duplicated identically 40 times each** to reach `n = 400`. That is why every threshold retention count reported in Section 3.3 is an exact multiple of 40: `th=0.1` (`200 = 5 × 40`), `th=0.3` (`200 = 5 × 40`), `th=0.5` (`160 = 4 × 40`), `th=1.0` (`80 = 2 × 40`). Consequently, the reported `n = 400` and BH-FDR `q < 10⁻¹⁰` reflect 40× inflated sample size. On the deduplicated `n = 10` unique pairs, exact Wilcoxon vs. 0 yields `p = 0.00195` (`L1H0`, `Pointer`) and `p = 0.160` n.s. (`L0H1`, which the paper reported as `q = 0.032`).
  2. **Final-Token & Punctuation Confound:** `c_o` ends on a noun (`月/花/風/...`) whereas `k_o` ends on `年` or `夜`, and the target is always period `。`. Thus the task confounds clause-final token identity and punctuation prediction with word order.
- **Independent Confound-Free Audit Test:** We constructed `n = 200` unique prefixes (length 10) from `heldout_poems_1000.json` where **both position 0 (`~`) and the final token (position 9) are held identical** between clean and corrupt, permuting only the interior tokens `[1..8]` (`mean gap = +0.3873` nats):
  | Component | Paper's Confounded 10-Template Task (`fwd` / `rev`) | Confound-Free `n=200` Fixed-Last-Token Order Task (`fwd` / `rev`) |
  |---|---:|---:|
  | **`L0H0`** | `-0.2555` / `+0.1551` | **`+0.2423` / `+0.1543` (#1)** |
  | **`L0MLP`** | `-0.0372` / `-0.2490` | **`+0.1373` / `+0.0373` (#2)** |
  | **`L1H0`** | **`+0.5717` / `+0.4984` (#1)** | **`+0.0832` / `+0.0372` (#3)** |
  | **`L0H1`** | `+0.1070` / `+0.1375` | `+0.0558` / `+0.0276` |
  | **`Pointer`** | `+0.0700` / `+0.0476` | `-0.0554` / `+0.0876` |
- **Impact & Recommended Correction:** Directly overturns the Abstract, Table V4, and Section 3.3 headline claim that `L1H0` is Daughter's "dominant sequence-order specialist (`+0.572` nats across all 400 pairs, >5× runner-up)". Replace `order_sensitivity` with a genuinely diverse, deduplicated, final-token-controlled permutation benchmark, and re-attribute general sequence-order sensitivity primarily to `L0H0` (with `L1H0` specializing in clause-final punctuation / phrase-boundary order).

---

#### [CRITICAL-2] Off-by-One Distance Bug in Pointer-Copy Sweep (`d=1` Actually Evaluates `d=0` Self-Copy) & Frequency-Tier Sweep (`d=5` Actually `d=4` + Trigger Collisions)
- **Locations:** [phase5_mechanistic.py](src/phase5_mechanistic.py#L701-L725), [phase5_mechanistic.py](src/phase5_mechanistic.py#L755-L760), [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py#L214-L226); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract, Table V6, Section 4.2.
- **Defect in Source Code:**
  ```python
  if dist == 1:
      seqs_match.append([0, a_trigger, tgt])      # len=3 -> query idx = 2, tgt idx = 2 -> d = 0!!
      seqs_unmatch.append([0, b_mismatch, tgt])   # query token is tgt, NOT a_trigger!
  else:
      pad2 = [fl[(ti + k) % len(fl)] for k in range(max(0, dist - 1))]
      seqs_match.append([0, a_trigger, tgt] + pad2 + [a_trigger])  # query idx = dist+2, tgt idx = 2 -> d = dist
  ```
  - **Bug 2A (`d=1` is actually `d=0`):** Measuring `p_copy[:, -1, 2]` on `[0, A, tgt]` queries index `2` (`tgt`) attending to index `2` (`tgt`), which is **`d = 0` self-reduplication** (not `d = 1` bigram match `[0, A, tgt, A]`). The paper invented an architectural explanation for this code bug (Section 4.2 & Table V6: *"exception at $d=1$ from split-key shift + $d=0$ notch inverts the ratio `0.488%` vs `1.307%`"*).
  - **Bug 2B (Frequency tiers labeled `d=5` are actually `d=4` with collisions):** Line 756 constructs `[0, a_trigger, tid, 2, fillers[0], fillers[1], a_trigger]` (length 7; query at index `6`, `tid` at index `2`, so **`6 - 2 = 4`**, not `5`). Moreover, `a_trigger = '的'` (`id=9`) is *inside* `high_top20` (`tid == 9` yields `[0, 9, 9, 2, 風, 雲, 9]`), and `fillers[1] = '雲'` (`id=193`) collides inside `mid_rank150_190`.
- **Independent Reproduction vs. Corrected Implementation:**
  - **Distance sweep (seed `10800`, 80 targets):**
    - Paper's buggy `d=1` (actual `d=0` self-copy): `copy_match = 0.613%`, `copy_mismatch = 1.168%`, lift = **`0.52×`** (seed `10500`: `0.488%` vs. `1.307%`).
    - **Corrected true `d=1` (`[0, A, tgt, A]` vs. `[0, B, tgt, A]`):** `copy_match = 3.350%`, `copy_mismatch = 0.109%`, lift = **`30.62×`**! (Strictly monotonic with `d=2`: `1.836%` vs `0.066%`, `27.67×`.) **There is NO inversion at `d=1`!**
  - **Frequency-tier sweep:**
    - Paper's buggy `d=4` (with `的`/`雲` collisions): High `1.305% / 0.511% (2.56×)`, Mid `1.779% / 0.126% (14.10×)`, Rare `1.855% / 0.055% (33.75×)`.
    - **Corrected true `d=5` (collision-free):** High `0.627% / 0.460% (1.36×)`, Mid `0.853% / 0.135% (6.31×)`, Rare `0.858% / 0.062% (13.81×)`.
- **Impact & Recommended Correction:** Remove the false "$d=1$ inversion" claim from V6 and Section 4.2 (replace with true `d=1` showing monotonic `30.6×` lift, and optionally report `d=0` separately as self-copy). Correct the frequency-tier distance label to `d=4` or re-run collision-free at true `d=5` (`13.8×` controlled lift, noting the ~10× High→Rare ratio expansion still holds).

---

### HIGH Findings

#### [HIGH-1] Widespread Report-vs-JSON Transcription & P-Value Exaggeration Errors in `PAPER_I_REPORT.md`
- **Locations:** [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Section 3.2 (Table), Section 3.4 (Table), Section 4.1 (Table & Prose) vs. [phase6b_experiments_abc.json](results/phase6b_experiments_abc.json).
- **Verified Discrepancies (confirmed against both the repo's own JSON and our independent audit):**
  1. **Table 4.1 (`Refrain Copy Prob`) — ALL 8 rows wrong by ~2×:**
     - Baseline: paper **`13.8%`** vs. actual JSON & audit **`7.4%` (`0.0744`)**
     - `A_no_tfm_shift`: paper **`12.6%`** vs. actual **`6.6%` (`0.0658`)**
     - `B_no_ptr_shift`: paper **`1.4%`** vs. actual **`0.9%` (`0.0088`)** (prose `10×` drop is actually `8.5×`)
     - `C_no_both_shift`: paper **`1.3%`** vs. actual **`0.7%` (`0.0072`)**
     - Per-head `L0H0/L0H1/L1H0/L1H1`: paper **`13.4% / 13.6% / 12.7% / 13.1%`** vs. actual **`7.9% / 7.3% / 6.9% / 7.1%`** (`0.0786, 0.0730, 0.0686, 0.0708`).
  2. **Table 3.4 (Experiment C Wilcoxon $p$-values) — exaggerated by 3 to 92 orders of magnitude:**
     - Zero `Distinct-1`: paper `$p < 10^{-9}$` vs. actual **`p = 1.31 × 10⁻⁵`**
     - Zero `Distinct-2`: paper `$p < 10^{-9}$` vs. actual **`p = 1.65 × 10⁻⁶`**
     - Zero `Idiom Hits / Poem`: paper `$p < 10^{-9}$` vs. actual **`p = 3.35 × 10⁻⁵`**
     - Zero `Cond. Entropy`: paper `$p < 10^{-100}$` vs. actual **`p = 2.05 × 10⁻³⁵`**
     - Mean `Cond. Entropy`: paper `$p < 10^{-100}$` vs. actual **`p = 4.70 × 10⁻⁸`** (92 orders of magnitude off!)
  3. **Table 3.2 (Experiment B Backup Super-Additivity 95% CIs):**
     - Gen Mean: paper `[.327, .365]` vs. actual JSON **`[.3326, .3590]`**
     - Gen Replacement: paper `[.189, .229]` vs. actual JSON **`[.1964, .2203]`**
     - Gen Zero: paper `[.118, .143]` vs. actual JSON **`[.1180, .1438]`** (rounds to `[.118, .144]`).
- **Recommended Correction:** Programmatically generate all LaTeX/Markdown tables directly from verified JSON artifacts; never hand-transcribe numbers or approximate exponents.

---

#### [HIGH-2] External Poetry Right-Padding Contamination (`'~'` Pad Tokens) & In-Sample Mean Leakage Bias External Mean Shapley Values by 10–25%
- **Location:** [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L410-L431), [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L461-L464), [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L516).
- **Defect in Source Code:** `ext_ids = np.zeros((N_ext, 48))` pads poems shorter than 48 tokens (`74 / 400` poems; `5.48%` of all positions) with token `0` (`'~'`, poem-start delimiter). Then lines 430–431 compute `ext_pos_means` and `ext_global_means` across **all 48 positions of the exact same 400 poems**, averaging real activations with padded `'~'` states and leaking evaluation poems into their own mean-ablation baseline. Likewise, D2's `matched_replace` (`torch.roll(base_out["comps"][c], shifts=1, dims=0)`) swaps real token activations with padded `'~'` activations whenever adjacent poems differ in length.
- **Empirical Impact (Paper Padded In-Sample vs. Independent Clean Unpadded 2-Fold Out-of-Sample Means):**
  | External Metric | Paper (`padded, in-sample`) | Clean Audit (`unpadded, 2-fold OOS`) | Relative Bias |
  |---|---:|---:|---:|
  | `ext_poem` `L0H0` | `+0.1051` | **`+0.0787`** | **`+33.5%` inflated (`-25.1%` drop)** |
  | `ext_punct` `L0H0` | `+0.4667` | **`+0.3628`** | **`+28.6%` inflated (`-22.3%` drop)** |
  | `ext_punct` `L1H0` | `+0.6991` | **`+0.6328`** | `+10.5%` inflated (`19.7×` vs Zero, not `22×`) |
  | `ext_punct` `L0H0+L1H0` | `-0.2293` | **`-0.1860`** | `+23.3%` inflated (`-18.9%` drop) |
  | `ext_copy` `L0H0` | `+0.2705` | **`+0.2069`** | `+30.7%` inflated (`-23.5%` drop) |
- **Recommended Correction:** Mask out padding positions strictly before computing component means, compute external means via $K$-fold cross-fitting (out-of-sample), and match replacement donors by valid length.

---

#### [HIGH-3] Undisclosed Asymmetric Baseline in ALL 128-Coalition "Mean-Ablation" Shapley Lattices (`Pointer` is Always Hard-Disabled `-inf`, Never Mean-Ablated)
- **Locations:** [phase5_mechanistic.py](src/phase5_mechanistic.py#L571-L579), [phase6a_stats_patching_shapley.py](src/phase6a_stats_patching_shapley.py#L362-L369), [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L461-L464).
- **Defect:** While single ablations (`phase5_mechanistic.py:296-299`) mean-ablate `Pointer` using `mean_acts["Pointer"]`, every 128-coalition "Mean-ablation" lattice hard-disables `Pointer` to `-inf` (`if c == "Pointer": dis.add("Pointer")`) while replacing `L0H0..L1MLP` with global position-averaged means. This asymmetry is never disclosed in `PAPER_I_REPORT.md`.
- **Empirical Impact (Generated `p250`, Out-of-Sample Means from `poems[250:1000]`):**
  | Regime | `Pointer` Poem Shapley | `Pointer` Copy Shapley | `L1H0` Punct Shapley | `L1H1` Punct Shapley | `L0H0+L1H0` Punct Int. |
  |---|---:|---:|---:|---:|---:|
  | Paper (`in-sample, Ptr = -inf`) | `+0.2881` | `+0.6514` | `+0.2727` | `-0.0500` | `-0.3970` |
  | Clean OOS (`global mean, Ptr = -inf`) | `+0.2878` | `+0.6504` | `+0.2752` | `-0.0531` | `-0.4011` |
  | **Consistent OOS (`global mean, Ptr = mean`)** | **`+0.2048` (`-29%`)** | **`+0.4589` (`-30%`)** | `+0.2738` | `-0.0547` | `-0.3859` |
  | **Consistent OOS (`pos mean, Ptr = mean`)** | **`+0.2070` (`-28%`)** | **`+0.4666` (`-28%`)** | `+0.2472` | `-0.0445` | `-0.3670` |
  | Zero-Ablation (`all = 0 / -inf`) | `+0.2749` | `+0.6139` | `-0.0262` | `+0.1761` | `-0.0708` |
- **Recommended Correction:** Either evaluate a fully consistent Mean-ablation lattice (mean-ablating `Pointer` scores too) or explicitly label the paper's lattice as **Hybrid Mean-Residual / Disabled-Pointer** and report the ~29% `Pointer` sensitivity alongside it. Note positively that the headline `L1H0`/`L1H1` sign reversals survive across *all* consistent Mean-ablation variants.

---

#### [HIGH-4] Unsupported "Hydra-Like Adaptive Backup" Interpretation from Static NLL Super-Additivity — Frozen-`L1H0` Audit Splits Zero (78% Static Convexity) from Mean/Replacement (60–65% True Hydra Self-Repair)
- **Locations:** [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py#L276-L336); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract, Section 3.2.
- **Methodological Flaw:** Because cross-entropy loss $-\log \operatorname{softmax}(z)$ is strictly convex in logits, two parallel additive components pushing the same logit automatically produce large $2 \times 2$ NLL super-additivity even with **zero downstream adaptation**. Inferring "Hydra-like adaptive backup" (McGrath et al., 2023) without checking whether `L1H0`'s output actually *changes* to compensate when `L0H0` is ablated is an unsupported causal leap.
- **Independent Causal Decomposition (Clamping `L1H0` to Clean Output While Ablating `L0H0`, `n = 1,000` poems):**
  | Intervention | Total Super-Additivity | Static Super-Additivity (`L1H0` Frozen Clean) | **True Hydra Adaptive NLL Savings (%)** | `L1H0` Scaled Punct Logit (`Base → L0H0 Off`) |
  |---|---:|---:|---:|---:|
  | **Zero-Ablation** | `+0.1306` | **`+0.1021` (`78.2%`)** | `+0.0285` (`21.8%`) | `+0.0800 → +0.0129` (**`-0.0671` drop!**) |
  | **Mean-Ablation (2-fold OOS)** | `+0.3464` | `+0.1389` (`40.1%`) | **`+0.2075` (`59.9%`)** | **`+0.0800 → +0.4335` (`+0.3536`, `5.4×`!)** |
  | **Matched-Replacement** | `+0.2086` | `+0.0720` (`34.5%`) | **`+0.1366` (`65.5%`)** | **`+0.0800 → +0.3345` (`+0.2545`, `4.2×`!)** |
- **Impact & Recommended Correction:** Do NOT cite Zero-ablation's `4.1×` ratio as Hydra self-repair (it is 78% static softmax convexity and `L1H0`'s punctuation logit *decreases*). Instead, incorporate this exact frozen-`L1H0` decomposition + direct logit-surge proof under Mean and Matched-Replacement, which *genuinely* proves Hydra-style downstream self-repair (`60–65%` of super-additivity, `4.2×–5.4×` logit surge).

---

#### [HIGH-5] Unexecuted JS Greedy Rollouts & Misstated Rollout Length (`32` vs. `48` Tokens) in `phase1_provenance.py`
- **Locations:** [phase1_provenance.py](src/phase1_provenance.py#L250-L264); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract, Table 2.2 ("Greedy 48-token Trajectories (JS vs PyTorch): 20/20").
- **Defect in Source Code:** `seq_js = list(gs)` on line 255 is never used; the loop runs `for _ in range(30):` (producing length-32 sequences, not 48, and contradicting even its own comment `"× 40 steps"`); and Node.js is invoked only once on the finished PyTorch sequence to check the single final token's top-1 argmax. Furthermore, `daughter_js_ref.mjs` was never verified against the actual WebWorker JS inside `cdn_sampler_index.html` (which casts `logProbs()` to `Float32Array`).
- **Independent Verification:** Our audit extracted `createModel()` directly from [cdn_sampler_index.html](archive/cdn_sampler_index.html) and ran **true step-by-step 48-token (2-char seed + 46 steps) autoregressive greedy rollouts** in Node.js vs. independent PyTorch `fp64`: **all `20/20` complete 48-token trajectories match identically**, with single-step CDN WebWorker max $|\Delta \log P| = 4.77 \times 10^{-7}$ (due to CDN's `Float32Array` output cast; `100.0%` Top-1). Fix `phase1_provenance.py` so the code actually executes what the paper claims.

---

### MEDIUM Findings

#### [MEDIUM-1] Cross-Validation Data Leakage in Phase 4 Frequency-Residualized Linear Probes
- **Locations:** [phase4_geometry.py](src/phase4_geometry.py#L163-L184), [phase4_geometry.py](src/phase4_geometry.py#L307-L315).
- **Defect:** `X_res = residualize_freq(X, log_freq)` computes the global mean and OLS slope `beta` across all `376` content characters *outside* `StratifiedKFold(5)`, leaking test-fold feature means and frequency correlations into training folds.
- **Empirical Impact (Leaked Outside-CV vs. Strict Inside-Fold Residualization):**
  - `1_descriptors`: POS `65.16% → 64.10%` (`-1.06 pp`), SEM `70.48% → 69.95%` (`-0.53 pp`)
  - `3_input_proj_desc`: POS `65.96% → 66.76%` (`+0.80 pp`), SEM `71.54% → 71.28%` (`-0.27 pp`)
  - `4_embed_combined`: POS `66.49% → 67.82%` (`+1.33 pp`), SEM `67.02% → 66.49%` (`-0.53 pp`)
  - `6_output_proj_desc`: POS `67.29% → 66.22%` (`-1.06 pp`), SEM `69.95% → 69.68%` (`-0.27 pp`)
  - `7_unembed_combined`: POS `64.89% → 66.22%` (`+1.33 pp`), SEM `71.81% → 69.95%` (`-1.86 pp`).
- **Correction:** Move frequency residualization strictly inside each CV fold (fit `f_mu`, `x_mu`, `beta` on `tr`, transform `te`). Core substantive conclusion (descriptors carry category semantics; word tables sit at chance `21.8%–26.6%`) remains unchanged.

#### [MEDIUM-2] Defective Simplified→Traditional Mapping Dictionary in External Poetry (`88` Duplicate Keys, `587` OOV Targets, `855` Destructive Semantic Corruptions)
- **Location:** [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L48-L145).
- **Defect:** Despite the comment *"ONLY for characters present in Daughter's 384-char zh-Hant vocab"*, `SIMP_TO_TRAD_DAUGHTER` contains `928` literal key-value entries (`840` unique keys, **`88` silently overwritten duplicate keys**, `491` no-op identity entries, and **`587` targets not in Daughter's 384-char vocab**). Critically:
  - `"里": "裡"` fires **`706` times** across Song Ci / Huajianji / Yuan Qu—corrupting `里` (`id=239`, *already in Daughter's vocab*, used in `千里`/`萬里`/`十里`) into `裡` (`id=154`, "inside").
  - Duplicate key `"发"` maps `"发": "發"` (line 61) then overwrites with `"发": "髮"` (lines 62, 117), firing **`113` times** and converting OOV verb `發` ("emit/bloom") into in-vocab `髮` (`id=143`, "hair").
  - Duplicate key `"余"` maps `"余": "余"` (line 80) then overwrites with `"余": "餘"` (line 138), firing **`36` times** and converting classical first-person pronoun `余` into in-vocab `餘` ("surplus").
- **Correction:** Use a verified traditional-Chinese converter (e.g., OpenCC `s2t` with lexical disambiguation) or restrict conversion strictly to unambiguous 1-to-1 S→T characters whose simplified source is absent from Daughter's vocab, and verify results separately on the zero-conversion native Tang corpus.

#### [MEDIUM-3] Punctuation Mask Mismatch (6-Token vs. 4-Token) in Section 5.2 Descriptor-vs-Word Comparison
- **Locations:** [phase5_supplement.py](src/phase5_supplement.py#L43) (`{。, ，, ？, ！, \n, ' '}`, 6 tokens) vs. [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L422) (`{。, ，, ？, ！}`, 4 tokens); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Section 5.2 Table Row 5.
- **Empirical Impact:**
  - **Consistent 4-token mask:** Generated `no_both_word = +0.4160` vs. `no_both_desc = +0.1899` (`2.2×`; `no_out_desc = -0.0820`) — paper reported the 6-token numbers (`+0.649` vs. `+0.260`, `-0.118`) next to external 4-token numbers (`+1.193` vs. `+0.054`, `22×`, `no_in_desc = -0.284`).
  - **Consistent 6-token mask:** External `no_both_word = +1.7214` vs. `no_both_desc = +0.3620` (**`4.8×` gap, NOT `22×`**), and `no_input_desc` **reverses sign** from `-0.2840` to **`+0.0947`**!
- **Correction:** Standardize on one punctuation mask across both datasets (4-token `{。, ，, ？, ！}` to match Phases 5/6A/6B/6C) and update Section 2.4 and Section 5.2 accordingly.

#### [MEDIUM-4] Stimulus-Selection Circularity Between Exploratory Scripts and Confirmatory Hand-Crafted Patching/Idiom Benchmarks
- **Locations:** `archive/exploratory/explore_all_5.py` *(historical local exploratory script omitted from public distribution; SHA-256 recorded in [phase0_manifest.json](manifest/phase0_manifest.json))* vs. [phase5_mechanistic.py](src/phase5_mechanistic.py#L421-L497) & [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py#L344-L348).
- **Defect:** Although random seeds were partitioned (`>= 10000`), the hand-crafted lexical stimuli in `idiom_completion` (`女兒, 原來, 親愛, 蝶衣, 鈴聲, 情債, 買花`), `semantic_assoc` (`買花, 情債, 無價, 女兒`), `reduplication` (`盈`), and `order_sensitivity` (`今夜的月`) were lifted directly from the standout findings in `explore_all_5.py` (exploratory poems `~今夜的月`, `~女兒`, `~盈盈`, R57 Trade & Debt cluster, and top-drift chars).
- **Correction:** Clearly disclose that these targeted patching sets test mechanistic localization on *known high-salience idioms* rather than randomly sampled out-of-sample bigrams, and complement them with algorithmically sampled high-PMI bigrams from external text.

#### [MEDIUM-5] Metric Conflation & Genre Mislabeling on Native Tang Subset ("strict Tang *lüshi*" `-0.013`)
- **Locations:** [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L590-L610); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract & Section 5.2 Table Row 1.
- **Defect:** (1) `71.5%` (`1,691 / 2,366`) of the scanned Tang corpus (`tang300 + poet_tang_0 + poet_tang_1000`) does not match standard 5-char (48-char) or 7-char (64-char) *lüshi* lengths—it mixes *jueju*, *gushi*, *yuefu*, and *lüshi*; (2) `-0.0126` (`-0.013`) is a **single zero-ablation $\Delta\text{NLL}$**, placed directly inside the Mean-Shapley comparison cell (`+0.288` vs. `+0.059` vs. `-0.013`).
- **Independent Verification:** Computing the exact Mean Shapley value on those same 200 native Tang poems yields **`Pointer = -0.0142`** (confirming the negative sign!). Rename to "native Traditional Tang poetry" and report the actual Mean Shapley (`-0.014`) rather than conflating it with single ablation.

#### [MEDIUM-6] Frozen `bias` Laplace +1 (`c_min = 0`) Unmodeled Solution: Exact Fit to `1,689` Excerpts & `[0, 0, 4, 4, 5, ...]` Cutoff
- **Locations:** [phase2_corpus_freq.py](src/phase2_corpus_freq.py#L104-L112); [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Section 2.4.
- **Defect:** `phase2_corpus_freq.py` tested Laplace smoothing only under `c_min = 1` (`c_est = est * (1 + alpha) - alpha`). However, the lowest reconstructed counts are **`[1, 1, 5, 5, 6, 7, 8, ...]`** (`貓` and `幸` = `1`, followed by zero tokens at `2, 3, 4`), and `'~'` (`id=0`, poem start) equals `1,690`. Under **Laplace `+1` with `c_min = 0`** ($b_i = \ln(c_i + 1) + C$), `est - 1` matches integers with the **exact same `max_abs_err = 9.85 × 10⁻⁴`**, yields **`57,330`** total raw counts, puts `'~'` at **`1,689` excerpts**, explains the stark `[1, 1, 5, 5]` gap as a min-frequency-4 cutoff plus 2 unseen tokens (`貓`, `幸`), and shifts `她/他` from `6.50×` (`91/14`) to **`6.92×` (`90/13`)**.
- **Correction:** Document the `c_min = 0, alpha = 1` solution (`57,330` counts; `1,689` `'~'` starts; `貓`/`幸` = 0 raw) alongside `57,714` in Section 2.4 to make the non-identifiability caveat concrete and mathematically complete.

---

### LOW Findings

- **[LOW-1] In-Sample Mean-Ablation Leakage on Generated Poems (`phase5_mechanistic.py:253-270`, `phase6a:315-320`, `phase6b:163-171`):** Mean activations are computed over `poems[0:1000]` and evaluated on `poems[0:250]` (Shapley) and `poems[0:1000]` (Exp B). Our strictly out-of-sample check (`poems[250:1000] → poems[0:250]`, 2-fold CV on Exp B) changes Shapley values by `≤ 0.003` nats and Exp B super-additivity by `0.0001` nats (`+0.3463` vs. `+0.3464`)—empirically negligible, but should be cross-fitted for methodological cleanliness.
- **[LOW-2] Estimand Mismatch Between Point/CI and Wilcoxon $p$-Value in Experiment B (`phase6b_experiments_abc.py:305-336`):** Point estimates and cluster bootstrap CIs compute token-weighted ratio-of-sums (`sum(nll)/sum(cnt)`), whereas `stats.wilcoxon` runs on unweighted poem-level averages (`s/c`). Align both to the same estimand (or report paired permutation $p$ on the ratio-of-sums statistic).
- **[LOW-3] Conflated Synthetic Repetition Benchmarks in Section 4.1 Prose (`phase3_positional.py:189` vs. `phase6b_experiments_abc.py:199`):** Prose cites Phase 3's `+2.16` nats (length-32, 5-char motif, baseline `1.796`) right above Table 4.1's `+1.994` nats (length-22, 6-char motif, baseline `2.5702`). Clarify that the two suites have different motif lengths and baselines.
- **[LOW-4] Minor Statistical Framing Notes:** (a) The Shapley efficiency identity `sum(phi) = v(N) - v(empty)` (`3.55e-15`) is an algebraic identity of `W_phi`, not an empirical finding—frame it strictly as an implementation sanity check; (b) `phase4_geometry.py:187` bootstraps fixed out-of-fold predictions rather than refitting classifiers per resample, understating finite-sample CV uncertainty; (c) `vocab_384_annotated.json` assigns 4 dual-role chars (`花, 名, 信, 笑`) to `noun` via hardcoded precedence (no weight circularity was detected, as labels depend only on static word lists and glosses).

---

## 3. Headline Quantitative Claim Reproduction Table

| # | Paper Claim ([PAPER_I_REPORT.md](PAPER_I_REPORT.md)) | Paper Value | Independent From-Scratch Value | Status |
|---|---|---|---|---|
| 1 | CDN HTML SHA-256 & bit-exact `uint32` weights | `b64b573c...`; `638,976/638,976` (`0.0`) | Exact SHA-256; `638,976/638,976` (`max_diff = 0.0`) | **VERIFIED** |
| 2 | Trainable / Frozen parameter split | `491,520` / `147,456` (`0` NaN/Inf) | `491,520` / `147,456` (`0` NaN/Inf) | **VERIFIED** |
| 3 | Independent `fp64` PyTorch vs. `daughter_js_ref.mjs` | `7.11e-15` max diff; `100%` Top-1/Top-5 | `7.11e-15` (`0.0` vs. `daughter.py`; `5.33e-15` NumPy) | **VERIFIED** |
| 4 | Greedy 48-token trajectories (JS vs. PyTorch) | `20/20` (code only ran 32 tok, Py-only!) | **`20/20`** true 48-tok rollout on live CDN WebWorker JS | **CODE BUG (`H5`), CLAIM HOLDS** |
| 5 | Frozen `bias` minimal integer sum & ULP error | `57,714`; `med=5.11e-6`, `384/384` ≤ 1 ULP | `57,714`; `med=5.11e-6`, `384/384` ≤ strict `0.5`-ULP; Laplace `+1` gives `57,330` & `1,689` excerpts | **VERIFIED + CAVEAT (`M6`)** |
| 6 | `position.{0,1,2}` held-out `d=65..127` max error | `9.53e-7`, `2.24e-7`, `2.25e-7` | `9.53e-7`, `2.24e-7`, `2.25e-7` (exact Toeplitz, `d=0==d=2`) | **VERIFIED** |
| 7 | `A_no_pos` / `F_no_ptr_pos` poem $\Delta\text{NLL}$ | `+0.267` / `+0.007` (`p=2.4e-10`) | `+0.2667` / `+0.0070` (`p=2.41e-10`; copy `19.7%→32.6%`) | **VERIFIED** |
| 8 | Phase 4 freq-controlled POS probe (`unembed` / `desc`) | `64.9%` / `65.2%` (leaked outside CV!) | Strict inside-CV: **`66.2%` / `64.1%`** (`±1.3 pp` shift) | **LEAKAGE (`M1`), QUALITATIVE HOLDS** |
| 9 | V3 (`H6`) idiom-divergence BH-FDR (`m=8`) | `div_du` PMI $\rho=-0.105$ (`q=0.111`); none `<0.05` | $\rho=-0.1051$ (`q=0.1110`); min `q=0.0689` (none `<0.05`) | **VERIFIED** |
| 10 | Punct Shapley `L1H0` (Mean vs. Zero) | `+0.273` vs. `-0.026` | `+0.2752` (OOS) / `+0.2738` (Ptr-mean) vs. `-0.0262` | **VERIFIED** |
| 11 | Punct Shapley `L1H1` (Mean vs. Zero) | `-0.050` vs. `+0.176` | `-0.0531` (OOS) / `-0.0547` (Ptr-mean) vs. `+0.1761` | **VERIFIED** |
| 12 | Poem & Copy Shapley `Pointer` (Mean lattice) | `+0.288` poem / `+0.651` copy (`Ptr=-inf`!) | Consistent Ptr-mean: **`+0.205` poem / `+0.459` copy** (`-29%`) | **DISCREPANCY (`H3`)** |
| 13 | Exp B `L0H0↔L1H0` super-additivity (Zero/Mean/Repl) | `+0.131` / `+0.346` / `+0.209` | `+0.1306` (`78%` static!) / `+0.3464` (`60%` Hydra!) / `+0.2086` (`65%` Hydra!) | **NUMBERS VERIFIED; CIs (`H1`) & CAUSALITY (`H4`) FLAWED** |
| 14 | Order-sensitivity patching (`L1H0` #1 across all 400) | `+0.572` nats (`n=400`, `q<10⁻¹⁰`) | **Only 10 unique pairs × 40!** Confound-free `n=200`: **`L0H0` #1 (`+0.242`), `L1H0` #3 (`+0.083`)** | **OVERTURNED (`C1`)** |
| 15 | Exp C `L1H1` diversity (D1/D2/Ent Zero vs. Mean) | Zero `p<10⁻⁹`/`p<10⁻¹⁰⁰`; Mean D1/D2 n.s. | Means verified; actual $p$: Zero `1.3e-5/1.7e-6/2.1e-35`, Mean Ent **`4.7e-8`** | **MEANS VERIFIED; $p$-VALUES WRONG (`H1`)** |
| 16 | Exp A split-key repetition NLL (`A_no_tfm` / `B_no_ptr`) | `2.5417` / `4.5024` (`+1.932` of `+1.994`) | `2.5417` / `4.5024` (`97%` localized to Pointer shift) | **VERIFIED** |
| 17 | Exp A `Refrain Copy Prob` (Base / A / B / C) | **`13.8%` / `12.6%` / `1.4%` / `1.3%`** | **`7.4%` / `6.6%` / `0.9%` / `0.7%`** (matches repo JSON!) | **WRONG BY ~2× (`H1`)** |
| 18 | Pointer copy at `d=1` ("inversion exception") | `0.488%` vs. `1.307%` (inverted) | Bug measured `d=0`! True `d=1`: **`3.350%` vs. `0.109%` (`30.6×`)** | **FALSIFIED BUG (`C2`)** |
| 19 | Pointer rare-char controlled lift "at `d=5`" | `33.7×` (`1.86% / 0.055%`) | Actually `d=4` w/ collisions; true `d=5` clean: **`13.8×`** (`0.86% / 0.062%`) | **OFF-BY-ONE BUG (`C2`)** |
| 20 | Exp D External Punct Shapley (`L0H0`, `L1H0`, Mean) | `L0H0 +0.467`, `L1H0 +0.699` (`22×` vs Zero) | Unpadded OOS: **`L0H0 +0.363` (`-22%`), `L1H0 +0.633` (`19.7×`)** | **PADDING BIAS (`H2`)** |
| 21 | Exp D Word vs. Desc Punct Split (Gen vs. Ext) | Gen `+0.649/+0.260` vs. Ext `+1.193/+0.054` | Mask mismatch (`6-tok` vs `4-tok`)! Matched `4-tok`: Gen `+0.416/+0.190`; matched `6-tok`: Ext `+1.721/+0.362` (`4.8×`) | **MASK MISMATCH (`M3`)** |
| 22 | Exp D Native Tang Pointer effect ("strict *lüshi*") | `-0.013` (in Shapley row) | Single zero-ablation `-0.0126`; exact Mean Shapley **`-0.0142`**; `71.5%` of Tang corpus is non-*lüshi* | **METRIC/GENRE ERROR (`M5`)** |

---

## 4. Methodological Circularity, Data Leakage & Causal Interpretation Audit

1. **Data Leakage Inventory:**
   - *Frequency residualization outside CV (`M1`):* Confirmed in `phase4_geometry.py:307`; fixing shifts probe accuracies by `±0.8–1.9 pp` without changing V2 verdicts.
   - *In-sample mean activations (`H2`, `L1`):* Confirmed across `phase5`, `phase6a`, `phase6b`, and `phase6c`. Negligible on uniform-length generated poems (`≤ 0.003` nats), but **compounded with `'~'` padding contamination on external poetry** (`phase6c`) to create `10–25%` Shapley inflation.
   - *RNG seed separation:* Confirmed that `heldout_poems_1000.json` (`seed=10002`) and all Phase 1–6 random generators use seeds `≥ 10000`, avoiding exploratory seeds `{0, 3, 7, 11}`.
2. **Circularity Inventory:**
   - *Stimulus-selection circularity (`M4`):* Hand-crafted patching and idiom evaluation sets reuse the exact standout phrases discovered in `explore_all_5.py`.
   - *Annotation non-circularity (VERIFIED CLEAN):* `vocab_384_annotated.json` labels (`pos_primary`, `semantic_primary`) were NOT derived from `descriptors` or model outputs (only hardcoded character sets + glosses).
   - *External S→T conversion & `≥ 50%` coverage filter (`M2`):* Filtering at `≥ 50%` coverage is transparently disclosed in Section 5.1/7, but the ad-hoc `SIMP_TO_TRAD_DAUGHTER` dictionary introduces 855 destructive lexical errors (`里→裡`, `发→髮`, `余→餘`) in non-Tang genres; native zero-conversion Tang avoids this entirely.
3. **Causal Interpretation Inventory:**
   - *Hydra self-repair (`H4`):* Properly tested via our frozen-`L1H0` intervention—refuted under Zero-ablation (78% static convexity), **newly confirmed** under Mean and Matched-Replacement (`60–65%` genuine adaptive compensation, `4.2×–5.4×` `L1H0` logit surge).
   - *`L1H0` sequence-order specialist (`C1`):* **Refuted** as a general claim once final-token identity and 40× pseudoreplication are removed (`L0H0` dominates true interior-order sensitivity by `2.9×`).
   - *Pointer forward vs. reverse patching asymmetry:* Appropriately caveated in Section 3.3 (forward-patching pointer score matrices scatters onto corrupt token IDs), though it structurally limits forward-patching comparability for `Pointer`.
   - *Zero-ablation norm/off-manifold confounding:* Properly highlighted by the paper as a central contribution (Contribution II) and strongly corroborated by our independent audit—even more vividly in our `H4` finding showing Zero-ablation drives `L1H0`'s punctuation logit *down* (`-0.067`) while Mean/Replacement drive it *up* (`+0.255` to `+0.354`).

---

## 5. Reproducibility Command

To reproduce every independent number in [ws1_audit_results.json](audit/ws1_audit_results.json) from raw read-only inputs (executes in ~8s on RTX 5090; automatically falls back to CPU if GPU memory is unavailable):

```bash
python3 \
  ./audit/ws1_independent_audit.py
```
