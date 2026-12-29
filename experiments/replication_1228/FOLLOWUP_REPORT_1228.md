# Follow-Up Report: Mechanism, Feature Dependence, and Cross-Corpus Reconciliation of `L0H0 → L1H0` Compensation in Daughter (Step 400)

> **Continuity & Scope:** This report documents all new experiments run since [SELF_REPAIR_REPORT.md](../../self_repair_study/SELF_REPAIR_REPORT.md) (Dec 26). All runs used strictly read-only Step 400 weights (`canonical_weights_f32_sha256: f464f2c03915f512449d9179af74137cda1e453f8be42fa3fa276cd4dda1e699`, verified `638,976 / 638,976` bit-exact against OpenAI's archived sampler HTML before and after every run) in `float64` precision inside the isolated directory `experiments/replication_1228/`.

---

## 1. Where the Last Report Left Off — and Why We Ran This Pass

Our previous report ([SELF_REPAIR_REPORT.md](../../self_repair_study/SELF_REPAIR_REPORT.md)) established that ablating `L0H0` (via position-matched mean) causes downstream head `L1H0` to shift attention onto the immediately preceding character (`d = 1`) and recover punctuation predictions on generated poems (`+0.2082` nats punctuation NLL, `+0.0399` all-token NLL, `+0.0212` binary punctuation AUROC), with `65%` surviving freezing all RMSNorm denominators and `0/20` random-weight replicas matching it.

However, four major open questions—and an apparent disagreement with an independent researcher (Jianing) comparing implementations on GitHub—remained unresolved:

1. **Implementation Parity:** Do two independent PyTorch implementations of Daughter agree to numerical precision (`< 1e-6`), or were any differences caused by subtle bugs in split-key shifting, copy-scatter normalization, RMSNorm freezing, or clamping?
2. **Exact Routing Mechanism:** We knew `L1H0`'s QK attention pattern drove the recovery (`C_A = +0.2365`) while its OV value path slightly hurt (`C_V = -0.0078`). *Why* does `L1H0`'s attention jump `+11 pp` to `d = 1`—is `L0H0` ablation changing `L1H0`'s **Query (`Q`)** at the current position, or the **Key (`K`)** at the previous position?
3. **Feature Cause & the `k0 × k127` Hypothesis:** Three of Daughter's 128 frozen descriptor features (`k = 0, 1, 127`) light up almost exclusively on punctuation and non-Han tokens. Does removing them globally kill the compensation—and does a local two-feature interaction (`k0 × k127` at the previous character `X`) explain why `，` and `。` trigger large `+19–23 pp` attention shifts in `~你XY` prompts while particles `呀` and `啊` do not?
4. **The External-Corpus Discrepancy:** In our last report, external classical poetry (`external_400_400`, `~40%` `<unk>`) collapsed to `+0.0291` on punctuation (`+0.0002` all-token, `0.0000` AUROC), leading us to conclude the backup failed out-of-distribution. Yet Jianing observed strong positive compensation (`+0.17` to `+0.36`) on zero-OOV matched Tang and modern Chinese excerpts. **Who was right, and why did the results conflict?**

---

## 2. Executive Summary: What Changed Since the Last Report

| Question | Conclusion in `SELF_REPAIR_REPORT.md` | What This Follow-Up Proved / Revised |
|---|---|---|
| **Do independent implementations agree?** | Single codebase only | **Confirmed (`21/21` exact rounding matches):** 376 Han start prompts (`~債` L0 zero `25.994759%` exact), 42 probes, and clean `d=1` on archival passages A (`57.74%`) and B (`54.38%`). CPU64 vs GPU64 `max \|ΔP\| = 1.44e-15`. |
| **How does `L1H0` re-route to `d=1`?** | Known to be QK-driven & localized to `d=1`, but Q vs K unknown | **92.6% Query-side (`Q`), only 5.1% Key-side (`K`):** Patching clean `Q` snaps `d=1` from `62.15% → 51.13%` (`+0.219 / +0.237`); patching clean `K` leaves `d=1` at `61.11%` (`+0.012`). Mass-matched `d=0/2/3` controls confirm `d=1` specificity. |
| **Do descriptors `{k=0, 1, 127}` drive it globally?** | Not tested | **Yes — 85–87% reduction (`0/30` matched random triplets):** Removing `{0,1,127}` on the input path cuts `C_A` from `+0.237 → +0.032` (Gen600) and `+0.244 → +0.037` (Sens48), vs `+0.242 ± 0.007` across 30 matched triplets. Output-only removal keeps `h1`/`A10` bit-exact invariant (`0.0`) while halving `C_A` via unembed readout. |
| **Does a local `k0 × k127` switch at `X` explain `，/。` vs `呀/啊`?** | Open hypothesis from thread | **Falsified:** Reciprocal swaps of `{k0, k1, 127}` at `X` move routing by `<1.5 pp` (less than a matched unrelated 3-dim control `-1.68 pp`). Out of the `19.2 pp` gap between `呀` and `。`, `~55%` comes from learned `input.word` and `~45%` from all 128 descriptors. |
| **Why did external poetry collapse to `+0.029`?** | Framed as OOD failure | **Reconciled — largely a reference-calibration reversal:** On strictly zero-OOV, 1:1 matched spans (`n=32` unique parents/source) under a clean reference, **all 4 sources recover positive compensation** (Daughter `+0.168`, Tang `+0.130`, Song/Huajianji `+0.135`, Yuanqu `+0.119`). Conversely, calibrating **Daughter's own poems** on the `~40%`-OOV external reference collapses Daughter from `+0.208 → +0.011` (below Tang `+0.069`). |
| **Does the backup use poetic semantics?** | Open | **No — structural/boundary shortcut:** Replacing `100%` of Han characters with a consistent random cipher preserves strong QK backup (`C_A = +0.248` fixed / `+0.210` matched). |

---

## 3. Detailed Experiments: What We Tested, How, Why, and What We Showed

### Experiment 1 — Cross-Implementation Alignment & Deliver-First Parity (Phase 0 & Phase A)

- **Why:** Before comparing mechanistic interpretations across two researchers, we had to eliminate any possibility of silent implementation drift (precision differences, teacher-forcing vs. incremental decoding, padding leakage, or indexing errors—especially distinguishing descriptor row `k = 1` from attention distance `d = 1`).
- **How:**
  - Verified bit-exact tensor equality (`638,976 / 638,976` float32 values) across `checkpoint/model.safetensors`, `daughter-eim1/model.safetensors`, and OpenAI's CDN sampler HTML, while archiving a read-only (`chmod 444`) backup.
  - Audited CPU `float64` vs. GPU `float64` vs. GPU `float32` vs. `src/daughter.py`, plus full vs. incremental teacher-forcing (`max |ΔP| ≤ 1.44e-15` in `float64`; `2.58e-7` in `float32`).
  - Ran a standalone `float64` **Deliver-First** suite before any large sweeps: all `376` Han start prompts (`X` alone, `~X`, L0/L1/joint zero, clamps, RMS-frozen, pos-1 leave-one-out mean), all `42` exact probes (`P01..P42`, `39` non-punct / `3` period, context lengths `1/2/3 = 31/9/2`), and two supplied archival passages from OpenAI's EIM-1 report: **Passage A (Turing, 51 chars, 9 punct)** and **Passage B (Laplace, 53 chars, 11 punct)**.
  - Extended Phase A across three splits—original `generated_600_400`, original `external_400_400`, and a clearly labeled independent `sensitivity_48_48` (64-char, `temp=0.85`, `613` punct targets)—plus `2^7 = 128` coalition Shapley screens (zero, symmetric mean, and asymmetric pointer-off mean) and `9` automated invariant tests (`tests_verify.py`).
- **What we showed:**
  - **Exact deterministic parity (`21/21` checks):** Every one of the 12 reported 376-Han metrics matches within rounding (e.g., `~X` clean `6.8702%`, L0 zero `8.2390%`, joint zero `22.9926%`, L0 zero + L1 clamp `15.0144%`, L0 LOO mean `6.6789%`, attn to `~` `70.4821% → 93.2040%`, RMS-frozen `10.6877% / 13.8080%`, `~債` L0 zero `25.994759%`), as do all 9 period-probe probabilities (`~債`, `~了`, `~雨`).
  - **Archival Passages A & B:** Clean `d = 1` weights match Jianing to **`0.00 pp`** (`57.74%` on A, `54.38%` on B). Under our `gen400` (`sens48`) pos-mean, A yields `d=1 57.74→64.68% (64.90%)`, `C = +0.1300 (+0.1152)`, `A-clamp = +0.2477 (+0.2451)`, `frozen C = -0.0127 (-0.0112)` (thread: `64.64%`, `+0.119`, `+0.246`, `-0.016`); B yields `d=1 54.38→60.84% (60.64%)`, `C = +0.2649 (+0.2483)`, `A-clamp = +0.2251 (+0.2100)`, `frozen C = +0.0884 (+0.0844)` (thread: `61.01%`, `+0.267`, `+0.228`, `+0.091`).
  - **Important negative/sensitivity findings:** On Passage A, freezing RMSNorm flips `C` slightly negative (`-0.013`), and on Passage B, **zero ablation flips the entire compensation negative (`C = -0.0342`, `A-clamp = -0.0687`)**—reinforcing that zero ablation and position-matched mean ablation test fundamentally different perturbations.
  - **Full-split & coalition confirmation:** `Gen 600/400` reproduces our exact historical baseline in `float64` (`C_AV = +0.2082 [+0.1934,+0.2236]`, equal-text `+0.1998`, `C_A = +0.2366`, `C_V = -0.0078`, `frozen C = +0.1361`, `ΔAUROC = +0.0218`); `Sens 48/48` closely matches (`+0.2214 / +0.2437 / +0.1622`, `ΔAUROC = +0.0230`). Exact 128-coalition Shapley pairwise interaction `I(L0H0, L1H0)` (efficiency error `≤ 3.55e-15`) confirms strong punctuation redundancy under symmetric mean (`-0.3560` Gen600, `-0.1350` Ext400).

![Figure 1: Implementation Parity](figures/fig1_parity.svg)
![Figure 2: Routing vs Predictive Benefit](figures/fig2_routing_vs_loss.svg)

---

### Experiment 2 — Query vs. Key Localization & Distance Specificity (Phase A & Phase B5)

- **Why:** Knowing that `L1H0`'s attention pattern `A` moves `+11.2 pp` onto `d = 1` does not tell us *how* that shift is computed, nor whether removing an equal amount of attention mass from other distances (`d = 0, 2, 3`) would hurt just as much.
- **How:**
  - Computed **mass-matched distance controls** on `Gen 600/400` (removing the exact per-row mass capped at `d = 1` from `d = 0`, `d = 2`, or `d = 3` instead, preserving causal masks and non-target conditional ratios) plus **common eligible subset (`t ≥ 3`)** checks.
  - Tested **last-position-only** ablation + clamping (`t = L - 2` only) vs. **all-positions** on `final_period_only` (`n = 118`).
  - Measured pre-softmax score gaps (`S[t, t-1] - logsumexp_{j≠t-1} S[t, j]`), attention entropy, Q/K norms, and directly patched **clean `Q` only**, **clean `K_raw` only**, **both `Q & K`**, and position-specific `K_raw` / `K_shifted` (verifying shifted-key assembly `K_shifted[j] = [K_raw[j-1,:64], K_raw[j,64:]]` to `0.0` error).
- **What we showed:**
  - **`d = 1` is uniquely causal even under mass-matched controls:** Capping `d = 1` (`4,530 / 5,635` punct rows modified, mean removed mass `0.1259`) costs **`+0.0923 [+0.0859,+0.0989]`** (`+0.0927` on `t ≥ 3`). Removing the *exact same mass* from `d = 0, 2, 3` yields `+0.0098`, **`-0.0312`**, and **`-0.0280`**—proving the penalty is specific to `d = 1`, not a generic perturbation to attention entropy.
  - **No upstream error-accumulation required:** Last-position-only intervention gives `C_AV = +0.2746 [+0.1936,+0.3530]` vs. `+0.2399 [+0.1457,+0.3310]` all-positions.
  - **Query-side (`Q`) dominance (`92.6%`):** Under `L0H0` ablation, the pre-softmax `d = 1` score gap rises by `+0.520` nats (`+0.304` boost at `S[t, t-1]` plus `-0.216` drop in competing `logsumexp`; entropy drops `-0.167` nats). Patching **clean `Q` only** snaps `d = 1` from `62.15% → 51.13%` (clean `50.92%`) and recovers **`+0.2190 / +0.2366` (`92.6%`)** of QK compensation. Patching **clean `K` only** leaves `d = 1` at `61.11%` and recovers only **`+0.0120` (`5.1%`)**. On `~你(，/。)Y`, patching clean `Q` recovers `109.9%` (`74.94% → 54.60%`) while patching `K` at `X` does almost nothing (`75.49%`).

---

### Experiment 3 — Descriptor Necessity vs. Refutation of the Local `k0 × k127` Swap Hypothesis (Phase B1–B4)

- **Why:** Inspecting the frozen `[128, 384]` descriptor matrix shows that `k = 0` (`9` positive tokens: space, `，`, `~`, `。`, `\n`, `？`, `！`, `呀`, `啊`), `k = 1` (`5` positive tokens: `~`, `。`, `\n`, `？`, `！`; `像` verified negative at `-0.018414`, rank `138`), and `k = 127` (all `8` non-Han tokens, including `<unk>` `＊`) isolate boundary/non-Han tokens. We wanted to test (a) whether `{0, 1, 127}` are uniquely necessary globally compared to matched random triplets, (b) whether output-only descriptor edits affect attention routing, and (c) whether a local `k0 × k127` feature interaction at `X` causes `，` and `。` to shift `d = 1` attention dramatically more than particles `呀` and `啊`.
- **How:**
  - Ran the complete `2^3 = 8` subset factorial of `{0, 1, 127}` independently on **input descriptors only**, **output descriptors only**, and **both**, recomputing fresh clean caches, RMS denominators, and reference means for every condition (plus fixed-original-reference sensitivity), without ever mutating shared weights.
  - Screened all **128 individual input dimensions** (with BH-FDR across the exploratory 125 dims), structural extremes (all input descriptors off, `input.word` only off, other 125 off keeping `{0, 1, 127}`), and **30 seeded unrelated triplets** matched as closely as possible on feature L2 norm, positive prevalence, and input projected magnitude.
  - Reproduced all 72 `~你XY` prompts (`6 X × 12 Y`), expanded `X` to all **384 tokens** (`4,608` prompts), varied prefixes/Y/natural contexts, and performed **paired reciprocal swaps** of `{k0, k1, k127}` (and all 8 subsets + matched unrelated 3-dim controls + self-swap & restoration no-op audits) between particles (`呀`, `啊`) and punctuation (`，`, `。`) at position `X` only.
- **What we showed:**
  - **Global input necessity (`-86.5%` / `0/30` controls):** Removing `{0, 1, 127}` on the input path collapses QK compensation `C_A` from **`+0.237 → +0.032`** (`frozen C: +0.136 → -0.017`) on `Gen 600/400`, and from **`+0.244 → +0.037`** (`frozen C: +0.162 → +0.003`) on `Sens 48/48`. Across **30 matched unrelated triplets**, `C_A` remains **`+0.2417 ± 0.0069` (min `+0.2329`)**—`0/30` approach `+0.032`. Outside `{0, 1, 127}`, the largest single-dimension drop among all 125 other dimensions is only `-0.0061` nats (`k = 103`), vs. `-0.144` for `k = 0`.
  - **Sufficiency & output-only invariance:** Removing the *other 125* input descriptors while keeping `{0, 1, 127}` **raises** `C_A` to `+0.399` (and removing `input.word` only raises `C_A` to `+0.476`). Removing `{0, 1, 127}` on the **output** path leaves hidden states `h1` and attention `A10` **bit-exact invariant (`0.0` diff)** while cutting `C_A` in half (`+0.237 → +0.120`) purely by shrinking punctuation unembed readouts. After input triple removal, residual `d = 1` capping drops to `+0.0314`.
  - **Decisive negative result — the local `k0 × k127` swap hypothesis at `X` fails:** On `~你XY`, clean `d = 1` attention matches Jianing to **`0.00 pp`** across all 6 `X` characters (`呀 64.37%`, `啊 68.37%`, `， 57.09%`, `。 55.79%`, `＊ 53.08%`, `我 66.18%`). Yet swapping `{k0, k1, 127}` at `X` from `，`/`。` into `呀`/`啊` shifts `d = 1` routing by only **`+1.48 pp`** (`+0.66 → +2.15 pp`), and swapping from `呀`/`啊` into `，`/`。` shifts it by only **`-1.37 pp`** (`+18.50 → +17.13 pp`)—*smaller* than the matched unrelated 3-dim control (`-1.68 pp`), with weak `k0 × k127` factorial contrast (`+0.64 pp` / `-0.14 pp`). A follow-up decomposition of `呀 ↔ 。` (`19.21 pp` gap) reveals why: **`input.word` alone explains ~55% (`+9.85 / -11.68 pp`)** and **all 128 descriptors explain ~45% (`+7.53 / -9.36 pp`)**, whereas `{0, 1, 127}` alone at `X` explains only `+2.98 / -0.38 pp`. Thus `{0, 1, 127}` is a **global sequence-wide boundary feature system**, not a two-bit local switch at `X`.

![Figure 3: Descriptor Ablations, Q/K Patching & Local Swaps](figures/fig3_descriptor_interactions.svg)

---

### Experiment 4 — Resolving the External-Corpus Conflict: OOV Calibration Reversal, Context Length & Cipher Controls (Phase C)

- **Why:** Our last report saw external classical poetry collapse to `+0.029`, whereas Jianing saw `+0.17` to `+0.36` on zero-OOV matched Tang and modern texts. We needed to disentangle four confounded variables: **(i) `<unk>` OOV rate in evaluation texts**, **(ii) `<unk>` OOV rate in the reference set**, **(iii) context length & prior-boundary distance**, and **(iv) genuine genre/semantic differences**.
- **How:**
  - Audited OOV directly with explicit input/target denominators before and after filtering (`standard ext400`: `39.01%` input OOV, `39.73%` target OOV).
  - Extracted strictly **zero-OOV** contiguous spans (never deleting unknowns or concatenating fragments) across all four available local sources—`daughter_gen`, Classical `tang`, `song_ci_huajian`, and vernacular `yuanqu`—and ran pre-fixed **1:1 strict covariate matching** (`n = 32` unique independent parent records per source, `reused_records = 0`, matched on span length `≈13.7–14.0`, prior-boundary distance `≈5.6–6.0`, char log-frequency, and repetition). *(Note: Modern Chinese prose/poetry and broader EIM-1 corpora beyond Passages A & B are not locally available; we exported `protocol/quadruplets_20_schema.json` rather than fabricating a replication.)*
  - Built a **cross-reference matrix** evaluating every zero-OOV source under BOTH `gen400_ref` (`0%` OOV) and `ext400_ref` (`~40%` OOV), strictly excluding eval parent documents.
  - Ran a **nested history-length sweep** (`L ∈ {2, 4, 8, 16, 32, 64, full}`) on `n = 80` identical period targets, separating synthetic `~` insertion from genuine raw suffixes, plus fixed-distance (`d = 5`) prior-boundary replacements.
  - Ran **0% → 50% nested-mask corruption sweeps** (`5` seeded draws) on `Gen 600` comparing `<unk>` (`＊`), frequency-matched in-vocab replacement, and consistent bijective Han substitution under **both fixed clean calibration and matched corrupted calibration**, plus `100%` bijective Han cipher, Han-only shuffle, and line-order shuffle controls.
- **What we showed:**
  - **All four zero-OOV matched sources show positive compensation (`n = 32` unique parents/source, common `gen400` ref):**
    - `daughter_gen`: final-period `C = +0.1680` (`C_A = +0.1547`), all-punct `C = +0.1313` (`C_A = +0.1210`)
    - `tang`: final-period `C = +0.1297` (`C_A = +0.1523`), all-punct `C = +0.1252` (`C_A = +0.1495`)
    - `song_ci_huajian`: final-period `C = +0.1346` (`C_A = +0.3029`), all-punct `C = +0.1404` (`C_A = +0.2271`)
    - `yuanqu`: final-period `C = +0.1191` (`C_A = +0.2210`), all-punct `C = +0.0445` (`C_A = +0.1477`)
  - **The smoking gun — Cross-reference calibration reversal:** Simply switching the reference baseline from `gen400_ref` (`0%` OOV) to `ext400_ref` (`~40%` OOV) collapses **`daughter_gen` itself** from `+0.2082 → +0.0111` (`C_A: +0.2367 → +0.0625`)—actually *reversing* the ordering below zero-OOV `tang` (`+0.0692`) and `song_ci_huajian` (`+0.0756`)!
  - **Corruption sweep confirms calibration asymmetry & non-semantic nature:**
    - Replacing `0 → 50%` of Han tokens with `<unk>` **increases** `C_AV` under fixed clean calibration (`+0.208 → +0.287`) but **decreases** it under matched corrupted calibration (`+0.208 → +0.134`; at 40% `<unk>`, `+0.154`), because `<unk>` (`＊`, `k127 > 0`) shifts the reference mean toward non-Han activations.
    - Frequency-matched in-vocab replacement reduces `C_AV` identically under both calibrations (`+0.208 → +0.165` vs `+0.164`).
    - **`100%` bijective Han cipher** (destroying all Chinese word meaning while preserving punctuation and repetition structure) retains **`C_AV = +0.312` (fixed) / `+0.184` (matched)** and **`C_A = +0.248 / +0.210`**; shuffling Han characters while preserving punctuation retains `C_A = +0.171 / +0.176`; shuffling line order (misaligning punctuation targets) collapses `C_A` to `+0.022 / +0.012`.
  - **Context length & boundary controls:** On `n = 80` common targets, synthetic `~` matters at `L = 2` (`+0.020` vs `-0.121` raw) and `L = 4` (`+0.175` vs `+0.099`), then converges with genuine history by `L = 8..64` (`C_A` peaking around `+0.17–+0.20` at `L = 16–32` while clean `d = 1` weight falls smoothly from `80.1% → 50.8%`). Replacing a genuine `d = 5` boundary (`。`/`，`) with a Han character (`的`) drops `C_AV` (`+0.037 → -0.025`) while leaving `C_A` intact (`+0.157 → +0.161`).

![Figure 4: Context Length & Boundary Controls](figures/fig4_context_length.svg)
![Figure 5: Corruption Sweeps](figures/fig5_corruption_sweeps.svg)

---

## 4. What We Can Now State With High Confidence — and What Remains Open

### Established on Daughter Step 400
1. **Verified cross-implementation parity:** Deterministic probabilities and clean attention match independent results to rounding / `< 1e-6` (`9/9` automated invariant tests + `./reproduce.sh --verify` passing).
2. **Concrete microscopic mechanism:** Under clean position-matched mean ablation of `L0H0`, `L1H0`'s backup is **92.6% Query-side (`Q`) attention re-routing onto `d = 1`**, uniquely specific to `d = 1` (mass-matched `d = 0/2/3` controls fail), `65%` invariant to freezing all RMSNorms, and **85–87% dependent on global input descriptor coordinates `{k = 0, 1, 127}`** (`0/30` matched random triplets).
3. **Structural rather than semantic:** The circuit survives `100%` bijective Han substitution (`C_A = +0.210–+0.248`) and generalizes across zero-OOV Tang, Song Ci/Huajianji, and Yuan Qu poetry when calibrated on a clean reference.
4. **Two critical falsifications/caveats:** (i) The local `k0 × k127` single-token swap hypothesis at `X` is **refuted** (`<1.5 pp` vs `input.word` + full descriptors), and (ii) measured compensation is **acutely sensitive to ablation baseline and reference-set OOV contamination** (`+0.208 → +0.011` on Daughter itself under an OOV-heavy reference; `+0.026` under zero ablation on Gen600; `-0.034` under zero ablation on Passage B).

### Still Open / Pending Collaborator Data
- **Single-checkpoint scope (`n = 1`, Step 400):** Nothing here establishes training intent or developmental dynamics across training steps.
- **Exact shared-reference parity & missing corpora:** Exchanging Jianing's **126 probe probabilities**, **96 archived 64-char sequences**, and **20 matched quadruplets** (including Modern Chinese and broader EIM-1 excerpts) will allow bit-exact diffing via `shareable_package/compare_implementations.py` and complete the four-way matched comparison on identical reference activations.

---

## 5. Artifacts & Reproducibility

- Full numerical breakdown & discrepancy log: `experiments/replication_1228/REPORT.md`
- Compact weight-free collaborator package (33 files, SHA-256 checksummed, zero local paths): `experiments/replication_1228/shareable_package/`
- One-command reproduction: `experiments/replication_1228/shareable_package/run_replication.sh`
- Automated verification suite (`9/9` PASS): `experiments/replication_1228/results/verification_tests.json`
