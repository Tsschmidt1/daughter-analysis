# Untrained-Initialization & Structural-Prior Ablation Study

## Research question
How much of Daughter's `L0H0 -> L1H0` compensation, QK attention shift, previous-character (`d = 1`) redistribution, RMSNorm-controlled compensation, `{0, 1, 127}` descriptor dependency, punctuation AUROC lift, and clause-length sensitivity emerges purely at initialization from frozen structural priors, versus requiring gradient training—and how do the trained weights interact with each frozen prior?

## Protocol
- **Zero training.** All 12 variants were evaluated in `float64` on the identical held-out generated split (`200` eval sequences, `400` disjoint reference sequences from `results/heldout_poems_1000.json`, length `48`) and the identical `0% <unk>` clause-length surgery splits (`2-ch`, `3-ch`, `5-ch`, `7-ch`, `150` sequences each).
- **Per-initialization reference means.** `L0H0` position-matched activation means (`[47, 128]`) were recomputed from the 400-poem reference split separately for every variant and every random seed.
- **Random initialization matching.** Variants `B`–`F` (`N = 100` independent seeds each) reinitialize all 26 trainable tensors from zero-mean Gaussians matched to each tensor's empirical standard deviation in Trained Daughter `A`, while preserving the 5 frozen buffers (`descriptors`, `bias`, `position.{0,1,2}`) according to each variant's spec. Two additional 30-seed init-scale controls on Variant `B` test uniform `N(0, 0.02^2)` (`B_ctrl_gpt002`) and Xavier `N(0, 1/sqrt(128))` (`B_ctrl_xavier`).
- **Trained-weight prior interventions.** Variants `A_C` (20 random descriptor column permutations), `A_D` (neutral causal positional mask: `0` lower-tri, `-100000` upper-tri), `A_E` (uniform zero unigram bias), and `A_F` (all three combined, 20 permutations) keep the Step-400 trained weights intact while removing each frozen prior.

![Figure 1: Trained vs. Untrained Replicas Across Structural-Prior Variants](figures/fig1_init_vs_trained_priors.svg)

## Summary Table

| Variant | n | Base NLL | Acc | Clean AUC | C_AV all | C_AV punct | C_A punct | Frz C_AV p | d1 clean | Δd1 (pp) | ΔAUROC | Δ01127 C_A | Meter 2−7 ΔAUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` Trained (original) | 1 | 2.451 | 43.4% | 0.932 | +0.0440 | +0.2248 | +0.2440 | +0.1378 | 44.3% | +9.39 | +0.0223 | +0.2105 | +0.1380 |
| `A_E` Trained, uniform bias | 1 | 3.368 | 34.2% | 0.899 | +0.0578 | +0.2404 | +0.2656 | +0.1323 | 44.3% | +9.39 | +0.0227 | +0.2394 | +0.1220 |
| `A_D` Trained, neutral pos | 1 | 2.726 | 36.3% | 0.861 | +0.0241 | +0.1436 | +0.1731 | +0.1344 | 6.5% | -0.09 | +0.0078 | +0.1989 | +0.0062 |
| `A_C` Trained, shuffled desc | 20 | 4.012 | 19.1% | 0.651 | +0.0029 | +0.0242 | +0.0037 | -0.0136 | 61.4% | +2.69 | +0.0023 | +0.0023 | +0.0025 |
| `A_F` Trained, minimal priors | 20 | 4.946 | 16.2% | 0.619 | +0.0016 | +0.0104 | -0.0034 | -0.0281 | 7.6% | +0.07 | -0.0001 | -0.0044 | +0.0001 |
| `B` Untrained (orig priors) | 100 | 4.180 | 15.4% | 0.521 | +0.0001 | -0.0003 | +0.0000 | +0.0015 | 66.9% | -0.00 | +0.0001 | +0.0000 | -0.0030 |
| `C` Untrained, shuffled desc | 100 | 4.186 | 14.7% | 0.487 | +0.0000 | -0.0001 | +0.0000 | +0.0013 | 66.9% | -0.00 | +0.0000 | +0.0000 | -0.0005 |
| `D` Untrained, neutral pos | 100 | 4.170 | 15.6% | 0.523 | +0.0000 | +0.0001 | +0.0000 | +0.0006 | 7.5% | +0.00 | +0.0001 | +0.0000 | -0.0001 |
| `E` Untrained, uniform bias | 100 | 5.547 | 5.9% | 0.463 | +0.0001 | +0.0001 | +0.0000 | +0.0013 | 66.9% | -0.00 | -0.0000 | +0.0000 | -0.0018 |
| `F` Untrained, minimal priors | 100 | 5.468 | 8.1% | 0.480 | +0.0000 | +0.0002 | +0.0000 | +0.0004 | 7.5% | -0.00 | +0.0000 | -0.0000 | -0.0001 |
| `B_ctrl_gpt002` (`N(0,0.02²)`) | 30 | 4.139 | 15.9% | 0.515 | +0.0003 | -0.0021 | -0.0000 | +0.0100 | 67.0% | -0.01 | +0.0024 | +0.0000 | -0.0117 |
| `B_ctrl_xavier` (`1/√128`) | 30 | 6.004 | 4.3% | 0.499 | -0.0030 | -0.0086 | -0.0011 | +0.2904 | 61.3% | +2.08 | +0.0015 | +0.0019 | -0.0148 |

*(Note on `B_ctrl_xavier` & statistical testing: the independent release audit verified `Frz C_AV_p = +0.2315` to `+0.2904` across `30/30` seeds depending on RNG draw, confirming that freezing all 5 RMSNorm denominators produces a large spurious compensation artifact in high-scale untrained models. Paired Wilcoxon signed-rank tests with BH-FDR across the 100-seed untrained series confirm that `bias` is the only frozen prior affecting baseline NLL at initialization.)*

## Main findings

1. **None of the compensation mechanism is present at initialization (at Daughter's weight scale).** Across 100 random initializations of Variant `B` (all frozen priors intact), `0/100` seeds approach Trained `A` on any compensation metric (`C_AV_punct = -0.0003 ± 0.0040` vs. `+0.2248`, `z = +56.1`; `C_A_punct = +0.0000 ± 0.0002` vs. `+0.2440`; `Δd1 = -0.00 ± 0.10 pp` vs. `+9.39 pp`; `ΔAUROC = +0.0001 ± 0.0027` vs. `+0.0223`; `Δ01127 = +0.0000` vs. `+0.2105`; `Meter 2−7 = -0.0030 ± 0.0195` vs. `+0.1380`). The same null holds under `N(0, 0.02^2)` (`B_ctrl_gpt002`) and across `C`–`F`.
2. **At initialization, only the frozen unigram bias carries baseline predictive power.** Untrained `B`, `C`, and `D` all sit near `4.18` nats (`~15%` top-1 accuracy), whereas removing `bias` (`E`, `F`) degrades NLL by `1.37` nats to `5.55` (`p = 2.56e-34`). Shuffling descriptors or neutralizing positional curves has negligible effect on untrained NLL.
3. **Trained-weight prior interventions separate the roles of the three frozen priors:**
   - **Unigram bias (`A_E`):** Removing `bias` hurts baseline NLL by `+0.92` nats (`2.451 -> 3.368`), but leaves the entire compensation circuit intact (`C_AV_punct = +0.2404`, `C_A_punct = +0.2656`, `Δd1 = +9.39 pp`, `ΔAUROC = +0.0227`, `Δ01127 = +0.2394`, `Meter 2−7 = +0.1220`).
   - **Descriptors (`A_C`):** Shuffling the 384 descriptor columns collapses baseline NLL nearly to untrained `B` (`4.012` vs. `4.180`) and eliminates QK compensation (`C_A_punct = +0.0037`), RMS-frozen compensation (`-0.0136`), AUROC lift (`+0.0023`), `{0,1,127}` drop (`+0.0023`), and meter contrast (`+0.0025`).
   - **Positional curves (`A_D`):** Replacing `position.{0,1,2}` with flat causal masks wipes out the `d = 1` shift (`+9.39 pp -> -0.09 pp`), wipes out the 2-ch vs. 7-ch meter contrast (`+0.1380 -> +0.0062`), and cuts punctuation AUROC lift by 65% (`+0.0223 -> +0.0078`). However, `{0,1,127}`-dependent QK compensation remains strongly positive (`C_A_punct = +0.1731`, `Δ01127 = +0.1989`, `Frz C_AV_punct = +0.1344`). Training learned a descriptor-driven QK routing mechanism that survives without `position.0`, while the frozen `-2.5 ln(d)` prior specifically channels it onto `d = 1`, amplifies its discriminative AUROC lift, and creates the Tang-meter sensitivity.
4. **Methodological caution from `B_ctrl_xavier` (`std = 1/sqrt(128)`):** At `~4×–7×` larger random weight variance, `C_AV_all` (`-0.0030`), `C_A_punct` (`-0.0011`), `ΔAUROC` (`+0.0015`), and `Δ01127` (`+0.0019`) remain zero—yet `Δd1` rises to `+2.08 ± 0.76 pp` (30/30 seeds positive) and `Frz C_AV_all` / `Frz C_AV_punct` jump to `+0.242` / `+0.290` nats (30/30 positive). Mean-ablating a high-variance random `L0H0` shrinks random QK logit variance entering `L1H0`, concentrating softmax onto the fixed `-2.5 ln(d)` mode (`d = 1`), while freezing RMSNorm denominators creates a non-discriminative scale mismatch across all tokens (`TP -0.26 pp` vs. `FP -0.27 pp`). This underscores why `d = 1` shift and RMS-frozen NLL should always be checked alongside QK-specific `C_A` and binary AUROC rather than treated as standalone proof of compensation.

## Follow-up Experiments (Items 1, 3, and 5)

![Figure 2: Boundary-vs-Han Rerouting and Damage-Matched Controls](figures/fig2_followup_135_mechanism.svg)

### 1. Positional-bias decomposition (all 8 combinations + `L0H0` vs. `L1H0` split)

| Config | Base NLL | `D_init_p` | `C_AV_p` | Recovery | `C_A_p` | Frz `C_AV_p` | `d1` clean | Δ`d1` (pp) | ΔAUROC | Δ`01127` | Meter 2−7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `111` Original (`A`) | 2.451 | +0.5503 | +0.2248 | 40.9% | +0.2440 | +0.1378 | 44.3% | +9.39 | +0.0223 | +0.2105 | +0.1380 |
| `101` No `position.1` | 2.463 | +0.5411 | +0.2339 | 43.2% | +0.2490 | +0.1425 | 44.2% | +9.57 | +0.0205 | +0.2123 | +0.1392 |
| `110` No `position.2` | 2.457 | +0.5412 | +0.2213 | 40.9% | +0.2381 | +0.1359 | 44.3% | +9.39 | +0.0213 | +0.2062 | +0.1366 |
| `100` Only `position.0` | 2.472 | +0.5323 | +0.2302 | 43.2% | +0.2432 | +0.1406 | 44.2% | +9.57 | +0.0196 | +0.2081 | +0.1374 |
| `011` No `position.0` | 2.710 | +0.2923 | +0.1384 | 47.4% | +0.1710 | +0.1337 | 6.4% | -0.11 | +0.0073 | +0.1982 | +0.0052 |
| `001` Only `position.2` | 2.722 | +0.2939 | +0.1473 | 50.1% | +0.1785 | +0.1384 | 6.5% | -0.09 | +0.0080 | +0.2051 | +0.0058 |
| `010` Only `position.1` | 2.710 | +0.2893 | +0.1351 | 46.7% | +0.1659 | +0.1297 | 6.4% | -0.11 | +0.0071 | +0.1923 | +0.0057 |
| `000` All neutral (`A_D`) | 2.726 | +0.2906 | +0.1436 | 49.4% | +0.1731 | +0.1344 | 6.5% | -0.09 | +0.0078 | +0.1989 | +0.0062 |
| `L0H0` neutral only | 2.565 | +0.2464 | +0.0343 | 13.9% | +0.0628 | +0.0123 | 56.7% | -2.15 | +0.0018 | +0.0792 | +0.0424 |
| `L1H0` neutral only | 2.550 | +0.7299 | +0.3054 | 41.8% | +0.3344 | +0.3432 | 4.2% | +1.55 | +0.0499 | +0.3021 | +0.0489 |

- Across all 8 combinations of `position.{0,1,2}`, `position.1` and `position.2` have virtually zero effect on the `L0H0 -> L1H0` circuit; the entire `A -> A_D` transition comes from `position.0` alone.
- Splitting `position.0` by head separates two distinct roles: `L0H0`'s `-2.5 ln(d)` bias is what makes `L0H0` a strong short-range punctuation head (neutralizing `L0H0` alone cuts `D_init_p` from `+0.550` to `+0.246` and collapses compensation to `13.9%` recovery, `ΔAUROC = +0.0018`). By contrast, neutralizing `L1H0` alone leaves `L0H0` carrying even more punctuation work (`D_init_p = +0.730`), and `L1H0` compensates *more* strongly without any positional bias of its own (`C_AV_p = +0.305`, `41.8%` recovery, `C_A_p = +0.334`, `ΔAUROC = +0.0499`—more than double Original `A`—while `Δd1` is only `+1.55 pp` and the 2−7 meter contrast drops from `+0.1380` to `+0.0489`).

### 3. Where does `L1H0`'s attention actually go? (Destination partition & causal surgery)

At true punctuation targets, removing `L0H0` does not cause `L1H0` to hunt for a single special position in `A_D` or `L1H0_neutral_only`—entropy actually rises slightly (`2.757 -> 2.792` in `A_D`, `2.544 -> 2.768` in `L1H0_neutral_only`) and top-1 weight drops. Instead, across **all three regimes**, `L1H0` executes the exact same underlying computation: **shedding attention away from non-Han boundary tokens (primarily prior punctuation and BOS `~`) onto earlier Han characters**:

- **`A_original` (`C_A_p = +0.2440`):** At punctuation targets, `Prev punct` drops `-8.32 pp` (`20.33% -> 12.01%`) and `BOS ~` drops `-0.84 pp` (while at non-punctuation targets, `Prev punct` stays flat at `+0.26 pp`). Causally clamping total attention mass on **All non-Han (`BOS + prev punct + struct`)** explains **`89.5%` necessity / `86.8%` sufficiency** (`Prev punct` alone: `77.0% / 72.4%`)—more than double `d = 1` alone (`33.3% / 55.8%`).
- **`L1H0_neutral_only` (`C_A_p = +0.3344`):** At punctuation targets, `Prev punct` drops `-13.25 pp` (`40.01% -> 26.77%`) and `BOS ~` drops `-3.83 pp` (`13.38% -> 9.55%`), redistributed diffusely onto Han tokens (`Other Han +11.01 pp`, `Clause opening +4.04 pp`, `Self Han +1.69 pp`), while non-punctuation targets shift much less (`Prev punct -2.05 pp`). Causal surgery on **All non-Han** gives **`90.2%` necessity / `79.8%` sufficiency**, while `d = 1` is only `5.7% / 6.5%`.
- **`A_D_all_neutral` (`C_A_p = +0.1731`):** `Prev punct` drops `-4.66 pp` and `BOS ~` drops `-2.93 pp` at punctuation targets (and `-3.60 / -1.66 pp` at non-punctuation targets, explaining the lower `ΔAUROC = +0.0078` once `L0H0` also loses `-2.5 ln(d)`). Causal surgery on **All non-Han** gives **`91.4%` necessity / `87.3%` sufficiency** (`Prev punct` `61.0% / 51.6%`, `BOS` `22.2% / 16.6%`), versus `5.3% / 7.0%` for `d = 1`, `8.0% / 12.1%` for clause openings, `1.3%` for exact repeats, and `0.5%` for semantically similar Han characters.

In short, the `d = 1` spotlight observed in `A` was a positional manifestation of a deeper boundary-vs-Han gate (aligned with `dim 127` and `{0, 1}`). With `-2.5 ln(d)` active in `L1H0`, shedding weight off boundaries automatically concentrates onto the nearest Han character (`d = 1`); without it, the same boundary-shedding spreads diffusely across Han characters.

### 5. Addressing the initial-ablation-damage confound

Comparing initial damage (`D_init_p = NLL_clamped_punct - NLL_clean_punct`) alongside compensation confirms that the confound raised against naive untrained controls `B`–`F` is real—and addresses it via two surgical single-head randomization controls with measured damage (`H1`, `H2`, 30 seeds each; note `H1` produces larger initial damage than `A` rather than exact damage matching):

| Condition | n | Base NLL | `D_init_p` | `D_init_a` | `D_auc` | `C_AV_p` | `C_A_p` | Recovery `C_AV_p / D_init_p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` Trained original | 1 | 2.451 | +0.5503 | +0.1959 | +0.0473 | +0.2248 | +0.2440 | **40.9%** |
| `A_D` Trained, neutral pos | 1 | 2.726 | +0.2906 | +0.0787 | +0.0199 | +0.1436 | +0.1731 | **49.4%** |
| `A_E` Trained, uniform bias | 1 | 3.368 | +0.7510 | +0.2273 | +0.0619 | +0.2404 | +0.2656 | **32.0%** |
| `A_C` Trained, shuffled desc | 20 | 4.008 | +0.1062 | +0.0340 | +0.0285 | +0.0247 | +0.0051 | 23.2% (`C_A` 4.8%) |
| `B` Untrained (`1× emp`) | 50 | 4.187 | -0.0009 | -0.0011 | -0.0034 | -0.0005 | +0.0000 | *(no damage)* |
| `B` Untrained (`4× emp`) | 30 | 6.183 | +0.0651 | +0.0094 | -0.0049 | -0.0361 | -0.0067 | -55.5% (worsens) |
| **`H1` Trained A + random `L1H0`** | 30 | 2.507 | **+0.6791** | **+0.2617** | **+0.0801** | **+0.0013** | **+0.0001** | **0.2%** |
| **`H2` Trained A + random `L0H0`** | 30 | 2.611 | -0.0042 | -0.0083 | +0.0004 | -0.0056 | -0.0097 | *(no damage)* |

- In full untrained replicas (`B`–`F`), `D_init_p` is effectively zero (`-0.0009`), so by themselves they cannot separate "no mechanism" from "nothing to compensate for."
- **`H1` randomization control with measured damage:** keeping all of Trained Daughter intact *except* reinitializing `L1H0` alone preserves strong task performance (`NLL = 2.507`) and creates *larger* initial `L0H0` ablation damage than Original `A` (`D_init_p = +0.6791`, `D_init_a = +0.2617`, `D_auc = +0.0801`). Even with real task damage and every frozen prior intact, an untrained `L1H0` recovers **`0.2%`** (`C_AV_p = +0.0013`, `C_A_p = +0.0001`, `Δd1 = +0.03 pp`, `ΔAUROC = +0.0003`) versus **`40.9%`** for trained `L1H0`. *(Scope note: all results here are inference-time interventions on one Step-400 checkpoint and synthetic random reinitializations, not direct reconstructions of actual training initialization or training history.)*

## Reproducibility
- Initial 12-variant script & results: [run_init_priors_study.py](run_init_priors_study.py) · [results/init_priors_results.json](results/init_priors_results.json)
- Follow-ups 1, 3, and 5 script & results: [run_followup_135.py](run_followup_135.py) · [results/followup_135_results.json](results/followup_135_results.json)
