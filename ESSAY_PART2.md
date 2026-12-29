# Daughter — Research Notes, Part 2

Follow-up working notes extending [Part 1](ESSAY.md) on Daughter (OpenAI EIM-1, `638,976` float32 parameters and buffers; `491,520` trainable + `147,456` frozen). Each note logs the starting question or hypothesis, what was run, what came back, what remains uncertain, and the exact scripts and outputs in this repository.

*(Workflow note: I used AI coding and research agents extensively to write experiment scripts, build the interactive viewer, and assist with drafting these notes, while steering the questions and verifying the runs against the weights. An interactive summary of both parts is hosted at [https://tsschmidt1.github.io/daughter-analysis/](https://tsschmidt1.github.io/daughter-analysis/) and available offline at [docs/index.html](docs/index.html).)*

---

## 1. Reconstructing the frozen descriptor table

### Research question
What is actually stored in the `128 × 384` frozen `descriptors` matrix (`49,152` floats): a pretrained embedding, a dimensionality reduction, or a hand-constructed feature table?

### Method
Inspected row/column norm structure across `descriptors`, solved for the pre-centering column norms separately on rows `0..95` and `96..127`, checked reconstruction residuals against the raw float32 tensor, and cross-checked the tone dimensions against standard Mandarin pinyin annotations.

### Findings
- All `49,152` floats invert to float32 rounding precision (`max |err| <= 1.19e-7` on rows `0..95`, `5.96e-8` on rows `96..127`).
- Rows `0..95` (Block 1) are an exact binary `0/1` membership matrix (`1,245` ones across 383 tokens; only `<unk>` `＊` has zero tags), normalized per column to L2 norm `2.0` and row-centered. Tags group semantic and grammatical categories (pronouns, kinship, seasons, motion, sound, garments, quantifiers, particles, etc.).
- Rows `96..127` (Block 2) are a 2-decimal Mandarin phonology table covering 19 rhyme finals (with partial cross-rhyme weights such as `0.62` for `-eng/-ing` and `0.50` for `-eng/-ong`), 8 initial/medial features, 4 tone features, and 1 non-Han flag (`dim 127`). These 32 rows were centered across 377 unique entries (376 Han characters plus one shared non-Han prototype), normalized to L2 norm `0.5`, copied onto all 8 non-Han tokens, and globally row-centered.
- Tone encoding matches 375/376 Han characters against standard pinyin. The sole discrepancy is heteronym `重`, encoded as Tone 2 (*chóng*, "again"), consistent with its repetition tag in `dim 68` rather than Tone 4 (*zhòng*, "heavy").
- Combined with the tiled unigram counts in `bias` (`489 B`) and the three log-decay formulas in `position.{0,1,2}` (`28 B`), all `590 KB` of frozen buffers reconstruct losslessly via a verified serialized disk round-trip of **`4,061 B` (`~4.06 KB` payload upper bound; `~5.0 KB` with decoder)**.
- At Step 400, ablating Block 1 degrades Generated-200 NLL by `+0.91` nats versus `+0.04` nats for all of Block 2 (which barely shifts consecutive-line rhyme mass).

### Limitations
- Inversion recovers exact numerical construction, not the original authoring process or human-readable tag names; semantic labels for the 96 binary categories are inferred from member characters and should be treated as provisional until reviewed by a fluent Chinese linguist.
- Pre-centering L2 norms differ 4:1 (`2.0` vs. `0.5`, 16:1 in squared norm), which may explain why phonology contributes little at Step 400, but without retraining we cannot separate norm scaling from corpus or training-budget effects.

### Relevant scripts and results
- [provenance_archaeology/scripts/track_a_provenance.py](provenance_archaeology/scripts/track_a_provenance.py) · [track_a_provenance.json](provenance_archaeology/results/track_a_provenance.json)
- [provenance_archaeology/scripts/track_b_descriptor_atlas.py](provenance_archaeology/scripts/track_b_descriptor_atlas.py) · [track_b_descriptor_atlas.json](provenance_archaeology/results/track_b_descriptor_atlas.json) · [descriptor_atlas_128.csv](provenance_archaeology/results/descriptor_atlas_128.csv)
- Recovered pre-centering arrays: [descriptors_B_binary_96x384.npy](provenance_archaeology/results/descriptors_B_binary_96x384.npy), [descriptors_R_phonology_32x384.npy](provenance_archaeology/results/descriptors_R_phonology_32x384.npy)

---

## 2. Frozen descriptors vs. learned character overrides (and `dim 48`)

### Research question
Every token embedding is `W_meaning @ D + W_word`. After 400 steps, how is work split between the projected frozen descriptors (`W_meaning @ D`) and learned per-character overrides (`W_word`), especially when distinct tokens share identical descriptors?

### Method
Measured input/output variance shares, ran frequency-stratified inference-time ablations on 200 generated poems and archival EIM-1 Passages A & B, compared pairwise cosine similarity in `W_word` for the 40 exact semantic twin groups (99 characters) against non-twins, and ran single-token counterfactual bit toggles on an anomalous semantic tag (`dim 48`, 22 nouns/verbs with zero punctuation marks) against 30 matched control tags.

![Figure 1: Frozen Descriptors vs. Learned Word Overrides and dim 48 Local Trigger](figures/essay_part2/1_descriptor_vs_word_ablation.svg)
*Left: Inference-time ΔNLL across frequency tiers on Generated-200 removing frozen descriptors versus learned `word` vectors. Right: Single-token counterfactual injection of `dim 48` versus 30 matched control dimensions across 160 prompts.*

### Findings
- Projected descriptors account for `78.2%` of input and `74.7%` of output embedding variance at Step 400.
- Across all five Han frequency tiers, removing descriptors hurts `2.25×` to `7.44×` more than removing `W_word` (`+1.03` vs. `+0.53` nats overall; Figure 1, left). Zero-exposure `貓` ("cat", zero raw training counts under Laplace `+1`) still produces grammatical zero-shot continuations (`~貓` -> `上`/`中`/`裡`; `~家裡的貓` -> `貓兒`) that disappear when its descriptor is removed.
- On punctuation and boundary tokens, the ratio flips to `0.31×`. The five major boundaries (`~`, `。`, `\n`, `？`, `！`) share identical 128-d descriptors, as do `，` and `␣`, so only `W_word` can separate them.
- Across the 11 non-Han identical-descriptor punctuation/control twin pairs (`~`, `。`, `\n`, `？`, `！` and `，`, `␣`), learned word vectors repel strongly (`E_word` mean `-0.143`; `，` and `␣` reach cosine `-0.491` in `output.word`). Across the 38 Han-only semantic twin groups (`90` pairs), however, `input.word` separation is null under vertex permutation (`mean -0.014`, `p = 0.133`; group unweighted mean `-0.0058`, `18/38` negative), while `output.word` shows a weaker negative shift (`p = 0.041`). `input.word` norms scale with log corpus frequency (`ρ = 0.65`). Across 7 clean high-span counterfactual conflict prompts with Pointer enabled, descriptors and learned word vectors are roughly balanced (`46.3%` vs. `37.2%` mean log-odds share).
- Removing `dim 48` on the input side reduces punctuation probability after member tokens (output-side removal does not), and injecting `dim 48` onto a single non-member token raises next-token punctuation probability by `+6.54 pp` on `40/40` characters (character-clustered Wilcoxon `p = 1.82e-12`; Figure 1, right). On 4 brand-new unseen prefixes × 40 fresh characters, `dim 48` raises `P(punct)` by `+10.39 pp` (`40/40` chars, 91-dim BH-FDR `q = 5.52e-11`, ranking `#2/91` behind `dim 69` at `+15.10 pp`). Removing `dim 48` leaves `L0H0 -> L1H0` coupling unchanged.

### Limitations
- Inference-time ablation measures Step-400 reliance, not from-scratch trainability without descriptors.
- Twin separation in `W_word` is observed only at Step 400; without intermediate checkpoints we cannot inspect the training trajectory directly.
- Why those exact 22 characters were grouped into `dim 48` remains an open authoring/linguistic question.

### Relevant scripts and results
- [provenance_archaeology/scripts/track_c_inherited_vs_acquired.py](provenance_archaeology/scripts/track_c_inherited_vs_acquired.py) · [track_c_inherited_vs_acquired.json](provenance_archaeology/results/track_c_inherited_vs_acquired.json)
- [provenance_archaeology/scripts/phase2_deep_probes.py](provenance_archaeology/scripts/phase2_deep_probes.py) · [phase2_deep_probes.json](provenance_archaeology/results/phase2_deep_probes.json) · [PHASE2_DEEP_PROBES.md](provenance_archaeology/PHASE2_DEEP_PROBES.md)

---

## 3. Re-examining `L1H1` and split-key attention

### Original question
In Part 1, `L1H1`'s punctuation Shapley value flipped sign between zero ablation (`+0.176`) and mean ablation (`-0.053`, with `79%` of that gap concentrated in sparse coalitions `k <= 2`), and the "diversity head" guess did not survive mean ablation (`p > 0.25`). What does `L1H1` actually compute?

### Method
Measured the fraction of QK bilinear Frobenius energy sitting in the shifted `[:64]` previous-token key half versus the unshifted `[64:]` current-token half across all five heads, then ran `L1H1` ablations (including disabling its split-key shift alone) stratified across eight token classes on 200 generated poems and 200 external classical poems.

![Figure 2: Resolving L1H1 Shifted-Key Energy and Clause-Opening Prediction](figures/essay_part2/2_l1h1_clause_openings.svg)
*Left: Fraction of QK bilinear energy in the shifted `[:64]` previous-token half across all five heads. Right: ΔNLL by token class when `L1H1`'s split-key shift is disabled on Generated-200 and Classical-200.*

### Findings
- `L1H1` places `68.3%` of its QK bilinear energy in the shifted `[:64]` half, higher than Pointer (`62.7%`) and all other heads (`44%–53%`; Figure 2, left).
- Disabling `L1H1`'s split-key shift slightly improves punctuation loss (`-0.027` gen, `-0.049` clean shuffled S→T classical), barely moves mid-clause characters, and substantially hurts non-repeat clause openings immediately following punctuation (`+0.212` nats generated, `+0.262` clean shuffled S→T classical; Figure 2, right). Top-helped examples also transfer structural line breaks (`。 -> \n`).
- Scoring a clause-opening head on punctuation targets accounts for why `L1H1` looked negative in Part 1.
- Separately, external checks across 4,203 sequences in `daughter-review` showed that disabling Pointer's split-key shift hurts gapped repeats (`+0.354` nats) while strongly helping immediate adjacent repeats (`d = 0`, `-1.531` nats) because shifting keys suppresses self-copying (and counterbalanced across all 376 content characters, vocabulary-wide bigram copy lift is `4.89×–6.59×`, vs. `24.4×–30.6×` on the single high-frequency `的/不` cue).

### Limitations
- Stratification identifies *where* `L1H1`'s shifted key helps most, not a complete circuit decomposition of what features it reads from earlier clause openings.

### Relevant scripts and results
- [provenance_archaeology/scripts/track_e_forensics.py](provenance_archaeology/scripts/track_e_forensics.py) · [track_e_forensics.json](provenance_archaeology/results/track_e_forensics.json)
- [provenance_archaeology/scripts/phase2_deep_probes.py](provenance_archaeology/scripts/phase2_deep_probes.py) · [phase2_deep_probes.json](provenance_archaeology/results/phase2_deep_probes.json)

---

## 4. Descriptor-dependent attention compensation (`L0H0 -> L1H0`)

### Research question
Which input features drive `L1H0`'s `d = 1` attention shift when `L0H0` is mean-ablated, and does the effect originate on the Query (`Q`) side or the Key (`K`) side?

### Method
Built a float64 replication package (`experiments/replication_1228`) checking the public-thread claims from Jianing across 376 Han start prompts, 42 exact probes, archival Passages A & B, global input/output ablations of descriptor dimensions `{0, 1, 127}` versus 30 matched random triplets, local reciprocal swaps on `~你XY`, and clean-`Q` versus clean-`K` patching in `L1H0`.

### Independent replication and findings
- Exact parity on all 12/12 public-thread numbers for the 376 Han start prompts, all 9/9 reported probe triples, and clean `d = 1` attention on archival Passages A (`57.74%`) and B (`54.38%`).
- Global input-only removal of just three descriptor coordinates (`{0, 1, 127}`) reduces `L1H0`'s QK compensation `C_A` by `~86%` on Gen-600 (`+0.237 -> +0.032`; `0/30` matched random triplets come close), acting additively (`d0 > d1 >> d127`, interactions `<= 0.005`) rather than through a `d0 × d127` synergy. Output-only removal leaves `L1H0` attention bit-exact invariant while halving `C_A` at the unembedding readout.
- Negative result on local `X`-only swaps: reciprocal swaps of `{0, 1, 127}` at `X` in `~你XY` shift routing by only `+1.48 pp` / `-1.37 pp` (and on-manifold renormalized swaps similarly fail); learned `input.word` carries `50%–65%` of the `呀/啊` vs. `，/。` divergence. Moreover, the upward shift onto `，/。` in `~你，Y` / `~你。Y` (`+18.6 / +22.2 pp`) reconciles cleanly with natural `Gen-200` clause openings (`+20.14 pp` onto `，/。`, `n = 1,083`), which have the opposite sign from punctuation-target clause endings (`-8.32 pp` off punctuation).
- Patching clean `Q` versus clean `K` in `L1H0` explains why local `X`-side Key swaps did little: `92.6%` of `L1H0`'s QK compensation comes from the Query (`Q`) at the current position (`d = 1` snaps from `62.15%` to `51.13%`), versus `5.1%` from `K`.
- Correction on `line_order_shuffle`: an earlier index-misalignment bug in `phaseC_corpus_corruption.py` falsely suggested shuffling line order collapsed compensation (`+0.012`). Once shuffled targets and masks are rebuilt from the permuted stream, compensation stays intact across 10 seeds (`+0.2088 ± 0.0038` fixed ref; `+0.1949 ± 0.0039` matched ref).

### Remaining confounds
- Archival Passages A and B show slight sensitivity to reference choice (`~3–4 pp` on pos-3 probes; Passage A's RMS-frozen compensation is slightly negative at `-0.013`, and Passage B flips negative under zero ablation).
- Exact parity on Jianing's 96 archived 64-char sequences and 20 matched quadruplets could not be run because those splits are not in this repository.

### Relevant scripts and results
- [experiments/replication_1228/REPORT.md](experiments/replication_1228/REPORT.md) · [FOLLOWUP_REPORT_1228.md](experiments/replication_1228/FOLLOWUP_REPORT_1228.md)
- [experiments/replication_1228/src/phaseA_deliver_first.py](experiments/replication_1228/src/phaseA_deliver_first.py) · [phaseB_descriptors_routing.py](experiments/replication_1228/src/phaseB_descriptors_routing.py) · [phaseB_results.json](experiments/replication_1228/results/phaseB_results.json)

---

## 5. Investigating OOD self-repair collapse and punctuation cadence

### Original hypothesis
In Part 1, `L0H0 -> L1H0` punctuation self-repair collapsed on external classical poetry (`+0.0002` all-token, `0.000` AUROC). The leading initial suspect was the `~40%–53%` `<unk>` rate in external classical poems.

### Contradictory evidence
- Crossing reference and evaluation sets in `replication_1228` showed strong reference-calibration sensitivity: evaluating Daughter's own poems against an `~40%`-OOV external reference collapses `C_AV`, and matched corrupted calibration lowers compensation relative to clean calibration.
- Under a clean generated reference, injecting `40%` uniform `<unk>`, `40%` pre-punctuation `<unk>`, or `100%` `<unk>` at every `d = 1` position right before punctuation still left punctuation AUROC lift positive (`+0.006` to `+0.033`; Figure 3, right).
- Stratifying generated poems by repetition rate on a strictly disjoint split (`0` eval/ref overlap) showed no split (`+0.022` high-rep vs. `+0.021` low-rep).

### Controlled experiments
Stripped punctuation from Daughter's own 100% in-vocabulary Han text (`0% <unk>`) and re-punctuated it at fixed clause intervals of 2, 3, 4, 5 (Tang *wǔyán*), and 7 (Tang *qīyán*) characters—tested both on spliced streams and on zero-splicing within-poem `len = 28` streams—evaluating under both the generated reference mean and a **phase-jittered** reference mean (avoiding the fixed-index collinearity of an unjittered periodic reference), plus irregular-spacing controls matched for identical punctuation counts.

![Figure 3: Clause-Length Surgery at 0% <unk> vs. Synthetic <unk> Controls](figures/essay_part2/3_meter_surgery_self_repair.svg)
*Binary punctuation AUROC lift after `L0H0` mean ablation. Left: 100% in-vocabulary Daughter text re-punctuated at fixed 2- to 7-character intervals. Right: Generated poems corrupted with synthetic `<unk>` tokens.*

### Revised hypothesis
Reference-mean calibration and **short regular clause cadence** jointly govern the external collapse. On zero-splicing within-poem `0% <unk>` streams under the phase-jittered reference, AUROC lift is positive only for short regular `2`- and `3`-char clauses (`+0.060`, `+0.078`) and turns flat/negative at `4`, `5`, and `7` characters (`-0.003`, `-0.016`, `-0.017`)—even though `L1H0`'s `d = 1` attention shift remains strong at `5`-char (`+8.54 pp`, retiring the earlier periodic `matched_ref` sparsity explanation). Crucially, **irregular spacing matched for the exact same punctuation count gives `-0.001` to `-0.006` at every density**, showing the coupling depends on short regular cadence rather than raw punctuation density.

On `91` rare zero-OOV `16`-character human poetry spans (`83` unique parents, `1.57%` selection rate), a strict parent-disjoint split yields a small, borderline AUROC lift (`+0.0141 [-0.0018, +0.0297]` vs. matched 16-char generated `+0.0184 [+0.0118, +0.0253]`), while broad external human poetry shows no net all-token or AUROC protection.

### Limitations
- Re-punctuated Daughter text isolates clause length at `0% <unk>` cleanly, but real Tang poetry also differs in syntax and vocabulary; zero-OOV matched-span checks in `replication_1228` (`n = 32` per source) still showed positive final-period compensation across Tang, Song Ci, and Yuan Qu when evaluated on short aligned spans under a clean reference.

### Relevant scripts and results
- [experiments/replication_1228/src/phaseC_corpus_corruption.py](experiments/replication_1228/src/phaseC_corpus_corruption.py) · [phaseC_results.json](experiments/replication_1228/results/phaseC_results.json)
- [provenance_archaeology/scripts/phase2_deep_probes.py](provenance_archaeology/scripts/phase2_deep_probes.py) · [phase2_deep_probes.json](provenance_archaeology/results/phase2_deep_probes.json)

---

## 6. Cultural associations and passive weight forensics

### Research questions
1. Are documented EIM-1 cultural bigrams encoded more strongly than ordinary classical Chinese poetry bigrams once corpus frequency is controlled?
2. Do any of the 31 tensors show unexplained statistical or bit-level anomalies?

### Controls and findings

![Figure 4: Three Controls That Cleared Early Alarms](figures/essay_part2/4_forensics_controls.svg)
*Left: Frequency-matched excess log-lift for 24 EIM-1 bigrams vs. 20 classical controls. Middle: Mantissa bit-0 ones rate across Daughter's trainable weights vs. a 20-step synthetic PyTorch float32 AdamW run. Right: Cosine alignment of zero-count `貓` and `幸` with `-mean(h_final)` in `output.word`.*

- **Cultural bigrams vs. classical controls:** Across 24 documented EIM-1 bigrams (`女兒`, `花兒`, `玉花`, `餘聲`, `知音`, `姊妹`, `價債`, `藍橋`, etc.) versus 20 ordinary classical bigrams (`春風`, `明月`, `白雪`, `花落`), mean excess log-lift over 20 frequency-matched random targets shows no group difference (`+3.62` vs. `+3.55` nats, `Mann–Whitney p = 0.897`; 15/24 vs. 13/20 surviving BH-FDR `q < 0.05`). Cohesion among memory/continuity characters (`記忘憶念留歸離別餘永`) sits in the frozen descriptors (`p = 0.001`) rather than learned word vectors (`p > 0.63`).
- **Trainable bit-0 deficit:** All 26 trainable matrices show `47.61%` ones in IEEE-754 mantissa bit 0 (`z = -33.45`) while bits 1–16 sit at `50.0%`. A 20-step synthetic PyTorch float32 iterative weight-decay/update run (e.g., AdamW) on random Gaussian weights reproduces a comparable deficit (`46.3%` bit 0, `50.0%` bit 1) via round-to-nearest-even breaking half-ULP ties toward `0`. This rules out steganography, though it does not uniquely identify a single optimizer over other float32 iterative decay rules.
- **Zero-count `貓` and `幸` cosine (`+0.757` in `output.word`):** Both vectors align strongly with `-mean(h_final)` (`+0.774` and `+0.733`), consistent with shared negative softmax gradients (`-p_j · h_final`) on tokens that never appear as positive targets. Their untouched `input.word` rows preserve a decayed initialization scale (`std = 0.0183`).
- **Integrity checks:** Zero NaNs, zero Infs, zero subnormals, `|excess kurtosis| <= 0.22` across all trainable tensors, and `0/256` dead MLP neurons.

### Limitations
- Absence of a group-level cultural excess lift does not rule out deliberate inclusion of specific low-count entries in the vocabulary or descriptor table (for example `貓`, `幸`, or `債` in `dim 44`, where ablating `債`'s tag cuts `P(債)` by `51%–82%` after wine/joy cues and lifts it `1.82×` after `還`). Establishing intent requires original construction records or blind Chinese linguist review.

### Relevant scripts and results
- [provenance_archaeology/scripts/track_d_cultural_archaeology.py](provenance_archaeology/scripts/track_d_cultural_archaeology.py) · [track_d_cultural_archaeology.json](provenance_archaeology/results/track_d_cultural_archaeology.json) · [cultural_bigrams_44.csv](provenance_archaeology/results/cultural_bigrams_44.csv)
- [provenance_archaeology/scripts/track_e_forensics.py](provenance_archaeology/scripts/track_e_forensics.py) · [track_e_forensics.json](provenance_archaeology/results/track_e_forensics.json) · [FORENSICS_REPORT.md](provenance_archaeology/FORENSICS_REPORT.md) · [ANOMALY_REGISTER.md](provenance_archaeology/ANOMALY_REGISTER.md)

---

## 7. Compression, spectral structure, and open architectural questions

### Research question
How much of Daughter's 2.56 MB raw storage is functionally active, where does low-rank learned structure concentrate, and which architectural trade-offs look worth testing in small-model experiments?

### Findings

![Figure 5: Model Footprint and Marchenko–Pastur Spectral Spike Asymmetry](figures/essay_part2/5_capacity_and_spectra.svg)
*Left: Raw float32 size vs. lossless frozen rules and symmetric `int4` quantization. Right: Marchenko–Pastur spike energy fraction across residual-writing vs. input-reading matrices.*

- Runtime activations span 41–49 of 128 dimensions for 95% variance (`PR 8.3 -> 18.1`). Symmetric `int4` quantization of trainable weights plus the `4.06 KB` serialized frozen rules shrinks the payload to `~250 KB` (`<10%` of raw size) with `+0.0126` nats on Gen-200 (`+0.0143` Fresh-200), but degrades `4×` more (`+0.0509` nats) on Archival EIM-1 Passages A+B. Ranked out-of-sample on `poems[200:600]`, pruning 50% of MLP neurons adds `+0.0150` nats on Gen-200; rank-48 SVD uses `57.81%` manifold DOF (`70.02%` factor storage) at `+0.0389` nats.
- Marchenko–Pastur spectral checks show residual-writing and readout matrices (`*.o`, `*.second`, `output.*`) concentrate `82%–93%` of Frobenius energy into 30–39 spectral spikes above the random edge, whereas input-side readers (`input.meaning`, `layers.*.first`, `*.v`) retain `63%–80%` bulk energy (Figure 5, right).

### Open architectural questions (hypotheses, not prescriptions)
Extrapolating from a 639K-parameter, 400-step model to larger architectures is speculative without training controls, so these are framed as experiments to run rather than established design rules:
- **Factored prior + residual embeddings (`W_meaning @ D + W_word`):** How much low-data efficiency comes from compositional or distilled attribute priors when paired with learned per-block variance gates (avoiding Daughter's 4:1 norm gap between Block 1 and Block 2)?
- **Selective split-key shifts and trainable positional slopes:** Pointer and `L1H1` benefit strongly from split-key shifting, while uniform shifting hurts `d = 0` repeats and frozen `-2.5 ln(d)` slopes lock `L1H0` into 2–3 character cadence. Testing per-head key shifts and trainable log-decay slopes from scratch would separate the depth-saving benefits from the frozen-prior failure modes.
- **Spectral asymmetry and unvisited-token drift:** Does the residual-writer vs. input-reader spike split persist at higher step counts and depth, or is it an artifact of 400 steps? And in continual-learning settings, does masking weight decay / regularizing unvisited unembedding rows prevent the `-mean(h_final)` collapse seen on `貓` and `幸`?

### Relevant scripts and results
- [provenance_archaeology/scripts/track_f_capacity.py](provenance_archaeology/scripts/track_f_capacity.py) · [track_f_capacity.json](provenance_archaeology/results/track_f_capacity.json)
- [provenance_archaeology/scripts/track_e_forensics.py](provenance_archaeology/scripts/track_e_forensics.py) · [track_e_forensics.json](provenance_archaeology/results/track_e_forensics.json)

---

## 8. Untrained-initialization and structural-prior ablations (zero-training control)

### Research question
Does any of Daughter's `L0H0 -> L1H0` compensation, QK rerouting, `d = 1` shift, `{0, 1, 127}` dependency, punctuation AUROC lift, or clause-length sensitivity emerge purely at initialization from her frozen priors—and how do the trained weights interact with each frozen prior individually?

### Method
Constructed 12 zero-training variants evaluated on the identical 200-poem held-out split and `0% <unk>` clause-length splits (`2-ch`, `3-ch`, `5-ch`, `7-ch`), recomputing `L0H0` activation reference means from the disjoint 400-poem split separately for every variant and every random seed:
- Trained-weight series: `A` (original), `A_C` (shuffled descriptors, 20 permutations), `A_D` (neutral causal positional mask), `A_E` (uniform bias), and `A_F` (all three removed, 20 permutations).
- Untrained series (`N = 100` random initializations each, per-tensor std matched to `A`): `B` (all original frozen priors), `C` (shuffled descriptors), `D` (neutral causal pos), `E` (uniform bias), and `F` (minimal baseline).
- Init-scale controls on `B` (`N = 30` seeds each): uniform `N(0, 0.02^2)` (`B_ctrl_gpt002`) and Xavier `N(0, 1/sqrt(128))` (`B_ctrl_xavier`).

![Figure 6: Trained vs. Untrained Replicas Across Structural-Prior Variants](experiments/init_priors_study/figures/fig1_init_vs_trained_priors.svg)
*Comparison of QK compensation `C_A` (punctuation), `d = 1` attention shift, and `2-ch` minus `7-ch` meter AUROC contrast across trained prior-intervention variants (`A`, `A_C`–`A_F`), 100-seed untrained replicas (`B`–`F`), and 30-seed init-scale controls.*

### Findings
- **Zero compensation at initialization (Daughter scale):** Across 100 random initializations of `B` (all frozen priors intact), `0/100` seeds approach `A` on any compensation metric (`C_AV_punct = -0.0003 ± 0.0040` vs. `+0.2248`; `C_A_punct = +0.0000 ± 0.0002` vs. `+0.2440`; `Δd1 = -0.00 ± 0.10 pp` vs. `+9.39 pp`; `ΔAUROC = +0.0001 ± 0.0027` vs. `+0.0223`; `Δ01127 = +0.0000` vs. `+0.2105`; `Meter 2−7 = -0.0030 ± 0.0195` vs. `+0.1380`). The same null holds for `C`–`F` and `B_ctrl_gpt002`. At initialization, only the frozen unigram `bias` carries predictive power (`B/C/D ≈ 4.18` nats vs. `E/F ≈ 5.5` nats).
- **Trained-weight prior interactions separate the three frozen buffers:**
  - Removing unigram `bias` (`A_E`) degrades baseline NLL (`2.451 -> 3.368`) while leaving the entire compensation circuit intact (`C_AV_punct = +0.2404`, `C_A_punct = +0.2656`, `Δd1 = +9.39 pp`, `ΔAUROC = +0.0227`, `Meter 2−7 = +0.1220`).
  - Shuffling descriptors (`A_C`) collapses baseline NLL (`4.012`) and eliminates QK compensation (`C_A_punct = +0.0037`), AUROC lift (`+0.0023`), `{0,1,127}` drop (`+0.0023`), and meter contrast (`+0.0025`).
  - Replacing `position.{0,1,2}` with neutral causal masks (`A_D`) eliminates the `d = 1` shift (`+9.39 pp -> -0.09 pp`), eliminates the 2-ch vs. 7-ch meter contrast (`+0.1380 -> +0.0062`), and cuts AUROC lift by 65% (`+0.0223 -> +0.0078`)—yet `{0,1,127}`-dependent QK compensation stays strongly positive (`C_A_punct = +0.1731`, `Δ01127 = +0.1989`, RMS-frozen `C_AV_punct = +0.1344`).
- **Scale-shrinkage artifact at Xavier init (`B_ctrl_xavier`):** At `~4×–7×` larger random weight variance, `C_AV_all` (`-0.0030`), `C_A_punct` (`-0.0011`), `ΔAUROC` (`+0.0015`), and `Δ01127` (`+0.0019`) remain zero, but `Δd1` rises to `+2.08 ± 0.76 pp` and RMS-frozen `C_AV_punct` jumps to `+0.2904` (30/30 seeds positive). Mean-ablating a high-variance random `L0H0` shrinks random QK noise entering `L1H0` (sharpening softmax onto the fixed `-2.5 ln d` mode) and induces a non-discriminative scale mismatch under frozen RMSNorm denominators.

### Follow-ups: positional decomposition, destination anatomy, and damage-matched controls

![Figure 7: Boundary-vs-Han Rerouting and Damage-Matched Controls](experiments/init_priors_study/figures/fig2_followup_135_mechanism.svg)
*Left: Causal necessity (% of `C_A_punct`) across attention destinations in `A`, `L1H0`-neutral-only, and `A_D`. Right: Initial ablation damage `D_init_punct` vs. `C_AV_punct` across variants, including damage-matched `H1` (Trained `A` with only `L1H0` reinitialized).*

- **All 8 combinations of `position.{0,1,2}` + head split:** `position.1` and `position.2` have negligible effect; `position.0` accounts for the entire `A -> A_D` shift. Splitting `position.0` by head shows that `L0H0`'s `-2.5 ln(d)` creates the short-range punctuation work (neutralizing `L0H0` alone drops `D_init_p` from `+0.550` to `+0.246` and cuts recovery to `13.9%`, `ΔAUROC = +0.0018`), whereas neutralizing `L1H0` alone raises `D_init_p` to `+0.730` and *increases* `L1H0`'s compensation (`C_AV_p = +0.305`, `41.8%` recovery, `C_A_p = +0.334`, `ΔAUROC = +0.0499`, `Δd1 = +1.55 pp`, meter 2−7 contrast `+0.0489`).
- **Where attention actually goes (boundary-vs-Han gate):** In `A_D` and `L1H0_neutral_only`, attention entropy slightly rises rather than sharpening onto one token. Across *all three* regimes (`A`, `L1H0_neutral_only`, `A_D`), `L1H0` sheds weight off **non-Han boundaries** (especially previous punctuation: `-8.32 pp` in `A`, `-13.25 pp` in `L1H0_neutral_only`, `-4.66 pp` in `A_D`, plus BOS `~`) onto Han characters. Causally clamping total non-Han mass explains **`89.5%` / `86.8%`** (necessity / sufficiency) of `C_A_punct` in `A`, **`90.2%` / `79.8%`** in `L1H0_neutral_only`, and **`91.4%` / `87.3%`** in `A_D` (versus `5.3% / 7.0%` for `d = 1` in `A_D`, and `33.3% / 55.8%` for `d = 1` in `A`). The `d = 1` spotlight in `A` is the positional projection of a deeper boundary-vs-Han gate.
- **Addressing the initial-damage confound:** In naive untrained controls (`B`–`F`), initial `L0H0` ablation damage `D_init_p` is near zero (`-0.0009`), leaving nothing to compensate for. Keeping all of Trained `A` intact while randomly reinitializing *only* `L1H0` (`H1`, 30 seeds — a randomization control with measured damage) preserves task performance (`NLL = 2.507`) and produces larger initial damage than `A` (`D_init_p = +0.6791`, `D_auc = +0.0801`), yet untrained `L1H0` recovers only **`0.2%`** (`C_AV_p = +0.0013`, `C_A_p = +0.0001`, `Δd1 = +0.03 pp`, `ΔAUROC = +0.0003`) versus `40.9%` in `A`.

---

## 9. Pre-softmax mechanism and independent release audit

### Research question
Under `L0H0` ablation, is `L1H0` actively hunting for Han characters, or passively relaxing its QK scores—and which Part 2 findings survive a zero-import code and statistical audit on fresh unseen poems?

### Findings (reused `Gen-200` + `200` fresh unseen poems, `seed=992026`)
- **Replication on fresh unseen poems:** All four cells replicate cleanly on 200 fresh poems (`D = +0.5125`, `C_AV_p = +0.1927`, `C_A_p = +0.2418`, `C_V_p = -0.0303`, `I_AV = -0.0188`, `ΔAUROC(free - cav) = +0.0235`, `ΔAUROC(free - intact) = -0.0258`).
- **Passive scale contraction + directional rotation:** Intact `L1H0` strongly favors non-Han (`-1.504`); position-mean ablation of `L0H0` shrinks raw QK score std by `31.9%` (`0.922 -> 0.628`) and relaxes the gap halfway toward zero (`-0.633`, still favoring non-Han). Pure rowwise std contraction against fixed `-2.5 ln(d)` reproduces **`64.4%` (`+0.1571`, reused) / `69.4%` (`+0.1677`, fresh)** of `C_A_p`, nearly matching fixed-std directional rotation (`78.9%` / `69.9%`). `RMSNorm1`-only freezing preserves the effect (`+1.051`), avoiding the `All-RMS-Frozen` scale artifact.
- **Distance-conditioned random controls & zero ablation:** In `A_original`, `d = 1`-conditioned mass-matched random subsets carry `37.4%` necessity / `46.3%` sufficiency / `50.8%` equal-dose scalar shifts, dropping cleanly to `10.5%–14.5%` once `L1H0`'s positional bias is neutralized (`L1H0_neutral_only`, `A_D`, vs. `98%–106%` for Han-vs-nonHan). Under **zero ablation**, the earlier "Contradicted" verdict was reversed: `ΔGap(punct) = -0.2795` vs. `ΔGap(nonpunct) = -0.7161` leaves a `+0.4366` between-class contrast, improving all-token NLL (`+0.0258`) and punctuation AUROC (`+0.0241` reused / `+0.0253` fresh, `89%–99%` reproduced by gap-only injection via false-positive suppression), though calibration/true-punct NLL (`C_A_p = +0.0023`) differs from pos-mean.
- **Retired bugs and overstatements:** External Exp 1 `<unk>` shifts slightly negative (`-0.0318` logits, `-0.11 pp`, `C_A_p = +0.0615`) under shuffled S→T poetry with `ext_ref`, retiring the `<unk>`-behaves-like-Han claim. In Exp 2.4, a clean `2×2` baseline×delta crossing (`RR +0.0335`, `BaseOnly +0.1454`, `DeltaOnly +0.0535`, `Full +0.2314`, `Interaction +0.0660`) retires the earlier `57.7%` dynamic `L1H0_QKV` pathway claim. Overall, the evidence supports **conditional short-clause punctuation coupling on this `N = 1` Step-400 checkpoint**, leaving general self-repair and training-time backup selection open.

### Relevant scripts and results
- [experiments/final_mechanistic_pass/REPORT.md](experiments/final_mechanistic_pass/REPORT.md)
- [experiments/final_mechanistic_pass/results/exp1_presoftmax_results.json](experiments/final_mechanistic_pass/results/exp1_presoftmax_results.json) · [exp2_descriptors_results.json](experiments/final_mechanistic_pass/results/exp2_descriptors_results.json)

### Limitations
- Trained-weight prior removals (`A_C`, `A_D`, `A_E`, and head splits) test inference-time reliance of Step-400 weights on frozen priors, not what a model trained from scratch without those priors would learn.

### Relevant scripts and results
- [experiments/init_priors_study/REPORT.md](experiments/init_priors_study/REPORT.md)
- [experiments/init_priors_study/run_init_priors_study.py](experiments/init_priors_study/run_init_priors_study.py) · [init_priors_results.json](experiments/init_priors_study/results/init_priors_results.json)
- [experiments/init_priors_study/run_followup_135.py](experiments/init_priors_study/run_followup_135.py) · [followup_135_results.json](experiments/init_priors_study/results/followup_135_results.json)

---

## Backlog / still unresolved

- **Blind fluent Chinese linguist review** of the 96 recovered binary semantic categories and specific tags (`dim 48`, `dim 94`, `債` in `dim 44`, zero-count `貓`/`幸`) to separate classical literary conventions from EIM-1-specific choices.
- **Matched four-way external evaluation** once Jianing's 96 archived 64-char sequences and 20 matched quadruplets (EIM-1 / Daughter / Tang / Modern) are available under a shared split.
- **From-scratch replica training** (architecture-matched models trained with and without frozen descriptors) to distinguish Step-400 reliance from genuine sample efficiency.
- **Per-neuron MLP mapping** across the 256 ReLU units and systematic target-side (`Y`) descriptor swaps.
