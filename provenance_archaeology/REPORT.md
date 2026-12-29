# Information Provenance and Computational Archaeology in *Daughter* (EIM-1)

**Comprehensive Technical Report**  
*Investigation Directory:* `provenance_archaeology/`  
*Primary Artifact:* `checkpoint/model.safetensors` (`638,976` `float32` values; bit-for-bit verified against OpenAI CDN HTML `SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`)

---

## Abstract

We present a six-track computational archaeology and information-provenance investigation of **Daughter** (Step 400), the `638,976`-parameter Traditional Chinese poetry model designed and trained by OpenAI's autonomous EIM-1 agents. Building on—without unnecessarily repeating—existing mechanistic interpretability audits (`analysis-of-daughter`, `daughter-review`, and collaborator Jianing's replication thread), we answer what information was explicitly supplied before training, what was acquired via gradient descent, and whether any numerical or structural anomalies remain unexplained.

Our principal contribution is the **exact algebraic inversion of the `128 × 384` frozen `descriptors` matrix to floating-point machine precision (`≤ 1.19 × 10⁻⁷`)**, completing a `100%` symbolic decoding of all `147,456` frozen buffer values (`589,824` raw bytes → **`4,061` serialized payload bytes upper bound**, `145.2×` compression; `~5.0 KB` with decoder). Using this exact decomposition—a `96`-dimensional binary semantic ontology (`1,245` active tags, `L2 = 2.0`; English tag names provisional pending blind Chinese linguist review) paired with a `32`-dimensional Mandarin phonological/tonal/non-Han table (`25` constants, `377`-entry centered, `L2 = 0.5`)—we establish how pre-training structure and learned parameters interact: projected frozen descriptors supply `74.7%–78.2%` of embedding/unembedding variance and outweigh learned per-character overrides by `2.25×–7.44×` across all Han character frequency tiers, while learned `word` vectors scale with frequency ($\rho = 0.646$) and strongly repel the `11` identical-descriptor **non-Han punctuation/control twin pairs** (`E_word` `-0.143`; `，–␣` `-0.491` in `U_word`), whereas Han-only `E_word` twin separation is null under vertex permutation (`p = 0.133`; `U_word` shows a weaker shift at `p = 0.041`). Against frequency-matched and classical Chinese poetry controls, documented EIM-1 cultural bigrams show no statistically excess lift over ordinary classical collocations (`+3.62` vs. `+3.55` nats, $p = 0.897$); strong cultural motifs arise from synergistic `Descriptor × Word × MLP` or `Pointer` mechanisms, while rare motifs (`姊妹`, `價債`, `藍橋`, `玉花`) are not strongly memorized. Finally, a passive model forensics audit resolves two newly observed statistical anomalies—a universal `z = -33.45` IEEE-754 bit-0 LSB deficit across all `26/26` trainable tensors (replicated by generic `float32` iterative weight decay/updates, `46.3%`, clearing steganography without uniquely identifying one optimizer) and a `+0.757` `output.word` alignment between zero-exposure tokens `貓` and `幸` (explained by shared negative softmax gradient drift, `cos(-mean_h) = +0.774 / +0.733`)—leaving zero evidence of covert embedding while logging six open mechanistic and linguistic questions for future study.

---

## 1. Context, Prior Research & Scope of This Investigation

### 1.1 What Existing Research Already Established
Before designing new experiments, we surveyed the local Daughter repositories (`daughter-eim1`, `analysis-of-daughter`, `daughter-review`) and public EIM-1 documentation:
1. **Architecture & Bit-Exact Verification (Established & Independently Reproduced):** `638,976` `float32` values (`491,520` trainable + `147,456` frozen) across `31` 2D tensors (`128×128` and `128×384`), 2 layers × 2 full-width split-key attention heads + `128`-neuron ReLU MLPs + split-key Pointer copy head with joint softmax. Clean-room PyTorch and Node.js `Float64Array` implementations match the embedded CDN JS worker to `≤ 7.11 × 10⁻¹⁵` (`f64`) and `4.77 × 10⁻⁷` (`f32`).
2. **Frozen `bias` & `position.{0,1,2}` (Established):** `bias` is a 128× tiled log-count vector aligning to integer counts summing to `57,714` (`1,689` raw excerpts / `162.91 KB` UTF-8 under Laplace `+1`, reconciling OpenAI's CDN header `1,689 excerpts / 163 KB`). `position.{0,1,2}` are exact Toeplitz log-decay curves (`-2.5 ln d`, `-0.7 ln d`, `+0.7 - 0.45 ln d` with `d=0 → 2` notch) plus `-100000` causal masks.
3. **Exhaustive `2⁷ = 128` Shapley Attribution & Baseline Sensitivity (Established & Reproduced in `daughter-review`):** Zero vs. Mean ablation causes `L1H1` to flip sign on generated punctuation (`+0.176` Zero vs. `-0.053` Mean; `78.98%` of the gap arises from sparse coalitions with $k \le 2$ active components).
4. **Split-Key Hardware Induction in Pointer (Established & Scoped):** Disabling Pointer's split-key shift accounts for `96.9%` of synthetic motif repetition collapse, while *helping* immediate adjacent repeats (`d=0`) on external poetry by removing self-copy suppression.
5. **`L0H0 → L1H0` QK Self-Repair & `{k=0,1,127}` Localization (Established with Jianing):** In-distribution QK re-routing to `d=1` (`50.9% → 62.2%`) yields `+0.0399` all-token NLL / `+0.0212` punctuation AUROC protection (`65%` surviving all-RMSNorm freezing), drops by `86%` upon removing descriptor dims `{0, 1, 127}` (`replication_1228`), is `92.6%` Query-side (`Q`), and collapses out-of-distribution on external classical poetry (`+0.0002` all-token Pos-Mean).
6. **Falsified Early Hypotheses (Established):** Idiom-drift correlation (`V3/H6`) failed BH-FDR ($q = 0.111$); `L1H1` surface diversity modulation vanished under Mean ablation ($p > 0.25$).

### 1.2 What Was Missing — Our Six Tracks
No prior study had decoded the exact generative construction of the `128 × 384` `descriptors` table, cataloged all `128` dimensions individually with causal ablations, dissected twin-separation and conflict resolution between frozen descriptors and learned word overrides, evaluated EIM-1 cultural motifs against frequency-matched and classical controls, conducted a full IEEE-754 bit-plane and Marchenko-Pastur spectral forensics audit across all `31` tensors, or mapped Daughter's exact symbolic vs. functional compression limits.

---

## 2. Track A — Information Provenance Inventory

*Scripts & Outputs:* [`scripts/track_a_provenance.py`](scripts/track_a_provenance.py), [`results/track_a_provenance.json`](results/track_a_provenance.json), [`PROVENANCE_INVENTORY.md`](PROVENANCE_INVENTORY.md), [`results/tensor_provenance_31.csv`](results/tensor_provenance_31.csv), and Figure 1 ([`figures/fig01_provenance_budget.svg`](figures/fig01_provenance_budget.svg)).

### 2.1 Primary-Source Verification & Full Frozen-Buffer Decoding
We verified `638,976 / 638,976` exact `uint32` matches between `daughter-eim1/model.safetensors`, `analysis-of-daughter/checkpoint/model.safetensors`, and the base64 payload embedded in OpenAI's CDN sampler HTML. Every single frozen buffer float (`147,456` floats = `23.08%` of storage) is now algebraically accounted for:

| Frozen Buffer | Shape | Raw Floats | Raw Bytes | Exact Generative Rule | Max Float32 Err | Lossless Symbolic Size |
|---|---|---:|---:|---|---:|---:|
| `position.{0,1,2}` | `3 × 128 × 128` | `49,152` | `196,608` | `c0 + alpha * ln(d_eff)` (`d_eff=2` at `d=0`), `-100000` upper | `9.54 × 10⁻⁷` | **`28 B`** |
| `bias` | `128 × 384` | `49,152` | `196,608` | `ln(count_i) + offset` (`N_smooth=57,714`), tiled 128× | `2.38 × 10⁻⁷` | **`489 B`** |
| `descriptors` Block 1 (`0..95`) | `96 × 384` | `36,864` | `147,456` | Exact binary $B \in \{0,1\}^{96\times 384}$, col `L2=2.0` (`＊`=0), row-centered | **`1.19 × 10⁻⁷`** | **`1,284 B`** |
| `descriptors` Block 2 (`96..127`) | `32 × 384` | `12,288` | `49,152` | Exact 2-dec phonology/tone/non-Han $R$, centered over `377` unique entries, col `L2=0.5`, 8 non-Han replicated, globally row-centered | **`5.96 × 10⁻⁸`** | **`2,187 B`** |
| **Total Frozen (Disk Round-Trip Upper Bound)** | **5 tensors** | **`147,456`** | **`589,824`** | **100% deterministic / symbolic** | **`≤ 9.54 × 10⁻⁷`** | **`4,061 B` (`145.2×`)** |

The discovery of the **`377`-entry pre-normalization centering step** in Block 2 (`376` Han characters + `1` shared non-Han prototype, matching the ratio `384 / 377 = 1.018568` and `1 / 377 = 0.002653` to 6 significant figures) drops Block 2 reconstruction error from `7.9 × 10⁻³` straight to **`5.96 × 10⁻⁸`** (sub-ULP at scale `0.5`).

### 2.2 Functional Competence by Provenance Source
Evaluating controlled inference-time ablations across `200` held-out generated poems, archival EIM-1 Passages A & B (`Turing` + `Laplace`), and `120` shuffled S→T high-coverage classical Chinese poems (`60` Tang, `34` Yuanqu, `21` Song Ci, `5` Huajianji; `3,902` targets):

| Condition | Gen-200 NLL | Gen-200 Acc | Archival A+B NLL | Archival Acc | Classical-120 NLL |
|---|---:|---:|---:|---:|---:|
| Uniform baseline (`ln 384`) | `5.9506` | `0.26%` | `5.9506` | `0.26%` | `5.9506` |
| Frozen `bias` unigram prior only | `4.1817` | `16.90%` | `4.5539` | `18.27%` | `5.8244` |
| **Full Intact Model** | **`2.4998`** | **`42.51%`** | **`3.0197`** | **`31.73%`** | **`5.2498`** |
| Remove all `descriptors` (`0..127`) | `3.5330` (`+1.033`) | `23.37%` | `3.7579` (`+0.738`) | `22.12%` | `5.6891` (`+0.439`) |
| Remove semantic block (`0..95`) | `3.4129` (`+0.913`) | `25.34%` | `3.6591` (`+0.639`) | `25.96%` | `5.6465` (`+0.397`) |
| Remove phonology block (`96..126`) | `2.5403` (`+0.041`) | `42.10%` | `3.0157` (`-0.004`) | `29.81%` | `5.2605` (`+0.011`) |
| Remove learned `word` overrides | `3.0282` (`+0.528`) | `34.29%` | `3.1530` (`+0.133`) | `32.69%` | `5.3226` (`+0.073`) |
| Remove frozen `bias` | `3.4234` (`+0.924`) | `33.52%` | `3.4826` (`+0.463`) | `29.81%` | `5.5561` (`+0.306`) |
| Remove `Pointer` copy head | `2.7802` (`+0.280`) | `37.00%` | `3.6365` (`+0.617`) | `25.00%` | `5.3333` (`+0.084`) |

*Interpretation caveat (Section 5):* Inference-time removal measures how heavily the *trained Step-400 network* relies on each pre-supplied source; it is not identical to training a model from scratch without that source (see `FOLLOWUP_EXPERIMENTS.md` #6). Nonetheless, in the deployed model, **frozen pre-training semantics (`0..95`) + corpus `bias` represent the single largest pillars of predictive competence**.

---

## 3. Track B — Semantic Archaeology of the `128 × 384` Descriptor Table

*Scripts & Outputs:* [`scripts/track_b_descriptor_atlas.py`](scripts/track_b_descriptor_atlas.py), [`results/track_b_descriptor_atlas.json`](results/track_b_descriptor_atlas.json), [`DESCRIPTOR_ATLAS.md`](DESCRIPTOR_ATLAS.md), [`results/descriptor_atlas_128.csv`](results/descriptor_atlas_128.csv), and Figure 2 ([`figures/fig02_descriptor_atlas_heatmap.svg`](figures/fig02_descriptor_atlas_heatmap.svg)).

### 3.1 Exact Decoded Taxonomy
- **Block 1 (`0..95`, Exact Binary Ontology):** `1,245` active memberships (`3.38%` density) across `383` tokens (`1` to `13` tags/char, median `3`; only `＊` has `0`). Organized sequentially by conceptual domain: punctuation/boundaries (`0–1`), pronouns/kinship/femininity/youth (`2–9`), love/affection (`10–11`), time/memory/seasons (`12–21`), cognition/audition/speech/music/writing/vision (`22–29`), garments/body/nature/light/colors/dream/home/emotion (`30–45`), objects/qualities/cadence/transfer/motion/commerce (`46–57`), quantifiers/classifiers/particles/syntax (`58–78`), and broad syntactic super-classes & thematic clusters (`79–95`). *(All 96 English semantic glosses are provisional post-hoc annotations pending blind fluent Chinese linguist review.)*
  - **Hierarchy & Graph Structure:** `6` strict subset pairs (`d1⊂d0`, `d2⊂d5`, `d3⊂d5`, `d6⊂d88`, `d15⊂d17`, `d16⊂d17`) and `12` co-occurrence communities (modularity `0.665`).
  - **Hub Characters:** Most polysemous tokens are `還` (`13` tags), `月` (`11`), `愛` (`10`), `昨/也/想/喚` (`9`), and `見/春/來` (`8`). `60` characters are singletons (`m = 1` tag only).
  - **Semantic Twins:** `40` groups (`99` characters, `25.8%` of vocab) share **exact identical `0..95` binary vectors**, including numerals (`千十百三二四七`), classifiers (`個寸片分刻輪遍`), kinship (`姊娘姐`), antonyms (`買/賣/換`, `醒/睡`), and exclamatives (`呀/啊`). Three groups are **full 128-d identical twins (`0.0` difference)**: `{~, 。, \n, ？, ！}`, `{，, ␣}`, and `{裏, 裡}`.
- **Block 2 (`96..127`, Exact 2-Decimal Mandarin Phonology + Non-Han):**
  - **`96..114` (19 Rhyme Finals):** Exact primary weight `1.00` plus `17` symmetric/asymmetric cross-rhyme similarity weights (`0.10–0.62`, e.g., `-eng ↔ -ing` = `0.62`, `-eng ↔ -ong` = `0.50`, `-e/o ← -er` = `0.60`, `-an ↔ -ian` = `0.55/0.42`, `-i ↔ -ü` = `0.48`).
  - **`115..122` (8 Initial/Medial Features):** Labial (`+0.36`) vs. Velar (`-0.26`) (`115`), Coronal (`+0.30`), Fricative/Affricate (`+0.24`), Retroflex (`+0.24`), Nasal (`+0.41`) / Liquid (`+0.26`), Aspirated (`+0.28`), `-i-` glide (`+0.36`), `-u-` glide (`+0.36`).
  - **`123..126` (4 Tone Features):** `375 / 376` Han characters match annotated Mandarin pinyin tones exactly (`T1 = (1,1,1,0)` [`87`], `T2 = (1,0,0,0)` [`82`], `T3 = (0,0,1,0)` [`74`], `T4 = (0,1,0,0)` [`121`], `T5 neutral = (0,0,0,1)` [`12`]). The **sole discrepancy** is heteronym **`重`**, which the agents encoded as **`chóng` (Tone 2, "again/repeat")** rather than `zhòng` (Tone 4, "heavy"), aligning with its membership in `dim 68` (repetition).
  - **`127`:** Exact binary non-Han indicator (`+1.00` for `。 ＊ ~ ， \n ？ ␣ ！`).

### 3.2 Computational Utilization of Semantics vs. Phonology
Single-dimension causal ablations across all `128` dimensions reveal strong selective utilization:
- Top causally consequential single dims: **`dim 0`** (`+0.0847` all, `+0.0592` punct), **`dim 58`** numbers (`+0.0381`), **`dim 1`** boundaries (`+0.0365`), **`dim 69`** particles (`+0.0205`), **`dim 90`** abstract nouns (`+0.0175`), **`dim 81`** cognitive/speech verbs (`+0.0173`), **`dim 94`** core EIM-1 lyric constellation (`+0.0170`, `#7`!), **`dim 5`** pronouns (`+0.0165`), and **`dim 48`** cadence/poetic motif (`+0.0149` all, **`+0.0330` punct — #2 overall on punctuation!**).
- **Phonology (`96..126`) Is Used Selectively at Line Ends, Primarily for Disambiguation:** Zeroing `phonology_all_96_126` hurts line-final content NLL **`2.51×` more** (`+0.1130`) than mid-line content (`+0.0451`) — with `rhyme_96_114` `2.81×` higher (`+0.0683` vs. `+0.0243`) and `tone_123_126` `3.88×` higher (`+0.0264` vs. `+0.0068`) — while *improving* punctuation NLL (`-0.0463`). However, on `1,651` consecutive line pairs, zeroing `rhyme_96_114` reduces same-rhyme probability mass by only **`-0.30 pp`** (`14.65% → 14.35%`) and hurts *non-rhyming* line-final NLL (`+0.0758`) more than rhyming line-final NLL (`+0.0427`). Thus, at Step 400, Daughter uses Block 2 (`1:16` variance ratio relative to Block 1) primarily as a **high-entropy lexical disambiguator** (separating `87` of the `99` semantic twins) rather than a strong cross-line rhyming circuit.

---

## 4. Track C — Inherited vs. Acquired Knowledge

*Scripts & Outputs:* [`scripts/track_c_inherited_vs_acquired.py`](scripts/track_c_inherited_vs_acquired.py), [`results/track_c_inherited_vs_acquired.json`](results/track_c_inherited_vs_acquired.json), and Figure 3 ([`figures/fig03_inherited_vs_acquired.svg`](figures/fig03_inherited_vs_acquired.svg)).

1. **Variance Budget & Frequency Scaling:** Projected descriptors supply **`78.21%`** of input squared norm (`mean ||E_m|| = 0.701` vs. `||E_w|| = 0.369`) and **`74.68%`** of output squared norm (`0.585` vs. `0.333`). Learned `input.word` norms scale strongly with log corpus frequency (**Spearman $\rho = +0.6464$, $p = 8.26 \times 10^{-47}$**), and `output.word` norms correlate at $\rho = +0.2395$ ($p = 2.06 \times 10^{-6}$). Individually, `word` reinforces a character's own projected direction on average (`mean cos(E_m, E_w) = +0.152`, `cos(U_m, U_w) = +0.240`).
2. **Twin Separation (Non-Han Punctuation Repulsion vs. Han-Only Null in `E_word`):** Across all `70,500` Han-character pairs (`73,536` across all `384` tokens), `D_sem` has a slightly negative RSA correlation with `E_word` ($\rho = -0.0322$) and `U_word` ($\rho = -0.0364$), while remaining strongly preserved in `E_total` ($\rho = +0.3676$) and `U_total` ($\rho = +0.3462$). Vertex-permutation tests (`10,000` permutations, correcting for dyadic non-independence) show that the pooled twin repulsion (`E_word` `-0.0284`, `p = 0.006`; `U_word` `-0.0336`, `p = 0.0035`) is driven primarily by the **`11` non-Han punctuation/control twin pairs** (`E_word` `-0.1429`, `U_word` `-0.1401`; `，–␣` reaches `-0.319 / -0.491`). Restricted to the **`38` Han-only semantic twin groups (`90` pairs)**, `E_word` separation is **null** (`pair mean -0.0144`, vertex-perm `p = 0.133`; unweighted group mean `-0.0058`, `18/38` negative), while `U_word` shows a weaker negative shift (`pair mean -0.0206`, vertex-perm `p = 0.041`; BH-FDR `q = 0.054` pair / `0.035` group). True graphic variants `裏–裡` stay positively aligned (`+0.139 / +0.203`).
3. **Frequency-Stratified Division of Labor:** Removing frozen descriptors inflicts **`2.25×` to `7.44×` larger NLL loss** than removing learned `word` overrides across every Han frequency stratum (`rare 1–20`: `+1.298` vs. `+0.577` [`2.25×`]; `very_high 501+`: `+1.109` vs. `+0.149` [`7.44×`]). Only on **structural/punctuation tokens** does `word` dominate (`+0.968` vs. `+0.301`, ratio `0.31×`), directly explained by the 5-way boundary descriptor collision.
4. **Positional Priors vs. Learned Attention:** Local heads (`L0H0`, `L1H0`) deviate substantially from their frozen `position.0` prior (`KL = 0.491` and `0.535` nats; pulling mean distance outward from `1.48` to `1.90` and `2.33` chars), whereas wide head `L0H1` tracks `position.1` closely (`KL = 0.212`, `TV = 0.014`, mean distance `9.25 → 9.71`), and `Pointer` allocates `24.8%` mean total copy mass at `t ≥ 15`.
5. **Counterfactual Descriptor-vs-Word Conflict Resolution:** Across `7` clean high-span (`span >= 2.0`) paired lexical prompts with Pointer enabled pitting `donor_desc + cue_word` against `cue_desc + donor_word`, frozen descriptors and learned word vectors are roughly balanced (**`46.3%`** descriptor share vs. **`37.2%`** word share; descriptive small-`n` result—earlier `60.3% vs. 22.7%` averages with Pointer disabled were skewed by a degenerate `<unk>` outlier). On tightly lexicalized bigrams (`我的名→字`, `我忘→了` vs. `我記→得`), `word` overrides successfully flip top-1 predictions even with the frozen descriptor locked.

---

## 5. Track D — Cultural and Associative Information Preservation

*Scripts & Outputs:* [`scripts/track_d_cultural_archaeology.py`](scripts/track_d_cultural_archaeology.py), [`results/track_d_cultural_archaeology.json`](results/track_d_cultural_archaeology.json), [`SEMANTIC_RELATIONSHIPS_CATALOG.md`](SEMANTIC_RELATIONSHIPS_CATALOG.md), [`results/cultural_bigrams_44.csv`](results/cultural_bigrams_44.csv), and Figure 4 ([`figures/fig04_cultural_associations.svg`](figures/fig04_cultural_associations.svg)).

1. **Controlled Comparison Against Classical Poetry:** Evaluating `24` documented EIM-1 cultural bigrams (`玉花, 花兒, 玉兒, 女兒, 姊妹, 餘聲, 餘生, 知音, 價債, 藍橋, 梨花, 兒紅, 名字, 忘記, 記得, 愛妳, 愛你, 疼你, 娘啊, 學你, 還你, 早晚, 晚早, 月影`) against `20` ordinary classical Chinese controls (`春風, 明月, 白雪, 秋雨, 山水, ...`) shows **`15/24` EIM-1** and **`13/20` classical** bigrams reach BH-FDR $q < 0.05$ over frequency-matched random Han targets, with **no significant group difference** (`mean excess lift +3.623 vs. +3.553`, Mann-Whitney $U = 234.0$, $p = 0.897$).
2. **Sharp Positive vs. Negative Split Inside Documented EIM-1 Motifs:**
   - **Strongly preserved:** `記得` (`p=0.752`, rank 1), `女兒` (`0.657`, rank 1; `~我們的女→兒` `0.896`), `名字` (`0.565`, rank 1; `~我給她你的名→字` `0.944`), `愛你` (`0.482`), `梨花` (`0.445`), `~女兒→紅` (`0.427`, rank 1 — true trigram compositionality vs. `~兒→紅` `0.012`), `知音` (`0.399`, rank 1, `98` occurrences in 1,000 generated poems vs. `2.1` expected), `娘啊` (`0.247`), `月影` (`0.205`, `111` gen occurrences), and **`餘聲` (`0.126`, rank 1, $q=0.019$)** — strongly preferred over standard Chinese `餘生` (`0.019`, rank 7, $q=0.064$).
   - **Not strongly preserved (Falsifying uniform cultural memorization):** `玉花` (`0.036`, rank 7, $q=0.153$), `玉兒` (`0.035`, rank 8, $q=0.148$), `姊妹` (`0.0004`, rank 149; even `~我們的姊→妹` only `0.0063`), `價債` (`0.0001`, rank 282), and `藍橋` (`0.0001`, rank 302, negative lift `-0.75`).
3. **Mechanistic Attribution:** Strong bigram collocations (`記得, 女兒, 名字, 知音, 梨花, 餘聲`) collapse under *either* descriptor removal (`0.003–0.018`) or word-override removal (`0.020–0.101`), yet survive or *increase* when attention is removed (`記得 0.752 → 0.944`, `女兒 0.657 → 0.956`), demonstrating a **`Descriptor × Word × MLP` feed-forward collocation circuit**. Conversely, repeated-structure archival motifs (`~她學我也→學` `0.141 → 0.0005` without Pointer; `~玉花的→玉` `0.046 → 0.011`) rely heavily on the **Pointer copy head**.
4. **Pre-Training Cultural Imprints & Enigmatic Dimensions:**
   - **Memory/Continuity Cohesion (`記忘憶念懷思留歸離別餘永故舊昔`):** Highly significant in `D_full` (`+0.088`, perm $p = 0.001$) and `E_total/U_total` (`+0.118 / +0.136`, $p = 0.001$), but **completely absent in learned `E_word` (`-0.010`, $p = 0.881$) and `U_word` (`+0.006`, $p = 0.632$)** — proving this thematic grouping was supplied before training.
   - **Enigmatic `dim 48` & `dim 94` (`ANOM-01`, `ANOM-02`):** `dim 48` (`來月花聲歌忘名候衣答音枝點盈雨暖梨白星返藍橋`) has zero punctuation yet triggers `#2` punctuation ablation damage (`+0.033`), `45.6%` pre-punctuation rate (vs. `27.1%` other Han, $p = 0.00027$), and `68.2%` level-tone enrichment ($p = 0.028$). `dim 94` (`我你愛月花夢兒歌春妳`) captures the exact lyric/identity nucleus and ranks `#7` in overall causal ablation impact (`+0.0170`). Both are flagged for fluent Chinese linguist & archival review.
   - **Zero-Shot Semantic Transfer for Unseen Tokens (`貓`, `幸`):** Despite `0` reconstructed raw occurrences, `貓` (`dims {88, 89}`) lands next to `窗, 門, 橋, 家, 女, 姐, 娘` and `幸` (`dims {44, 47}`) lands next to `暖 (0.788), 歡, 笑, 火, 樂` purely through `W_meaning @ D`.

---

## 6. Track E — Passive Model Forensics & Unexplained Information

*Scripts & Outputs:* [`scripts/track_e_forensics.py`](scripts/track_e_forensics.py), [`results/track_e_forensics.json`](results/track_e_forensics.json), [`FORENSICS_REPORT.md`](FORENSICS_REPORT.md), [`ANOMALY_REGISTER.md`](ANOMALY_REGISTER.md), and Figure 5 ([`figures/fig05_forensics_spectral_bitplanes.svg`](figures/fig05_forensics_spectral_bitplanes.svg)).

Summary of key forensic results (full details in [`FORENSICS_REPORT.md`](FORENSICS_REPORT.md)):
- **Zero covert artifacts:** `0` NaNs, `0` Infs, `0` subnormals, `0` dead or saturated MLP neurons (`0/256`), `0` heavy-tailed trainable tensors (`|kurtosis| ≤ 0.22`), `0.0` hidden variance in duplicated `bias` rows or `-100000` causal masks, and exact explanation of all `254` negative zeros (`127 × 2` from `-2.5 ln 1` and `-0.7 ln 1`).
- **Resolved `z = -33.45` Universal Trainable LSB Bias (`RES-01`):** All `26/26` trainable tensors show `bit 0 = 47.61%` ones (`bits 1..16 ≈ 50.0%`), intensifying at small exponents (`36.8%` at $2^{-12}$). Replicated by `20` steps of synthetic `float32` iterative weight decay/updates (e.g., PyTorch `AdamW`: `bit 0 = 46.3%`, `bit 1 = 50.0%`), consistent with IEEE-754 round-to-nearest-even arithmetic (clearing steganography without uniquely identifying a single optimizer). Lilliefors normality testing with BH-FDR flags `4/26` trainable tensors as non-normal (mild skew/tails, `|kurtosis| <= 0.22`).
- **Resolved `貓–幸` Alignment (`RES-02`):** Their `+0.757` `output.word` cosine is pure shared negative softmax gradient drift (`cos(-mean_h) = +0.774 / +0.733`), while their untouched `input.word` columns fossilize Daughter's decayed initialization scale (`std = 0.01827`).
- **Marchenko-Pastur Spectral Hierarchy:** Output-side residual writers (`*.o`, `*.second`, `output.*`) concentrate `82.3%–92.7%` of Frobenius energy into `30–39` spectral spikes above the MP random-matrix edge, whereas input-side maps (`input.meaning`, `layers.*.first`) retain `63%–80%` bulk energy.
- **Open Forensic Lead (`ANOM-04`):** `L1H1` concentrates **`68.3%`** of its QK bilinear energy in the shifted previous-token half (`:64`)—exceeding even `Pointer` (`62.7%`)—despite negative punctuation Mean Shapley.

---

## 7. Track F — Architectural Information Capacity & Utilization

*Scripts & Outputs:* [`scripts/track_f_capacity.py`](scripts/track_f_capacity.py), [`results/track_f_capacity.json`](results/track_f_capacity.json), and Figure 6 ([`figures/fig06_capacity_utilization_curves.svg`](figures/fig06_capacity_utilization_curves.svg)).

Keeping storage, degrees of freedom, compressibility, effective dimensionality, and functional utilization strictly separate:

| Property | Frozen Buffers (5 tensors) | Trainable Weights (26 tensors) | Total Model (31 tensors) |
|---|---:|---:|---:|
| Raw float32 count | `147,456` (`23.1%`) | `491,520` (`76.9%`) | `638,976` (`100%`) |
| Raw storage (bytes) | `589,824 B` | `1,966,080 B` | `2,555,904 B` |
| Direct `zlib` on raw f32 | `50.8 KB` | `1,825.5 KB` (`92.85%` ratio) | `1,876.4 KB` |
| Serialized lossless round-trip (upper bound) | **`4,061 B` (`145.2×`; `~5.0 KB` w/ decoder)** | — (continuous trained weights) | — |
| `int4` quantized payload | `4.06 KB` payload | **`245.8 KB` (`+0.0126` Gen-200 / `+0.0143` Fresh-200 / `+0.0509` Archival A+B)** | **`~250 KB` (`<10%` of raw)** |

- **Activation-Space Effective Dimensionality:** Residual stream Participation Ratio expands from **`8.3` (`0_embed`) → `13.8` (`after L0 attn`) → `12.5` (`after L0 MLP`) → `15.9` (`after L1 attn`) → `18.1` (`final RMSNorm`)**, with `95%` variance contained in **`41–49` of `128` dimensions (`32%–38%`)**.
- **Low-Rank & Pruning Resilience (True Manifold DOF vs. Factor Storage):** Distinguishing manifold DOF $r(m+n-r)$ from factor storage $r(m+n)$ (with dense fallback when $r(m+n) \ge mn$): global SVD truncation to `rank <= 64` uses `71.67%` manifold DOF (`93.35%` dense-fallback storage) at `+0.0134` nats; `rank <= 48` uses `57.81%` DOF (`70.02%` storage) at `+0.0389` nats (`acc 42.05%`); `40%` unstructured magnitude pruning adds `+0.0285` nats (`acc 41.90%`).
- **Out-of-Sample Feature Concentration (Pareto Curves, ranked on `poems[200:600]`, evaluated on `poems[:200]`):** Retaining the top `10/128` (`7.8%`) descriptor dims recovers `47.0%` of descriptor benefit (`ΔNLL = +0.5471` Gen-200); top `64/128` adds `+0.0818` (`Gen-200`) / `+0.1454` (`Archival A+B`). Retaining half of MLP neurons (`128/256`) costs `+0.0150` nats, and zeroing **all `256` MLP neurons** costs `+0.1641` nats (`acc 39.30%`).

---

## 8. Final Assessment: Novelty, Reproduction, Verification & Limitations

### 8.1 Classification of Findings
| Category | Specific Findings | Verification Basis |
|---|---|---|
| **Reproduces existing research** | Bit-exact `638,976`-float CDN parity; `bias` integer count reconstruction (`1,689` excerpts / `162.9 KB`, `max err 2.38e-7`); `position.{0,1,2}` exact log-decay curves; Pointer split-key induction dominance (`62.7%` prev-half bilinear energy); factored descriptor dominance over `word` on semantics vs. `word` dominance on punctuation. | Bit-exact & causal reproduction |
| **Extends existing research** | Frequency-stratified descriptor-vs-word ablation (`2.25×–7.44×` Han vs. `0.31×` structural); Pointer-ON conflict resolution (`46.3%` desc vs. `37.2%` word on `n=7` high-span prompts); positional prior KL vs. realized attention; memory/continuity cohesion proven 100% pre-training; OOS Pareto, manifold-DOF SVD, and `int4` (`+0.0126` Gen / `+0.0509` Archival). | Controlled ablation & OOS sweeps |
| **Potentially novel discoveries** | (1) **Exact algebraic inversion of all `128 × 384` `descriptors`** (`96` binary `1,245` ones `L2=2.0` + `32` phonology/tone `377`-centered `L2=0.5`, `max err 1.19e-7 / 5.96e-8`, `375/376` tone accuracy + `重` heteronym; `4,061 B` serialized round-trip upper bound); (2) **Non-Han punctuation twin repulsion** (`E_word -0.143`, `，–␣ = -0.491`; Han-only `E_word` is null `p=0.133`, `U_word p=0.041`); (3) **Universal `z = -33.45` trainable bit-0 LSB deficit** replicated by generic `float32` iterative decay/updates; (4) **Zero-exposure fossil archaeology** (`貓`/`幸` init scale `0.01827`, zero-shot semantic placement, and negative-gradient drift resolution of `+0.757` cosine); (5) **Characterization of `dim 48`** (`+6.54 / +10.39 pp` local trigger, `#2/91` fresh-prefix BH-FDR) and **`dim 94`** (`#7` overall); (6) **Line-final phonology usage (`2.5×–3.9×`)** as disambiguation rather than strong rhyming; (7) **`L1H1` `68.3%` shifted-key bilinear dominance** (clause-opening head). | Algebraic inversion + controlled verification |
| **Requires independent linguistic interpretation** | Semantic/cultural origins of all `96` provisional binary tag names, `dim 48`, `dim 94`, `債 ∈ dim 44`, `貓 ∈ {88, 89}`, and completion of blinded Chinese linguist review (`audit/blinded_chinese_review.xlsx`). | Open (`ANOM-01`, `ANOM-02`) |
| **Requires collaborator validation** | Jianing's `96` archived 64-char sequences and `20` matched quadruplets (`EIM-1 / Daughter / Tang / Modern`) to close OOD self-repair attenuation (`ANOM-05`). | Open (`ANOM-05`) |
| **Requires additional training experiments** | Controlled `2×2` architecture-matched replicas with intermediate checkpoints (`steps 0..400`) to separate inference-time dependence from training-time sample efficiency and observe twin repulsion / coupling emergence (`FOLLOWUP_EXPERIMENTS.md` #6–7). | Proposed |
| **Remains unresolved** | `ANOM-01` through `ANOM-06` documented in [`ANOMALY_REGISTER.md`](ANOMALY_REGISTER.md). | Tracked |

### 8.2 Key Limitations
1. **Single checkpoint (`n = 1`, Step 400):** Without intermediate checkpoints or training scripts, inferences about training dynamics (e.g., initialization scale `0.02`, optimizer decay, twin repulsion trajectory) remain forensic reconstructions rather than direct training-log observations.
2. **Inference-time vs. training-time ablation:** Removing `descriptors` at inference time (`ΔNLL = +1.033`) proves Step-400 reliance, not that a model trained without descriptors would suffer identical loss.
3. **Archival corpus incompleteness:** Only two archival EIM-1 passages (Turing & Laplace) and public report summaries are available locally; the raw `163 KB` training corpus and agent descriptor-generation code are unavailable, so authorial intent cannot be established from weights alone.

---

## 9. Deliverable Index & Reproducibility

All code, data, figures, and reports live in `provenance_archaeology/` and reproduce end-to-end via `python scripts/run_all.py`:

- **Reports:** [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md) · [`REPORT.md`](REPORT.md) · [`PROVENANCE_INVENTORY.md`](PROVENANCE_INVENTORY.md) · [`DESCRIPTOR_ATLAS.md`](DESCRIPTOR_ATLAS.md) · [`SEMANTIC_RELATIONSHIPS_CATALOG.md`](SEMANTIC_RELATIONSHIPS_CATALOG.md) · [`FORENSICS_REPORT.md`](FORENSICS_REPORT.md) · [`ANOMALY_REGISTER.md`](ANOMALY_REGISTER.md) · [`FOLLOWUP_EXPERIMENTS.md`](FOLLOWUP_EXPERIMENTS.md)
- **Scripts:** [`scripts/run_all.py`](scripts/run_all.py) · [`track_a_provenance.py`](scripts/track_a_provenance.py) · [`track_b_descriptor_atlas.py`](scripts/track_b_descriptor_atlas.py) · [`track_c_inherited_vs_acquired.py`](scripts/track_c_inherited_vs_acquired.py) · [`track_d_cultural_archaeology.py`](scripts/track_d_cultural_archaeology.py) · [`track_e_forensics.py`](scripts/track_e_forensics.py) · [`track_f_capacity.py`](scripts/track_f_capacity.py) · [`generate_figures.py`](scripts/generate_figures.py) · [`export_catalogs.py`](scripts/export_catalogs.py)
- **Machine-Readable Results (`results/`):** `track_{a..f}_*.json`, `anomaly_register.json`, `descriptors_B_binary_96x384.npy`, `descriptors_R_phonology_32x384.npy`, `tensor_provenance_31.csv`, `descriptor_atlas_128.csv`, `cultural_bigrams_44.csv`
- **Figures (`figures/`):** [`figures/index.html`](figures/index.html) + `fig01`–`fig06` SVGs.
