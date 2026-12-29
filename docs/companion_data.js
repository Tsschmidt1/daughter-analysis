/* ==========================================================================
   Inside Daughter (EIM-1) — Plain-Language Companion Data
   Written in a direct, understated technical-essay voice (LessWrong style):
   concrete numbers first, explicit denominators, honest caveats, no filler.
   ========================================================================== */
(function (global) {
  "use strict";

  var GLOSSARY = {
    nll: {
      id: "nll",
      term: "NLL & Nats (Negative Log-Likelihood)",
      category: "Statistics & Math",
      aliases: ["NLL", "ΔNLL", "nats", "nat", "negative log-likelihood", "cross-entropy"],
      plain: "The negative natural log of the probability assigned to the actual next character. Lower is better. A positive ΔNLL after an intervention means the intervention hurt prediction on that target.",
      analogy: "Nats are the natural-log equivalent of bits (1 nat is about 1.44 bits). Increasing NLL by +0.69 nats cuts the probability assigned to the true character roughly in half.",
      in_daughter: "Intact Daughter averages 2.50 nats on 200 held-out generated poems (42.5% top-1 accuracy). Zeroing her frozen descriptors raises that to 3.53 nats (+1.03 nats) and drops accuracy to 23.4%."
    },
    shapley: {
      id: "shapley",
      term: "Exact Shapley Value (128 Coalitions)",
      category: "Interpretability",
      aliases: ["Shapley", "Shapley value", "Shapley values", "128 coalitions", "2⁷ = 128", "coalitions"],
      plain: "Given a set of components that can each be turned on or off, a component's Shapley value averages its marginal effect across all subsets of other active components, weighting each subset size k equally.",
      analogy: "With 6 other components, there are 20 ways to leave 3 active and only 1 way to leave all 6 active. Equal weight per group size gives sparse, heavily damaged partial models far more influence than you might expect.",
      in_daughter: "Daughter has 7 main components, so all 2⁷ = 128 combinations can be evaluated exactly without sampling error. On generated punctuation, 78.98% of the Zero-vs-Mean disagreement on L1H1 comes from coalitions with k ≤ 2 active other parts."
    },
    zero_ablation: {
      id: "zero_ablation",
      term: "Zero Ablation",
      category: "Interpretability",
      aliases: ["Zero ablation", "zero-ablation", "zero ablation", "zeroing"],
      plain: "Disabling a component by replacing its output vector with all zeros.",
      analogy: "Zeroing removes both the component's context-dependent signal and its steady average offset. Downstream normalization layers and ReLU gates can shift off-distribution as a result.",
      in_daughter: "Under Zero ablation, L1H1 gets +0.176 nats of Shapley credit on generated punctuation, and zeroing L0MLP on external poetry produces a +0.581-nat apparent self-repair signal that flips negative under Mean ablation."
    },
    mean_ablation: {
      id: "mean_ablation",
      term: "Mean Ablation (Global & Position-Matched)",
      category: "Interpretability",
      aliases: ["Mean ablation", "mean ablation", "Pos-Mean", "Global Mean", "position-matched mean"],
      plain: "Disabling a component by substituting its average output measured over a disjoint reference set of sequences (either pooled across all positions or matched at the same position t).",
      analogy: "This strips out what the component computes for the current sequence while keeping its typical background offset intact. The choice of reference set still matters when distributions differ.",
      in_daughter: "Switching from Zero to Global Mean flips L1H1 on generated punctuation from +0.176 to -0.053 nats (paired diff +0.229, 95% CI [+0.224, +0.234]), and removes the apparent L1H1 diversity effect (p > 0.25)."
    },
    split_key: {
      id: "split_key",
      term: "Split-Key Attention ([:64] Shifted Half)",
      category: "Architecture",
      aliases: ["split-key", "Split-Key", "Split-key", "shifted key", "shifted-key", "[:64]", "hardware induction"],
      plain: "In all five attention heads (4 transformer heads plus Pointer), the first half of each key vector at position t is taken from position t-1, while the second half comes from position t.",
      analogy: "A standard transformer needs two stacked layers to match 'A B ... A → B'. Baking the previous token directly into every key lets a single layer match the preceding cue and attend straight to B.",
      in_daughter: "Disabling this shift in Pointer alone causes 96.9% of synthetic repetition collapse, though it hurts immediate adjacent repeats (d = 0). L1H1 puts 68.3% of its QK bilinear energy into the shifted half to align clause openings."
    },
    pointer: {
      id: "pointer",
      term: "Pointer-Copy Head & Joint Softmax",
      category: "Architecture",
      aliases: ["Pointer", "Pointer head", "Pointer-Copy", "joint softmax", "Joint Softmax", "copy head", "scatter_add"],
      plain: "An output-stage attention head whose scores over earlier context positions are concatenated with the 384 vocabulary logits inside one softmax. Copy probability on each earlier position is added onto that token's vocabulary probability.",
      analogy: "It provides a direct copying path from the context that does not have to pass rare character identities through the standard vocabulary readout.",
      in_daughter: "On external Chinese poetry, Pointer's absolute copy probability stays roughly flat across frequency tiers (1.44%–1.74%) even as vocabulary probability drops 7×–42× on rare characters (14.74× rare copy/vocab ratio)."
    },
    rmsnorm: {
      id: "rmsnorm",
      term: "Pre-RMSNorm",
      category: "Architecture",
      aliases: ["RMSNorm", "Pre-RMSNorm", "RMS-frozen", "normalization"],
      plain: "Normalizing each vector by its root-mean-square magnitude before attention, MLP, and final readout. Daughter's RMSNorm has no learned gain parameters (eps = 1e-6).",
      analogy: "When you ablate an upstream head, the residual stream norm shrinks and RMSNorm scales everything else up passively. Freezing every RMS denominator to its clean value separates real routing changes from passive rescaling.",
      in_daughter: "Freezing all five RMSNorm denominators turned out to create a +0.290-nat spurious artifact in high-scale random models (B_ctrl_xavier); freezing RMSNorm1 alone cleanly separates routing from rescaling (+1.051)."
    },
    residual_stream: {
      id: "residual_stream",
      term: "Residual Stream",
      category: "Architecture",
      aliases: ["residual stream", "Residual Stream", "residual writers"],
      plain: "The 128-dimensional vector carried across layers at each position; embeddings initialize it, and every attention head and MLP adds its output into it.",
      analogy: "Because all components read from and write to the same 128-dimensional space, we can measure how many dimensions are actually used and how much upstream perturbations propagate downstream.",
      in_daughter: "Across 200 generated poems, 95% of residual-stream activation variance lies in 41 to 49 of the 128 dimensions (Participation Ratio rises from 8.3 at embedding to 18.1 at final RMSNorm)."
    },
    qk_ov: {
      id: "qk_ov",
      term: "QK (Attention Pattern) vs. OV (Value Path)",
      category: "Interpretability",
      aliases: ["QK", "OV", "QK/OV", "Query-side", "Key-side", "attention re-routing"],
      plain: "Separating an attention head into QK (which earlier positions receive weight) and OV (what vectors are read from those positions and written to the residual stream).",
      analogy: "Clamping only the attention weights A to their clean values while leaving V free isolates whether a head's compensation comes from looking somewhere different or from carrying a different value.",
      in_daughter: "Under L0H0 mean ablation, clamping L1H0's QK pattern costs +0.237 nats on punctuation (92.6% Query-side), whereas clamping OV alone is slightly negative (-0.008 nats free, -0.081 RMS-frozen)."
    },
    auroc: {
      id: "auroc",
      term: "Binary Punctuation AUROC",
      category: "Statistics & Math",
      aliases: ["AUROC", "false-positive", "false positive", "TP/FP", "discriminative"],
      plain: "Area Under the ROC Curve measuring how cleanly total punctuation probability separates true punctuation positions (。 ， ？ ！) from non-punctuation positions (0.50 = chance, 1.00 = perfect).",
      analogy: "Scoring NLL only on true punctuation spots cannot catch a head that blindly raises punctuation probability everywhere. AUROC and false-positive mass test whether the gain is actually selective.",
      in_daughter: "On generated poems (Gen-200 / Fresh-200), L1H0's coupling lifts AUROC by +0.022 / +0.024. On zero-splicing 5- and 7-char Tang meter (phase-jittered ref), AUROC turns negative (-0.016 / -0.017), and irregular spacing matched for punctuation count drops to -0.001 / -0.006."
    },
    descriptors: {
      id: "descriptors",
      term: "Frozen Descriptors (128 × 384 Table)",
      category: "Architecture",
      aliases: ["descriptors", "descriptor", "Descriptor", "binary ontology", "Block 1", "Block 2", "377-entry"],
      plain: "A fixed 128×384 character feature matrix supplied before training: 96 exact binary semantic/grammatical tags (Block 1, col L2 = 2.0) and 32 exact 2-decimal Mandarin rhyme, initial, tone, and non-Han features (Block 2, 377-centered, col L2 = 0.5).",
      analogy: "Rather than an opaque learned table, all 49,152 floats reconstruct from sparse binary tags and a small phonological table to within 1.19×10⁻⁷.",
      in_daughter: "Block 1 carries 16× the squared norm of Block 2 (2.0² vs 0.5²). Removing descriptors at inference time costs +1.033 nats on generated poems (+0.913 from Block 1 alone, +0.041 from Block 2)."
    },
    factored_embed: {
      id: "factored_embed",
      term: "Factored Embeddings (meaning + word)",
      category: "Architecture",
      aliases: ["factored", "Factored", "word override", "word overrides", "input.word", "output.word", "W_meaning", "input.meaning", "output.meaning"],
      plain: "Every character's input and output vector is the sum of a learned 128×128 linear projection of its frozen descriptor (W_meaning @ D) plus a learned per-character vector (W_word).",
      analogy: "Shared semantic categories can generalize across rare or unseen characters through W_meaning, while W_word is free to encode character-specific exceptions.",
      in_daughter: "Projected descriptors account for 78.2% of input and 74.7% of output embedding variance. Learned W_word norms scale strongly with corpus frequency (Spearman ρ = +0.646, p = 8.3×10⁻⁴⁷)."
    },
    twin_decollision: {
      id: "twin_decollision",
      term: "Twin De-Collision",
      category: "Interpretability",
      aliases: ["twin de-collision", "Twin De-Collision", "semantic twins", "full 128-d twins", "de-collision", "repulsion"],
      plain: "When distinct characters share identical frozen descriptor vectors, W_meaning @ D maps them to the exact same point, so gradient descent pushes their learned W_word vectors apart (negative cosine similarity).",
      analogy: "This separates tokens that the pre-training ontology collapsed together—including antonyms like 醒/睡 and identical-descriptor punctuation marks.",
      in_daughter: "Non-Han identical-descriptor twins (~/。/\\n/？/！ and ，/␣; 11 pairs) are pushed strongly apart in learned word space (E_word mean cos -0.143; ，–␣ reaches -0.491 in U_word). Across the 38 Han-only twin groups (90 pairs), E_word separation is null under vertex permutation (mean -0.014, p = 0.133) while U_word shows a weaker negative shift (p = 0.041)."
    },
    cosine_sim: {
      id: "cosine_sim",
      term: "Cosine Similarity & RSA",
      category: "Statistics & Math",
      aliases: ["cosine", "cos(", "RSA", "Representational Similarity"],
      plain: "The dot product of two unit-normalized vectors (+1 = same direction, 0 = orthogonal, -1 = opposite). Representational Similarity Analysis (RSA) correlates all 73,536 pairwise cosines between two representation spaces.",
      analogy: "Cosine isolates directional alignment independently of vector length, which is useful when frequent words have larger norms than rare words.",
      in_daughter: "On the 376 Han characters, frozen semantic similarity correlates positively with total embeddings (ρ = +0.368) but slightly negatively with learned word overrides (ρ = -0.032)."
    },
    l2_norm: {
      id: "l2_norm",
      term: "L2 Norm & Variance Share",
      category: "Statistics & Math",
      aliases: ["L2", "L2-normalized", "Frobenius", "norm", "variance share"],
      plain: "Euclidean vector length (sqrt of summed squares). Comparing squared norms gives the fraction of signal energy contributed by each additive component.",
      analogy: "Because dot products scale with vector norms, a 4:1 ratio in L2 norm translates into a 16:1 ratio in variance.",
      in_daughter: "Block 1 semantic columns have pre-centering L2 norm 2.0, while Block 2 phonological columns have L2 norm 0.5—explaining why Block 1 dominates gradient flow and ablation impact."
    },
    bh_fdr: {
      id: "bh_fdr",
      term: "Benjamini–Hochberg FDR (q-value)",
      category: "Statistics & Math",
      aliases: ["BH-FDR", "FDR", "q < 0.05", "q-value", "multiple comparisons"],
      plain: "A multiple-testing adjustment that controls the expected fraction of false positives among rejected hypotheses. Only tests with adjusted q < 0.05 are treated as surviving correction.",
      analogy: "When you scan 44 bigrams or 376 characters at once, raw p < 0.05 produces false positives by construction. BH-FDR prevents cherry-picking noise.",
      in_daughter: "BH-FDR falsified the early idiom-drift hypothesis (min q = 0.069 / 0.111) and separated reliably encoded EIM-1 bigrams (15/24) from weak pairs like 玉花 (q = 0.153)."
    },
    nonparametric: {
      id: "nonparametric",
      term: "Rank Tests (Spearman, Mann–Whitney, Wilcoxon)",
      category: "Statistics & Math",
      aliases: ["Spearman", "Mann–Whitney", "Mann-Whitney", "Wilcoxon", "Fisher"],
      plain: "Nonparametric tests operating on ranks rather than Gaussian assumptions—Spearman for monotonic correlation, Mann–Whitney for two independent groups, Wilcoxon for paired differences, Fisher's exact for 2×2 counts.",
      analogy: "Word frequencies and per-token NLL deltas are heavily skewed, so rank tests avoid false significance from a handful of extreme tokens.",
      in_daughter: "Mann–Whitney shows no difference in excess lift between EIM-1 and classical bigrams (p = 0.897); character-clustered paired Wilcoxon confirms dim 48 injection raises punctuation probability on 40/40 characters (p = 1.8×10⁻¹²; fresh-prefix 91-dim BH-FDR q = 5.5×10⁻¹¹)."
    },
    excess_lift: {
      id: "excess_lift",
      term: "Excess Log-Lift (Frequency-Matched)",
      category: "Statistics & Math",
      aliases: ["log-lift", "excess lift", "Excess Log-Lift", "frequency-matched"],
      plain: "Log ratio log(P(Y | ~X) / P_bias(Y)) minus the mean log ratio of 20 random Han targets closest in corpus frequency to Y.",
      analogy: "Raw conditional probability rewards common target words. Subtracting frequency-matched random controls tests whether X specifically predicts Y above baseline.",
      in_daughter: "Documented EIM-1 bigrams average +3.623 nats excess lift vs. +3.553 nats for 20 ordinary classical Chinese bigrams—statistically indistinguishable (p = 0.897)."
    },
    marchenko_pastur: {
      id: "marchenko_pastur",
      term: "Marchenko–Pastur Spectral Spikes & SVD",
      category: "Forensics & Precision",
      aliases: ["Marchenko–Pastur", "Marchenko-Pastur", "MP", "spectral spikes", "singular value", "SVD"],
      plain: "Singular Value Decomposition (SVD) factors a weight matrix into orthogonal directions ordered by magnitude. The Marchenko–Pastur (MP) upper edge predicts the largest singular value expected from pure random noise of the same shape and bulk variance.",
      analogy: "Singular values above the MP edge ('spikes') measure how much coherent, low-rank structure gradient training actually built on top of random initialization.",
      in_daughter: "Residual-writing matrices (*.o, *.second, output.*) pack 82%–93% of their Frobenius energy into 30–39 MP spikes, while input projections (input.meaning, layers.*.first) retain 63%–80% bulk energy."
    },
    ieee_lsb: {
      id: "ieee_lsb",
      term: "IEEE-754 Float32, LSB & ULP",
      category: "Forensics & Precision",
      aliases: ["IEEE-754", "LSB", "ULP", "bit-0", "bit 0", "mantissa", "float32", "round-to-nearest-even"],
      plain: "Standard 32-bit floating-point format (1 sign, 8 exponent, 23 mantissa bits). Bit 0 is the least-significant bit (LSB); 1 ULP is the spacing between adjacent representable float32 values.",
      analogy: "Under IEEE-754 round-to-nearest-even, exact half-ULP ties always round to an even mantissa (bit 0 = 0). Small float32 optimizer updates hit these ties often, creating a predictable deficit of 1s in bit 0.",
      in_daughter: "All 26 trainable tensors show 47.61% ones in bit 0 (z = -33.45) while bits 1–16 sit at 50.0%. A 20-step synthetic PyTorch float32 iterative decay/update run reproduces 46.3% bit-0, ruling out steganography without uniquely identifying a single optimizer."
    },
    adamw: {
      id: "adamw",
      term: "AdamW & Negative-Gradient Drift",
      category: "Forensics & Precision",
      aliases: ["AdamW", "weight decay", "gradient descent", "negative-gradient"],
      plain: "An optimizer with decoupled weight decay (shrinking every parameter slightly every step regardless of gradient). In softmax cross-entropy, any token that never appears as a target still receives a negative push proportional to -p_j · h_t every step.",
      analogy: "Both mechanisms leave passive fingerprints on zero-count tokens: input rows decay quietly from initialization, while unembedding rows drift in parallel away from the mean hidden state.",
      in_daughter: "Zero-count tokens 貓 and 幸 preserve decayed initialization scale in input.word (std = 0.01827, bit-0 = 42–44%) and align with -mean(h_final) in output.word (cos = +0.774 and +0.733), explaining their +0.757 cosine with each other."
    },
    laplace_bias: {
      id: "laplace_bias",
      term: "Frozen Unigram Bias & Laplace +1",
      category: "Statistics & Math",
      aliases: ["Laplace +1", "Laplace", "unigram", "bias", "rank-1", "RANK1_COLLAPSE"],
      plain: "The 128×384 bias tensor repeats one 384-element log-frequency row 128 times. Adding +1 to raw counts before taking logs (Laplace smoothing) keeps zero-count tokens finite.",
      analogy: "Because all 384 ratios match small integers within float32 precision, dividing by the minimum smoothed count (1) gives a minimal consistent corpus scale—though the bias alone cannot prove the exact smoothing rule without the raw text.",
      in_daughter: "Subtracting 1 gives 1,689 start markers (~) and 162.91 KB UTF-8—matching the CDN sampler's '1,689 excerpts / 163 KB' header, and placing 貓 and 幸 at 0 raw occurrences."
    },
    toeplitz_pos: {
      id: "toeplitz_pos",
      term: "Toeplitz Log-Decay Positional Buffers",
      category: "Architecture",
      aliases: ["Toeplitz", "log-decay", "position.0", "position.1", "position.2", "causal mask"],
      plain: "Three fixed 128×128 matrices adding a distance-only score c - α ln(d_eff) to attention logits (with d_eff = 2 at d = 0, and -100,000 in the upper triangle to block future tokens).",
      analogy: "They give Daughter three fixed attention horizons from step 0: local (-2.5 ln d), medium (-0.7 ln d), and long-range copy (+0.7 - 0.45 ln d). The -100,000 mask caused the initial LSB scanner alert.",
      in_daughter: "Local heads L0H0/L1H0 deviate substantially from position.0 (KL = 0.49–0.54 nats), while L0H1 stays close to position.1 (KL = 0.21, TV = 0.014)."
    },
    participation_ratio: {
      id: "participation_ratio",
      term: "Participation Ratio (PR) & Effective Rank",
      category: "Statistics & Math",
      aliases: ["Participation Ratio", "participation ratio", "PR", "effective rank", "effective dimensionality", "eRank", "r95"],
      plain: "Measures how many orthogonal dimensions carry the variance of a representation: PR = (Σ s_i²)² / Σ s_i⁴. Equal variance across k dimensions gives PR = k.",
      analogy: "Parameter count, compression size, and active dimensionality measure different things; PR tracks how much of the 128-dimensional residual width is actually populated at runtime.",
      in_daughter: "Activations expand from PR = 8.3 (r95 = 41) at embeddings to PR = 18.1 (r95 = 49) at final RMSNorm—roughly 38% of the 128-wide stream."
    },
    quantization: {
      id: "quantization",
      term: "int4 Quantization & Pareto Curves",
      category: "Forensics & Precision",
      aliases: ["int4", "quantization", "Pareto", "magnitude pruning", "low-rank"],
      plain: "Per-tensor symmetric rounding of float32 weights down to 4-bit integers (15 discrete levels), tested alongside SVD truncation, magnitude pruning, and top-k feature retention curves.",
      analogy: "Tests how much of the stored 2.56 MB file is functionally load-bearing versus excess floating-point precision.",
      in_daughter: "int4 trainable weights (245.8 KB) plus 4.06 KB serialized frozen buffers (~250 KB total, <10% of raw size) add +0.0126 nats on Gen-200 (+0.0143 Fresh-200) and +0.0509 on Archival EIM-1 A+B (4× larger out of distribution). Ranked out-of-sample on poems[200:600], pruning half of MLP neurons adds +0.0150 nats."
    },
    counterfactual: {
      id: "counterfactual",
      term: "Counterfactual Edit & Activation Patching",
      category: "Interpretability",
      aliases: ["counterfactual", "Counterfactual", "activation patching", "clamping", "clamped", "causal surgery"],
      plain: "Modifying one specific feature or activation at runtime (e.g., toggling a single descriptor bit on one token, or freezing L1H0's attention pattern to its clean values) while holding everything else fixed.",
      analogy: "Observational statistics show correlation; counterfactual edits test whether the model actually uses that feature during a forward pass. Inference-time removal still differs from retraining a model without that feature.",
      in_daughter: "Local edits showed dim 48 raises punctuation probability (+6.54 pp on 40/40 chars; +10.39 pp on fresh unseen prefixes, #2/91 dims), removing 債 from dim 44 cuts P(債) by 51–82% after wine/joy cues, and patching clean Q drives L1H0's punctuation coupling."
    },
    linguistics_zh: {
      id: "linguistics_zh",
      term: "Heteronym (多音字), Píngshēng & OOV (<unk>)",
      category: "Linguistics",
      aliases: ["heteronym", "Píngshēng", "qīngshēng", "yùnmǔ", "OOV", "<unk>"],
      plain: "A heteronym has multiple readings (重: zhòng 'heavy' vs. chóng 'again'). Píngshēng are level tones (Tones 1 & 2) used in classical meter. OOV / <unk> denotes characters outside Daughter's 384-token vocabulary, mapped to ＊ (id = 1).",
      analogy: "External classical poems hit ~40%–53% OOV rates in Daughter's small vocabulary, so any out-of-distribution test must separate OOV corruption from poetic style and meter.",
      in_daughter: "Mandarin tones match on 375/376 characters (重 is encoded as chóng, matching its tag in dim 68 repetition). Probe 4 showed OOV rate did not cause the external self-repair collapse—5/7-char clause meter did."
    },
    kurtosis: {
      id: "kurtosis",
      term: "Excess Kurtosis",
      category: "Forensics & Precision",
      aliases: ["kurtosis", "heavy tails", "outliers", "subnormal"],
      plain: "Fourth standardized moment minus 3 (0 for a Gaussian). High positive kurtosis indicates extreme outlier weights or spiky distributions.",
      analogy: "Used in passive weight audits to check for anomalous parameter populations or injected payload values.",
      in_daughter: "All 26 trainable tensors have excess kurtosis between -0.07 and +0.22, with zero NaNs, zero Infs, zero subnormals, and zero dead MLP neurons."
    }
  };

  var CHAPTER_SUMMARIES = {
    overview: {
      id: "overview",
      kicker: "Margin Notes · Overview",
      title: "Why inspect a 639K-parameter checkpoint?",
      paragraphs: [
        "OpenAI's EIM-1 agents trained a small Traditional Chinese poetry model they called Daughter on 163 KB of their own writing. The published browser sampler embeds all 638,976 float32 values directly in the HTML.",
        "Because the model has only two layers, 384 characters, and seven main computational components, we could run exhaustive checks that are impractical on larger models: exact 128-coalition Shapley attribution, algebraic inversion of every frozen table, and targeted causal interventions across every head and descriptor dimension.",
        "What came out is a clean split: 147,456 floats are frozen scaffolding that reconstruct losslessly from a 4,061-byte serialized upper bound (~4.06 KB), and roughly three-quarters of character embedding variance still comes from those pre-training descriptors after 400 steps."
      ],
      takeaway: "The core structural findings survived independent zero-import verification, while several Part 2 follow-up claims were corrected or narrowed after a full code and statistical audit.",
      terms: ["descriptors", "factored_embed", "nll", "quantization"]
    },
    architecture: {
      id: "architecture",
      kicker: "Margin Notes · Architecture",
      title: "31 tensors, two layers, and one copy head",
      paragraphs: [
        "Daughter has no 1D tensors at all—every tensor is either 128×128 or 128×384. Five tensors (147,456 floats) are frozen buffers: the 128×384 character descriptor table, three 128×128 log-distance positional curves, and a 128×384 unigram bias matrix with one row tiled 128 times.",
        "The 491,520 trainable weights consist of factored input/output embeddings (projected descriptors plus per-character overrides), two Pre-RMSNorm transformer layers (2 split-key heads + 128 ReLU neurons each), and a split-key Pointer copy head that competes with the 384-character vocabulary inside a single joint softmax.",
        "Use the component bar between the diagram and inspector to click through each part and see its parameter share, spectral spikes, and inter-layer interactions."
      ],
      takeaway: "All five attention heads (four transformer heads plus Pointer) now have experimentally established roles—including L1H1, which stayed unresolved until Phase 2.",
      terms: ["residual_stream", "split_key", "pointer", "rmsnorm", "toeplitz_pos"]
    },
    descriptors: {
      id: "descriptors",
      kicker: "Margin Notes · 128-D Atlas",
      title: "Inverting the frozen descriptor table",
      paragraphs: [
        "Earlier work probed the 128×384 descriptor matrix linearly and checked a few punctuation coordinates ({0, 1, 127}). By solving for the pre-centering column norms, we recovered the exact generative construction of all 128 rows to float32 rounding precision (≤1.19×10⁻⁷).",
        "Rows 0–95 are an exact binary membership matrix (1,245 ones across 383 tokens; only ＊ has zero tags), normalized per character to L2 = 2.0 and row-centered. Rows 96–127 are a 2-decimal Mandarin phonology table (19 rhyme finals with cross-rhyme weights, 8 initial/medial features, 4 tone features, 1 non-Han flag), centered over 377 unique entries, normalized to L2 = 0.5, and globally row-centered.",
        "Tone accuracy is 375/376 against standard pinyin—the lone difference is heteronym 重, encoded as chóng (Tone 2, 'repeat') rather than zhòng ('heavy')."
      ],
      takeaway: "Because 96 binary tags cannot uniquely isolate all 384 characters, 40 groups (99 characters) share identical semantic vectors, and all five major boundaries (~ 。 \\n ？ ！) share identical 128-d descriptors.",
      terms: ["descriptors", "l2_norm", "linguistics_zh", "twin_decollision"]
    },
    "lab-1": {
      id: "lab-1",
      kicker: "Margin Notes · Lab 1",
      title: "What the blueprint carries vs. what training adds",
      paragraphs: [
        "At inference time, removing frozen descriptors degrades NLL by +1.033 nats on generated poems (+0.738 on archival EIM-1 Passages A & B), compared to +0.528 (+0.133 archival) when removing all learned per-character word vectors. Across every Han frequency stratum, removing descriptors hurts 2.25× to 7.44× more than removing word overrides.",
        "On punctuation and boundary tokens, that ratio inverts to 0.31×. Because ~, 。, \\n, ？, and ！ have identical 128-d descriptors, the model has no choice but to rely on learned word vectors to separate them.",
        "Because the 11 non-Han identical-descriptor punctuation/control pairs cannot be separated by descriptors, gradient descent pushes them strongly apart in learned word space (E_word mean cos -0.143; comma and space reach -0.491 in output.word). Across the 38 Han-only twin groups, however, E_word separation is null under vertex permutation (p = 0.133) while U_word shows a weaker negative shift (p = 0.041). Meanwhile, zero-exposure tokens 貓 and 幸 still behave coherently through W_meaning @ D."
      ],
      takeaway: "Inference-time removal measures Step-400 reliance rather than from-scratch trainability, but in the trained checkpoint inherited descriptors do most of the semantic work and learned word vectors break collisions.",
      terms: ["factored_embed", "twin_decollision", "cosine_sim", "counterfactual"]
    },
    "lab-2": {
      id: "lab-2",
      kicker: "Margin Notes · Lab 2",
      title: "Why ablation baseline changes L1H1's sign",
      paragraphs: [
        "Evaluating all 2⁷ = 128 on/off coalitions of Daughter's seven components removes coalition-sampling noise completely. Yet on the exact same 250 generated sequences (2,327 punctuation targets), L1H1 scores +0.176 nats under Zero replacement and -0.053 nats under Global Mean replacement.",
        "Splitting the Shapley average by the number of other active components k resolves where that +0.229-nat gap comes from: when all six other parts are active (k = 6), Zero gives +0.005 and Mean gives -0.023 (a 0.028-nat difference). When all six others are disabled (k = 0), the gap balloons to 0.599 nats.",
        "Because Shapley weights each group size equally, the sparse coalitions k ∈ {0, 1, 2} account for 78.98% of the total disagreement. On external classical poetry, both baselines are negative (-0.106 Zero, -0.274 Mean)."
      ],
      takeaway: "The question 'does L1H1 help punctuation?' does not have a baseline-free answer; most of the apparent sign reversal lives in heavily damaged partial models.",
      terms: ["shapley", "zero_ablation", "mean_ablation", "rmsnorm"]
    },
    "lab-3": {
      id: "lab-3",
      kicker: "Margin Notes · Lab 3",
      title: "Split-key copying in Pointer and clause openings in L1H1",
      paragraphs: [
        "All five attention heads shift the first 64 coordinates of each key by one position. On 500 synthetic repeated motifs, disabling that shift in the Pointer head alone causes 96.9% of repetition collapse (2.57 → 4.50 nats), while disabling it across all four transformer heads barely moves loss (2.54 nats).",
        "Independent checks in daughter-review found a sharp boundary condition: on 4,203 external sequences, disabling Pointer's shift hurts gapped repeats (d ≥ 2, +0.354 nats) but strongly helps immediate adjacent repeats (d = 0, -1.531 nats) because the shift suppresses self-copying.",
        "Separately, Phase 2 Probe 3 resolved L1H1: it puts 68.3% of its QK bilinear energy into the shifted :64 half—more than Pointer (62.7%)—and uses it to predict parallel clause openings (+0.212 nats generated, +0.262 clean S→T classical when unshifted) and line breaks after periods."
      ],
      takeaway: "L1H1's negative punctuation attribution was a consequence of testing a clause-opening and continuation head on punctuation targets.",
      terms: ["split_key", "pointer", "qk_ov", "nll"]
    },
    "lab-4": {
      id: "lab-4",
      kicker: "Margin Notes · Lab 4",
      title: "Conditional L0H0 → L1H0 punctuation coupling, dim 48, and cadence",
      paragraphs: [
        "When L0H0 is mean-ablated on generated poems (Gen-200 / Fresh-200), L1H0's Query shifts, shrinking raw QK score variance and relaxing non-Han preference toward Han (+0.225 / +0.193 C_AV_p, +0.244 / +0.242 C_A_p, +0.022 / +0.024 AUROC). Pure rowwise QK score contraction against fixed -2.5 ln(d) reproduces 64%–69% of C_A_p alongside directional rotation (70%–79%), and removing {0, 1, 127} additively (d0 > d1 >> d127) cuts QK coupling by ~86%. (All-RMSNorm freezing was retired after B_ctrl_xavier exposed a +0.290 spurious random-scale artifact; RMSNorm1-only freezing remains clean.)",
        "Randomizing L1H0 alone inside trained Daughter (H1 control, larger initial damage D_init_p = +0.679) drops recovery from 40.9% to 0.2%. Neutralizing L1H0's positional bias removes the d = 1 spike while preserving boundary-vs-Han QK routing (C_A_p = +0.334). On broad external human poetry, net all-token and AUROC protection disappears.",
        "Probe 4 tested cadence at 0% <unk> on zero-splicing streams with a phase-jittered reference: AUROC lift is positive only for short regular 2–3 char clauses (+0.060 / +0.078) and collapses on 4–7 char clauses (-0.003 to -0.017) AND on irregular spacing matched for punctuation count (-0.001 to -0.006). Meanwhile, dim 48 is an independent input-side trigger (+6.54 pp on 40/40 chars; +10.39 pp on fresh unseen prefixes, #2/91 dims)."
      ],
      takeaway: "At Step 400 (N = 1 checkpoint), L0H0 → L1H0 exhibits conditional short-clause punctuation coupling rather than general self-repair.",
      terms: ["qk_ov", "auroc", "counterfactual", "toeplitz_pos"]
    },
    "lab-5": {
      id: "lab-5",
      kicker: "Margin Notes · Lab 5",
      title: "Cultural controls, AdamW bit-0 rounding, and 250 KB capacity",
      paragraphs: [
        "Testing 24 documented EIM-1 bigrams against 20 ordinary classical Chinese poetry bigrams with frequency-matched random controls yields no group difference (+3.62 vs. +3.55 nats excess lift, Mann–Whitney p = 0.897). Frequent phrases (女兒, 知音, 餘聲) depend on Descriptor × Word × MLP synergy; rare documented motifs (玉花, 姊妹, 藍橋, 價債) are not strongly encoded.",
        "Passive forensics cleared steganography alarms. A universal bit-0 deficit across all 26 trainable matrices (47.61% ones, z = -33.45) is replicated by 20 steps of generic float32 iterative weight decay/updates (46.3%) via IEEE-754 round-to-nearest-even (without uniquely identifying one optimizer). The +0.757 cosine between zero-count 貓 and 幸 in output.word is explained by shared negative softmax drift toward -mean(h_final) (+0.774 / +0.733).",
        "Capacity sweeps show symmetric int4 quantization (~250 KB total) adds +0.0126 nats on Gen-200 (+0.0143 Fresh-200) but +0.0509 nats (4× larger) on Archival EIM-1 Passages A+B."
      ],
      takeaway: "Nothing in the weights points to covert encoding or special cultural memorization beyond ordinary corpus exposure and the pre-training descriptor table.",
      terms: ["excess_lift", "bh_fdr", "ieee_lsb", "adamw", "marchenko_pastur", "quantization"]
    },
    chronology: {
      id: "chronology",
      kicker: "Margin Notes · Chronology",
      title: "From a false-positive security scan to Phase 2",
      paragraphs: [
        "This project began as a local security check on the unpacked Hugging Face checkpoint after a weight scanner flagged a rank-1 bias matrix and positional LSB bias. Checking whether those flags were benign turned into Paper I, five adversarial audits, an independent reproduction in daughter-review, a collaborative replication with Jianing, and finally the six-track provenance and Phase 2 probes.",
        "Each phase lists what failed or had to be narrowed—such as retiring the idiom-drift claim, downgrading L1H1's diversity role, fixing an early off-by-one lag bug, and dropping <unk> density as the explanation for OOD self-repair attenuation."
      ],
      takeaway: "Recording the dead ends alongside the findings makes it clear which conclusions actually survived controls.",
      terms: ["laplace_bias", "shapley", "nonparametric", "bh_fdr"]
    },
    epistemics: {
      id: "epistemics",
      kicker: "Margin Notes · Epistemics",
      title: "Separating settled mechanisms from open questions",
      paragraphs: [
        "Eleven early hypotheses or buggy pipeline results were falsified, corrected, or retired on the left: the security scanner alerts, L1H1 diversity modulation, trainable LSB steganography, the 貓–幸 cultural link, local k0×k127 swaps, <unk>-driven collapse, uniform cultural memorization, All-RMSNorm freezing as standalone proof, line_order_shuffle collapse and <unk>-acts-like-Han bugs, Exp 2.4's 57.7% dynamic pathway and zero-ablation dismissal, and Han-only E_word twin repulsion plus Probe 4D phase collinearity.",
        "Five questions remain genuinely open on the right: why the agents included specific words in dims 48, 94, 44 (債), and 88/89 (貓); blind fluent Chinese linguist review of all 96 provisional tag names; Jianing's matched 20-quadruplet corpus; from-scratch replica training beyond N = 1 Step-400 weights; and per-neuron MLP mapping."
      ],
      takeaway: "Establishing computational behavior at Step 400 does not by itself establish training history or authorial intent.",
      terms: ["bh_fdr", "kurtosis", "linguistics_zh", "counterfactual"]
    },
    analysis: {
      id: "analysis",
      kicker: "Margin Notes · Design Notes",
      title: "What carries over to other small models",
      paragraphs: [
        "Once every piece of Daughter is decoded, six architectural choices stand out as directly relevant to small language models and continual-learning setups—some as patterns worth reusing and others as clear failure modes to avoid.",
        "Three ideas generalize well with minor fixes: factored prior-plus-residual embeddings for low-data and zero-shot vocabulary expansion, per-head split-key attention for single-layer induction in shallow networks, and a joint-softmax copy head to keep rare-entity recall out of slow parametric weights.",
        "Three observations serve as design guardrails: initialize multi-scale positional slopes rather than freezing them (freezing baked in a brittle short-clause reflex), focus plastic/low-rank updates on residual-writing projections rather than input readers, and guard unvisited vocabulary rows against silent negative-softmax drift and weight decay."
      ],
      takeaway: "The central lesson is modularity of speed and prior: inject structure where it buys early specialization, keep horizons learnable, and separate shared attributes from per-item exceptions.",
      terms: ["factored_embed", "split_key", "pointer", "toeplitz_pos", "marchenko_pastur", "adamw"]
    },
    sources: {
      id: "sources",
      kicker: "Margin Notes · Sources",
      title: "Traceable scripts, checksums, and datasets",
      paragraphs: [
        "Every [Source] pill on this page jumps directly to one of the 19 verified entries below, listing the local repository path, sample size or SHA-256 checksum, experimental method, and verification basis.",
        "Numeric charts and tables are synced directly from the verified JSON artifacts across the repository's experiment suites."
      ],
      takeaway: "If you jumped here from a citation pill, click the floating return button at the bottom right to go back to your previous scroll position.",
      terms: ["laplace_bias", "ieee_lsb", "nonparametric"]
    }
  };

  var WALKTHROUGH_SECTIONS = [
    {
      id: "wt-big-picture",
      num: "01",
      kicker: "Overview",
      title: "What Daughter is, and why we could take it apart",
      techTarget: "overview",
      lead: "Daughter is a 638,976-parameter Traditional Chinese character model trained by OpenAI's EIM-1 agents on roughly 163 KB of their own poetry. About a quarter of its stored numbers are frozen tables built before training started.",
      paragraphs: [
        "This started as a routine check on a Hugging Face checkpoint after a local weight scanner flagged two anomalies: a 128×384 bias matrix where every row was identical, and a strong bit-0 bias in three positional matrices. Unpacking the weights directly from OpenAI's browser sampler HTML confirmed zero bit differences across all 638,976 float32 values, and both flags turned out to be ordinary architecture choices (tiled log word counts and -100,000 causal masks).",
        "Because the model has only two layers, four attention heads, two 128-neuron MLPs, and one copy ('Pointer') head, we could run analyses that are too expensive on large models. We evaluated all 128 on/off combinations of its seven components without sampling error, inverted every frozen table back to its exact generating rules, and tested every major anomaly with targeted interventions.",
        "The broad finding is straightforward: Daughter is heavily scaffolded. Its 147,456 frozen values reconstruct losslessly from a 4,061-byte serialized payload (~4.06 KB upper bound, ~5 KB with decoder), and even after 400 steps of training, roughly three-quarters of its embedding variance still comes from those pre-training descriptors rather than from per-character learned weights."
      ],
      visualMethod: "renderPlainArchitectureCartoon",
      visualTitle: "How Daughter computes a next-character distribution",
      visualCaption: "Each character combines a learned projection of its frozen descriptor with a per-character override, passes through two layers of split-key attention and ReLU MLPs, and finishes in a joint softmax over the 384-character vocabulary and the Pointer copy head.",
      highlights: [
        { label: "Descriptor Variance Share", value: "78.2% / 74.7%", note: "input / output embedding squared norm coming from frozen descriptors" },
        { label: "Frozen Buffer Upper Bound", value: "4.06 KB", note: "exact disk round-trip reconstruction of 590 KB frozen floats (145.2×)" },
        { label: "int4 Payload Size", value: "~250 KB", note: "+0.0126 nats Gen-200 (+0.0143 Fresh-200), +0.0509 Archival EIM-1 A+B" }
      ],
      sourceIds: ["src_openai_eim1", "src_track_a"]
    },
    {
      id: "wt-cheat-sheet",
      num: "02",
      kicker: "Frozen Tables",
      title: "Decoding all 128 dimensions of the descriptor table",
      techTarget: "descriptors",
      lead: "Two of the frozen tables (bias and position.{0,1,2}) had simple formulas. The third—a 128×384 character descriptor table—turned out to be an exact two-part hand-tagged ontology and phonetics lookup, not a pretrained embedding.",
      paragraphs: [
        "By solving for the pre-centering column lengths, we inverted all 49,152 floats in descriptors to float32 rounding precision (maximum error 1.19×10⁻⁷ on rows 0–95 and 5.96×10⁻⁸ on rows 96–127). Rows 0–95 are an exact yes/no binary table across 96 semantic and grammatical categories—pronouns, kinship, seasons, time, sound, writing, garments, weather, commerce, quantifiers, and classical vs. spoken particles—with each character's tag vector normalized to L2 = 2.0 and row-centered. Only the unknown token ＊ has zero tags.",
        "Rows 96–127 encode Mandarin phonology and punctuation using 25 two-decimal constants: 19 rhyme finals (with explicit cross-rhyme weights such as 0.62 between -eng and -ing, and 0.50 between -eng and -ong), 8 initial and glide features, 4 tone features, and 1 non-Han flag. These 32 rows were centered over 377 unique entries (376 Han characters plus one shared non-Han prototype), normalized to L2 = 0.5, replicated across all 8 non-Han tokens, and globally row-centered.",
        "Against annotated Mandarin pinyin, the tone encoding matches 375 of 376 Han characters exactly. The sole discrepancy is the heteronym 重, which the agents encoded as Tone 2 chóng ('again/repeat', matching its tag in dim 68) rather than Tone 4 zhòng ('heavy'). Because Block 2 has norm 0.5 versus 2.0 for Block 1 (a 1:16 variance ratio), Daughter uses phonetics mostly for line-final lexical disambiguation (+0.113 nats line-final vs. +0.045 mid-line) and barely shifts consecutive-line rhyme mass (-0.30 pp)."
      ],
      visualMethod: "renderPlainSizeShrink",
      visualTitle: "Raw checkpoint storage vs. lossless symbolic size and 4-bit quantization",
      visualCaption: "Bars are drawn proportionally relative to the full 2.56 MB checkpoint. Raw parameter count, lossless compressibility, and functional precision measure different things and diverge sharply here.",
      highlights: [
        { label: "Block 1 (dims 0..95)", value: "96 binary tags", note: "1,245 exact 0/1 memberships, zero fractional weights, col L2 = 2.0" },
        { label: "Mandarin Tone Match", value: "375 / 376", note: "sole exception is heteronym 重 encoded as chóng (Tone 2)" },
        { label: "Identical Descriptor Twins", value: "40 groups", note: "99 chars share identical semantic tags; 5 boundary marks share all 128 dims" }
      ],
      sourceIds: ["src_track_a", "src_track_b", "src_track_f"]
    },
    {
      id: "wt-blueprint-vs-learning",
      num: "03",
      kicker: "Inherited vs. Acquired",
      title: "How training splits work between frozen descriptors and learned word vectors",
      techTarget: "lab-1",
      lead: "Every character vector is the sum of a projected frozen descriptor and a learned per-character override. On Chinese content words, the frozen descriptors carry most of the load; on punctuation and colliding twins, learned overrides take over.",
      paragraphs: [
        "Across all five Han frequency tiers on 200 held-out generated poems, removing frozen descriptors at inference time costs 2.25× to 7.44× more NLL than removing all learned word overrides (+1.033 vs. +0.528 nats overall; +0.738 vs. +0.133 on archival EIM-1 Passages A & B). In 7 high-span counterfactual swap prompts with the Pointer enabled, descriptors and learned word vectors are roughly balanced (46.3% vs. 37.2% mean log-odds share; earlier 60.3% vs. 22.7% figures were skewed by a degenerate <unk> outlier with Pointer disabled). Keep in mind that inference-time removal tests reliance in the Step-400 checkpoint, not how well a model would train from scratch without descriptors.",
        "On punctuation and boundary tokens, the pattern reverses: removing learned word overrides costs 3.2× more than removing descriptors (+0.968 vs. +0.301 nats). The reason is structural: all five major boundary symbols (~, 。, \\n, ？, ！) have 100% identical 128-d descriptors, and comma (，) and space (␣) also have identical 128-d descriptors. Without learned word overrides, Daughter cannot tell them apart.",
        "Looking closely at twin separation reveals an important split: those 11 non-Han punctuation/control twin pairs are pushed strongly apart in learned word space (E_word mean cos -0.143; comma and space reach -0.491 in output.word), whereas across the 38 Han-only semantic twin groups (90 pairs), E_word separation is null under vertex permutation (mean -0.014, p = 0.133) and U_word shows only a weaker negative shift (p = 0.041). Separately, Phase 2 Probe 1 settled dim 48 (22 Han chars, zero punctuation): toggling dim 48 on locally raises punctuation probability by +6.54 pp on 40/40 characters (char-clustered p = 1.8×10⁻¹²), and by +10.39 pp on 4 brand-new prefixes (#2 of 91 dims behind dim 69, BH-FDR q = 5.5×10⁻¹¹)."
      ],
      visualMethod: "renderPlainWhoDoesWhat",
      visualTitle: "Inference-time ablation damage by token type, and the dim 48 local punctuation edit",
      visualCaption: "Left: Descriptors dominate across both rare and frequent Chinese characters, while learned word overrides dominate boundary punctuation. Right: Adding or removing dim 48 locally shifts punctuation probability cleanly across 40/40 characters.",
      highlights: [
        { label: "Han Word Tiers", value: "2.25× – 7.44×", note: "larger ΔNLL removing descriptors than removing word overrides" },
        { label: "Non-Han Twins (，–␣)", value: "cos = -0.491", note: "punctuation twins repelled strongly; Han-only E_word is null (p = 0.133)" },
        { label: "dim 48 Local Edit", value: "+6.54 / +10.39 pp", note: "40/40 chars (original) & fresh unseen prefixes (#2/91 dims, q = 5.5e-11)" }
      ],
      sourceIds: ["src_track_c", "src_probe1_dim48"]
    },
    {
      id: "wt-heads-and-copying",
      num: "04",
      kicker: "Attribution & Attention Heads",
      title: "128-coalition sensitivity, Pointer copying, and what L1H1 actually does",
      techTarget: "lab-3",
      lead: "Evaluating all 128 on/off combinations of Daughter's seven components showed how sharply attribution depends on baseline choice, isolated single-layer copying to the Pointer head, and—after a follow-up stratification—identified L1H1's real role.",
      paragraphs: [
        "On 250 fixed generated sequences (2,327 punctuation targets), the exact Shapley value of attention head L1H1 flips sign depending on what replaces disabled parts: +0.176 nats under Zero replacement versus -0.053 nats under Global Mean replacement (paired difference +0.229, 95% CI [+0.224, +0.234]). Grouping the 64 marginal differences by the number of other active components k shows that 78.98% of that disagreement comes from sparse coalitions with k ≤ 2 active other parts; when all six other parts are intact (k = 6), the gap shrinks to 0.028 nats (+0.005 vs. -0.023). On 400 external human poems, both baselines are negative (-0.106 Zero, -0.274 Mean).",
        "Daughter shifts the first half of every attention key by one character so a single layer can match 'A B ... A → B'. On 500 synthetic repeated motifs, turning off that shift in the Pointer head alone accounts for 96.9% of repetition collapse (2.57 → 4.50 nats), whereas turning it off in all four transformer heads leaves repetition intact (2.54 nats). On 4,203 external sequences, however, disabling Pointer's shift hurts gapped repeats (d ≥ 2, +0.354 nats) while strongly helping immediate adjacent repeats (d = 0, -1.531 nats) by removing self-copy suppression.",
        "L1H1 remained puzzling for months: our early 'diversity head' guess did not survive Mean ablation (p > 0.25), yet Track E showed L1H1 puts 68.3% of its QK bilinear energy into the shifted :64 half—more than Pointer (62.7%). Stratifying L1H1 across eight token classes in Phase 2 resolved it: disabling L1H1's split-key shift alone damages non-repeat clause openings right after punctuation by +0.212 nats on generated text and +0.262 nats on clean shuffled S→T classical poetry, and top-helped examples copy structural line breaks (。→ \\n) while suppressing premature punctuation. L1H1 only looked negative because we were scoring a clause-opening head on punctuation targets."
      ],
      visualMethod: null,
      highlights: [
        { label: "L1H1 Sign-Flip Source", value: "78.98%", note: "of Zero-minus-Mean Shapley gap comes from sparse coalitions (k ≤ 2)" },
        { label: "Pointer Shift Collapse", value: "96.9%", note: "of synthetic motif loss (4.89×–6.59× counterbalanced lift; -1.531 at d = 0)" },
        { label: "L1H1 Clause Openings", value: "+0.262 nats", note: "clean S→T classical clause-opening damage when L1H1's shift is disabled" }
      ],
      sourceIds: ["src_paper1", "src_daughter_review", "src_probe3_l1h1"]
    },
    {
      id: "wt-self-repair-meter",
      num: "05",
      kicker: "Punctuation Coupling & Cadence",
      title: "Why L0H0 → L1H0 punctuation coupling works in-distribution and breaks on Tang cadence",
      techTarget: "lab-4",
      lead: "When short-memory head L0H0 is mean-ablated on generated poems, L1H0's Query shifts and recovers punctuation discrimination. On external classical poetry, net protection disappears—and controlled cadence tests show the coupling depends on short regular 2–3 character rhythm, not unknown words.",
      paragraphs: [
        "On 200 reused generated poems and 200 fresh unseen poems (seed 992026), letting L1H0 react freely after L0H0 position-mean ablation improves punctuation NLL by +0.225 / +0.193 nats (C_A_p = +0.244 / +0.242, C_V_p = -0.000 / -0.030) and lifts binary punctuation AUROC by +0.022 / +0.024. Pre-softmax decomposition shows this looks more like passive relaxation toward the non-punctuation operating point than active Han-seeking: intact L1H0 prefers non-Han (-1.504), and ablating L0H0 contracts QK score std by 31.9%, relaxing the gap halfway toward zero (-0.633). Pure rowwise scale contraction against fixed -2.5 ln(d) reproduces 64%–69% of C_A_p alongside directional rotation (70%–79%). Trained L1H0 weights are still strictly required at Step 400: randomizing L1H0 alone inside trained Daughter (H1 control, larger initial damage D_init_p = +0.679) drops recovery from 40.9% to 0.2%.",
        "On 400 external classical poems (~40%–53% <unk>), net all-token and AUROC protection vanishes under Pos-Mean (+0.0002 all-token, 0.000 AUROC) and turns negative under Replacement (-0.0092), though on 91 rare zero-OOV 16-char human spans (1.57% of parents), a strict parent-disjoint split shows a small, borderline AUROC lift (+0.0141 [-0.0018, +0.0297]). Meanwhile, injecting 40%–100% synthetic <unk> into generated poems leaves AUROC lift positive (+0.006 to +0.033), and a clean disjoint repetition split shows high-rep (+0.022) and low-rep (+0.021) behave almost identically.",
        "Probe 4 tested cadence directly at 0% <unk> on zero-splicing within-poem streams with a phase-jittered reference (avoiding fixed-index collinearity): AUROC lift stays positive on short regular 2- and 3-char clauses (+0.060 / +0.078) and flips negative on 4-, 5-, and 7-char clauses (-0.003 / -0.016 / -0.017) even though L1H0's d = 1 attention still jumps +8.5 pp at 5-char. Crucially, irregular spacing matched for the exact same punctuation count gives -0.001 to -0.006 at every density—showing the coupling depends on short regular cadence rather than raw punctuation density."
      ],
      visualMethod: "renderPlainMeterStory",
      visualTitle: "Clause-length surgery at 0% <unk> (phase-jittered ref) vs. synthetic <unk> controls",
      visualCaption: "Re-punctuating 100% in-vocabulary Daughter text to 5- or 7-char Tang clauses turns AUROC lift negative under both gen_ref and phase-jittered ref, whereas 40%–100% <unk> injection leaves coupling positive.",
      highlights: [
        { label: "2–3 Char Regular (0% OOV)", value: "+0.060 / +0.078", note: "AUROC lift under phase-jittered ref (within-poem, zero splicing)" },
        { label: "5–7 Char Tang / Irregular", value: "-0.016 / -0.017", note: "negative on 5/7-char AND irregular spacing (-0.001 to -0.006)" },
        { label: "Scale Contraction / H1", value: "64%–69% / 0.2%", note: "pure rowwise std contraction share of C_A_p; H1 random L1H0 recovery" }
      ],
      sourceIds: ["src_self_repair", "src_init_priors", "src_final_mech", "src_probe4_meter"]
    },
    {
      id: "wt-culture-and-forensics",
      num: "06",
      kicker: "Controls & Forensics",
      title: "Cultural associations, zero-count fossils, and resolving two statistical alarms",
      techTarget: "lab-5",
      lead: "Testing cultural motifs against classical controls and running a passive bit-level audit across all 31 tensors ruled out steganography and uniform cultural memorization, while turning up two useful artifacts of softmax and float32 optimization.",
      paragraphs: [
        "Across 24 documented EIM-1 bigrams (including 女兒, 花兒, 玉花, 餘聲, 知音, 姊妹, 價債, 藍橋) versus 20 ordinary classical poetry bigrams (春風, 明月, 白雪, 花落), mean excess log-lift over frequency-matched random targets is statistically indistinguishable (+3.623 vs. +3.553 nats, Mann–Whitney p = 0.897; 15/24 vs. 13/20 surviving BH-FDR q < 0.05). High-frequency EIM-1 terms (女兒, 女兒紅, 知音, 名字, and 餘聲—strongly preferred over standard 餘生) are strongly encoded through Descriptor × Word × MLP synergy, while low-frequency documented motifs (玉花, 姊妹, 價債, 藍橋) are not. Memory/continuity word cohesion (記忘憶念留歸離別餘永) sits entirely in the frozen descriptors (p = 0.001) and is absent from learned word vectors (p > 0.63).",
        "Under Laplace +1 frequency reconstruction, exactly two tokens—貓 ('cat') and 幸 ('fortune')—have zero raw training occurrences, yet received full hand-tagged descriptors. Purely through W_meaning @ D, Daughter still generates coherent zero-shot continuations for 貓 (locatives 上/中/裡 after ~貓, and 貓兒 'kitty' after ~家裡的貓, both disappearing when 貓's descriptor is ablated). Their striking +0.757 cosine in output.word turned out not to be a cultural link: because neither token was ever a positive target, softmax negative gradients pushed both along -mean(h_final) (cos = +0.774 and +0.733). Meanwhile, their untouched input.word columns preserve Daughter's decayed initialization scale (std = 0.01827).",
        "Finally, a passive IEEE-754 bit-plane scan flagged all 26 trainable tensors for a bit-0 LSB deficit (47.61% ones, z = -33.45, p < 10⁻²⁴⁰) while bits 1–16 sat at 50.0%. Running 20 steps of standard float32 iterative weight decay/updates (e.g., PyTorch AdamW) on random Gaussian weights reproduced the exact bias (46.3% bit-0, 50.0% bit-1): it is IEEE-754 round-to-nearest-even breaking half-ULP ties toward 0 (ruling out steganography, though not uniquely identifying one optimizer). No tensor contains NaNs, Infs, subnormals, heavy tails (|kurtosis| ≤ 0.22), or dead MLP neurons (0/256)."
      ],
      visualMethod: null,
      highlights: [
        { label: "EIM-1 vs. Classical Bigrams", value: "p = 0.897", note: "+3.62 vs. +3.55 nats excess lift; no overall EIM-1 advantage" },
        { label: "Float32 Bit-0 Control", value: "47.6% vs. 46.3%", note: "generic float32 iterative decay/updates reproduce the z = -33.45 LSB deficit" },
        { label: "貓–幸 Drift Check", value: "cos +0.77 / +0.73", note: "both output.word vectors align with -mean(h_final), not a hidden link" }
      ],
      sourceIds: ["src_track_d", "src_track_e", "src_probe2_quirky"]
    },
    {
      id: "wt-honest-limits",
      num: "07",
      kicker: "Open Questions",
      title: "What remains unresolved and what would settle it",
      techTarget: "epistemics",
      lead: "Even in a 639K-parameter model with every frozen buffer decoded, five concrete questions cannot be settled from a single Step-400 checkpoint alone.",
      paragraphs: [
        "First, four idiosyncratic ontology choices remain open as historical or linguistic questions: why those exact 22 characters form dim 48, why 債 ('debt') was placed in dim 44 alongside warmth/wine/joy (a tag Daughter genuinely computes with—removing it cuts P(債) by 51%–82% after wine/joy cues and raises it 1.82× after 還), why dim 94 groups 10 core lyric words, and why zero-count 貓 and 幸 remained in the 384-character vocabulary. Distinguishing classical literary convention (such as Du Fu's 酒債 'wine debt') from EIM-1-specific quirks requires a blinded review by a fluent Chinese linguist or the original agent logs.",
        "Second, we do not have Jianing's 96 archived 64-character sequences or 20 matched quadruplets (EIM-1 / Daughter / Tang / Modern), which are needed to separate modern Chinese and broader EIM-1 prose from Tang verse under a single matched protocol.",
        "Third, we have only one checkpoint (Step 400) and no training runs without descriptors. Inference-time ablations tell us how Step-400 Daughter relies on its frozen tables, not how much sample efficiency those tables bought over 400 steps of training. Training architecture-matched replicas from scratch with and without descriptors (~15 minutes on one GPU) and mapping Daughter's 256 individual MLP neurons are the cleanest next experiments."
      ],
      visualMethod: null,
      highlights: [
        { label: "Retired / Corrected", value: "11 items", note: "including All-RMS-Frozen proof, line_order_shuffle & <unk> bugs, Exp 2.4 57.7%, Han E_word twins" },
        { label: "Open Items", value: "5 tracked", note: "blind Chinese linguist review, Jianing quadruplets, from-scratch replicas, MLP map, Y-side swaps" },
        { label: "Scope Boundary", value: "Step 400 (N = 1)", note: "conditional coupling established on one checkpoint; training history & intent remain open" }
      ],
      sourceIds: ["src_audit_ledger", "src_track_f", "src_probe2_quirky"]
    },
    {
      id: "wt-design-notes",
      num: "08",
      kicker: "Design Takeaways",
      title: "What Daughter's architecture suggests for other small models",
      techTarget: "analysis",
      lead: "Daughter was engineered for one tiny 163 KB poetry corpus, not as a general blueprint. Still, watching which architectural choices held up—and which ones snapped out of distribution—points to six concrete design notes for small language models built with plasticity or scaling in mind.",
      paragraphs: [
        "First, factored embeddings (a learned map of structured token attributes plus a trainable per-token residual) work remarkably well in the low-data regime. In Daughter, the projected attributes still supply 78.2% of input and 74.7% of output embedding variance after 400 steps, let zero-exposure tokens like 貓 behave grammatically zero-shot, and leave the per-token residual free to de-collide overlapping tokens (pushing identical-descriptor twins like ， and ␣ apart to cosine -0.491). For a general small model, you do not need hand-tagged ontologies: compositional subword, morphological, or distilled teacher priors paired with a trainable per-token residual give the same low-data floor and zero-shot vocabulary expansion. Just fix Daughter's variance imbalance—her phonological block had 1/16 the squared norm of her semantic block and barely received gradient—by normalizing feature blocks and adding learned per-block gates.",
        "Second, split-key attention and a joint-softmax Pointer head are high-leverage depth savers. Shifting half of each key by one position gave Daughter single-layer induction in Pointer (96.9% of synthetic repetition collapse when disabled) and parallel clause-opening alignment in L1H1 (+0.262 nats clean S→T classical when unshifted), while the joint-softmax Pointer kept rare-token copy probability flat (1.44%–1.74%) even as vocabulary probability fell 7×–42×. The catch is that shifting every head uniformly hurts immediate adjacent repeats (d = 0, -1.531 nats) and steals half the current-token key width from local heads. Selective per-head or gated key shifts keep the induction win without the d = 0 penalty, and the same joint-softmax copy mechanism extends cleanly to an external episodic or fast-weight key-value bank.",
        "Third, Daughter offers three sharp guardrails for plasticity and continual learning. (1) Initialize multi-scale log-decay positional curves, but never freeze them: locking L0H0 and L1H0 to -2.5 ln d created fast step-0 specialization at the cost of a brittle short-clause reflex that turns negative on 5- and 7-character Tang cadence (phase-jittered AUROC -0.016 / -0.017 at 0% <unk>). (2) Target plastic or low-rank updates at residual-stream writers: Marchenko–Pastur forensics showed output-side writers (*.o, *.second, output.*) pack 82%–93% of their energy into 30–39 spectral spikes while input readers stay 63%–80% bulk, suggesting slow shared input maps paired with faster plastic output projections. (3) Guard unvisited vocabulary rows: under standard cross-entropy plus weight decay, zero-count tokens silently drift together toward -mean(h_final) in the unembedding matrix (+0.774 / +0.733) while their input embeddings decay—something any continual-learning loop should mask or regularize."
      ],
      visualMethod: null,
      highlights: [
        { label: "Keep & Adapt", value: "Factored + Copy", note: "prior + residual embeddings, selective split-key heads, joint-softmax memory" },
        { label: "Init, Don't Freeze", value: "Pos Slopes & Bias", note: "multi-scale log-decay gives fast startup, but frozen slopes break OOD meter" },
        { label: "Plasticity Target", value: "82%–93% Spikes", note: "residual writers (*.o, *.second, output.*) hold coherent low-rank structure" }
      ],
      sourceIds: ["src_track_c", "src_track_e", "src_track_f", "src_probe3_l1h1", "src_probe4_meter"]
    }
  ];

  var DESIGN_ANALYSIS = {
    cards: [
      {
        id: "factored-embeddings",
        num: "01",
        title: "Factored Embeddings (Structured Prior + Per-Token Residual)",
        verdict: "Keep & adapt",
        tone: "teal",
        what_daughter_did: "Defined each token's input and output vector as W_meaning @ D + W_word: a learned linear projection of a frozen 128-d attribute table added to a trainable per-character override.",
        what_we_measured: "Projected priors still account for 78.2% of input and 74.7% of output variance after 400 steps; removing them costs 2.25×–7.44× more NLL than removing W_word across all Han tiers (+1.033 vs. +0.528 nats overall). Zero-count 貓 behaves grammatically zero-shot through W_meaning @ D, while W_word scales with log frequency (ρ = +0.646) and strongly repels identical-descriptor punctuation twins (non-Han E_word -0.143; ，–␣ = -0.491 in U_word; Han-only E_word is null at p = 0.133).",
        how_to_apply: "In small or continually expanding models, replace hand-tagged tables with compositional priors (morphemes, subword bags, phonetic/structural features, or frozen embeddings distilled from a larger teacher) plus a trainable per-token residual. New or rare tokens inherit reasonable behavior on step 0 without overwriting shared geometry.",
        caveat: "Fix Daughter's variance imbalance: Block 2 phonology had L2 = 0.5 vs. Block 1's 2.0 (a 1:16 variance ratio), starving phonology of gradient (+0.041 vs. +0.913 nats). Normalize feature blocks and add learned per-block scalar gates.",
        source_ids: ["src_track_a", "src_track_b", "src_track_c"]
      },
      {
        id: "selective-split-key",
        num: "02",
        title: "Split-Key Attention for Single-Layer Induction",
        verdict: "Adapt selectively",
        tone: "teal",
        what_daughter_did: "Concatenated the first half of the previous token's key with the second half of the current token's key (k_t = [k_{t-1}[:d/2], k_t[d/2:]]) uniformly across all five attention heads.",
        what_we_measured: "Bought single-layer induction in a 2-layer model: disabling Pointer's shift causes 96.9% of synthetic motif repetition collapse (2.57 → 4.50 nats), and L1H1 places 68.3% of its QK bilinear energy in the shifted half to align clause openings (+0.212 nats generated, +0.262 clean S→T classical when unshifted). However, on 4,203 external sequences, Pointer's shift hurts immediate adjacent repeats (d = 0, -1.531 nats when disabled).",
        how_to_apply: "Standard transformers need at least two layers to build an induction circuit (A B ... A → B). In shallow SLMs (2–6 layers) where depth is expensive, a 1-step key lag or lightweight causal conv on keys provides direct bigram/motif matching inside a single layer.",
        caveat: "Do not shift every head uniformly. Short-range heads (L0H0, L0H1) put under half their energy in [:64] while sacrificing half their current-token key width, and uniform shifting penalizes d = 0 repeats. Apply key shifting only to designated wide/copy heads or gate it per head.",
        source_ids: ["src_paper1", "src_daughter_review", "src_probe3_l1h1"]
      },
      {
        id: "joint-softmax-copy",
        num: "03",
        title: "Joint-Softmax Pointer Head as Working Memory",
        verdict: "Keep & extend",
        tone: "teal",
        what_daughter_did: "Concatenated a single output-stage attention head's context logits with the 384 vocabulary logits inside one joint softmax, scattering copy probability directly onto each attended token's ID.",
        what_we_measured: "On external Chinese poetry, Pointer maintains a flat absolute copy probability (1.44%–1.74%) across common, medium, and rare words even as vocabulary probability drops 7×–42× on rare tokens (14.74× rare copy/vocab ratio), and carries 99.6% of repeated-structure recall on ~她學我也 → 學.",
        how_to_apply: "Offloading exact symbol, name, and motif recall to a joint-softmax copy head frees small d_model weights from memorizing session-specific details. The same formulation extends naturally beyond the prompt window to an external episodic or fast-weight key-value memory bank competing inside the same softmax.",
        caveat: "Monitor calibration as memory bank size grows: raw attention logits over thousands of external slots can swamp vocabulary logits without length-aware temperature scaling or a learned copy-vs-vocab offset.",
        source_ids: ["src_paper1", "src_track_c", "src_track_d"]
      },
      {
        id: "learnable-priors",
        num: "04",
        title: "Multi-Scale Log-Decay Slopes & Unigram Priors",
        verdict: "Init only, don't freeze",
        tone: "amber",
        what_daughter_did: "Froze three Toeplitz log-distance curves (-2.5 ln d, -0.7 ln d, +0.7 - 0.45 ln d; 28 bytes of formulas) and a corpus log-frequency unigram bias (489 bytes symbolic) throughout training.",
        what_we_measured: "Gave instant step-0 head specialization and saved +0.924 nats in-distribution from the unigram bias alone. Out of distribution, both froze in brittle assumptions: Probe 4 showed that locking L0H0/L1H0 to -2.5 ln d baked in a short-clause reflex that lifts AUROC on regular 2–3 char clauses (+0.060 / +0.078 phase-jittered ref at 0% <unk>) but flips negative on 5- and 7-char Tang meter (-0.016 / -0.017) and irregular spacing (-0.001 to -0.006).",
        how_to_apply: "Initialize attention heads with heterogeneous multi-scale log-decay slopes so short, medium, and long horizons separate immediately on small budgets, and keep domain frequency priors modular so they can be swapped or annealed when the domain shifts.",
        caveat: "Make positional slopes trainable (e.g., softplus-parameterized per head) after warm-up so heads can widen or tighten their horizon when exposed to longer phrasing, code blocks, or new structural rhythms.",
        source_ids: ["src_track_a", "src_track_c", "src_probe4_meter"]
      },
      {
        id: "plasticity-writers",
        num: "05",
        title: "Targeting Plastic & Low-Rank Updates to Residual Writers",
        verdict: "Target plasticity here",
        tone: "indigo",
        what_daughter_did: "Paired parameter-free Pre-RMSNorm with 128-unit ReLU MLPs across two 128-wide residual blocks (491,520 trainable floats total).",
        what_we_measured: "Marchenko–Pastur spectral analysis revealed a sharp structural asymmetry: residual-writing and readout matrices (*.o, *.second, output.*) concentrate 82.3%–92.7% of Frobenius energy into 30–39 spectral spikes above the random bulk, whereas input-side readers (input.meaning, layers.*.first, *.v) retain 63%–80% bulk energy. Parameter-free Pre-RMSNorm + ReLU kept 0/256 dead neurons, activations use ~38% (49/128) of residual width (PR 8.3 → 18.1), and symmetric int4 weights (~250 KB) add +0.0126 nats on Gen-200 (+0.0143 Fresh-200) and +0.0509 on Archival A+B.",
        how_to_apply: "For dual-speed architectures (slow consolidated base + fast plastic adapters, LoRA, or test-time adaptation), concentrate plastic capacity on output residual writers (W_O, MLP down-projection W_2, copy/readout heads, and per-token residuals) while keeping shared input feature projections slow and stable.",
        caveat: "Daughter was trained for only 400 steps on 163 KB. Verify whether this input-bulk vs. output-spike asymmetry holds at larger scales and longer training horizons before hard-coding frozen input maps.",
        source_ids: ["src_track_e", "src_track_f"]
      },
      {
        id: "unvisited-drift",
        num: "06",
        title: "Protecting Rare & Continual-Learning Tokens from Softmax Drift",
        verdict: "Guard against this",
        tone: "rose",
        what_daughter_did: "Trained standard cross-entropy with AdamW decoupled weight decay over a fixed 384-token vocabulary containing two zero-occurrence tokens (貓 and 幸).",
        what_we_measured: "Without ever appearing as positive targets, both tokens received steady negative softmax gradients (-p_j · h_final), pulling their output.word rows into alignment with -mean(h_final) (cos = +0.774 and +0.733) and creating a spurious +0.757 cosine with each other. Meanwhile, decoupled weight decay shrank their untouched input.word columns (std = 0.01827, bit-0 = 42%–44%).",
        how_to_apply: "In continual learning or narrow-domain fine-tuning, any token absent from the current phase experiences the exact same silent collapse: its unembedding drifts toward the negative mean hidden state while its input vector decays toward zero.",
        caveat: "Factored unembeddings soften the damage because W_meaning @ D stays updated through shared attributes, but explicit training guards are cleaner: mask decoupled weight decay on unvisited rows and freeze or regularize unvisited unembedding rows during short adaptation windows.",
        source_ids: ["src_track_e", "src_probe2_quirky"]
      }
    ],
    summary_rows: [
      {
        mechanism: "Factored embeddings (prior + residual)",
        status: "Keep & adapt",
        tone: "teal",
        evidence: "78.2%/74.7% variance; zero-shot 貓; twin repulsion (-0.491)",
        recommendation: "Use compositional/distilled priors + learned per-block gates to fix Block 2's 1:16 norm starvation."
      },
      {
        mechanism: "Split-key shifted attention",
        status: "Adapt selectively",
        tone: "teal",
        evidence: "96.9% Pointer induction; L1H1 +0.262 clean S→T classical openings; hurts d=0 (-1.531)",
        recommendation: "Enable per-head or gated shifts on wide/copy heads; leave local heads unshifted."
      },
      {
        mechanism: "Joint-softmax Pointer copy head",
        status: "Keep & extend",
        tone: "teal",
        evidence: "Flat 1.44%–1.74% copy mass; 14.74× rare copy/vocab ratio",
        recommendation: "Separate working memory from slow weights; extendable to external episodic KV banks."
      },
      {
        mechanism: "Frozen multi-scale positional curves & bias",
        status: "Init only, don't freeze",
        tone: "amber",
        evidence: "Instant head roles & +0.924 nats ID, but Tang meter & irregular spacing flip AUROC negative",
        recommendation: "Initialize from multi-scale log-decay, then keep slopes trainable and unigram biases swappable."
      },
      {
        mechanism: "Residual-writer spectral concentration",
        status: "Target plasticity here",
        tone: "indigo",
        evidence: "82%–93% spike energy in *.o / *.second / output.* vs. 63%–80% bulk in inputs",
        recommendation: "Place fast adapters / low-rank plastic updates on residual writers; keep input readers slow."
      },
      {
        mechanism: "Unvisited-token softmax & AdamW drift",
        status: "Guard against this",
        tone: "rose",
        evidence: "Zero-count 貓/幸 align +0.77/+0.73 with -mean(h_final); input.word decays",
        recommendation: "Mask weight decay and regularize/freeze unvisited unembedding rows during continual adaptation."
      }
    ]
  };

  global.DAUGHTER_COMPANION = {
    glossary: GLOSSARY,
    chapter_summaries: CHAPTER_SUMMARIES,
    walkthrough_sections: WALKTHROUGH_SECTIONS,
    design_analysis: DESIGN_ANALYSIS
  };
})(window);
