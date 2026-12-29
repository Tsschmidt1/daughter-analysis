# Executive Summary: Information Provenance & Computational Archaeology in *Daughter*

## The Central Question

**Daughter** is a `638,976`-parameter (`491,520` trainable + `147,456` frozen) Traditional Chinese character-level poetry model built and trained by OpenAI's autonomous EIM-1 agents on ~`163 KB` of their own off-task poetry. This investigation asks:

> **What information did the EIM-1 agents explicitly encode before training, what did Daughter acquire through gradient learning, and what remains unexplained?**

We preserve all existing research repositories untouched and conduct a reproducible, six-track computational archaeology pass in [`provenance_archaeology/`](.) with full machine-readable outputs, SVG visualizations, statistical controls, and an explicit 0–6 evidentiary scale.

---

## Six Headline Findings

### 1. All `147,456` Frozen Floats Are Now 100% Decoded — Reconstructible from `3.99 KB` (`147.9×` Compression)
Prior work decoded `bias` (128× row-tiled log corpus frequencies matching OpenAI's `1,689 excerpts / 163 KB` header under Laplace `+1`) and `position.{0,1,2}` (three exact logarithmic distance curves + `-100000` causal mask). **Here, we algebraically invert and decode the final frozen tensor—the `128 × 384` `descriptors` table—to floating-point machine precision (`≤ 1.19 × 10⁻⁷`):**
- **Block 1 (`dims 0..95`, Semantic/Grammatical Ontology):** An **exact sparse binary tag matrix** $B \in \{0, 1\}^{96 \times 384}$ (`1,219` memberships, `0` non-binary entries), L2-normalized to **exact norm `2.0`** per character (except `<unk>` `＊`, which is all-zero), and row-centered (`max_abs_err = 1.19e-7`).
- **Block 2 (`dims 96..127`, Mandarin Phonology, Tones & Non-Han Flag):** An **exact 2-decimal phonological table** (`19` rhyme finals with cross-rhyme weights `0.10–0.62`, `8` initial/medial features, `4` Mandarin tone features matching pinyin on **`375 / 376`** characters—with the sole difference being heteronym `重` encoded as `chóng` Tone 2 "repeat"—and `1` non-Han flag), centered over **`377` unique entries** (`376` Han + `1` shared special prototype), L2-normalized to **exact norm `0.5`**, replicated across all `8` non-Han tokens, and globally row-centered (`max_abs_err = 5.96e-8`).
- Together, all `589,824` bytes of frozen buffers compress losslessly to **`3,988` bytes (`3.99 KB`)**.

### 2. Pre-Training Descriptors Carry Roughly Three-Quarters of Daughter's Embedding Variance — and Outweigh Learned Word Overrides on Every Han Character Tier
- Projected frozen descriptors (`W_meaning @ D`) account for **`78.2%`** of input embedding variance and **`74.7%`** of unembedding variance.
- Removing frozen descriptors hurts in-distribution NLL by **`+1.033` nats** (`2.50 → 3.53`, accuracy `42.5% → 23.4%`), nearly **double** the damage of removing all learned per-character `word` overrides (`+0.528` nats). On archival EIM-1 Passages A & B, the gap is nearly **5×** (`+0.738` vs. `+0.133` nats).
- Across **every** Han frequency tier (from rarest `1–20` counts to top `501+` counts), removing frozen descriptors causes **`2.25×` to `7.44×` more NLL damage** than removing learned word overrides. On **punctuation/boundary tokens**, this reverses completely (`0.31×`): because all five major boundary tokens `{~, 。, \n, ？, ！}` share **identical 128-d descriptors (`0.0` diff)**, Daughter must rely on learned `word` overrides to distinguish them.
- In counterfactual conflict prompts pitting a donor's frozen descriptor against a cue's learned word vector, **frozen descriptors capture `60.3%` of the log-odds shift** vs. `22.7%` for learned word vectors.

### 3. Training Uses Learned `word` Overrides as an Active "Twin De-Collision" Channel
Because `40` groups of characters (`99` characters, `25.8%` of the vocabulary) share identical `0..95` semantic descriptors—including antonyms (`買/賣`, `醒/睡`) and punctuation twins (`，/␣`, `~/。/\n/？/！`)—gradient descent actively pushes descriptor twins **apart** in learned `word` space (`E_word` twin cosine `-0.0284` vs. non-twin `+0.0038`, $p = 0.027$; `U_word` `-0.0336` vs. `+0.0135`, $p = 0.0056$; `，–␣` reaches `-0.491`!). Meanwhile, `input.word` norms scale sharply with corpus frequency ($\rho = +0.6464$, $p = 8.26 \times 10^{-47}$).

### 4. Cultural Associations Are Preserved Primarily Through Ordinary Exposure + Factored Synergy, Not a Uniform Cultural Cipher
- Across `24` documented EIM-1 bigrams vs. `20` ordinary classical Chinese poetry controls, **mean excess log-lift over frequency-matched random targets is statistically indistinguishable (`+3.62` vs. `+3.55`, Mann-Whitney $p = 0.897$)**.
- High-exposure EIM-1 motifs (`女兒`, `女兒紅`, `知音`, `餘聲` [strongly preferred over `餘生`], `名字`, `梨花`, `月影`) are strongly encoded via **Descriptor × Word × MLP synergy** (collapsing under either descriptor or word removal, yet surviving/strengthening without attention), while low-exposure documented motifs (`玉花`, `玉兒`, `姊妹`, `價債`, `藍橋`) fail to reach FDR significance or top-1 prediction.
- Cohesion of memory/continuity vocabulary (`記忘憶念懷思留歸離別餘永故舊昔`) resides **100% in frozen descriptors** ($p = 0.001$) and is absent from learned `word` vectors ($p > 0.63$).
- Two unusual semantic dimensions stand out for human linguist review: **`dim 48`** (`n=22`, zero punctuation yet `#2` punctuation ablation penalty `+0.033`, `45.6%` empirical pre-punctuation rate, $p = 0.00027$) and **`dim 94`** (`我你愛月花夢兒歌春妳`, `#7` overall causal dim).

### 5. Passive Model Forensics Finds No Steganography — and Solves Two Surprising Numerical Puzzles
- **Universal LSB Deficit (`z = -33.45`):** All `26/26` trainable tensors show `bit 0 = 47.61%` ones ($p < 10^{-240}$), while `bits 1..16` sit at `50.0%`. A 20-step synthetic PyTorch `float32` `AdamW` control reproduces the exact effect (`bit 0 = 46.33%`, `bit 1 = 50.00%`), confirming it as an **IEEE-754 round-to-nearest-even optimizer fingerprint** rather than hidden data.
- **Zero-Exposure Fossils (`貓` & `幸`):** The two zero-raw-count tokens preserve Daughter's decayed initialization scale in `input.word` (`std = 0.01827`), exhibit zero-shot semantic placement purely via `W_meaning @ D`, and their striking `+0.757` cosine in `output.word` is completely explained by shared negative softmax gradient drift (`cos(-mean_h) = +0.774 / +0.733`).
- **Zero Dead Neurons & Sharp Spectral Hierarchy:** `0 / 256` MLP neurons are dead; output-side matrices (`*.o`, `*.second`, `output.*`) pack `82%–93%` of Frobenius energy into `30–39` Marchenko-Pastur spectral spikes.

### 6. High Compression Resilience: Daughter's Functional Behavior Fits in `~250 KB` (`<10%` of Raw Size)
- Daughter actively uses `~38%` (`49/128`) of its residual-stream dimensions for 95% activation variance (`PR` grows `8.3 → 18.1`).
- Symmetric **`int4` quantization** (`245.8 KB` trainable payload + `3.99 KB` symbolic frozen = `~250 KB`) preserves **`99.9%` of top-1 accuracy** (`42.51% → 42.48%`, $\Delta\text{NLL} = +0.0126$).
- Just the **top 10 of 128 descriptor dimensions (`7.8%`)** recover `48.2%` of the entire descriptor NLL benefit; removing half of all `256` MLP neurons costs only `+0.0155` nats.
