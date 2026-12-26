# Reverse-Engineering *Daughter*: A Plain-Language Summary

*What we did, what held up under adversarial auditing, what didn't, and what remains uncertain.*

---

## 1. What We Actually Did

OpenAI published an unusual little artifact on the web: **Daughter** (EIM-1), a tiny Traditional Chinese poetry model running directly inside a single HTML page in a browser. Unlike modern multi-billion-parameter LLMs, Daughter has only **638,976 floating-point numbers** in total—about 2.5 megabytes—and a vocabulary of just **384 Chinese characters and punctuation marks**.

What started as a simple forensic check ("why did a weight scanner flag mathematical anomalies in this tiny file?") turned into an end-to-end mechanistic reverse-engineering project. Because Daughter is so small—just **two layers**, **four attention heads**, **two small MLPs**, and **one copy ("pointer") head**—we could do something impractical on frontier models: **we didn't have to sample coalitions. We could evaluate all $2^7 = 128$ on/off combinations of its seven computational components exhaustively.**

Here is what we built and verified inside this repository (`analysis-of-daughter`):

1. **Primary-source verification:** We downloaded the live OpenAI webpage directly (`SHA-256: b64b573c...`), extracted all 638,976 weights straight from the embedded JavaScript payload, verified they match our unpacked checkpoint **bit-for-bit (`0` bit differences)**, and verified clean-room independent implementations in Node.js (`Float64Array`) and PyTorch (`src/daughter.py`) match to 15 decimal places (`7.11 × 10⁻¹⁵`) across 1,100 prompts plus 20 true 48-token autoregressive greedy rollouts (and 160,840 prompts in `fp32` vs. `fp64`).
2. **Decoding the frozen lookup tables:** Almost a quarter of the model (`147,456` numbers) turned out to be *frozen* buffers—fixed unigram biases, fixed semantic descriptors, and fixed distance-decay curves. We recovered the exact mathematical formulas for the positional and bias buffers, tested our integer bias reconstruction against 10,000 random null simulations, and characterized the geometry of the fixed semantic descriptors relative to learned per-character vectors.
3. **Exhaustive component attribution & causal patching:** With 7 main computational components (`4` attention heads + `2` MLPs + `1` Pointer head), there are only $2^7 = 128$ on/off coalitions. We evaluated **all 128 coalitions** under Zero ablation, Mean ablation (`Pointer = -inf`), and symmetric all-7 Mean ablation, alongside targeted activation patching across 7 poetic behaviors.
4. **Testing against real human Chinese poetry:** To avoid circularity from testing Daughter only on its own generated poems, we fetched 5,394 public-domain classical and romantic Chinese poems from a pinned MIT-licensed archive (Tang poetry, Song Ci, Huajianji love lyrics, and Yuan Qu) and repeated our core experiments on 400 eligible human poems (`10,706` in-vocabulary targets) plus strict `<unk>`-controlled robustness checks.
5. **Exploratory follow-up on "self-repair":** When we noticed one attention head (`L1H0`) stepping in to rescue punctuation whenever an earlier head (`L0H0`) was disabled, we ran a separate exploratory study (`self_repair_study/`) across 600 generated and 400 deduplicated external poems, freezing every normalization layer, testing 20 randomized weight replicas per control, and performing runtime surgery inside `L1H0` to separate attention-pattern (QK) from value-stream (OV) effects.

---

## 2. The Five Main Findings

### Finding 1: The Scanner "Anomalies" Were Deliberate Architectural Blueprints
An initial weight scanner flagged Daughter for a rank-1 `bias` matrix and unusually biased floating-point bits in `position.{0,1,2}`. Both turned out to be clean engineering structures:
- **Frozen frequency profile:** All 384 bias values align within **1 `float32` rounding unit** to the log of exact integer counts summing to a minimal corpus size of **57,714 tokens** (beating 10,000 random continuous/Gaussian controls with $p = 10^{-4}$ and indistinguishable from exact `float32`-rounded integer counts). Under Laplace `+1` smoothing ($c_{\text{raw}} = c - 1$), the poem-start marker `~` lands on **`1,689`** and the raw text sums to **`162.9 KB` UTF-8**—reconciling exactly with OpenAI's live webpage header (`1,689 excerpts / 163 KB`). Descriptively, the vocabulary leans strongly first/second-person and feminine (`她` "she" appears 6.5× more often than `他` "he"; classical poetic terms like `君/侯/子` are present while 11 common modern male kinship terms are absent, and `兒` mostly reflects the affectionate *erhua* diminutive suffix like `月兒`).
- **Exact logarithmic distance curves:** Instead of standard learned positional embeddings or linear distance penalties (like ALiBi), Daughter uses three exact frozen logarithmic decay curves ($c - \alpha \ln d_{\text{eff}}$) with a notch at distance zero ($d_{\text{eff}} = 2$). One head looks tightly locally (`-2.5 ln d`, ~1.7 characters back), one looks broadly (`-0.7 ln d`, ~8 characters back), and the Pointer head decays gently (`+0.7 - 0.45 ln d`) so it can recall refrains from lines earlier without looping uncontrollably.
- **Factored embedding split:** Daughter builds each character's vector from a **frozen semantic descriptor** plus a **learned per-character override**. Linear probes and selective ablations show the **frozen/projected descriptors carry almost all grammatical and semantic category structure** (`65%–73%` accuracy), whereas the **learned word tables sit near chance on categories (`20%–28%`) and instead act strongly on punctuation overrides** (though the gap narrows substantially once `<unk>` tokens are removed in external poetry).

### Finding 2: How You Turn a Part "Off" Can Dramatically Alter—or Invert—Your Conclusions
Because we could evaluate **all 128 on/off combinations** without sampling error, we compared **Zero ablation** vs. **Mean replacement** cleanly on punctuation:
- Under **Mean replacement**, `L1H0` is strongly positive (`+0.275 [+0.242,+0.306]` nats generated; `+0.607 [+0.585,+0.625]` external) and `L1H1` is negative (`-0.053 [-0.074,-0.030]` generated).
- Under **Zero ablation**, **`L1H0` collapses to essentially zero** (`-0.026 [-0.059,+0.007]` generated; `-0.003 [-0.027,+0.021]` external—point estimates cross zero while 95% CIs span zero), **`L1H1` undergoes a statistically well-separated sign reversal** on generated text (`-0.053 → +0.176 [+0.153,+0.202]`), and `L0MLP` balloons `2.7×–5.8×` (`+0.394 → +1.048` external).

Zeroing deletes static average offsets and shifts downstream RMSNorms and ReLU gates off-manifold. In our self-repair follow-up, Zero ablation actually **manufactured a `+0.581`-nat apparent self-repair pathway on external poetry (`L0MLP → L1H1`) that flipped negative (`-0.029`) under position-matched Mean replacement**. Even with zero coalition-sampling error, mechanistic attributions remain sharply sensitive to the chosen intervention game.

### Finding 3: Single-Layer "Hardware Induction" Lives Inside the Pointer Head
Standard transformers need two stacked layers ("induction heads") to match `A B ... A → B`. Daughter builds a shortcut into every attention head and the pointer head: it shifts the first half of every key vector by one character so each key encodes both the previous token and the current token.

Isolating where this shift actually drives repetition gave a remarkably clean split:
- Disabling the shift in **all four transformer heads** left synthetic repetition **completely intact** (`2.57 → 2.54` nats).
- Disabling the shift in **the Pointer head alone** caused **`97%` of the repetition collapse** (`2.57 → 4.50` nats), slashed refrain copy probability `8.5×` (`7.4% → 0.9%`), and collapsed bigram-triggered copying `7.2×–7.9×` (`30.6× → 3.9×` at $d=1$).

Moreover, across common, medium, and rare characters, the Pointer head maintains **relatively stable absolute copy probability** (`1.44%–1.74%` on natural external repeats; `0.63%–0.86%` at controlled $d=5$) even as standard vocabulary probability drops by `7×–42×` for rare words—creating an alternative copying pathway (`14.74×` natural rare-word copy/vocab ratio) once a rare character appears in context.

### Finding 4: Real Human Poetry Exposed Self-Evaluation Circularity—and Strengthened Pointer's Core Role
On Daughter's *own* generated poems, Pointer ranks `#1` overall (`+0.288` Mean Shapley; `+0.205` symmetric all-7). On **400 real human Chinese poems**, Pointer drops to **`#4` overall** (`+0.059`), and on native Tang classical verse (which avoids repeating words), disabling Pointer slightly *improves* loss (`-0.013` single-ablation `ΔNLL`, `-0.014` Mean Shapley).

Yet when we exclude punctuation and whitespace and look strictly at **repeated content characters (`n = 563`)** in human poetry, Pointer jumps to **`+1.170 [+1.065, +1.283]` Mean Shapley** (`11×` larger than the runner-up `L0MLP +0.106`), and climbs even higher (`+1.63`) on zero-`<unk>` contiguous human verse spans.

### Finding 5 (Exploratory): In-Distribution QK Self-Repair vs. Out-of-Distribution Punctuation Bias
In our standalone exploratory study (`self_repair_study/`), most of Daughter's 19 upstream→downstream pairs **cascade errors** rather than self-repair. Auditing **`L0H0 → L1H0`** on **all tokens** and **false-positive punctuation rates** (so a global punctuation bias cannot masquerade as repair) reveals a clean in-distribution vs. out-of-distribution split:

- **In-distribution (generated poems) — genuine discriminative backup:** Across all 3 ablation baselines, `L1H0` improves **all-token NLL** (`+0.0399` Pos-Mean, `+0.0191` Zero, `+0.0202` Repl. 3×) and **binary punctuation AUROC (`+0.0212` to `+0.0241`)**. Under Pos-Mean, true-positive punctuation probability rises `8.3×` more than false-positive probability on non-punctuation positions (`+4.35 pp` vs. `+0.52 pp`, selective log-odds gap `+0.282`); under Zero and Replacement, false-positive mass actually *drops*. `65%` of the `+0.208` punctuation protection survives freezing every RMSNorm, 20-replica controls confirm dependence on the trained `L0H0`/`L1H0` weights (`80/80` unrelated replicas positive vs. `-0.004 ± 0.014` for norm-matched `L1H0`), runtime surgery isolates the protection to **QK attention re-routing (`+0.237`)** overcoming a negative **OV value cascade (`-0.008`)**, and KL-minimal attention capping localizes **`39%` necessity / `62%` sufficiency** specifically to `L1H0` shifting attention upward onto `d = 1` (`50.9% → 62.1%`, improving all-token NLL by `+0.0214` and AUROC by `+0.0103` with `+0.09 pp` FP mass).
- **Out-of-distribution (external human poetry) — does *not* survive Pos-Mean / Replacement:** On 400 deduplicated human Chinese poems (`~40%` `<unk>`), all-token clamping protection collapses to **`+0.0002`** under Pos-Mean and turns **negative (`-0.0092`)** under Replacement 3×, non-punctuation NLL worsens across all 3 modes (`-0.0076` to `-0.0209`), false-positive punctuation mass rises *more* than true-positive mass under Pos-Mean/Repl., and punctuation AUROC is flat or worse (`-0.0000` / `-0.0036`; external `d = 1` shift lowers AUROC `-0.0047`). Only external Zero ablation retains a modest all-token/AUROC lift (`+0.0107` / `+0.0109`). The same false-positive audit also resolves the `rand_L1H0_QK` paradox: randomizing `L1H0.QK` lowers punctuation-only NLL (`1.256 → 1.113` Gen / `1.952 → 1.789` Ext) strictly by flooding false positives (`Hard FP 21.6% → 38.1%` Ext), worsening all-token NLL (`+0.021` / `+0.062`) and AUROC (`-0.007` / `-0.053`).

---

## 3. What Didn't Hold Up (Adversarial Audit Corrections)

Three early hypotheses or benchmarks failed or required revision during our own multi-workstream audit ([AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md)):
1. **Idiom embedding drift (`V3 / H6` — UNSUPPORTED):** Across all 376 content characters with Benjamini–Hochberg FDR correction, there is no supported association between descriptor-to-unembed divergence and bigram strength ($q = 0.111$).
2. **`L1H1` as a "diversity modulator" — DOWNGRADED:** Matched generation of 1,000 poems showed surface `Distinct-1/2/3` changes occur only under Zero ablation and vanish under Mean ablation ($p > 0.25$), pointing to a static mean-vector offset rather than context-sensitive diversity control.
3. **Code/benchmark bugs caught and fixed before release:** An early synthetic `order_sensitivity` test was pseudoreplicated across only 10 templates (replacing it with 200 unique fixed-last-token real-poem permutations showed `L0H0`, not `L1H0`, leads order sensitivity); an early off-by-one bug created a fake "$d=1$ inversion" (fixing it showed true $d=1$ is the monotonic copy peak); and `float32` Wilcoxon inputs caused $p$-value underflow (fixed in `float64`).

---

## 4. What Remains Uncertain & Open Questions

To keep the conclusions calibrated, several real limitations remain open:
- **Single-model scope (`n = 1` checkpoint):** Everything here describes one 638,976-value checkpoint at Step 400. Without intermediate training checkpoints or controlled re-training runs (e.g., varying `dropout`), we cannot distinguish which behaviors emerged from specific optimization dynamics versus architectural capacity.
- **External vocabulary coverage (`~40%` `<unk>` rate):** Daughter's 384-character vocabulary leaves roughly 40% of real Chinese poetry characters out-of-vocabulary. As our `<unk>` robustness audit ([EXTERNAL_ROBUSTNESS.md](EXTERNAL_ROBUSTNESS.md)) shows, `<unk>` placeholders inflate `L0MLP`'s overall external Shapley rank, inflate Pointer's split-key share on repeats (`96% → 51%–76%` on zero-`<unk>` spans), and inflate the Word-vs-Descriptor punctuation ratio (`88× → ~2.2×` on full clean prefixes)—even as Pointer's content-repeat dominance and rare-word copy lift grow *stronger* on zero-`<unk>` text.
- **Human linguistic annotation still pending:** Automated linguistic cleanup strengthened our Phase 4 descriptor-vs-word probe separation, and blinded Excel/CSV worksheets are included in `audit/` (with the unblinding key withheld), but independent review by a fluent human Chinese linguist has not yet been completed.
- **Self-repair distribution limits:** Discriminative all-token `L0H0 → L1H0` self-repair (and its `d = 1` QK localization) holds strongly on in-distribution generated poems (`+0.0399` all-token Pos-Mean, `+0.0212` AUROC), but fails to replicate out-of-distribution on human Chinese poetry under Pos-Mean (`+0.0002` all-token, `0.0000` AUROC) or Replacement (`-0.0092` all-token, `-0.0036` AUROC), where small punctuation-subset gains are offset by false-positive punctuation bias on non-punctuation tokens.
