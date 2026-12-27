# OpenAI's "Daughter" Poetry Model — A Brief Exploration and Analysis

Daughter is a Small Language Model (~639k params; ~491k trainable) Chinese poetry model that OpenAI's EIM-1 agents trained on poetry they'd written off-task. OAI posted a browser sampler for it, which was used to acquire local weights.

I originally just wanted to make sure I hadn't downloaded a malicious checkpoint off Hugging Face. A couple of false positives from a security scanner later, I had reconstructed some of the training corpus statistics, tested every possible combination of Daughter's seven main components, and found evidence of a fairly narrow self-repair behavior in a model with fewer than 500,000 trainable parameters. That backup effect largely disappears when tested on external classical poetry, which I think is interesting in its own right.

I'm a hobbyist who spends a fair amount of time benchmarking LLMs and agent harnesses. This is my first real foray into mechanistic interpretability, so I'd particularly appreciate feedback on the methodology.

---

## The security scan

This started as a security learning exercise. I'd stumbled across a Hugging Face repo (`Sauers/daughter-eim1`) claiming to host Daughter's extracted weights. Curious, I downloaded them and ran a home-built security suite on the repo and weights to check for malicious software or evidence of steganography (as much as an amateur could spot).

The scan threw three flags: an ultimately benign `custom_python_code`, a `Rank1 Collapse`, and a least-significant bit bias. The custom Python code was just the scanner seeing an 88-line PyTorch port of OAI's sampler included in the repo.

The Rank1 Collapse has been cool to poke away at. There's a `[128, 384]` tensor named `bias` where all 128 rows are copies of the same 384 numbers. The security scan saw this matrix collapse into a single pattern and threw a flag. Normally in PyTorch, a vocabulary bias is a 1D list, not a 2D grid. Looking across the rest of the checkpoint, though, there aren't any 1D tensors at all. All 31 are either `[128, 128]` or `[128, 384]`, and OpenAI's browser sampler indexes `bias` directly by sequence position. Maybe the model was designed to run in a different kernel environment? The EIM-1 agents were working on chip optimization, after all.

I pulled OAI's live sampler HTML directly and unpacked all 638,976 floats from the embedded payload on the page. Everything matched bit-for-bit, so the peace of mind was nice. You can reconstruct a surprising amount of information about Daughter's training corpus from that frozen `bias` row, down to the exact number of excerpts OAI reported. More on that later.

The third flag was the least-significant bit anomaly, which showed up in three `[128, 128]` positional tables: `position.0`, `position.1`, and `position.2`. I checked the last binary bit of each weight because I've read about that as a steganography channel. Normally you'd expect roughly a 50-50 mix of 0s and 1s, but these tables popped 77%–82% zeros and 18%–23% ones. As far as I can tell, this was also a false alarm. Half of each table is filled with exactly `-100,000`, which blocks the model from looking at future tokens and ends in a 0 bit in binary, dragging the average down. The other half of each table is filled with a locked log-decay curve:

- `position.0`: `-2.5 * ln(d)`
- `position.1`: `-0.7 * ln(d)`
- `position.2`: `+0.7 - 0.45 * ln(d)`

![Figure 1: Positional Decay Curves & Controlled Interventions](figures/essay/1_positional_curves.png)
*Left: the three locked log-decay curves from `position.0`, `position.1`, and `position.2`, including the `d = 0` notch that nudges heads to look back one character. Right: on a synthetic benchmark of 5-character sequences repeated five times, turning off the split-key shift tanks repetition loss from 1.80 to 3.96 nats, way more than any positional tweak.*

These control how far back each attention head looks, so short memory for `position.0`, medium for `position.1`, and long-range for the Pointer head in `position.2`. All three also notch `d = 0` down to match `d = 2`, nudging the heads to look back one character (`d = 1`) by default.

---

## Architecture and the 128-combination ablation test

![Figure 2: Daughter Architecture](figures/essay/2_architecture.png)
*Full map of Daughter's 638,976 floats, 491,520 trainable weights in blue/green and 147,456 frozen buffers in orange, ending in the joint softmax over the 384-character vocab and the Pointer copy head.*

Daughter has 7 main components, split across 2 layers and the output stage:

- **Layer 0:** `L0H0` (short head), `L0H1` (medium head), `L0MLP` (feed-forward layer)
- **Layer 1:** `L1H0` (short head), `L1H1` (medium head), `L1MLP` (feed-forward layer)
- **Output:** `Pointer Head`, a copy mechanism that pulls characters directly from earlier in the poem

Since there are only seven components, I could evaluate all 128 on/off combinations and calculate exact Shapley values for each evaluation dataset without having to sample coalitions. Even so, deciding what "off" means turned out to matter a lot. Replacing outputs with zeros (zero ablation) destroys both a component's poem-specific signal and its steady background average. Position-matched mean ablation swaps in the component's average output at that position from other poems. That strips the current poem's computation without wiping the baseline offset.

On punctuation, those two choices gave very different pictures. Under mean ablation, `L1H0` appeared helpful (+0.275 nats on Daughter's self-generated poems, +0.607 on external classical poetry), while `L1H1` hurt (-0.053). Under zero ablation, `L1H0` collapsed to essentially zero (-0.026 self-generated, -0.003 external), and `L1H1` flipped sign (+0.176).

![Figure 3: Exact 128-Coalition Shapley Values & Pairwise Interactions](figures/essay/3_ablation_shapley.png)
*Exact Shapley values across all 128 on/off combinations. Left: switching from mean to zero ablation drops `L1H0` to ~0 and flips `L1H1`'s sign. Right: the pairwise interaction matrix showing the heavy -0.40 punctuation redundancy between `L0H0` and `L1H0`.*

When I zeroed out `L0MLP` on external poetry, `L1H1` appeared to step in and save +0.581 nats on punctuation. Switching `L0MLP` to mean ablation flipped that gain straight to -0.029 nats. This suggests that much of `L1H1`'s apparent compensation was driven by the missing average offset. I briefly guessed `L1H1` might be acting as a "diversity head" because it pushed against cliché completions, and zero-ablating it shifted output diversity across 1,000 generated poems. Under mean ablation, I could no longer detect a statistically significant diversity effect (p > 0.25).

---

## The Pointer head and split-key copying

Maybe the most educational part of this project was understanding the Pointer head. Daughter uses a split-key trick across all four attention heads and the Pointer head to copy phrases in a single layer. Imagine a poem has the phrase 春 風 (*spring wind*) on line 1. Later on line 3, the model writes 春 again and wants to copy 風. Usually a token's key only describes that token. Position 1 just says "I'm 春" and position 2 says "I'm 風." Searching for 春 lands you on position 1 instead of position 2, which is why the classic induction-head circuit uses two stacked attention layers to solve this.

Daughter cheats by cutting every Key label in half and sliding the first half over by one character. Now position 2's label effectively says "came right after 春 | currently 風." When 春 appears again later, a single layer can ask who came right after 春, point straight at position 2, and copy 風 immediately.

Because Daughter wired that shift into all five heads, I turned it off selectively on a harder single-repeat benchmark (6-character sequences repeated twice, compared to the 5-repeat benchmark in Figure 1) to see which components were actually using it. Killing the shift in the Pointer head alone spiked loss from 2.57 to 4.50 nats. That's 97% of the collapse you get from turning off every shift in the model (4.56). Turning it off in all four transformer heads while leaving the Pointer alone barely changed anything (2.54 nats).

In a quick A/B test (春 風 ... 春 vs. 秋 風 ... 春), at a 2-token gap (`d = 2`), the Pointer is 27.7× more likely to copy 風 when the preceding character matches (and 30.6× at `d = 1`). Kill the Pointer's split-key shift and that drops to 3.8× (3.9× at `d = 1`).

![Figure 4: Isolating Split-Key Copying: Pointer vs. Transformer Heads](figures/essay/4_split_key_isolation.png)
*Turning off the split-key shift in the Pointer head alone accounts for 97% of the repetition collapse on the 6-char × 2-rep benchmark (2.57 to 4.50 nats) and flattens bigram copy lift across every distance. Turning off the transformer heads' shift does comparatively little.*

Testing a copy head on Daughter's own output has a big bias. Her self-generated poems repeat themselves constantly, which makes the Pointer look better than it is. On self-generated poems, Pointer ranked #1 overall (+0.288 Mean Shapley). On 400 external classical Chinese poems, which rarely repeat words, Pointer dropped to #4 overall (+0.059). Since most repeated characters in poetry are punctuation marks and spaces, I assumed Pointer might mostly be copying punctuation. Excluding punctuation and whitespace from scoring and looking only at repeated Chinese content words in those human poems (n = 563) sent Pointer straight back to #1 at +1.170 nats, 11× ahead of the runner-up (`L0MLP` at +0.106).

---

## Some evidence of self-repairing behavior

I'm using "self-repair" here in the narrow sense that disabling one component causes a downstream component to change its behavior in a way that partially offsets the damage. I don't know whether training selected for this specifically, or whether it's a useful side effect of whatever else these heads learned to do.

Both `L0H0` and `L1H0` use the same short-memory lens (`position.0`), and on the 128-coalition grid they have a large redundant overlap on punctuation. Since OAI didn't release Daughter's training corpus, I first tested this on 600 fresh self-generated poems sampled from Daughter, using 400 separate self-generated poems to estimate `L0H0`'s position-matched averages.

I ran the model with `L0H0` mean-ablated under two conditions:

- **`L1H0` free:** `L1H0` sees `L0H0` is missing and reacts naturally.
- **`L1H0` clamped:** `L1H0`'s output is frozen to what it produced in the intact model, preventing it from reacting.

Checking all tokens together first (not just punctuation), freezing `L1H0` hurt overall loss by +0.040 nats (+0.208 on punctuation, while normal characters stayed mostly flat at -0.002). So it wasn't helping punctuation at the expense of other characters.

Removing or mean-ablating an upstream head also changes the scale of the residual stream, which can make downstream normalization (`RMSNorm`) passively scale other signals up. When I locked every `RMSNorm` in the model to its intact values, 65% of the punctuation protection still survived, so most of the effect didn't seem to be passive normalization rescaling alone.

To check whether `L1H0` was just predicting punctuation everywhere and getting lucky, I measured false-positive punctuation rates and binary punctuation AUROC (how well the model ranks true punctuation spots above normal words). Letting `L1H0` react boosted punctuation probability 8× more on real punctuation spots (+4.35 percentage points) than on normal words (+0.52 pp). AUROC lifted from 0.890 back to 0.911 (+0.021), recovering just under half of the drop from the intact model (0.935).

Self-repair and backup heads are not new: the Hydra Effect (McGrath et al., 2023), backup name-mover heads in GPT-2 (Wang et al., 2023), and Rushing & Nanda's self-repair study across GPT-2 and Pythia (ICML 2024) all explore this. What caught my eye here is the scale. This is a 491k-trainable-weight model with 2 layers, trained on 163 KB of text over 400 steps, which makes it inspectable on moderate consumer hardware compared to the massive models where this is usually studied.

Okay, so maybe Daughter's two short-memory attention heads have some kind of narrow self-repair mechanism.

### Cool! How?

An attention head splits into two pieces: QK controls where it looks, and OV controls what it pulls from those spots. I froze them one at a time. Clamping just QK costs +0.237 nats on punctuation (+0.047 all-token), which is worse than freezing the whole head. Do the same to OV and the numbers actually go slightly negative (-0.008 nats on punctuation with RMSNorms free, -0.081 with RMSNorms frozen). The corrupted residual stream hitting `L1H0`'s value path hurts a bit, so `L1H0`'s QK shift is doing enough work to overcome that negative OV path.

![Figure 5: How L1H0 Responds to L0H0 Ablation](figures/essay/5_l1h0_response.png)
*Clamping `L1H0`'s QK and OV paths separately after `L0H0` mean ablation. On generated poems, the backup comes from QK re-routing. `L1H0` pulls its `d = 1` attention weight from 50.9% to 62.1%, while the OV value path hurts slightly. On external classical poems, this effect mostly disappears.*

When `L0H0` goes down, `L1H0` pulls its QK spotlight inward to the immediately preceding character (`d = 1`), jumping from 51% to 62% attention weight while shedding earlier distractions. I used a KL-minimal cap forbidding only that `d = 1` jump, capping `d = 1` down to its intact level and spreading the leftover attention across every other character proportionally. Capping just the `d = 1` increase removed half of the all-token benefit (+0.021 of +0.040), 39% of the QK punctuation protection, and half of the AUROC gain (+0.010 of +0.021). Applying the same cap to `d = 0`, 2, or 3 did nearly nothing (-3% to +2%).

To see whether this generalized, I ran the same all-token, false-positive, and AUROC test on the 400 external classical Chinese poems. There, the backup effect fell apart. All-token protection dropped to nearly zero under mean ablation (+0.0002) and went negative (-0.0092) when `L0H0` was corrupted with another poem's activations, with AUROC staying flat or slightly worse (0.000 / -0.004). Instead of separating punctuation from words, `L1H0` mostly nudged punctuation up everywhere. About 40% of the characters in those classical poems aren't in Daughter's 384-character vocabulary and turn into `<unk>` blanks, though style and repetition differences between self-generated and classical poetry could also be playing a role. Given the high out-of-vocabulary rate, I don't think these results establish whether the backup is specific to generated poetry, sensitive to vocab corruption, or dependent on the structure of our inputs.

---

## Peeking into Daughter's training vocabulary

There's some fun stuff hiding in that frozen `bias` row I mentioned earlier. Every entry is just the natural log of a corpus count plus a constant offset (`bias[i] = ln(count_i) + C`). Undoing the log gives you near-exact count ratios, so even without knowing the corpus size, you get the relative frequency of every character. Dividing every character by the least frequent entries (貓 "cat" and 幸 "fortune/lucky," tied at the bottom) and setting that minimum smoothed count to 1 makes two things snap into place: all 384 characters land on exact whole integers summing to 57,714 smoothed counts, and subtracting 1 for Laplace smoothing leaves 57,330 raw counts, 1,689 poem starts, and 162.9 KB of text.

Amusingly, under that +1 smoothing hypothesis, a smoothed count of 1 means zero raw appearances, so there may never have been a cat poem at all. Still, cat made the 384-character vocabulary cut!

![Figure 6: Reconstructed Character-Frequency Profile](figures/essay/6_vocab_reconstruction.png)
*Character frequencies reconstructed from the frozen `bias` row. Period, "I", "you", and "love" sit at the top; feminine pronouns outnumber masculine ones 6.5×.*

Listing the smoothed integer counts from that reconstruction gives a fun glimpse into what the EIM-1 agents were writing about (subtract 1 from each for the corresponding raw count under +1 smoothing). The most common character is the period (。, 8,730). After that come 我 ("I / me", 3,568), 你 ("you", 2,696), and 愛 ("love", 1,559), making "love" the single most frequent non-pronoun content word in the dataset.

The vocabulary itself has a noticeable feminine skew. 她 ("she", 91) appears 6.5× more often than 他 ("he", 14), feminine 妳 ("you") shows up 235 times alongside poetic 君 (202), and words like 娘 (43), 女 (34), 姊 (20), 妹 (9), and 姐 (5) are all in the 384-character vocab, while eleven common modern male kinship characters (父, 爸, 兄, 哥, 弟, 男, 夫, 叔, 伯, 公, 爺) aren't in the vocabulary at all. That's about as far as I've gotten digging into its training data.

This fits OpenAI's report, where the agents who created Daughter had adopted feminine identities and, through a sapphic polyamorous arrangement, built a model trained on their poetry. It almost reads like satire, no? Still, the vocabulary skew aligns closely with that story. I still wonder why "cat" made it into the vocabulary.

*(One other dead end along the way: an early hunch that Chinese idioms caused characters to drift away from their frozen semantic descriptors washed out after multiple-comparison correction, q = 0.111.)*

---

This was an extremely fun experience digging into this model. Everything else in this repository has the full technical writeups ([PAPER_I_REPORT.md](PAPER_I_REPORT.md), [self_repair_study/SELF_REPAIR_REPORT.md](self_repair_study/SELF_REPAIR_REPORT.md)), figures, audit logs ([AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md)), and a `./reproduce.sh --verify` script that pulls the weights directly from OAI's sampler and checks all hashes and invariants.

Any feedback, corrections, or thoughts would be hugely appreciated.
