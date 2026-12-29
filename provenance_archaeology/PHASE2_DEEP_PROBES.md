# Phase 2 Deep Mechanistic Probes (Items 1–4; Zero Training)

*Scripts & Outputs:* [`scripts/phase2_deep_probes.py`](scripts/phase2_deep_probes.py), [`results/phase2_deep_probes.json`](results/phase2_deep_probes.json), and Figure 7 ([`figures/fig07_phase2_deep_probes.svg`](figures/fig07_phase2_deep_probes.svg)).

All four zero-training probes yielded decisive causal results on Step-400 Daughter, resolving the computational mechanisms behind **`ANOM-01` (`dim 48`)**, **`ANOM-04` (`L1H1`)**, and **`ANOM-05` (OOD self-repair collapse)**, and quantifying the exact causal function of **`dim 94`**, **`債 ∈ dim 44`**, and zero-shot **`貓` / `幸`**.

---

## Probe 1 — `dim 48` Is a Causal, Input-Side Clause-Termination Trigger (`ANOM-01` Mechanism Resolved)

- **Factorial Path Isolation (`gen200`):** Removing `dim 48` on the **input path only** causes `punct_after_d48_nll` to spike by **`+0.2366` nats** and slashes `mean P(punct)` right after `dim 48` characters by **`-6.36 pp`** (`34.97% → 28.61%`), whereas removing `dim 48` on the **output path only** has *zero* punctuation harm (`-0.0118` nats, `+0.39 pp`).
- **Local Counterfactual Injection (`160` prompts = `4` prefixes × `40` frequency-matched non-`dim 48` Han characters):**
  - Adding `dim 48` (re-normalizing Block 1 to `L2 = 2.0`) at the final token ONLY **raises `P(punct)` on `99.4%` (`159 / 160`) of prompts**, by a mean of **`+6.54 pp`** (median `+6.00 pp`, Wilcoxon $p = 5.76 \times 10^{-28}$).
  - **Rank `#1` out of `30` matched unrelated semantic dimensions** (`ctrl_30_dims mean = -0.09 pp`; runner-up `dim 9` is `+2.43 pp` — `dim 48` is **`2.7×` stronger** than any control).
  - Conversely, removing `dim 48` locally from its own members **slashes `P(punct)` by `-10.13 pp`** ($p = 3.86 \times 10^{-16}$).
- **Distributional Fingerprint (Generated vs. Classical Chinese):** `dim 48` characters precede punctuation disproportionately in **both** Daughter (`45.6%` vs. `27.1%`, `1.68×`, $p = 0.00027$) **and** `14,299` external Classical Chinese poems (`21.9%` vs. `16.6%`, `1.32×`, $p = 0.0146$), establishing that they form a genuine Chinese poetic clause-final cadence class further amplified in EIM-1 poetry.
- **Orthogonal to `{0, 1, 127}` Self-Repair:** Globally zeroing `dim 48` leaves `L0H0 → L1H0` self-repair intact (`C_AV_punct: 0.2248 → 0.2200`, `C_A_punct: 0.2440 → 0.2419`, `d=1 shift: +9.39 → +9.43 pp`).

**Verdict (Evidence Level 4):** `dim 48` functions as an **input-side clause-closing punctuation trigger**, completely independent of the `{0, 1, 127}` self-repair circuit. *(Only the historical origin of why the agents selected those exact 22 characters remains archival/open.)*

---

## Probe 2 — Functional Counterfactuals on `dim 94`, `債 ∈ dim 44`, and Zero-Shot `貓` / `幸`

1. **`dim 94` (`我你愛月花夢兒歌春妳`):** Acts primarily as an **input-side contextual predictor for *other* (non-`dim 94`) tokens**: `input_only` ablation hurts `prev_in_d94 → tgt_other` by **`+0.0569` nats** (`+0.0753` joint), `3×` larger than its effect on predicting `dim 94` targets themselves (`+0.0190`).
2. **`債` ("debt") Inside `dim 44` (Warmth / Joy / Wine / Fire) Is Causally Active:**
   - Counterfactually removing `債` from `dim 44` (keeping `{57, 90}` commerce + abstract noun, re-normalized to `L2 = 2.0`) **cuts `P(債)` by `51%–82%` after every warmth/wine/joy cue**: `~歡` (`0.176×`), `~笑` (`0.313×`), `~火` (`0.326×`), `~酒` (`0.366×`), `~杯` (`0.422×`), `~暖` (`0.455×`), `~醉` (`0.488×`), and `~情` (`0.821×`).
   - Simultaneously, it **raises `P(債)` after commerce/repayment cues**: `~還` (`1.821×`), `~賣` (`1.304×`), `~買` (`1.188×`), `~餘` (`1.099×`), `~價` (`1.051×`).
   - *Conclusion:* Whether deliberate poetic metaphor (e.g., tavern/love debt `酒債`/`情債`) or tagging quirk, Daughter actively *uses* `債 ∈ dim 44` computationally (**Evidence Level 4**).
3. **Zero-Shot Unseen Tokens `貓` ("cat") and `幸` ("fortune"):**
   - Removing `貓`/`幸`'s frozen descriptors shifts their continuation distributions *away* from semantically aligned controls (`JS advantage` worsens by `-0.0136` for `貓` and `-0.0343` for `幸`), and qualitatively drives specific zero-shot grammatical behaviors: after `~貓`, intact Daughter predicts locative postpositions (`上`, `中`, `裡` via `dim 89` domestic/spatial) and after `~家裡的貓`, predicts **`兒` (`貓兒`, "kitty", via `dim 88` animate/kinship)**—both of which vanish when `貓`'s descriptor is ablated (`top5_no_desc = ['。', '，', '＊', '亮', '月']`). However, overall raw JS distance to high-frequency seen controls (`女/家/門`) remains higher because seen nouns carry strong learned `input.word` lexical idioms (`女兒`, etc.).

---

## Probe 3 — `L1H1`'s Mystery Role Solved: Long-Range Split-Key Clause-Opening & Repeat Head (`ANOM-04` Resolved)

Stratifying `L1H1`'s position-matched mean ablation and **single-head split-key shift ablation** across `8` token classes on both `Generated-200` and `Classical-200` completely explains why `L1H1` puts `68.3%` of its QK bilinear energy into the shifted previous-token half (`:64`) despite negative punctuation Shapley:

| Token Class | Gen-200 `dMean` | Gen-200 `dNoShift` | Gen-200 `dZPrev (:64)` vs `dZCurr (64:)` | Classical-200 `dMean` | Classical-200 `dNoShift` | Classical-200 `dZPrev` vs `dZCurr` |
|---|---:|---:|---:|---:|---:|---:|
| **Clause openings (non-rep)** | **`+0.0285`** | **`+0.2115`** | **`+0.0361` vs `-0.0015`** | `+0.0128` | **`+0.2706`** | **`+0.0532` vs `-0.0003`** |
| **Bigram repeats (`A B…A→B`)** | **`+0.0434`** | **`+0.1145`** | **`+0.0244` vs `+0.0024`** | `+0.0046` | `-0.0038` | `-0.0026` vs `+0.0090` |
| **Content repeats (`d ≥ 2`)** | **`+0.0308`** | **`+0.0933`** | **`+0.0081` vs `+0.0032`** | **`+0.0374`** | **`+0.0665`** | **`+0.0129` vs `+0.0018`** |
| **Clause endings (non-rep)** | `+0.0019` | `+0.0149` | `+0.0015` vs `+0.0041` | `+0.0148` | `+0.0486` | `+0.0028` vs `-0.0170` |
| **Punctuation (`。，？！`)** | **`-0.0076`** | **`-0.0269`** | `-0.0132` vs `+0.0054` | **`-0.0434`** | **`-0.0427`** | `-0.0005` vs `+0.0261` |

- **Mechanism:** Using its wide `position.1` lens and shifted previous-token key (`k[t-1, :64]`), `L1H1` looks back at **what followed previous clause boundaries (`。/，/\n`) and repeated cue tokens**—predicting parallel line openings (`dNoShift = +0.212` Gen / `+0.271` Classical!), structural line breaks (`~知音。\n尋你。 → \n`, attending `59.9%` to the prior `\n` after `。`), and repeated bigrams (`+0.115`), while actively suppressing premature punctuation (`DLA = -0.085` on classical punctuation) and kinship suffixes (`兒/妹/童/娘/姊`).
- **Verdict (Evidence Level 4):** `L1H1` is Daughter's **Long-Range Split-Key Parallel Clause-Opening & Continuation Head**. Earlier negative punctuation attribution was purely an artifact of evaluating a clause-opening/continuation head solely on punctuation targets.

---

## Probe 4 — Why `L0H0 → L1H0` Self-Repair Collapses on External Classical Poetry (`ANOM-05` Resolved)

Testing all four candidate causes independently yields an unambiguous separation:

| Experiment / Factor Tested | `n_punct` | `C_AV_all` | `C_AV_punct` | `C_A_punct` | **AUROC Lift** | **TP / FP Shift (pp)** | `d=1` Shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline:** Generated (`gen_ref`) | `1,856` | `+0.0440` | `+0.2248` | `+0.2440` | **`+0.0223`** | `+4.65 / +0.61` | `+9.39 pp` |
| **Baseline:** Classical (`ext_ref`) | `1,349` | `+0.0020` | `+0.0356` | `+0.0922` | `+0.0133` | `-0.01 / -0.27` | `+6.15 pp` |
| **Baseline:** Classical (`gen_ref`) | `1,349` | `+0.0488` | `+0.2339` | `+0.2580` | **`-0.0241`** | `+3.69 / +3.06` | `+11.38 pp` |
| **Factor A — Repetition (RULED OUT):** High-rep vs Low-rep gen | `1423 / 490` | `+0.049 / +0.047` | `+0.211 / +0.234` | `+0.230 / +0.267` | **`+0.0255 / +0.0214`** | `+4.5/0.3` vs `+4.4/0.9` | `+9.2 / +9.6 pp` |
| **Factor B — `<unk>` Placement (RULED OUT):** `40%` uniform `<unk>` | `1,856` | `+0.0677` | `+0.2985` | `+0.2910` | **`+0.0326`** | `+5.25 / +1.38` | `+10.71 pp` |
| **Factor B — `<unk>` at `d=1` before punct (`40%` / `100%`)** | `1,856` | `+0.044 / +0.036` | `+0.228 / +0.188` | `+0.245 / +0.173` | **`+0.0185 / +0.0055`** | `+4.2/0.8` vs `+4.0/1.0` | `+9.3 / +9.0 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `2-char` (`gen_ref`)** | `2,250` | **`+0.1506`** | **`+0.3995`** | `+0.2716` | **`+0.0941`** | **`+7.04 / -2.07`** | `+6.66 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `3-char` (`gen_ref`)** | `1,650` | **`+0.0760`** | **`+0.3685`** | `+0.3576` | **`+0.0464`** | **`+6.12 / +1.17`** | `+12.26 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `4-char` (`gen_ref`)** | `1,350` | `+0.0050` | `+0.0972` | `+0.1877` | **`-0.0149`** | **`+1.54 / +2.00`** | `+11.86 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `5-char` Tang (`gen_ref`)** | `1,050` | **`-0.0141`** | **`-0.0255`** | `+0.1111` | **`-0.0386`** | **`-0.76 / +1.98`** | `+10.58 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `7-char` Tang (`gen_ref`)** | `750` | `+0.0001` | **`-0.1167`** | `+0.0492` | **`-0.0439`** | **`-2.06 / +0.88`** | `+8.48 pp` |
| **Factor C — Zero-`<unk>` Clause Meter `5-char` (`matched_ref`)** | `1,050` | `+0.0092` | `+0.0795` | **`+0.0133`** | `+0.0074` | `+1.27 / +0.46` | **`+0.73 pp`** |

- **Causal Explanation (Evidence Level 4):** **Clause length / punctuation cadence—not `<unk>` rate and not repetition—kills `L0H0 → L1H0` self-repair.** Taking **pure `0% <unk>` Daughter Han text** and merely re-punctuating it from short `2–3`-character clauses (Daughter's native staccato cadence) to strict Tang `5`-char or `7`-char meter reproduces the **exact OOD collapse**:
  1. Under `gen_ref`, `L1H0` still fires its `d = 1` inward shift (`+8.5 to +10.6 pp`), **but a `d = 1` spotlight cannot count to 5 or 7 characters**—so it floods mid-clause false positives (`FP +1.98 pp` vs `TP -0.76 pp`), flipping **AUROC negative (`+0.094 → +0.046 → -0.015 → -0.039 → -0.044`)** and flipping `C_AV_punct` negative (`+0.400 → -0.117`)!
  2. Under a **matched-meter reference (`matched_ref`)**, `L0H0`'s mean output already reflects sparse punctuation cadence, so mean-ablating `L0H0` induces almost **no `d = 1` shift at all (`+0.73 pp` at 5-char vs. `+10.58 pp`)**, collapsing QK compensation `C_A` from `+0.244` down to `+0.013`.
