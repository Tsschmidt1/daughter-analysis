# Daughter Step 400 — Replication & Follow-Up Report (`replication_1228`)

## 1. Executive Summary & Phase Status

All local experiments were executed in `float64` (with CPU `float64` reference checks) on the unmodified Step 400 Daughter checkpoint (`canonical_weights_f32_sha256: f464f2c03915f512449d9179af74137cda1e453f8be42fa3fa276cd4dda1e699`), verified bit-exact (`638,976 / 638,976` float32 values) against OpenAI's archived sampler HTML (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`) and unchanged before/after every run.

| Phase | Scope | Status | Primary Output |
|---|---|---|---|
| **Phase 0** | Experimental contract, tensor/axis map, precision checks, splits, importer | **Complete** | `protocol/protocol_v1.json`, `protocol/tensor_axis_map.md` |
| **Deliver-First** | 376 Han start prompts, 42 exact probes (126 probs), Archival Passages A & B | **Complete** | `deliver_first/deliver_first_summary.json`, CSVs, JSONLs |
| **Phase A** | Gen 600/400, Ext 400/400, Sens 48/48, zero/pos-mean/3×donor, clamps, RMS-freeze, `d=0..3` caps + mass-matched, AUROC, 128-coalitions | **Complete** (awaiting collaborator's 96 seqs & 126 probe archive for direct diff) | `results/phaseA_extended_results.json` |
| **Phase B** | 384-token descriptors (`k=0,1,127`), 8-subset in/out/both factorial, 128 single-dim + 30 matched triplets, 72/384 prompts, `k0×k127` swaps, Q/K/gap/post-triple `d=1` cap | **Complete** | `results/phaseB_results.json`, 4 CSVs |
| **Phase C** | OOV audit, 20-quadruplet schema, zero-OOV 4-source strict matching (`n=32`), cross-ref matrix, nested history `2..64/full`, `0..50%` corruption sweeps & shuffles | **Partial** (local 4-source zero-OOV complete; Modern Chinese corpus, broader EIM-1 archive & Jianing's 20 quadruplets not locally available) | `results/phaseC_results.json`, `protocol/quadruplets_20_schema.json` |
| **Verification & Package** | 9 automated invariant tests, 5 XML-validated SVGs, comparison CLI, hygiene-checked `shareable_package/` | **Complete** | `results/verification_tests.json`, `shareable_package/` |

---

## 2. Phase 0 — Contract & Precision Parity

- **Implementation & precision checks (`protocol/protocol_v1.json`):**
  - Clean-room `src/daughter.py` vs `DaughterEngine` (CPU `float64`) on all 42 probes + Passages A & B: `max |ΔP| = 4.44e-16`.
  - CPU `float64` vs GPU `float64`: `max |ΔP| = 1.44e-15`.
  - CPU `float64` vs GPU `float32`: `max |ΔP| = 2.58e-07` (`< 1e-6`).
  - Full vs incremental teacher-forced forward pass on Passages A & B: `max |ΔP| = 8.88e-16`.
- **Splits recovered & exported (`protocol/reference_splits/`):**
  - Original Generated `600/400` (`results/heldout_poems_1000.json`, fingerprint `c32ce3f73f2ddd43`, `0` overlap, `0` internal duplicates, length 48).
  - Original External `400/400` (pinned MIT `chinese-poetry` commit `b8594f81a8`, seed `30001`, fingerprint `382c3f96364eaee2`, `0` overlap, length ≤ 48).
  - Independent `48/48` 64-character `temp=0.85` sensitivity sample (seeds `1228000..1228095`, fingerprint `8cd29e3be5bb3358`, `0` overlap, `613` eligible punctuation targets excluding first target, `146` internal `~`). Clearly labeled as an independent sensitivity split, **not** an exact replication of Jianing's 96 archived sequences (`617` punct targets).

---

## 3. Deliver-First & Phase A — Implementation Alignment

![Figure 1: Implementation Parity](figures/fig1_parity.svg)

### 3.1 Exact Deterministic Parity (21/21 Checks Within Rounding Interval)
- **376 Han character start prompts (`deliver_first/han376_start_prompts.csv`):** All **12/12** thread observations match within exact rounding intervals:
  - `X` alone `P(。)`: `20.4396%` (reported `20.44%`); `~X` clean: `6.8702%` (`6.87%`); L0 zero: `8.2390%` (`8.24%`); L1 zero: `9.9282%` (`9.93%`); joint zero: `22.9926%` (`22.99%`); L0 zero + L1 clean-output clamp: `15.0144%` (`15.01%`); L0 pos-1 leave-one-out mean: `6.6789%` (`6.68%`).
  - Mean `L1H0` attention to `~`: `70.4821% → 93.2040%` (`70.48% → 93.20%`).
  - All-RMS-frozen L0 zero free / clamped: `10.6877% / 13.8080%` (`10.69% / 13.81%`).
  - Exact spot check `~債` L0 zero: `25.994759%` (`25.994759…%`).
- **42 Exact Probes (`deliver_first/probes_42_triples.csv`):** Verified `39` non-punctuation and `3` period targets; context lengths `1/2/3` have counts `31/9/2`. All **9/9** reported period-triple percentages match: `~債` `13.2177 / 25.9948 / 26.4599%` (`13.22/25.99/26.46`), `~了` `28.1176 / 48.9941 / 49.1160%` (`28.12/48.99/49.12`), `~雨` `18.1158 / 22.0698 / 31.4940%` (`18.12/22.07/31.49`).
- **Archival Passages A (Turing, 51 chars, 9 punct) & B (Laplace, 53 chars, 11 punct):**
  - **Clean `d=1` attention matches to `0.00 pp`:** Passage A `57.74%` (`57.74%`), Passage B `54.38%` (`54.38%`).
  - Under fixed-reference position-matched mean (using our `gen400` len-48 ref with logged tail fallback at `t≥48`, and our `sens48` len-64 ref with zero fallback):
    - **Passage A:** `d=1` `57.74 → 64.68%` (`sens48`: `64.90%`; Jianing: `64.64%`), `C = +0.1300` (`+0.1152`; `+0.119`), `A-clamp = +0.2477` (`+0.2451`; `+0.246`), `frozen C = -0.0127` (`-0.0112`; `-0.016`).
    - **Passage B:** `d=1` `54.38 → 60.84%` (`sens48`: `60.64%`; Jianing: `61.01%`), `C = +0.2649` (`+0.2483`; `+0.267`), `A-clamp = +0.2251` (`+0.2100`; `+0.228`), `frozen C = +0.0884` (`+0.0844`; `+0.091`).
  - **Negative/divergent findings on A & B:** (i) Passage A's `frozen C` is slightly **negative** (`-0.013` / `-0.011`) despite large `A-clamp` (`+0.248`), showing RMSNorm rescaling + OV cascade offset QK benefit on A; (ii) under **zero ablation**, Passage B flips sign to `C = -0.0342`, `A-clamp = -0.0687` (vs `+0.265` under pos-mean).

### 3.2 Full Split Results, Distance Caps, and 128-Coalition Screens

![Figure 2: Routing vs Predictive Benefit](figures/fig2_routing_vs_loss.svg)

| Split (Pos-Mean, Normal RMS) | Punct `C_AV` [95% CI] (Equal-Text) | Punct `C_A` (QK) | Punct `C_V` (OV) | Frozen `C_AV` | Joint `I` | `d=1` Shift (`pp`) | `d=1` Cap | All-Tok `C_AV` | `ΔAUROC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen 600/400** (`5,635` punct) | `+0.2082 [+0.1934,+0.2236]` (`+0.1998`) | `+0.2366` | `-0.0078` | `+0.1361` | `+0.3508` | `50.92→62.15` (`+11.24`) | `+0.0923` | `+0.0408` | `+0.0218` |
| **Sens 48/48** (`613` punct, 64ch) | `+0.2214 [+0.1818,+0.2610]` | `+0.2437` | `+0.0028` | `+0.1622` | `+0.3399` | `49.61→61.60` (`+11.99`) | `+0.0928` | `+0.0486` | `+0.0230` |
| **Ext 400/400** (`~40%` OOV) | `+0.0291 [+0.0155,+0.0433]` | `+0.0820` | `-0.0528` | `+0.0161` | `+0.1323` | `58.85→61.50` (`+2.65`) | `+0.0409` | `+0.0002` | `-0.0000` |

- **Distance specificity & mass-matched controls (`Gen 600/400`, pos-mean):** Capping `d=1` (`4,530/5,635` punct rows modified, mean removed mass `0.1259`) incurs `+0.0923 [+0.0859,+0.0989]` (`t≥3` common eligible subset: `+0.0927`). By contrast, capping `d=0` (`+0.0047`), `d=2` (`-0.0057`), or `d=3` (`-0.0003`) is near-zero or negative, and **mass-matched controls** removing the exact `d=1` removed mass from `d=0/2/3` yield `+0.0098`, `-0.0312`, and `-0.0280` respectively.
- **Last-position-only vs all-positions check (`Gen 600/400`, `final_period_only`, `n=118`):** Applying `L0H0` pos-mean and `L1H0` clamp at the last position only yields `C_AV = +0.2746 [+0.1936,+0.3530]`, slightly *higher* than all-positions (`+0.2399 [+0.1457,+0.3310]`), confirming compensation does not require upstream sequence-wide perturbation accumulation.
- **Zero & 3× Donor baselines (`Gen 600/400`, punct):** `donor_3x` yields `C_AV = +0.1359 [+0.1229,+0.1493]` (`C_A = +0.1632`); `zero` yields `C_AV = +0.0261 [+0.0131,+0.0390]` (`C_A = -0.0058`), showing zero ablation behaves markedly differently from mean/donor interventions on long generated texts.
- **128-coalition Shapley screens (`v(S) = -NLL`, efficiency error `≤ 3.55e-15`):** Pairwise Shapley interaction `I(L0H0, L1H0)` on punctuation is strongly redundant under symmetric mean ablation (`-0.3560` Gen600, `-0.1350` Ext400) and weaker under zero ablation (`-0.0599` Gen600, `-0.1699` Ext400).

---

## 4. Phase B — What Changes Routing vs Predictive Benefit

![Figure 3: Descriptor Ablations, Q/K Patching & Swaps](figures/fig3_descriptor_interactions.svg)

### 4.1 Descriptor Orientation & Exact Membership (`B1`)
- `W["descriptors"]` has shape `[128, 384]` (`[k, token_id]`). Strict positive (`> 0`) membership matches reported sets **exactly** (`0` extra, `0` missing):
  - `k=0` (9 tokens): space, `，`, `~`, `。`, `\n`, `？`, `！`, `呀`, `啊`.
  - `k=1` (5 tokens): `~`, `。`, `\n`, `？`, `！`.
  - `k=127` (8 tokens): all 8 non-Han tokens (`~`, `＊`, `。`, `\n`, `，`, space, `？`, `！`).
- **`像` at `k=1`:** `-0.018414` (rank `138/384`, strictly negative — confirming the correction).
- **`＊` (id=1):** Unknown-token fallback in `Daughter.encode`, masked `-inf` in generation; `k127 > 0` (shares non-Han membership in `k127` while `k0 < 0, k1 < 0`).

### 4.2 Descriptor Ablation Factorial, 128-Dim Screen & 30 Matched Triplets (`B2`)
- **Output-only invariance audit:** Zeroing `{0,1,127}` on output descriptors produces `max |Δh1| = 0.0` and `max |ΔA10| = 0.0` on fixed teacher-forced inputs, yet reduces `C_A` from `+0.237` to `+0.120` (Gen600) and `+0.244` to `+0.131` (Sens48) purely by changing the unembed readout projection of punctuation logits.
- **Input-only `{0,1,127}` factorial (fresh caches & reference means per intervention):**
  - **Gen 600/400:** Base `C/C_A/frz = +0.208/+0.237/+0.136` → `-k0`: `+0.084/+0.092/+0.024` → `-k1`: `+0.165/+0.181/+0.098` → `-k127`: `+0.197/+0.222/+0.122` → **`-{0,1,127}`: `+0.061/+0.032/-0.017`** (`-86.5%` reduction in `C_A`!).
  - **Sens 48/48 (64ch):** Base `+0.221/+0.244/+0.162` → `-k0`: `+0.103/+0.101/+0.048` → `-k1`: `+0.169/+0.183/+0.110` → `-k127`: `+0.208/+0.226/+0.144` → **`-{0,1,127}`: `+0.075/+0.037/+0.003`** (`-84.8%` reduction in `C_A`, closely tracking Jianing's 48-seq `.244/.278/.168 → .069/.033/-.012`).
  - **Fixed-original-reference sensitivity** for triple removal still collapses `C_A` (`+0.054` input-only / `+0.025` both on Gen600; `+0.058 / +0.027` on Sens48).
  - **Structural extremes (Gen600):** Removing the *other 125* input descriptors while keeping `{0,1,127}` **increases** `C_A` to `+0.399` (`C_AV = +0.314`, baseline damage `+0.308`); removing `input.word` only also increases `C_A` to `+0.476` (`C_AV = +0.408`); removing all 128 input descriptors drops `C_A` to `+0.027` (`frz = -0.125`).
  - **30 matched unrelated triplets:** On Gen600, all 30 matched triplets leave `C_A` at **`+0.2417 ± 0.0069` (range `[+0.2329, +0.2667]`)** — `0/30` approach `+0.032`. (Note: `{0,1,127}` are extreme outliers in sparsity/prevalence and projected norm compared to the other 125 dims, so exact matching is impossible; matching residual is documented in `results/phaseB_results.json`.)
  - **Exploratory 125-dim screen (BH-FDR):** The single largest `C_A` drop outside `{0,1,127}` is `k=103` at only `-0.0061` nats (vs `-0.144` for `k=0` and `-0.055` for `k=1`).

### 4.3 Prompts `~你XY`, 384-ID Expansion & **Refutation of the Local `k0 × k127` Swap Hypothesis (`B3–B4`)**
- **72 prompts `~你XY`:** Clean `d=1` attention matches Jianing to **`0.00 pp`** across all 6 `X` characters (`呀 64.37%`, `啊 68.37%`, `， 57.09%`, `。 55.79%`, `＊ 53.08%`, `我 66.18%`). Under `gen400` pos-mean (`sens48` pos-mean), ablated `d=1` is `呀 65.59 (65.51)`, `啊 68.48 (68.39)`, `， 73.66 (76.69)`, `。 76.22 (78.58)`, `＊ 51.01 (51.99)`, `我 71.75 (72.01)` — see Discrepancy Log.
- **384-ID expansion (`results/phaseB_expand_384_X.csv`):** Across all 376 Han tokens, mean `d=1` shift is positive, while `呀`/`啊` sit near the bottom of Han shifts; across natural contexts in `Gen600`, `，` and `。` show strong positive shifts when appearing at `d=1`.
- **Negative / contradictory finding — Reciprocal swaps at `X` refute a pure `k0 × k127` local mechanism:**
  - Swapping `{k0, k1, k127}` from `，`/`。` into `呀`/`啊` at `X` only shifts `d=1` routing by just **`+1.48 pp`** (`+0.66 → +2.15 pp`), and swapping from `呀`/`啊` into `，`/`。` shifts it by only **`-1.37 pp`** (`+18.50 → +17.13 pp`, *smaller* in magnitude than the matched unrelated 3-dim control `-1.68 pp`!).
  - Exact 3-way factorial contrasts on `d=1` routing show weak `k0 × k127` interaction (`+0.64 pp` particle→punct, `-0.14 pp` punct→particle) and negligible `k127` main effect (`-0.25 pp` / `+0.01 pp`).
  - **Root-cause decomposition (`呀 ↔ 。` at `X`):** Out of the `19.21 pp` gap (`+1.22` vs `+20.43 pp`), swapping `{k0, k1, k127}` accounts for only `+2.98 pp` (`呀←。`) / `-0.38 pp` (`。←呀`), whereas **learned `input.word` alone** accounts for `+9.85 pp` / `-11.68 pp` (`~55%`) and **all 128 descriptors** account for `+7.53 pp` / `-9.36 pp` (`~45%`).

### 4.4 Pre-Softmax Q/K Mechanics & Post-Triple `d=1` Cap (`B5`)
- **Query-side dominance (`Gen600` punct):** Clean `d=1` `50.92% → 62.15%` (`Δscore_gap = +0.520` nats = `+0.304` increase at `S[t,t-1]` minus `-0.216` drop in competing `logsumexp`, entropy `-0.167` nats).
  - **Patching clean `Q` only** snaps `d=1` back to **`51.13%`** and recovers **`+0.2190 / +0.2366` (`92.6%`)** of QK compensation!
  - **Patching clean `K` only** leaves `d=1` at **`61.11%`** and recovers only **`+0.0120` (`5.1%`)**!
  - On `~你(，/。)Y`, patching clean `Q` recovers `109.9%` (`74.94% → 54.60%` vs clean `56.44%`), while patching clean `K` (`74.83%`) or `K_raw` at `X` (`75.49%`) does almost nothing. Shifted-key assembly (`K_shifted[j] = [K_raw[j-1,:64], K_raw[j,64:]]`) verified to `0.0` error.
- **Post-triple `d=1` cap:** After removing input `{0,1,127}`, `d=1` capping still has a small residual effect of `+0.0314 [+0.0286,+0.0343]` on Gen600 (accounting for virtually all of the remaining `C_A = +0.032`).

---

## 5. Phase C — Resolving the Conflicting Corpus Results

![Figure 4: Context Length & Boundary Controls](figures/fig4_context_length.svg)
![Figure 5: Corruption Sweeps](figures/fig5_corruption_sweeps.svg)

### 5.1 OOV Audit & Zero-OOV Four-Source Matching (`C1–C3`)
- **Direct OOV audit:** Standard `external_400_400` eval has **`39.01%` input OOV** and **`39.73%` target OOV** (vs `0.00%` on `generated_600_400` and Passages A & B).
- **Strict 1:1 zero-OOV 4-source matching (`n=32` unique independent parent records per source, `reused_records=0`, matched on `len≈13.7–14.0`, `prev_boundary_dist≈5.6–6.0`, char log-freq, repetition, common `gen400` ref):**
  - **`daughter_gen`:** final-period `C = +0.1680` (`C_A = +0.1547`), all-punct `C = +0.1313` (`C_A = +0.1210`, `d=1 60.1→65.9%`).
  - **`tang`:** final-period `C = +0.1297` (`C_A = +0.1523`), all-punct `C = +0.1252` (`C_A = +0.1495`, `d=1 62.8→67.0%`).
  - **`song_ci_huajian`:** final-period `C = +0.1346` (`C_A = +0.3029`), all-punct `C = +0.1404` (`C_A = +0.2271`, `d=1 62.8→67.0%`).
  - **`yuanqu`:** final-period `C = +0.1191` (`C_A = +0.2210`), all-punct `C = +0.0445` (`C_A = +0.1477`, `d=1 58.9→63.9%`).
- **Key resolution — Cross-reference matrix reverses source ordering!** Evaluating all zero-OOV sources under **`gen400_ref`** vs **`ext400_ref`** (`~40%` OOV reference):
  - Putting `daughter_gen` itself on `ext400_ref` collapses its all-punct `C_AV` from **`+0.2082` down to `+0.0111`** (`C_A: +0.2367 → +0.0625`), actually *below* `tang` (`+0.0692`) and `song_ci_huajian` (`+0.0756`)!
  - Putting zero-OOV `tang` and `song_ci_huajian` on `gen400_ref` lifts them to **`+0.1647` and `+0.1946`**! Thus the earlier external collapse (`+0.029`) was heavily driven by calibrating the position-matched mean on an OOV-heavy reference corpus.

### 5.2 Nested History Length & Boundary Controls (`C4`)
- Across `n=80` independent common period targets (`L ∈ {2, 4, 8, 16, 32, 64, full}`):
  - At `L=2`, inserting synthetic `~` yields `C_AV = +0.020` (`C_A = +0.013`), whereas raw 2-char suffix without `~` is **negative** (`C_AV = -0.121`, `C_A = -0.010`).
  - By `L=8..32`, synthetic `~` vs raw genuine suffix converge almost identically (`L=16`: `C_AV +0.133 vs +0.138`, `C_A +0.172 vs +0.175`; `L=32`: `C_A +0.199 vs +0.196`), while clean `d=1` weight declines monotonically (`80.1% → 50.8%`).
- **Fixed-distance (`d=5`) prior boundary replacement:** Replacing a genuine boundary (`。`/`，`) with a non-boundary Han character (`的`) drops `C_AV` from `+0.037` to `-0.025` while leaving `C_A` nearly unchanged (`+0.157 → +0.161`), whereas swapping `。↔，` slightly raises both (`+0.063 / +0.195`).

### 5.3 Corruption Sweeps & Structural Controls (`C5`)
- **0→50% nested-mask sweeps (5 seeded draws, `Gen600`):**
  - **`<unk>` replacement:** Under **fixed clean calibration**, `C_AV` *rises* (`+0.208 → +0.287`); under **matched corrupted calibration**, `C_AV` *drops* (`+0.208 → +0.134`; at 40% `<unk>`, `+0.154`). Stratifying at 40% `<unk>`, positions where `<unk>` directly hit `d=1` actually show *larger* `C_AV` (`+0.211` matched / `+0.359` fixed) than clean `d=1` positions (`+0.121` / `+0.233`), even though `Δd=1` routing shift is smaller (`+7.25 pp` vs `+11.73 pp`).
  - **Frequency-matched in-vocab replacement:** Smoothly reduces `C_AV` (`+0.208 → +0.165` fixed, `+0.164` matched — calibration-invariant!).
  - **Consistent bijective Han substitution (`100%`):** Retains large compensation (`+0.312` fixed / `+0.184` matched; `C_A = +0.248 / +0.210`), proving the backup mechanism relies primarily on **positional/boundary structure and non-Han descriptors** rather than specific lexical semantics.
  - **Shuffled Han preserving punctuation** retains `C_AV = +0.139 / +0.141` (`C_A = +0.171 / +0.176`). **Post-audit fix on `line_order_shuffle`:** an earlier version of `phaseC_corpus_corruption.py` permuted variable-length clauses while leaving `tgt_orig` and `pmask` at unshuffled indices (producing a spurious collapse to `+0.012`). Rebuilding targets and punctuation masks from each permuted stream (verified across 10 seeds) shows **line-order shuffling preserves compensation**: `C_AV_p = +0.2088 ± 0.0038` under fixed `gen400` ref (paired diff `+0.0006 [-0.0100, +0.0027]`) and `+0.1949 ± 0.0039` under matched ref (paired diff `-0.0133 [-0.0214, -0.0089]`, `ΔAUROC = +0.021–0.022`).

---

## 6. Discrepancy Log

| Item | Our Observed Value | Thread Reported Value | Diagnosis |
|---|---|---|---|
| 376 Han (12 checks) & 3 probe triples (9 checks) | All 21/21 exact within rounding | Exact match | **Full parity** (prob diff `< 1e-6`, `~債` L0 zero `25.994759%` exact). |
| Passage A & B clean `d=1` | `57.74%`, `54.38%` | `57.74%`, `54.38%` | **Exact parity (`0.00 pp`)**. |
| Passage A & B pos-mean `C / A-clamp / froz` | A: `+0.130/+0.248/-0.013` (gen400), `+0.115/+0.245/-0.011` (sens48); B: `+0.265/+0.225/+0.088` (gen400) | A: `+0.119/+0.246/-0.016`; B: `+0.267/+0.228/+0.091` | Small `0.001–0.015` nat offset fully explained by different reference sequences (our 400-seq / 48-seq vs Jianing's 48 archived seqs). |
| 72 prompts `~你XY` clean vs ablated `d=1` | Clean: **exact 0.00 pp match** all 6 X; Ablated (`gen400` / `sens48`): `呀 65.59/65.51`, `啊 68.48/68.39`, `， 73.66/76.69`, `。 76.22/78.58` | `呀 61.66`, `啊 64.66`, `， 76.32`, `。 78.40` | Clean is exact; ablated differs on `呀/啊` (`+3–4 pp`) due to different position-3 reference mean (and note zero ablation gives `呀 62.28%`, `啊 64.19%`, closer to Jianing's direction on `呀/啊`). Needs shared reference vector to confirm exact parity. |
| `B2` triple ablation `C_A` on `Gen600` | `+0.032` (input-only) / `+0.025` (both, fixed orig ref) | Historical `.017` | Check whether historical `.017` used `float32`, both in+out, or all-positions mask incl `t=0`; here `C_A` drops `86.5%` (`+0.237 → +0.032`) on `Gen600` and `84.8%` (`+0.244 → +0.037`) on `Sens48`. |
| `B4` local `k0 × k127` swap at `X` | Shifts `d=1` by only `+1.48 pp` (`呀/啊←，/。`) / `-1.37 pp` (`，/。←呀/啊`) | Hypothesis expected large shift | **Refuted locally:** `~55%` of `呀↔。` gap comes from `input.word`, `~45%` from all 128 descriptors (global `{0,1,127}` removal works across *all* boundary tokens + query/key pathways, not a single-position `k0×k127` switch at `X`). |

---

## 7. Ordinary-Language Explanation & Surviving Alternatives

**What the interventions actually do:** When we replace `L0H0`'s output with its average value from other poems, `L0H0` can no longer tell Layer 1 whether the current position is near a clause boundary. In response, `L1H0`'s **query vector** (`Q` at the current token — `93%` of the effect!) changes so that `L1H0` shifts roughly `+11` percentage points more attention onto the immediately preceding character (`d=1`), which helps recover punctuation probability. Removing the three boundary-sensitive input descriptors `{k=0, 1, 127}` globally removes `85–87%` of that QK recovery (`0/30` matched random triplets come close).

**Surviving alternative explanations:**
1. **Structural/positional shortcut rather than semantic self-repair:** `100%` bijective Han scrambling preserves almost all compensation (`C_A = +0.210` to `+0.248`), so the mechanism operates primarily on structural boundary/non-Han features and positional rhythm rather than lexical meaning.
2. **Reference-calibration dependence:** Calibration baseline choice dramatically alters measured `C` (`+0.208` on clean `gen400_ref` vs `+0.011` on OOV-heavy `ext400_ref` for the *same* `daughter_gen` texts; and `+0.026` under zero ablation).
3. **Single checkpoint (`n = 1`, Step 400) & RMSNorm caveat:** Nothing here establishes training intent or developmental trajectory. Subsequent untrained random-scale controls (`experiments/init_priors_study/`) also showed that freezing all five RMSNorm denominators creates a `+0.23–+0.29` spurious artifact in high-scale random models, so `RMSNorm1`-only freezing (`experiments/final_mechanistic_pass/`) is preferred over all-RMSNorm freezing.

---

## 8. Contribution / Provenance Table & Missing Data Request

| Artifact / Source | Provenance | Shareable? |
|---|---|---|
| Step 400 weights | OpenAI CDN sampler HTML (`SHA-256: b64b573c...`), unpacked locally | No weights bundled; fetched via `./reproduce.sh --fetch` |
| `generated_600_400`, `sensitivity_48_48` | Model-generated sequences from Step 400 | Yes (included in `shareable_package/splits/`) |
| 42 exact probes & Passages A/B | Supplied in public GitHub issue (A/B from OpenAI EIM-1 report; training inclusion unknown) | Flagged for permission check before broader redistribution |
| External Tang / Song Ci / Huajianji / Yuanqu | Pinned MIT `chinese-poetry` (`b8594f81a8`) | Fetched on demand; raw texts excluded from package |

**Exact missing data needed from Jianing for bit-exact Phase A/C alignment:**
1. The **126 target probabilities** (`probes_42_triples.csv` equivalent) from Jianing's implementation for automated `< 1e-6` diffing via `compare_implementations.py`.
2. The **96 archived 64-character sequences** (exact token IDs or UTF-8 strings + `ref`/`eval` split indices) so both sides can run Passages A/B, the 72 `~你XY` prompts, and the 48-seq descriptor factorial on the **identical** reference mean.
3. The **20 matched quadruplets** (`set_id`, `source`, `parent_id`, exact text, `target_pos`) formatted per `protocol/quadruplets_20_schema.json`, plus provenance/license details for the Modern Chinese and EIM-1 corpora.

**Proposed next experiment:** Once the 96 archived sequences and 20 quadruplets are exchanged, run our `compare_implementations.py` diff to confirm `< 1e-6` agreement on all 126 probe probabilities and on Passages A/B under the shared 48-seq reference, then decompose *why* `Q10` at position `t` shifts when `L0H0` is ablated under `{k0, k1, k127}` removal vs `input.word` preservation across all four matched zero-OOV corpora (EIM-1, Daughter, Tang, Modern).
