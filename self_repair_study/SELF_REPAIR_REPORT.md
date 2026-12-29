# Exploratory Study: Compensatory Self-Repair in Daughter

> **Scope, Separation & Post-Audit Notice:** This is a standalone exploratory investigation housed in `self_repair_study/`, kept separate from the main manuscript ([PAPER_I_REPORT.md](../PAPER_I_REPORT.md)). All results characterize conditional `L0H0 -> L1H0` punctuation coupling on a single Step-400 checkpoint (`N = 1`). Two methodological updates from subsequent controls ([init_priors_study](../experiments/init_priors_study/REPORT.md) and [final_mechanistic_pass](../experiments/final_mechanistic_pass/REPORT.md)) apply to the interpretation below: (1) freezing **all five** RMSNorm denominators creates a `+0.23–+0.29` nat spurious compensation artifact in untrained high-scale random models (`B_ctrl_xavier`), so All-RMS-Frozen figures should not be used as standalone proof of active computation (`RMSNorm1`-only freezing in `final_mechanistic_pass` avoids this artifact); (2) Experiment D's linear chord interpolation $u(\alpha)$ shrinks intermediate activation variance (`0.5×` at $\alpha = 0.5$), confounding off-manifold norm shrinkage with circuit dynamics, so its "four dynamical regimes" framing is retired. All runs use read-only weights unpacked on demand via `src/fetch_assets.py`.

---

## Executive Summary

Building on the `L0H0 ↔ L1H0` punctuation redundancy observed in Paper I, we ran four targeted experiments (**A–D**) plus a 20-replica randomization battery and runtime QK/OV dissection across **`600` independent generated sequences** (`28,200` tokens; `5,636` punctuation, `8,813` repeated content, `11,587` non-repeated content; dataset fingerprint `c32ce3f73f2ddd43`) and **`400` deduplicated external MIT-licensed Chinese poems** (`10,667` in-vocab tokens; `2,289` punctuation, `503` repeated content, `6,898` non-repeated content; pinned commit `b8594f81a8`, dataset fingerprint `382c3f96364eaee2`, `0` eval/reference sequence overlap), using **strictly padding-masked position-matched means** on disjoint 400-doc reference splits and **3 independent length-matched donor permutations** for matched activation replacement. All JSON files (`self_repair_results.json`, `l0mlp_l1h1_supplement.json`, `rigorous_randomization_and_anatomy.json`, `d1_localization_results.json`, `punct_bias_audit.json`) share identical dataset fingerprints.

1. **Is `L0H0 → L1H0` genuine active downstream compensation? (All-token & false-positive check):** **Yes in-distribution on generated poems; does *not* survive out-of-distribution on external human poetry under Pos-Mean or Matched-Replacement.** Leading with **all-token** clamping protection (so a global punctuation bias cannot masquerade as repair):
   - **Generated poems (in-distribution):** All-token NLL improves across all 3 interventions (**`+0.0399 [+0.0360,+0.0439]` Pos-Mean**, `+0.0191` Zero, `+0.0202` Repl. 3×), binary punctuation **AUROC increases by `+0.0212` to `+0.0241`** (`AP +0.0371` to `+0.0510`, `BCE saved +0.0240` to `+0.0359`), and true-positive punctuation mass rises `8.3×` more than false-positive mass under Pos-Mean (`+4.35 pp` vs. `+0.52 pp`, selective log-odds gap `+0.2821`; false-positive mass *drops* under Zero `-1.68 pp` and Repl. `-0.19 pp`). On the punctuation subset (`+0.2082` Pos-Mean / `+0.1356` Repl.), `65%` (`+0.1361`) and `80%` (`+0.1098`) survive freezing **every intermediate and final RMSNorm denominator**.
   - **External human poetry (out-of-distribution, `~40%` `<unk>`):** All-token protection collapses to **`+0.0002 [-0.0037,+0.0041]` (Pos-Mean)** and turns **negative (`-0.0092 [-0.0134,-0.0045]`) under Matched-Replacement 3×**; non-punctuation NLL worsens across all three modes (`-0.0076` Pos-Mean, `-0.0188` Repl., `-0.0209` Zero). Under Pos-Mean and Repl., false-positive punctuation mass rises *more* than true-positive mass (`+0.26 pp` vs `+0.23 pp` Pos-Mean; `+0.53 pp` vs `+0.05 pp` Repl.) and **punctuation AUROC is flat or worse (`-0.0000` Pos-Mean, `-0.0036` Repl.)** — showing that the modest external punctuation-subset NLL gains (`+0.0291` / `+0.0261`) reflect an indiscriminate punctuation bias rather than discriminative self-repair. Only external Zero ablation retains a modest all-token/AUROC lift (`+0.0107` all-token, `+0.0109` AUROC, at the cost of `-0.0209` non-punct NLL and `+2.90 pp` hard FP rate).
2. **How widespread is self-repair across Daughter?** **Rare and tightly task- and distribution-localized.** Across all `19` strictly causal directed pairs `(u → d)`, only `L0H0 → L1H0` achieves consistent all-token + discriminative punctuation protection on generated poems (and even that fails to replicate all-token/AUROC on external Pos-Mean/Repl.). On repeated and non-repeated content characters, `L0H0 → L1H0` vanishes or turns negative (`-0.0379` to `+0.0036` nats). **The dominant behavior across the network is cascading error (anti-repair)**—notably `L0H0 → L0MLP` (`-0.1734` to `-0.2098` gen punct), `L0H0 → Pointer` (`-0.1088` to `-0.1869`), and `L0MLP → Pointer` (`-0.0844` to `-0.1239` ext all).
3. **How sensitive is apparent self-repair to methodology?** **Acutely sensitive — Zero ablation manufactures massive mean-offset compensation.** Under Zero ablation, `L0MLP → L1H1` appears to be the **single largest self-repair pathway in Daughter** (`+0.1352` gen / **`+0.5806` ext** on punctuation, surviving all-RMSNorm freezing!). Yet under Position-Matched Mean ablation (which preserves `L0MLP`'s static mean bias), `L0MLP → L1H1` collapses `5.8×` on generated poems (`+0.0232`) and **flips negative (`-0.0287`) on external poetry**. Thus `L1H1` compensates for the *unnatural removal of `L0MLP`'s static mean offset*, not its context-dependent computation.
4. **How does self-repair respond to partial damage (`0%–100%`)?** We observe **four dynamical regimes**: progressive convex acceleration (`L0H0 → L1H0` Pos-Mean), progressive late saturation (`L0H0 → L1H0` Matched-Replacement), high-threshold turn-on (`L0H0 → L1H0` Zero gen), and **non-monotonic destabilization / sign flip** (`L0MLP → L1H0` compensates at `25%–50%` damage then flips into cascading error at `75%–100%`).

---

## 1. Experiments A & B — Exhaustive Directed Compensation Map & Baseline Comparison

For each of the 6 upstream components (`L0H0, L0H1, L0MLP, L1H0, L1H1, L1MLP`) and all `19` strictly downstream causal targets (`L0MLP, L1H0, L1H1, L1MLP, Pointer`), we measure the **causal clamping penalty**:
$$\Delta \text{NLL}_{\text{clamp}}(u \to d) = \text{NLL}(u\text{ abl},\; d\text{ clamped to clean}) - \text{NLL}(u\text{ abl},\; d\text{ free}).$$
Positive values ($\Delta \text{NLL}_{\text{clamp}} > 0$) indicate compensation (preventing $d$ from reacting worsens loss); negative values indicate cascading error (preventing $d$ from reacting reduces loss). Compensation ratios $R_{\text{NLL}} = \Delta\text{NLL}_{\text{clamp}} / (\text{NLL}_{\text{clamp}} - \text{NLL}_{\text{intact}})$ are suppressed (`—`) whenever the denominator falls below `0.02` nats or flips sign in `>5%` of bootstrap replicates. All intervals are `1,000×` document-level cluster bootstrap 95% CIs ([self_repair_results.json](results/self_repair_results.json)).

### Baseline Comparison Table (Selected Key Pairs Across All 4 Token Subsets)

| Dataset & Pair | Intervention | `All` $\Delta\text{NLL}_{\text{clamp}}$ `[95% CI]` (Ratio) | `Punct` $\Delta\text{NLL}_{\text{clamp}}$ `[95% CI]` (Ratio) | `Rep Content` `[95% CI]` | `Non-Rep Content` `[95% CI]` |
|---|---|---:|---:|---:|---:|
| **Gen:** `L0H0 → L1H0` | Zero | `+0.0191 [+.015,+.023]` (`+12%`) | `+0.0261 [+.014,+.039]` (`+11%`) | `-0.0167 [-.022,-.011]` | `+0.0235 [+.018,+.029]` |
| **Gen:** `L0H0 → L1H0` | **Pos-Mean** | **`+0.0399 [+.036,+.044]` (`+22%`)** | **`+0.2082 [+.194,+.223]` (`+39%`)** | `-0.0076 [-.013,-.002]` | `-0.0059 [-.010,-.002]` |
| **Gen:** `L0H0 → L1H0` | **Repl. (3×)** | **`+0.0202 [+.017,+.024]` (`+7%`)** | **`+0.1356 [+.123,+.148]` (`+25%`)** | `-0.0084 [-.014,-.003]` | `-0.0077 [-.012,-.003]` |
| **Ext:** `L0H0 → L1H0` | Zero | `+0.0107 [+.006,+.015]` (`+16%`) | **`+0.1267 [+.114,+.139]` (`+42%`)** | `-0.0046 [-.024,+.018]` | `-0.0379 [-.043,-.033]` |
| **Ext:** `L0H0 → L1H0` | Pos-Mean | `+0.0002 [-.004,+.004]` (`+1%`) | **`+0.0291 [+.014,+.043]` (`+11%`)** | `+0.0036 [-.013,+.021]` | `-0.0107 [-.015,-.007]` |
| **Ext:** `L0H0 → L1H0` | Repl. (3×) | `-0.0092 [-.013,-.005]` (`-8%`) | **`+0.0261 [+.011,+.040]` (`+7%`)** | `-0.0058 [-.023,+.010]` | `-0.0151 [-.020,-.010]` |
| **Gen:** `L0MLP → L1H1` | **Zero** | `+0.0126 [+.011,+.014]` (`+14%`) | **`+0.1352 [+.130,+.140]` (`+56%`)** | `-0.0182 [-.020,-.016]` | `-0.0210 [-.023,-.019]` |
| **Gen:** `L0MLP → L1H1` | Pos-Mean | `-0.0056 [-.007,-.004]` (`-6%`) | `+0.0232 [+.019,+.027]` (`+20%`) | `-0.0116 [-.013,-.010]` | `-0.0070 [-.008,-.006]` |
| **Ext:** `L0MLP → L1H1` | **Zero** | **`+0.1055 [+.101,+.111]` (`+31%`)** | **`+0.5806 [+.572,+.589]` (`+38%`)** | `-0.0677 [-.084,-.051]` | `-0.0441 [-.048,-.040]` |
| **Ext:** `L0MLP → L1H1` | Pos-Mean | **`-0.0215 [-.025,-.019]` (`-16%`)** | **`-0.0287 [-.033,-.025]` (`-11%`)** | `-0.0269 [-.034,-.019]` | `+0.0171 [+.015,+.020]` |
| **Gen:** `L0MLP → L1H0` | Pos-Mean | `+0.0054 [+.003,+.007]` (`+5%`) | `+0.0670 [+.060,+.073]` (`+43%`) | `-0.0055 [-.008,-.003]` | `-0.0137 [-.016,-.012]` |
| **Ext:** `L0MLP → L1H0` | Zero / Repl. | `-0.0936` / `-0.0424` *(cascades!)* | **`-0.4903` / `-0.1015`** *(cascades!)* | `+0.0629` / `-0.0413` | `+0.0535` / `-0.0211` |
| **Gen:** `L0H0 → L0MLP` | Pos-Mean / Repl. | `-0.0747` / `-0.1163` *(cascades)* | **`-0.1734` / `-0.2098`** *(cascades)* | `-0.0386` / `-0.0814` | `-0.0641` / `-0.1066` |
| **Gen:** `L0H0 → Pointer` | Pos-Mean / Repl. | `-0.0446` / `-0.0907` *(cascades)* | **`-0.1088` / `-0.1869`** *(cascades)* | **`-0.0445` / `-0.1643`** | `-0.0233` / `+0.0114` |

**Preserved Negative Results:**
- **No Pointer Self-Repair:** Across all 6 upstream components and all 3 interventions, `Pointer` almost never compensates for upstream ablation—instead, it consistently **amplifies damage** on repeated content (`-0.0445` to `-0.1643` for `L0H0 → Pointer`) because corrupted residual streams corrupt `pointer.{q,k}` matching.
- **No Broad Content-Token Self-Repair:** On punctuation, `L0H0 → L1H0` is the only pair achieving consistent positive clamping deltas across all 6 cells; on content tokens, smaller consistent positive deltas also occur for `L1H0 → L1MLP` (`+0.0014` to `+0.0247` nats across all 6 cells on `all` and `rep_content`) and `L0MLP/L1MLP → Pointer` on non-repeated content.
- **`L0H1 → *` and `L1H1 → *` Show Negligible Repair:** Ablating the broad-context heads produces near-zero or slightly negative clamping deltas on nearly all downstream targets (except a mild `L0H1 → L1H0` external punct effect of `+0.0206–0.0452` under Pos-Mean/Repl that does *not* replicate on generated poems).

![Self-Repair Figure 1: Exhaustive 19-Pair Compensation Heatmap](figures/sr_fig1_compensation_heatmap.svg)

---

## 2. Experiment C — Compensation Isolation, Normalization Controls & Logit Decomposition

To separate **(i) active downstream computation**, **(ii) passive RMSNorm rescaling**, and **(iii) nonlinear softmax curvature**, we evaluated **Linear Direct `u`-Only**, **Free**, **Final-RMSNorm-Frozen**, and **All-RMSNorms-Frozen** (freezing every intermediate `L0_attn, L0_mlp, L1_attn, L1_mlp` and `final` RMS denominator at clean values), plus the exact 3-way target-logit decomposition $\Delta C_d^{\text{free}} = \underbrace{\gamma_{\text{clean}}\langle\Delta d, U_y\rangle}_{\text{Active Comp}} + \underbrace{(\gamma_{\text{abl}}-\gamma_{\text{clean}})\langle d_{\text{clean}}, U_y\rangle}_{\text{Passive Final-RMS}} + \underbrace{(\gamma_{\text{abl}}-\gamma_{\text{clean}})\langle\Delta d, U_y\rangle}_{\text{Cross}}$ ([self_repair_results.json](results/self_repair_results.json), [l0mlp_l1h1_supplement.json](results/l0mlp_l1h1_supplement.json)):

| Dataset, Pair & Mode (Punctuation) | `u` Direct-Only $\Delta$NLL | Free $\Delta\text{NLL}_{\text{clamp}}$ | **Final-RMS Frozen** | **ALL-RMS Frozen** | Active Comp ($\gamma_c \Delta d$) | Passive Final-RMS | All-RMS-Frz Comp |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gen `L0H0→L1H0` (Pos-Mean)** | `+0.0851` | **`+0.2082`** | **`+0.1637`** (`79%`) | **`+0.1361`** (`65%`) | **`+0.2512`** | `+0.0432` | **`+0.2261`** |
| **Gen `L0H0→L1H0` (Repl.)** | `+0.1024` | **`+0.1368`** | **`+0.1107`** (`81%`) | **`+0.1098`** (`80%`) | **`+0.1791`** | `+0.0362` | **`+0.1642`** |
| **Ext `L0H0→L1H0` (Zero)** | `-0.0113` | **`+0.1267`** | **`+0.1114`** (`88%`) | **`+0.0898`** (`71%`) | **`+0.1682`** | `+0.0391` | **`+0.1369`** |
| **Ext `L0H0→L1H0` (Pos-Mean)** | `+0.0873` | **`+0.0291`** | **`+0.0255`** (`88%`) | **`+0.0161`** (`55%`) | **`+0.0211`** | `+0.0336` | **`+0.0029`** |
| **Gen `L0MLP→L1H0` (Pos-Mean)** | `+0.0788` | `+0.0670` | `+0.0637` (`95%`) | **`+0.0905`** (`135%`) | `+0.1677` | `+0.0221` | `+0.2020` |
| **Gen `L0MLP→L1H1` (Zero)** | — | **`+0.1352`** | `+0.1220` (`90%`) | **`+0.1066`** (`79%`) | **`+0.2745`** | `-0.0024` | **`+0.2166`** |
| **Gen `L0MLP→L1H1` (Pos-Mean)** | — | `+0.0232` | `+0.0160` | `+0.0168` | `+0.0182` | `-0.0022` | `+0.0083` |
| **Ext `L0MLP→L1H1` (Zero)** | — | **`+0.5806`** | `+0.3981` (`69%`) | **`+0.4086`** (`70%`) | **`+0.5214`** | `-0.2089` | **`+0.5343`** |
| **Ext `L0MLP→L1H1` (Pos-Mean)** | — | **`-0.0287`** | `-0.0274` | `+0.0281` | `-0.0485` | `-0.0730` | `+0.0280` |
| **Gen `L0H0→L0MLP` (Pos-Mean)** | `+0.0851` | `-0.1734` | `-0.1358` | `-0.1779` | **`-0.3226`** | **`+0.1653`** | **`-0.3809`** |

**Key Takeaways from Experiment C:**
1. **`L0H0 → L1H0` Retains Substantial Active Computation When RMSNorms Are Frozen:** On generated poems, `65%–80%` of free clamping protection survives even with every RMSNorm frozen (`+0.1361` Pos-Mean, `+0.1098` Repl). On external poetry, `71%` (`+0.0898`) survives under Zero ablation and `55%` (`+0.0161`, 95% CI `[-0.0007, +0.0323]`) survives under Pos-Mean ablation (note that on external Pos-Mean, the net effect is modest because strong positive QK compensation `+0.1431` is nearly offset by a `-0.1319` negative OV cascade, as shown in Section 5!).
2. **Passive Final-RMSNorm Rescaling Masks Cascading Error in MLPs:** On `L0H0 → L0MLP` (Gen Pos-Mean), passive final-RMSNorm rescaling injects `+0.1653` nats of apparent positive logit boost—partially hiding `L0MLP`'s `-0.3226` nat active computational breakdown.
3. **`L0MLP → L1H1` Zero-Ablation Repair Is Mean-Offset Compensation:** Even with all RMSNorms frozen, `L1H1` computes `+0.2166` (gen) / `+0.5343` (ext) nats of punctuation logit when `L0MLP` is zeroed—yet drops to `+0.0083` / `+0.0280` under position-matched mean ablation (`-0.0287` free NLL on external poetry).

![Self-Repair Figure 2: Clamping Isolation & RMSNorm Controls](figures/sr_fig2_isolation_and_rms_controls.svg)

---

## 3. Experiment D — Partial Damage Interpolation (`0%, 25%, 50%, 75%, 100%`)

Interpolating $u(\alpha) = (1-\alpha) u_{\text{clean}} + \alpha u_{\text{abl}}$ across $\alpha \in \{0, 0.25, 0.50, 0.75, 1.0\}$ reveals **four distinct dynamical regimes** on punctuation (`clamp_extra_nll` in nats):

| Dynamical Regime | Pair, Dataset & Mode | `0%` | `25%` | `50%` | `75%` | `100%` | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| **1. Progressive Convex** | Gen `L0H0→L1H0` (Pos-Mean) | `0.000` | `+0.025` | `+0.073` | `+0.142` | **`+0.208`** | Smooth, accelerating compensation |
| **1. Progressive Convex** | Ext `L0H0→L1H0` (Zero) | `0.000` | `+0.010` | `+0.033` | `+0.074` | **`+0.127`** | Smooth progressive compensation on external poetry |
| **2. Late Saturation** | Gen `L0H0→L1H0` (Repl.) | `0.000` | `+0.026` | `+0.071` | `+0.116` | **`+0.137`** | Marginal gain halves from `50–75%` (`+0.045`) to `75–100%` (`+0.021`) |
| **3. High Threshold** | Gen `L0H0→L1H0` (Zero) | `0.000` | `-0.012` | `-0.016` | `-0.004` | **`+0.026`** | Mild cascade through `75%`; flips positive only at `100%` |
| **4. Non-Monotonic Destabilization** | Gen `L0MLP→L1H0` (Zero) | `0.000` | `+0.013` | **`+0.022`** | `+0.021` | `+0.000` | Compensates moderate damage (`25–75%`), collapses at `100%` |
| **4. Non-Monotonic Sign Flip** | Ext `L0MLP→L1H0` (Repl.) | `0.000` | **`+0.016`** | `+0.015` | **`-0.023`** | **`-0.100`** | Compensates up to `50%`, then flips into cascading error |
| **Anti-Repair (Cascade)** | Gen `L0H0→L0MLP` (Pos-Mean) | `0.000` | `-0.015` | `-0.043` | `-0.094` | **`-0.173`** | Strictly monotonic error amplification across all $\alpha$ |

![Self-Repair Figure 3: Partial Damage Interpolation Curves](figures/sr_fig3_partial_damage_curves.svg)

---

## 4. Rigorous 20-Replica Randomization Battery (Circuit-Specificity Controls)

To test whether `L0H0 → L1H0` punctuation compensation depends specifically on the trained participating heads rather than generic architecture or activation-norm shrinkage, we evaluated **20 independent replicas per randomized condition** across `600` generated sequences (`5,636` punct tokens) and `400` deduplicated external poems (`2,289` punct tokens), recomputing strictly padding-masked position-matched `L0H0` means fresh for every replica ([run_rigorous_randomization.py](src/run_rigorous_randomization.py), [rigorous_randomization_and_anatomy.json](results/rigorous_randomization_and_anatomy.json)). We tested three separate randomization controls—(a) std-matched Gaussian, (b) **output-norm-matched Gaussian** (rescaling `W_o` to match trained head output norm), and (c) **SVD-spectrum-preserving orthogonal rotations**—and report **both** explicit replica counts: `> 0` (any positive protection) and `>= orig` (matching or exceeding the intact model; $p_{\text{emp}} = (1 + \#\{\ge\text{orig}\})/21$):

| Condition (`20` replicas each; Position-Matched Mean) | Gen BaseP | Gen Clamp Free (Mean ± SD) | Gen `>0` / `>=orig` (`p`) | Ext BaseP | Ext Clamp Free (Mean ± SD) | Ext `>0` / `>=orig` (`p`) |
|---|---:|---:|---|---:|---:|---|
| **Original Daughter (1)** | `1.256` | **`+0.2082`** (`aRMS +0.136`) | — | `1.952` | **`+0.0291`** (`aRMS +0.016`) | — |
| **Unrelated `L0H1` (Norm-Match)** | `1.289` | **`+0.2433 ± .012`** | `20/20` / `20/20` (`1.000`) | `2.068` | **`+0.0533 ± .030`** | `18/20` / `16/20` (`0.809`) |
| **Unrelated `L0H1` (SVD Ortho)** | `1.309` | **`+0.2723 ± .005`** | `20/20` / `20/20` (`1.000`) | `1.978` | **`+0.1027 ± .013`** | `20/20` / `20/20` (`1.000`) |
| **Unrelated `L1H1` (Norm-Match)** | `1.264` | **`+0.2089 ± .004`** | `20/20` / `11/20` (`0.571`) | `1.738` | **`+0.0296 ± .003`** | `20/20` / `10/20` (`0.524`) |
| **Unrelated `L1H1` (SVD Ortho)** | `1.257` | **`+0.2136 ± .002`** | `20/20` / `20/20` (`1.000`) | `1.711` | **`+0.0316 ± .001`** | `20/20` / `20/20` (`1.000`) |
| **Full Trainable (Gauss Std / SVD)** | `2.256 / 2.352` | `+0.0023±.003` / `-0.0002±.004` | `16/20,9/20` / **`0/20,0/20`** (`0.048`) | `2.851 / 2.938` | `+0.0001±.012` / `+0.0056±.011` | `11/20,14/20` / `0/20,1/20` |
| **Rand. `L0H0` (Norm-Match / SVD)** | `1.422 / 1.450` | `-0.0227±.026` / `-0.0087±.010` | `4/20,5/20` / **`0/20,0/20`** (`0.048`) | `2.193 / 2.157` | `-0.0039±.027` / `-0.0012±.009` | `8/20,10/20` / `4/20,0/20` |
| **Rand. `L1H0` (Norm-Match / SVD)** | `1.322 / 1.305` | **`-0.0043±.014` / `+0.0019±.008`** | `9/20,12/20` / **`0/20,0/20`** (`0.048`) | `2.207 / 2.165` | **`-0.0106±.021` / `+0.0019±.007`** | `5/20,13/20` / `1/20,0/20` (`0.095,0.048`) |
| **Rand. `L1H0` QK-Only (SVD)** | **`1.113`** | **`+0.0022 ± .002`** (`aRMS -0.077`) | `17/20` / **`0/20`** (`0.048`) | **`1.789`** | **`-0.0409 ± .001`** (`aRMS -0.125`) | **`0/20`** / **`0/20`** (`0.048`) |
| **Rand. `L1H0` OV-Only (Norm / SVD)** | `1.323 / 1.305` | `+0.0103±.013` / `+0.0015±.012` | `15/20,12/20` / **`0/20,0/20`** (`0.048`) | `2.181 / 2.168` | `+0.0053±.018` / `+0.0005±.010` | `14/20,10/20` / `2/20,0/20` |

**Calibrated Interpretation & Explicit Caveats:**
- **Depends specifically on the trained `L0H0` and `L1H0` weights:** `rand_L1H0_norm_matched` matches the intact head's output norm (`0.453` vs. `0.459`) and sits near `rand_L0H1_norm_matched`'s baseline punctuation NLL (`1.322` vs. `1.289`), yet drives generated clamping protection to **`-0.0043 ± 0.014` (`0/20` reach Original, `p = 0.048`)** while unrelated-head randomizations (`L0H1`, `L1H1`) stay positive in **`80/80` Generated (`71/80 >= orig`)** and **`78/80` External (`66/80 >= orig`)** replicas.
- **Both QK and OV inside `L1H0` are jointly necessary (and `rand_L1H0_QK`'s lower punct NLL is a false-positive artifact):** Randomizing `L1H0.QK` alone lowers punctuation-only NLL (`1.256 → 1.113` Gen; `1.952 → 1.789` Ext), but Section 5.2 shows this is strictly a **global punctuation bias**: it *worsens* all-token NLL (`+0.0205` Gen / `+0.0624` Ext), inflates hard false-positive punctuation (`11.89% → 15.87%` Gen; `21.57% → 38.12%` Ext), and degrades punctuation AUROC (`-0.0073` Gen / `-0.0529` Ext), while eliminating dynamic compensation (`+0.0022` Gen / `-0.0409` Ext; `-0.077` / `-0.125` All-RMS-Frozen).
- **Important statistical limitations:** With `N = 20` replicas per condition, the minimum attainable empirical $p$-value is `1/21 ≈ 0.0476`; on external poetry, `rand_L1H0_norm_matched` has `1/20` reaching Original (`p = 0.095`) due to higher variance (`SD = 0.0211`) around a smaller effect (`+0.0291`). Moreover, randomized weight replicas are not exchangeable draws from training trajectories, so these controls demonstrate **dependence on the trained `L0H0`/`L1H0` circuit** rather than establishing the optimization dynamics that created it during training.

![Self-Repair Figure 4: 20-Replica Rigorous Randomization Battery](figures/sr_fig4_rigorous_randomization.svg)

---

## 5. Microscopic Circuit Mechanism: QK Attention Re-Routing vs. Value-Side Cascade

To isolate how `L1H0` responds on the intact trained model, we performed runtime surgery inside `L1H0`—independently clamping **only its attention pattern $A$ (QK)**, **only its value tensor $V$ (OV)**, both (`A + V`), or **`L0MLP`**—and explicitly quantified the **non-additive QK×OV interaction** $(T_{AV} - T_A - T_V)$ with 1,000× document-level bootstrap 95% CIs ([rigorous_randomization_and_anatomy.json](results/rigorous_randomization_and_anatomy.json)):

| Runtime Surgery on Intact Daughter (Punctuation) | Gen Free `[95% CI]` | Gen All-RMS-Frozen `[95% CI]` | Ext Free `[95% CI]` | Ext All-RMS-Frozen `[95% CI]` |
|---|---:|---:|---:|---:|
| **Total `L1H0` Clamping (`A + V`)** | `+0.2082 [+.1931,+.2225]` | `+0.1361 [+.1232,+.1482]` | `+0.0291 [+.0155,+.0433]` | `+0.0161 [-.0007,+.0323]` |
| **Clamp Attention Pattern $A$ Only (QK change)** | **`+0.2365 [+.2244,+.2498]`** | **`+0.2146 [+.2045,+.2260]`** | **`+0.0820 [+.0702,+.0936]`** | **`+0.1431 [+.1292,+.1570]`** |
| **Clamp Value Tensor $V$ Only (OV change)** | **`-0.0078 [-.0155,-.0001]`** | **`-0.0806 [-.0881,-.0739]`** | **`-0.0528 [-.0602,-.0457]`** | **`-0.1319 [-.1383,-.1250]`** |
| **Non-Additive Interaction (`Total − A − V`)** | `-0.0206 [-.0234,-.0180]` | `+0.0022 [+.0005,+.0038]` | `-0.0000 [-.0012,+.0012]` | `+0.0049 [+.0034,+.0064]` |
| **Direct `L0H0 → L1H0` (`L0MLP` clamped)** | `+0.0869 [+.0783,+.0948]` (`42%`) | `+0.0992 [+.0908,+.1076]` (`73%`) | `+0.0209 [+.0138,+.0277]` (`72%`) | `+0.0492 [+.0401,+.0591]` |

**Microscopic Findings:**
1. **Attention-Pattern (QK) Re-Routing Drives Protection While Value-Stream (OV) Changes Cascade:** Clamping `L1H0`'s attention pattern $A$ alone incurs a larger punctuation penalty (`+0.2365` Gen / `+0.0820` Ext; `+0.2146` / `+0.1431` All-RMS-Frozen) than clamping the full head (`+0.2082` / `+0.0291`). Conversely, clamping `L1H0`'s value input $V$ alone is **negative** (`-0.0078` Gen Free, upper CI `-0.0001` near zero, strengthening to `-0.0806` All-RMS-Frozen; `-0.0528` Ext Free / `-0.1319` All-RMS-Frozen), and the linear OV transfer $\langle A_{\text{clean}}(\Delta h_{\text{L0H0}}/r_1) W_{\text{OV}}^{\text{L1H0}}, U_{\text{punct}} \rangle$ is likewise negative (`-0.0488` Gen / `-0.0522` Ext). Because $A$ and $V$ interact nonlinearly (interaction `-0.0206` Gen Free; near-zero `-0.0000` Ext Free), we report the full factorial table rather than treating `A` and `V` as a strictly additive mediation split.
2. **Inward Attention Shift to `d = 1`:** When `L0H0` is mean-ablated at punctuation positions, `L1H0`'s attention pattern shifts (`TV = 0.184` Gen / `0.109` Ext): mean attention distance **contracts inward from `1.98 → 1.59` tokens** (`1.94 → 1.80` Ext), and attention weight on the immediately preceding character (`d = 1`) **increases from `50.9% → 62.1%` Gen (`58.9% → 61.5%` Ext)**.
3. **Both Direct and `L0MLP`-Mediated Pathways Contribute:** Clamping `L0MLP` retains `42%` (Free) to `73%` (All-RMS-Frozen) of `L0H0 → L1H0` protection on generated poems and `72%` (Free) on external poetry, showing that `L1H0`'s QK response reacts both directly to the missing `L0H0` residual stream and to `L0MLP`'s intermediate downstream change.

### 5.1 Causal Localization: Selective `d = 1` Attention Intervention

To test whether `L1H0`'s compensatory QK response is specifically localized to its `d = 1` increase rather than general attention-pattern changes, we applied an **exact KL-minimal attention projection** ([run_d1_localization.py](src/run_d1_localization.py), [d1_localization_results.json](results/d1_localization_results.json)) that caps $A^*_{t,t-1} = \min(A^{\text{abl}}_{t,t-1}, A^{\text{clean}}_{t,t-1})$ while preserving $A^{\text{abl}}(j \mid j \neq t-1)$ identically (`non_d1_cond_tv_vs_abl = 0.000000`). We paired this necessity test with a sufficiency test (`only_d1_inc_allowed`: allowing *only* the `d = 1` increase from $A^{\text{clean}}$) and identical distance-specificity controls on `d = 0`, `d = 2`, `d = 3`, and `d ≥ 2`:

| Selective Attention Surgery (`V` free; `1,000×` Doc Bootstrap) | Gen Free Loss `[95% CI]` (% QK) | Gen All-RMS-Frz Loss (% QK) | Ext Free Loss `[95% CI]` (% QK) | Ext All-RMS-Frz Loss (% QK) |
|---|---:|---:|---:|---:|
| **Reference: Full QK Clamp (`A_clean`)** | `+0.2365` (`100%`) | `+0.2146` (`100%`) | `+0.0820` (`100%`) | `+0.1431` (`100%`) |
| **Necessity: Cap `d = 1` Increase (`≤ clean`)** | **`+0.0923 [+.0856,+.0988]` (`39.0%`)** | **`+0.0695` (`32.4%`)** | **`+0.0409 [+.0340,+.0483]` (`49.9%`)** | **`+0.0347` (`24.2%`)** |
| **Sufficiency: Allow *Only* `d = 1` Increase** *(recovered vs `A_clean`)* | **`+0.1458 [+.1363,+.1549]` (`61.7%` rec.)** | **`+0.1239` (`57.7%` rec.)** | **`+0.0512 [+.0429,+.0593]` (`62.4%` rec.)** | **`+0.0640` (`44.8%` rec.)** |
| **Control: Cap `d = 0` Increase (`≤ clean`)** | `+0.0047 [+.0039,+.0054]` (`2.0%`) | `+0.0010` (`0.4%`) | `+0.0024 [+.0019,+.0028]` (`2.9%`) | `+0.0010` (`0.7%`) |
| **Control: Cap `d = 2` Increase (`≤ clean`)** | `-0.0057 [-.0067,-.0049]` (`-2.4%`) | `-0.0028` (`-1.3%`) | `+0.0067 [+.0058,+.0077]` (`8.2%`) | `+0.0032` (`2.3%`) |
| **Diagnostic: Two-Sided Pin `d = 2` (`== clean`)** | **`+0.0779 [+.0703,+.0858]` (`32.9%`)** | **`+0.0750` (`34.9%`)** | `+0.0042 [+.0025,+.0061]` (`5.1%`) | `+0.0026` (`1.8%`) |
| **Control: Cap `d = 3` Increase (`≤ clean`)** | `-0.0003 [-.0006,-.0000]` (`-0.1%`) | `+0.0001` (`0.0%`) | `+0.0008 [-.0001,+.0016]` (`1.0%`) | `+0.0011` (`0.8%`) |
| **Control: Cap `d ≥ 2` Total Increase (`≤ clean`)** | `-0.0074 [-.0084,-.0064]` (`-3.1%`) | `-0.0034` (`-1.6%`) | `-0.0119 [-.0133,-.0104]` (`-14.5%`) | `-0.0035` (`-2.5%`) |

**Localized Mechanism (with All-Token / False-Positive Qualification):**
- **In-distribution (Generated): genuine discriminative `d = 1` localization:** Blocking *only* `L1H0`'s upward attention shift to `d = 1` removes **`39.0%`** (`+0.0923` nats) of QK punctuation protection — and Section 5.2 confirms this shift genuinely improves **all-token NLL (`+0.0214`)**, **non-punctuation NLL (`+0.0037`)**, and **punctuation AUROC (`+0.0103`)** with negligible false-positive mass (`+0.09 pp`). Permitting *only* the `d = 1` increase recovers **`61.7%`** (`57.7%` All-RMS-Frozen) of full QK protection, while identical upward-cap controls on `d = 0`, `d = 2`, `d = 3`, and `d ≥ 2` produce negligible effects (`-3.1%` to `+2.0%`). The contrast between capping `d = 2` increases (`-2.4%`) versus pinning `d = 2` two-sided (`+32.9%`) reveals complementary distractor pruning at `d ≥ 2`.
- **Out-of-distribution (External): punctuation-bias confound:** Although blocking `d = 1` removes `49.9%` (`+0.0409` nats) of external QK punctuation-subset NLL, Section 5.2 shows that the external `d = 1` shift leaves all-token NLL near zero (`+0.0015`), **worsens non-punctuation NLL (`-0.0093`)**, inflates false-positive punctuation mass (`+0.65 pp`), and **reduces punctuation AUROC (`-0.0047`)**. Thus the selective `d = 1` QK backup is genuinely discriminative in-distribution, but acts as an indiscriminate punctuation bias on out-of-distribution human poetry.

### 5.2 All-Token, False-Positive Punctuation, and Binary Discrimination Audit

Because scoring NLL strictly on true punctuation positions rewards *any* global upward shift in punctuation probability—even one that hurts non-punctuation tokens—we audited every `L0H0 → L1H0` condition and `rand_L1H0_QK_svd` (`20` replicas) on **all-token NLL**, **non-punctuation NLL**, **false-positive punctuation mass** $P(\text{punct} \mid \neg\text{punct})$, **hard argmax FP rate**, **selective log-odds shift** ($\Delta\text{logit}_{\text{true}} - \Delta\text{logit}_{\text{non-punct}}$), and **binary punctuation AUROC / AP / BCE** ([run_punct_bias_audit.py](src/run_punct_bias_audit.py), [punct_bias_audit.json](results/punct_bias_audit.json)):

| Dataset & Mode (`L1H0` Free vs. Clamped `A+V`) | **All-Token** $\Delta$NLL `[95% CI]` | Non-Punct $\Delta$NLL | Punct $\Delta$NLL | $\Delta P(\text{p}\mid\text{T})$ vs. **$\Delta P(\text{p}\mid\text{FP})$** | Selective Log-Odds | **$\Delta$AUROC** | **$\Delta$BCE saved** | `d=1` Cap $\Delta$All / $\Delta$AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen Pos-Mean** | **`+0.0399 [+.0360,+.0439]`** | `-0.0021` | `+0.2082` | `+4.35 pp` vs **`+0.52 pp`** | **`+0.2821`** | **`+0.0212`** | **`+0.0359`** | **`+0.0214` / `+0.0103`** |
| **Gen Zero** | **`+0.0191 [+.0155,+.0229]`** | **`+0.0173`** | `+0.0261` | `+0.46 pp` vs **`-1.68 pp`** | **`+0.2666`** | **`+0.0241`** | **`+0.0240`** | **`+0.0172` / `+0.0118`** |
| **Gen Repl. (3×)** | **`+0.0202 [+.0165,+.0239]`** | `-0.0086` | `+0.1356` | `+2.16 pp` vs **`-0.19 pp`** | **`+0.1928`** | **`+0.0236`** | **`+0.0306`** | **`+0.0160` / `+0.0119`** |
| **Ext Pos-Mean** | **`+0.0002 [-.0037,+.0041]`** | **`-0.0076`** | `+0.0291` | `+0.23 pp` vs **`+0.26 pp`** | `+0.0511` | **`-0.0000`** | `+0.0046` | `+0.0015` / **`-0.0047`** |
| **Ext Zero** | `+0.0107 [+.0061,+.0150]` | `-0.0209` | `+0.1267` | `+3.50 pp` vs `+0.93 pp` | `+0.1547` | `+0.0109` | `+0.0191` | `+0.0011` / **`-0.0031`** |
| **Ext Repl. (3×)** | **`-0.0092 [-.0134,-.0045]`** | **`-0.0188`** | `+0.0261` | `+0.05 pp` vs **`+0.53 pp`** | **`-0.0146`** | **`-0.0036`** | `+0.0018` | `-0.0030` / **`-0.0047`** |

| Intact-Model Paradox Check (`rand_L1H0_QK_svd`, `20` replicas) | All-Token NLL (`Δ`) | Punct NLL (`Δ`) | Non-Punct NLL (`Δ`) | Hard Argmax FP Rate (`Δ`) | Punct AUROC (`Δ`) |
|---|---:|---:|---:|---:|---:|
| **Generated (`clean → rand_QK`)** | `2.5220 → 2.5425` (**`+0.0205`** worse) | `1.2562 → 1.1130` (`-0.1432`) | `2.8382 → 2.8996` (`+0.0614`) | `11.89% → 15.87%` (**`+3.98 pp`**) | `0.9349 → 0.9275` (**`-0.0073`**) |
| **External (`clean → rand_QK`)** | `4.9638 → 5.0262` (**`+0.0624`** worse) | `1.9523 → 1.7891` (`-0.1633`) | `5.7866 → 5.9106` (`+0.1240`) | `21.57% → 38.12%` (**`+16.55 pp`**) | `0.8668 → 0.8139` (**`-0.0529`**) |

![Self-Repair Figure 5: Microscopic QK vs OV Mechanism Dissection](figures/sr_fig5_qk_ov_mechanism.svg)

---

## 6. Reproducibility

Run the full standalone pipeline from a clean checkout via:
```bash
./reproduce.sh --self-repair
```
This automatically fetches and SHA-256-verifies OpenAI's CDN HTML and the pinned MIT external poetry corpus (`b8594f81a8`), runs [run_self_repair_study.py](src/run_self_repair_study.py), [run_l0mlp_l1h1_supplement.py](src/run_l0mlp_l1h1_supplement.py), [run_randomization_screen.py](src/run_randomization_screen.py), [run_rigorous_randomization.py](src/run_rigorous_randomization.py), [run_d1_localization.py](src/run_d1_localization.py), and [run_punct_bias_audit.py](src/run_punct_bias_audit.py), regenerates all 5 SVG figures ([figures/index.html](figures/index.html)), and verifies cross-study dataset fingerprints and numerical invariants.
