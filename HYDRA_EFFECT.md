# Workstream 4: Hydra Effect & Adaptive Compensation Analysis in Daughter

**Target Model:** Daughter (OpenAI EIM-1 Poetry Sampler, Step 400; `638,976` parameters & buffers; strictly read-only on `checkpoint/`)  
**Theoretical Framework:** McGrath et al. (2023), *The Hydra Effect: Emergent Self-repair in Language Model Computations* (arXiv:2307.15771)  
**Precision & Hardware:** Full `torch.float64` on NVIDIA GeForce RTX 5090 (verified against `float32`: max $|\Delta \text{NLL}| = 3.58 \times 10^{-6}$ across conditions `C0–C3`; exact 3-way super-additivity identity verified to $\le 2.49 \times 10^{-14}$)  
**Deliverables:**
- Analysis & Figure Script: [ws4_hydra_effect.py](audit/ws4_hydra_effect.py)
- Full Machine-Readable Results (`3.47 MB`): [ws4_hydra_results.json](audit/ws4_hydra_results.json)
- Figures:
  - [fig_hydra_l0h0_l1h0_decomposition.svg](audit/figures/fig_hydra_l0h0_l1h0_decomposition.svg)
  - [fig_hydra_all_19_pairs.svg](audit/figures/fig_hydra_all_19_pairs.svg)
  - [fig_hydra_network_vs_norm.svg](audit/figures/fig_hydra_network_vs_norm.svg)

---

## Executive Summary & Headline Verdicts

In [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Section 3.2, ablating `L1H0` inflicts `2.9×–6.8×` larger punctuation loss when `L0H0` is absent than when `L0H0` is present (`+0.131` to `+0.347` nats super-additivity), motivating a "Hydra-like backup" label. However, as McGrath et al. (2023) emphasize, **super-additive ablation loss alone does not prove adaptive self-repair**: it conflates (1) **genuine adaptive computation repair** ($D_{\text{abl}} \ne D_{\text{clean}}$ actively restoring lost margin), (2) **static redundancy / softmax saturation** ($D$ unchanging, nonlinear softmax buffering loss), and (3) **passive RMSNorm rescaling** (ablating $U$ shrinks $\|x\|$, raising $\gamma = 1/\operatorname{rms}(x)$ and passively amplifying all surviving residual vectors).

By freezing downstream activations ($D \leftarrow D_{\text{clean}}$) and parameter-free RMSNorm scales ($\gamma_k \leftarrow \gamma^{\text{clean}}_k$) across **all 19 architecturally valid directed upstream → downstream pairs**, **3 corpora** (including a **zero-`<unk>` external human poetry subset**), and **3 intervention baselines** (Zero, Leave-One-Out Mean, Matched-Replacement), we establish **five decisive mechanistic findings**:

1. **Verdict on `L0H0 → L1H0` (Punctuation): GENUINE ADAPTIVE HYDRA COMPENSATION — Co-Occurring with Secondary Static Redundancy and RMSNorm Rescaling.**
   - On generated poetry punctuation (`n = 1,000` poems, `9,375` punctuation targets), **`L1H0` genuinely adapts its computation to repair `L0H0` ablation across all 3 baselines**, surviving both final-RMSNorm freezing (`C4 − C3`: **`+0.1644 [+0.1546, +0.1738]`** nats Mean, **`+0.1146 [+0.1045, +0.1241]`** Replacement, **`+0.0118 [+0.0026, +0.0211]`** Zero; all BH-FDR $q < 0.05$) and **freezing ALL four downstream RMSNorm scales simultaneously** (`L0mlp`, `L1attn`, `L1mlp`, `final`: **`+0.1377`** Mean, **`+0.1120`** Replacement, **`+0.0619`** Zero).
   - Under Mean and Replacement ablations, **genuine adaptive repair accounts for `59.9%–66.0%`** of total observed super-additivity (`+0.2076 / +0.3466` Mean; `+0.1393 / +0.2110` Replacement), driven by a massive pre-RMSNorm direct punctuation logit surge in `L1H0` (`ΔDLA_vec = +0.2485` Mean, **`105%` of `L0H0`'s entire clean punctuation DLA `+0.2367`**, vs. only `+0.0432` from passive RMSNorm scaling).
   - **Baseline & Regime Nuance:** Under **Zero ablation** on generated punctuation, adaptive repair shrinks to **`21.8%` raw / `9.0%` norm-controlled** of super-additivity (`+0.0285` / `+0.0118` of `+0.1306`), while **static redundancy (`+0.0558`, `42.7%`)** and **RMSNorm rescaling (`+0.0463`, `35.5%`)** dominate (`ΔDLA_vec = -0.1026`). Across **all tokens overall (`gen_poems [overall]`)**, `L0H0 → L1H0` is **`MIXED_STATIC_AND_ADAPTIVE_HYDRA`**: adaptive repair is statistically significant across 3/3 baselines (`+0.0110 / +0.0300 / +0.0174`, all $q < 10^{-6}$), but static redundancy (`+0.0490 / +0.0332 / +0.0560`) is `2.4×` larger.
   - **External Human Poetry Replication (Zero-`<unk>` Control):** On **`244` authentic zero-`<unk>` classical Chinese couplets** (`0%` OOV), `L0H0 → L1H0` replicates cleanly as **`GENUINE_ADAPTIVE_COMPENSATION`** (`NormCtrlRep = +0.1248` Zero [$q < 10^{-6}$], `+0.0583` Mean [$q = 0.009$], `+0.0297` Replacement; `ΔDLA_vec = +0.1418` Zero, `+0.0675` Mean). On external repeated tokens (`ext_full [repeat]`, `2,576` tokens), `L0H0 → L1H0` is also **`GENUINE_ADAPTIVE_COMPENSATION`** across **3/3 baselines** (`+0.0933 / +0.0443 / +0.0246`, all $q < 0.01$). On full external punctuation (`ext_full [punct]`, containing `<unk>` context), bootstrap 95% CIs are strictly positive across all 3 baselines (`+0.1059 / +0.0195 / +0.0193`), but Mean/Replacement Wilcoxon medians fail BH-FDR due to heavy right skew (`INCONCLUSIVE_BASELINE_DEPENDENT`).

2. **Across All 19 Directed Pairs, Anti-Repair / Cascading Disruption Is the Rule, Not the Exception (`12 / 19` Pairs on Generated Punctuation, `10 / 19` Overall).**
   - In Daughter's compact 2-layer architecture, **true Hydra compensation is rare and localized**: on generated punctuation, only **3 / 19 pairs** exhibit consistent norm-controlled Hydra repair (`L0H0 → L1H0`, `L0MLP → L1H0`, `L0MLP → L1H1`), while **12 / 19 pairs** exhibit statistically significant **anti-repair / cascading disruption** (freezing $D$ at $D_{\text{clean}}$ *improves* loss!).
   - The strongest cascading disruption occurs on **`L0H0 → L0MLP`** (`-0.0957 / -0.1360 / -0.1798` nats on generated punctuation; `-0.1608 / -0.1024 / -0.1548` on external punctuation; `-0.2112 / -0.1471 / -0.1203` on zero-`<unk>` couplets) and **`L0H0 → Pointer`** / **`L0MLP → Pointer`** (`-0.0608` to `-0.1829` nats on generated punctuation; up to `-0.5381` nats on controlled refrains). This causally explains the strong positive Shapley synergy (`L0H0 ↔ L0MLP = +0.168`) discovered in Phase 6a: `L0MLP` and `Pointer` depend sequentially on upstream representations rather than backing them up.

3. **Joint All-Downstream Freeze Proves Cascading Disruption Overwhelms Single-Head Hydra Repair.**
   - When `L0H0` is ablated on generated punctuation (`Mean`), `L1H0` alone repairs `+0.1644` nats (norm-controlled), yet freezing **all 5 downstream components jointly** yields a **net negative repair of `-0.1924` nats** (`-0.2313` Zero, `-0.2816` Replacement; `-0.1309` on external punctuation; `-0.1170` on zero-`<unk>` couplets). Daughter does **not** achieve net network-level self-repair upon `L0H0` ablation: `L1H0`'s genuine Hydra compensation only partially offsets the severe cascading disruption induced in `L0MLP`, `L1MLP`, and `Pointer`.

4. **Architectural Discovery — Daughter's Final RMSNorm Has a Dual Linear (Unembed) vs. Quadratic (Pointer) Scaling Role.**
   - Because `final RMSNorm` feeds **both** the linear vocabulary unembedding ($Z^{\text{vocab}} \propto \gamma_{\text{final}}$) **and** the bilinear Pointer QK attention ($S^{\text{ptr}} \propto \gamma_{\text{final}}^2$), naive global `final RMSNorm` freezing conflates two distinct mechanisms.
   - Separating `final_unembed_only` from full `final` freeze shows: (a) on `gen_poems [overall]`, passive linear unembed RMSNorm amplification genuinely buffers `L0MLP` ablation (`+0.0279` to `+0.0472` nats) and `L1MLP` ablation (`+0.0111` to `+0.0156` nats), while Pointer unit-RMS stabilization adds another `+0.044` to `+0.062` nats; (b) on `ctrl_refrain`, freezing `final RMSNorm` globally inflates loss by **`+0.324` to `+0.687` nats** solely from quadratic Pointer QK shrinkage, whereas freezing `final_unembed_only` actually *reduces* refrain NLL (`-0.060` to `-0.137` nats)!

5. **Controlled Behavioral Tasks Reveal Task-Specific Hydra Circuits (Including `L0H0 → L0MLP` & `L1H0 → L1MLP` on Idioms and `L1H1 → Pointer` on Refrains).**
   - On `ctrl_idiom`, **4 / 19 pairs** show genuine Hydra repair (`L0H0 → L0MLP`, `L1H0 → L1MLP`, `L0H1 → L1MLP`, `L1H1 → L1MLP`), whereas `L0H0 → L1H0` only repairs under Zero ablation (`+0.1285`, vs. `+0.0027` Mean, `-0.0021` Replacement — classic baseline-dependent artifact!).
   - On `ctrl_refrain`, `L0H0 → L1H1` is a textbook **`NORMALIZATION_ARTIFACT`** (raw repair `+0.0121` Mean / `+0.0248` Zero vanishes when norm-controlled, while total super-additivity `+0.0383` is norm-driven).

---

## 1. Exact Mathematical Framework & Causal Conditions

### 1.1 Daughter's Computational DAG & 19 Directed Pairs

Daughter consists of 7 primary computational components arranged in 5 strictly ordered topological stages, interleaved with 5 parameter-free RMSNorm sites (`L0attn`, `L0mlp`, `L1attn`, `L1mlp`, `final`), where $\gamma_k(x) = \big(\frac{1}{D}\sum_{d=1}^D x_d^2 + 10^{-6}\big)^{-1/2}$:

$$\underbrace{\{\text{L0H0}, \text{L0H1}\}}_{\text{Stage 0}} \xrightarrow{\gamma_{\text{L0mlp}}} \underbrace{\text{L0MLP}}_{\text{Stage 1}} \xrightarrow{\gamma_{\text{L1attn}}} \underbrace{\{\text{L1H0}, \text{L1H1}\}}_{\text{Stage 2}} \xrightarrow{\gamma_{\text{L1mlp}}} \underbrace{\text{L1MLP}}_{\text{Stage 3}} \xrightarrow{\gamma_{\text{final}}} \underbrace{\text{Pointer}}_{\text{Stage 4}}$$

Enumerating every ordered pair $(U \to D)$ with $\text{stage}(U) < \text{stage}(D)$ yields exactly **`19` architecturally valid directed pairs**:
- From `{L0H0, L0H1}` to `{L0MLP, L1H0, L1H1, L1MLP, Pointer}` (`2 × 5 = 10` pairs)
- From `L0MLP` to `{L1H0, L1H1, L1MLP, Pointer}` (`4` pairs)
- From `{L1H0, L1H1}` to `{L1MLP, Pointer}` (`2 × 2 = 4` pairs)
- From `L1MLP` to `{Pointer}` (`1` pair)

### 1.2 Causal Intervention Conditions (`C0–C4` & Joint Controls)

For each upstream component $U$, downstream component $D$, and intervention baseline $b \in \{\text{Zero}, \text{LOO-Mean}, \text{Matched-Replacement}\}$:
- **Zero:** $a^{\text{base}}_U = \mathbf{0}$.
- **Out-of-Sample Leave-One-Out (LOO) Mean:** For sequence $i$ at position $t$, $a^{\text{base}}_{U,i,t} = \frac{1}{N_t - 1}\sum_{j \ne i, \text{valid}(j,t)} a^{\text{clean}}_{U,j,t}$ when valid position count $N_t \ge 20$, falling back to the LOO global valid-token mean when $N_t < 20$.
- **Matched-Replacement (Resample):** $a^{\text{base}}_{U,i} = a^{\text{clean}}_{U,\pi(i)}$ using a length-compatible derangement $\pi(i) \ne i$ with $L_{\pi(i)} \ge L_i$ so no padded positions are ever resampled into valid tokens.

We evaluate the exact McGrath-style intervention suite:
- **`C0` (Clean):** Unmodified forward pass; records clean activations $a^{\text{clean}}_c$, attention patterns $A^{\text{clean}}_c$, and RMSNorm scales $\gamma^{\text{clean}}_k$.
- **`C1` (Ablate $U$):** Set $a_U \leftarrow a^{\text{base}}_U$; all downstream components and RMSNorm scales run freely.
- **`C2` (Ablate $U$ + Freeze $D = D_{\text{clean}}$):** Set $a_U \leftarrow a^{\text{base}}_U$ and $a_D \leftarrow a^{\text{clean}}_D$; blocks $D$'s adaptive computation change $\Delta D = a^{\text{abl}}_D - a^{\text{clean}}_D$.
- **`C3_final` / `C3_unembed` / `C3_l1attn` / `C3_allnorm`:** Ablate $U$ while freezing $\gamma_{\text{final}}$ (globally or unembed-only), $\gamma_{\text{L1attn}}$, or all downstream RMSNorm scales $\gamma_k$ ($k > U$) at $\gamma^{\text{clean}}_k$.
- **`C4_final` / `C4_allnorm`:** Ablate $U$ + Freeze $D = D_{\text{clean}}$ + Freeze $\gamma_{\text{final}}$ (or all downstream $\gamma_k$).
- **`C_D_off`, `C_both_off` (free & `final`-frozen):** Single-$D$ and joint-$(U, D)$ ablations to decompose total super-additivity.
- **`C_freeze_all_down` (free, `final`-frozen, `allnorm`-frozen):** Ablate $U$ while freezing **every** component strictly downstream of $U$ simultaneously.

### 1.3 Exact Metrics & Algebraic Identities

1. **Raw & Norm-Controlled Adaptive Repair (True Hydra Effect):**
   $$\text{Repair}_{\text{raw}}(U \to D) = \text{NLL}(C2) - \text{NLL}(C1), \qquad \text{Repair}_{\text{pure}}(U \to D) = \begin{cases} \text{NLL}(C4_{\text{final}}) - \text{NLL}(C3_{\text{final}}) & D \ne \text{Pointer} \\ \text{NLL}(C2) - \text{NLL}(C1) & D = \text{Pointer} \end{cases}$$
   *(Architectural exactness note: Because `Pointer` executes strictly **after** `final RMSNorm` and does not write back into $x^{(2)}$, $\gamma_{\text{final}}(C2) \equiv \gamma_{\text{final}}(C1)$ identically and `Pointer` always receives unit-RMS input in `C1` and `C2`. Freezing $\gamma_{\text{final}}$ into `Pointer` in `C3` would instead introduce a spurious quadratic $\gamma_{\text{final}}^2$ distortion on `Pointer` QK dot products.)*
   Positive $\text{Repair} > 0$ proves that $D$'s adaptation $\Delta D$ causally **reduced** ablation loss (Hydra repair); negative $\text{Repair} < 0$ proves **anti-repair / cascading disruption**. We analogously compute target-relative effective log-probability margin repair $\text{Repair}_{\text{margin}} = M_{\text{eff}}(C1) - M_{\text{eff}}(C2)$ where $M_{\text{eff}}(t) = \log P(y_t) - \max_{v \ne y_t} \log P(v)$ (plus vocabulary-only logit margin).

2. **Exact 3-Way Super-Additivity Decomposition Identity (Verified to $\le 2.49 \times 10^{-14}$):**
   Let `fn` denote freezing $\gamma_{\text{final}} = \gamma^{\text{clean}}_{\text{final}}$. Observed backup super-additivity splits **exactly** with zero residual:
   $$\underbrace{\big[\text{NLL}(\text{BothOff}) - \text{NLL}(C1)\big] - \big[\text{NLL}(D\text{Off}) - \text{NLL}(C0)\big]}_{\text{Total Super-Additivity}} \;\equiv\; \underbrace{\text{NLL}(C2) - \text{NLL}(C1)}_{\text{1. Adaptive Hydra Repair of } D} \;+\; \underbrace{\big[\text{NLL}(\text{BothOff}_{\text{fn}}) - \text{NLL}(C4)\big] - \big[\text{NLL}(D\text{Off}_{\text{fn}}) - \text{NLL}(C0)\big]}_{\text{2. Static Redundancy (Frozen } D \text{ \& } \gamma_{\text{final}})} \;+\; \underbrace{\big[\text{NLL}(\text{BothOff}) - \text{NLL}(\text{BothOff}_{\text{fn}})\big] - \big[\text{NLL}(C2) - \text{NLL}(C4)\big] - \big[\text{NLL}(D\text{Off}) - \text{NLL}(D\text{Off}_{\text{fn}})\big]}_{\text{3. Final-RMSNorm Rescaling Super-Additivity Artifact}}$$
   For `L0H0 → L1H0`, we additionally compute **Pure Softmax-Saturation Super-Additivity (`PureSA`)**, freezing **all other downstream components** (`L0MLP`, `L1H1`, `L1MLP`, `Pointer`) and **all downstream RMSNorms** so `L0H0` and `L1H0` act as 100% static linear vectors into softmax.

3. **Exact Pre-RMSNorm vs. Post-RMSNorm Direct Logit Attribution (DLA) Decomposition:**
   With centered unembedding $\tilde{U}_v = U_v - \frac{1}{V}\sum_{v'} U_{v'}$ and pre-norm $\text{DLA}^{\text{pre}}_D(t) = a_D(t) \cdot \tilde{U}_{y_t}$:
   $$\Delta \text{DLA}^{\text{post}}_D = \underbrace{\gamma^{\text{clean}}_{\text{final}} \big(\text{DLA}^{\text{pre}}_{D,\text{abl}} - \text{DLA}^{\text{pre}}_{D,\text{clean}}\big)}_{\Delta \text{DLA}_{\text{vec}} \; (\text{True Vector Adaptation})} \;+\; \underbrace{\big(\gamma^{\text{abl}}_{\text{final}} - \gamma^{\text{clean}}_{\text{final}}\big) \text{DLA}^{\text{pre}}_{D,\text{clean}}}_{\Delta \text{DLA}_{\text{norm}} \; (\text{Passive RMSNorm Scaling})} \;+\; \underbrace{\big(\gamma^{\text{abl}}_{\text{final}} - \gamma^{\text{clean}}_{\text{final}}\big)\big(\text{DLA}^{\text{pre}}_{D,\text{abl}} - \text{DLA}^{\text{pre}}_{D,\text{clean}}\big)}_{\Delta \text{DLA}_{\text{int}}}$$

4. **Statistical Inference & Verdict Criteria:**
   Every metric reports poem/prompt-level `1,000×` cluster bootstrap 95% CIs, paired Wilcoxon signed-rank $p$-values, and **Benjamini-Hochberg FDR $q$-values** across all `19` directed pairs per `(dataset, slice, baseline)`. Using threshold $|\Delta \text{NLL}| \ge 0.005$ nats and BH-FDR $q < 0.05$ on $\text{Repair}_{\text{pure}}$:
   - **`GENUINE_ADAPTIVE_COMPENSATION`**: Statistically significant positive $\text{Repair}_{\text{pure}} \ge +0.005$ across $\ge 2/3$ baselines (with $0$ negative), not outweighed by larger static redundancy.
   - **`MIXED_STATIC_AND_ADAPTIVE_HYDRA`**: Significant positive $\text{Repair}_{\text{pure}}$ across $\ge 2/3$ baselines, co-occurring with larger static redundancy ($\text{Static} > \max(|\text{Repair}_{\text{raw}}|, 0.02)$).
   - **`STATIC_REDUNDANCY`**: Large super-additivity ($\ge 0.02$) with $\text{Static} \ge 50\%$ of total and $0/3$ baselines showing significant adaptive repair.
   - **`NORMALIZATION_ARTIFACT`**: Raw repair or super-additivity ($\ge 50\%$) driven by RMSNorm rescaling with $0/3$ baselines surviving norm control.
   - **`ANTI_REPAIR_CASCADING_DISRUPTION`**: Significant negative $\text{Repair}_{\text{pure}} \le -0.005$ across $\ge 2/3$ baselines ($0$ positive).
   - **`INCONCLUSIVE_BASELINE_DEPENDENT`**: Conflicting signs, only $1/3$ baseline significant, or split/sub-FDR super-additivity ($\ge 0.02$).
   - **`NEGLIGIBLE_OR_INDEPENDENT`**: $|\text{Repair}_{\text{pure}}| < 0.005$ and $|\text{SuperAdd}| < 0.02$ across baselines.

---

## 2. Deep Decomposition of `L0H0 → L1H0` Across 3 Datasets × 3 Baselines

### 2.1 Replication of Paper I & Exact 3-Way Super-Additivity Split

Our `float64` `C0`, `C1`, `C_D_off`, and `C_both_off` values replicate [PAPER_I_REPORT.md](PAPER_I_REPORT.md) Table 3.2 to 4 decimals (`Zero`: `1.2475 / 1.4576 / 1.2902 / 1.6309`, `SuperAdd = +0.1306`; `Mean`: `1.5672 / 1.3074 / 1.9737`, `SuperAdd = +0.3466`, differing from in-sample mean by `0.0003` due to strict LOO out-of-sample mean).

| Dataset & Slice (`n_tokens`, `C0`) | Baseline | `SuperAdd` Total | **1. Adaptive Repair (`C2−C1`)** | **2. Static Redundancy** | **3. Final-Norm Artifact** | **Pure Rep (`C4−C3`) `[95% CI]`** | BH-FDR $q$ | All-Norm Pure Rep | Pure Softmax SA* | Margin Rep (`Pure`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen Punct** (`9,375`, `1.2475`) | Zero | `+0.1306` | `+0.0285` (`21.8%`) | **`+0.0558`** (`42.7%`) | `+0.0463` (`35.5%`) | **`+0.0118`** `[+.003,+.021]` | `2.8e-2` | `+0.0619` | `+0.0174` | `+0.0225` |
| **Gen Punct** (`9,375`, `1.2475`) | **Mean** | **`+0.3466`** | **`+0.2076` (`59.9%`)** | `+0.0603` (`17.4%`) | `+0.0786` (`22.7%`) | **`+0.1644`** `[+.155,+.174]` | `<1e-16` | **`+0.1377`** | `+0.0155` | **`+0.1711`** |
| **Gen Punct** (`9,375`, `1.2475`) | **Repl** | **`+0.2110`** | **`+0.1393` (`66.0%`)** | `+0.0310` (`14.7%`) | `+0.0408` (`19.3%`) | **`+0.1146`** `[+.105,+.124]` | `<1e-16` | **`+0.1120`** | `+0.0193` | **`+0.1231`** |
| **Gen Overall** (`47,000`, `2.5222`) | Zero | `+0.0937` | `+0.0181` (`19.3%`) | **`+0.0490`** (`52.3%`) | `+0.0266` (`28.4%`) | `+0.0110` `[+.008,+.014]` | `<1e-16` | `+0.0132` | `+0.0291` | `+0.0173` |
| **Gen Overall** (`47,000`, `2.5222`) | Mean | `+0.1022` | `+0.0390` (`38.2%`) | `+0.0332` (`32.5%`) | `+0.0300` (`29.4%`) | `+0.0300` `[+.027,+.032]` | `<1e-16` | `+0.0185` | `+0.0189` | `+0.0112` |
| **Gen Overall** (`47,000`, `2.5222`) | Repl | `+0.0910` | `+0.0214` (`23.5%`) | **`+0.0560`** (`61.5%`) | `+0.0136` (`14.9%`) | `+0.0174` `[+.014,+.020]` | `<1e-16` | `+0.0151` | `+0.0378` | `+0.0187` |
| **Ext 0-`<unk>` Punct** (`341`, `1.9904`) | **Zero** | **`+0.3616`** | **`+0.1431` (`39.6%`)** | `+0.0807` (`22.3%`) | `+0.1379` (`38.1%`) | **`+0.1248`** `[+.092,+.157]` | `<1e-16` | `+0.0315` | `+0.0342` | **`+0.1223`** |
| **Ext 0-`<unk>` Punct** (`341`, `1.9904`) | **Mean** | **`+0.1723`** | **`+0.0709` (`41.1%`)** | `+0.0469` (`27.2%`) | `+0.0544` (`31.6%`) | **`+0.0583`** `[+.026,+.089]` | `9.2e-3` | `-0.0574` | `+0.0326` | **`+0.0609`** |
| **Ext 0-`<unk>` Punct** (`341`, `1.9904`) | Repl | `+0.0736` | `+0.0329` (`44.7%`) | `+0.0407` (`55.3%`) | `+0.0001` (`0.1%`) | `+0.0297` `[-.010,+.070]` | `0.274` | `-0.0139` | `+0.0348` | `+0.0435` |
| **Ext Full Punct** (`2,262`, `1.9044`) | Zero | `+0.1951` | **`+0.1224`** (`62.7%`) | `+0.0269` (`13.8%`) | `+0.0457` (`23.4%`) | **`+0.1059`** `[+.095,+.117]` | `<1e-16` | `+0.0798` | `+0.0083` | `+0.1088` |
| **Ext Full Punct** (`2,262`, `1.9044`) | Mean | `+0.1289` | `+0.0237` (`18.4%`) | `+0.0463` (`35.9%`) | `+0.0589` (`45.7%`) | `+0.0195` `[+.007,+.031]` | `0.439` | `+0.0064` | `+0.0135` | `+0.0192` |
| **Ext Full Punct** (`2,262`, `1.9044`) | Repl | `+0.0738` | `+0.0211` (`28.6%`) | `+0.0186` (`25.2%`) | `+0.0341` (`46.2%`) | `+0.0193` `[+.005,+.033]` | `0.233` | `+0.0053` | `+0.0100` | `+0.0218` |
| **Ext Full Repeat** (`2,576`, `2.1487`) | Z / M / R | `+.144/+.098/+.060` | `+.089/+.030/+.014` | `+.017/+.030/+.022` | `+.039/+.037/+.024` | **`+.093/+.044/+.025`** | **all `<.01`** | `+.068/+.031/+.022` | `+.017/+.004/+.004` | `+.088/+.050/+.032` |
| **Ctrl Punct** (`400`, `1.0620`) | Z / M / R | `+.174/+.086/+.093` | `+.049/+.042/+.037` | `+.073/+.029/+.042` | `+.052/+.015/+.014` | `+.035/+.029/+.030` | `>.24` | `+.054/+.045/+.021` | `+.026/+.025/+.051` | `+.058/+.054/+.061` |
| **Ctrl Idiom** (`400`, `2.1224`) | Z / M / R | `+.300/+.005/-.004` | `+.166/+.004/-.003` | `+.138/+.003/-.002` | `-.005/-.002/+.001` | `+.129/+.003/-.002` | `0 / .91 / .51` | `+.134/+.003/-.006` | `+.136/-.005/-.017` | `+.651/-.009/-.007` |
| **Ctrl Refrain** (`400`, `2.8354`) | Z / M / R | `-.030/+.019/-.016` | `-.138/+.027/+.030` | `+.002/-.018/-.029` | `+.106/+.010/-.017` | `-.256/+.025/+.028` | **all `<.05`** | `-.333/+.032/+.012` | `+.021/+.013/-.008` | `-.273/+.030/+.029` |

*\*Pure Softmax SA = 2×2 super-additivity of `(L0H0, L1H0)` when ALL other downstream components (`L0MLP`, `L1H1`, `L1MLP`, `Pointer`) and ALL downstream RMSNorms are frozen at clean values.*

### 2.2 Mechanistic Anatomy of `L1H0`'s Adaptation When `L0H0` Is Ablated

| Condition | Rel. L2 Shift $\|\Delta D\|/\|D_0\|$ | Cosine Sim. | Attn JSD (nats) | Attn TV | $\gamma_{\text{final}} / \gamma_0$ | $\gamma_{\text{L1attn}} / \gamma_0$ | Clean $\text{DLA}_{\text{L1H0}}$ | **Pre-Norm Vec $\Delta \text{DLA}_{\text{vec}}$** | **Passive Norm $\Delta \text{DLA}_{\text{norm}}$** | Total Post $\Delta \text{DLA}_{\text{post}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen Punct · Zero** | `0.745` | `0.747` | `0.0273` | `0.1630` | `1.121×` | `1.112×` | `+0.0800` | `-0.1026` | `+0.0214` | `-0.0671` |
| **Gen Punct · Mean** | `0.717` | `0.770` | `0.0344` | `0.1839` | `1.189×` | `1.221×` | `+0.0800` | **`+0.2485`** | `+0.0432` | **`+0.3538`** |
| **Gen Punct · Repl** | `0.892` | `0.653` | `0.0467` | `0.2107` | `1.119×` | `1.100×` | `+0.0800` | **`+0.1821`** | `+0.0366` | **`+0.2569`** |
| **Gen Overall · Mean** | `0.664` | `0.809` | `0.0285` | `0.1686` | `1.106×` | `1.132×` | `+0.0978` | `+0.0570` | `+0.0177` | `+0.0874` |
| **Ext Full Punct · Zero** | `0.562` | `0.858` | `0.0149` | `0.1157` | `1.132×` | `1.148×` | `+0.3686` | **`+0.1654`** | `+0.0431` | **`+0.2293`** |
| **Ext Full Punct · Mean** | `0.447` | `0.894` | `0.0118` | `0.1026` | `1.104×` | `1.146×` | `+0.3686` | `+0.0168` | `+0.0348` | `+0.0539` |
| **Ext 0-`<unk>` Punct · Zero** | `0.468` | `0.889` | `0.0105` | `0.0941` | `1.121×` | `1.139×` | `+1.0037` | **`+0.1418`** | `+0.1241` | **`+0.2851`** |
| **Ext 0-`<unk>` Punct · Mean** | `0.419` | `0.915` | `0.0095` | `0.0911` | `1.127×` | `1.167×` | `+1.0037` | `+0.0675` | `+0.1303` | `+0.2109` |

**Why this resolves the McGrath critique cleanly:**
- On **generated poetry punctuation (Mean & Replacement)**, `L1H0` undergoes a large internal shift (`rel L2 = 0.717–0.892`, attention TV `0.184–0.211`, JSD `0.034–0.047` nats) that increases its pre-RMSNorm direct punctuation logit by **`+0.182` to `+0.249` logits** (`5×–6×` larger than passive RMSNorm rescaling `+0.037–+0.043`). Even freezing **all four downstream RMSNorm scales** leaves **`+0.112–+0.138` nats** of pure computational repair intact!
- On **zero-`<unk>` external human couplets**, clean `L1H0` already carries huge punctuation logit mass (`+1.0037`), so passive RMSNorm rescaling contributes substantially (`+0.124–+0.130` logits as $\gamma_{\text{final}}$ rises `1.12×–1.13×`), **yet** `L1H0` STILL contributes an additional **`+0.068–+0.142`** true pre-norm vector adaptation and **`+0.058–+0.125` nats** of norm-controlled NLL repair ($q < 0.01$). Notably, freezing `L1attn` RMSNorm in `ext_zero_unk [punct]` (`AllNormCtrlRep = -0.0574` Mean vs `+0.0583` Final-Norm-Only) reveals that on external couplets, part of `L1H0`'s punctuation boost is **mediated via intermediate `L1attn` RMSNorm amplification** ($\gamma_{\text{L1attn}} = 1.167\times$, `norm_effect_l1attn_only = +0.0360`) sharpening `L1H0`'s attention and value magnitudes — whereas on generated poetry punctuation, `L1H0` repairs **`+0.1377` nats even with `L1attn` RMSNorm frozen**!

![Figure H1: Exact McGrath Decomposition of L0H0 -> L1H0 Punctuation Backup](audit/figures/fig_hydra_l0h0_l1h0_decomposition.svg)

---

## 3. Exhaustive 19-Pair Directed Upstream → Downstream Analysis

### 3.1 Complete Classification Table Across All 19 Valid Pairs

Table below reports **norm-controlled adaptive NLL repair** ($\text{Repair}_{\text{pure}}$ in nats; positive = Hydra repair, negative = anti-repair) on **Generated Poetry Punctuation (`n = 1,000`)** with `1,000×` cluster bootstrap 95% CIs, BH-FDR $q$-values across all 19 pairs, Mean-baseline effective margin repair, relative L2 shift, and explicit verdicts across **four primary corpora/slices** (`GP` = Generated Punctuation, `GO` = Generated Overall, `EP` = External Full Punctuation, `EZ` = External Zero-`<unk>` Punctuation):

| # | Directed Pair ($U \to D$) | GP Pure Rep (Zero) `[95% CI]` ($q$) | GP Pure Rep (Mean) `[95% CI]` ($q$) | GP Pure Rep (Repl) ($q$) | GP Marg (M) | Rel L2 (M) | **Verdict: Gen Punct (`GP`)** | **Verdict: Gen All (`GO`)** | **Verdict: Ext Punct (`EP`)** | **Verdict: Ext 0-`<unk>` (`EZ`)** |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---|
| 1 | **`L0H0 → L1H0`** | `+0.0118` `[+.003,+.021]` (`2.8e-2`) | **`+0.1644`** `[+.155,+.174]` (`<1e-16`) | **`+0.1146`** (`<1e-16`) | `+0.171` | `0.717` | **GENUINE HYDRA** | **MIXED HYDRA+STATIC** | Baseline-Dep.* | **GENUINE HYDRA** |
| 2 | **`L0MLP → L1H1`** | **`+0.1216`** `[+.118,+.125]` (`<1e-16`) | **`+0.0152`** `[+.012,+.018]` (`<1e-16`) | **`+0.0247`** (`<1e-16`) | `+0.014` | `0.278` | **GENUINE HYDRA** | Baseline-Dep. | Baseline-Dep. | Baseline-Dep. |
| 3 | **`L0MLP → L1H0`** | `+0.0069` `[+.002,+.012]` (`0.249`) | **`+0.0649`** `[+.060,+.069]` (`<1e-16`) | **`+0.0328`** (`<1e-16`) | `+0.072` | `0.383` | **GENUINE HYDRA** | Baseline-Dep. | Anti-Repair | Baseline-Dep. |
| 4 | `L0MLP → L1MLP` | `+0.0715` `[+.067,+.076]` (`<1e-16`) | `-0.0029` `[-.005,-.001]` (`0.099`) | `-0.0060` (`5.1e-4`) | `-0.003` | `0.372` | Baseline-Dep. | Baseline-Dep. | Baseline-Dep. | **GENUINE HYDRA** |
| 5 | `L0H1 → L1H1` | `+0.0131` `[+.011,+.015]` (`<1e-16`) | `-0.0044` `[-.006,-.002]` (`3.0e-6`) | `-0.0056` (`2.6e-5`) | `-0.006` | `0.373` | Baseline-Dep. | Baseline-Dep. | Anti-Repair | Anti-Repair |
| 6 | `L1H1 → L1MLP` | `+0.0041` `[+.003,+.006]` (`0.067`) | `-0.0019` `[-.003,-.001]` (`<1e-16`) | `-0.0007` (`5.1e-4`) | `-0.004` | `0.143` | Negligible | Negligible | Baseline-Dep. | Baseline-Dep. |
| 7 | `L0H1 → L1MLP` | `-0.0006` `[-.002,+.001]` (`0.035`) | `-0.0033` `[-.005,-.002]` (`1.0e-6`) | `-0.0081` (`<1e-16`) | `-0.012` | `0.230` | Baseline-Dep. | Baseline-Dep. | Baseline-Dep. | Negligible |
| 8 | `L0H1 → L0MLP` | `-0.0010` `[-.004,+.002]` (`0.072`) | `-0.0085` `[-.011,-.007]` (`<1e-16`) | `-0.0194` (`<1e-16`) | `-0.017` | `0.193` | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. | Negligible |
| 9 | `L0H1 → Pointer` | `-0.0108` `[-.014,-.008]` (`<1e-16`) | `-0.0082` `[-.011,-.005]` (`3.0e-6`) | `-0.0190` (`<1e-16`) | `-0.014` | `0.227` | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. | Baseline-Dep. |
| 10 | `L1H1 → Pointer` | `-0.0105` `[-.013,-.008]` (`<1e-16`) | `-0.0083` `[-.011,-.006]` (`0.093`) | `-0.0215` (`<1e-16`) | `-0.008` | `0.130` | **ANTI-REPAIR** | **ANTI-REPAIR** | **GENUINE HYDRA** | Baseline-Dep. |
| 11 | `L0H0 → L1H1` | `-0.0122` `[-.016,-.009]` (`<1e-16`) | `-0.0147` `[-.018,-.012]` (`<1e-16`) | `-0.0158` (`<1e-16`) | `-0.006` | `0.499` | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. |
| 12 | `L1H0 → L1MLP` | `-0.0193` `[-.021,-.017]` (`<1e-16`) | `-0.0350` `[-.037,-.033]` (`<1e-16`) | `-0.0147` (`<1e-16`) | `-0.034` | `0.323` | **ANTI-REPAIR** | Negligible | **ANTI-REPAIR** | **ANTI-REPAIR** |
| 13 | `L1H0 → Pointer` | `-0.0091` `[-.013,-.005]` (`<1e-16`) | `-0.0132` `[-.017,-.009]` (`<1e-16`) | `-0.0520` (`<1e-16`) | `-0.004` | `0.254` | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. |
| 14 | `L1MLP → Pointer` | `-0.0408` `[-.045,-.037]` (`<1e-16`) | `-0.0173` `[-.020,-.014]` (`<1e-16`) | `-0.0376` (`<1e-16`) | `-0.028` | `0.177` | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. | Baseline-Dep. |
| 15 | `L0H1 → L1H0` | `-0.0962` `[-.101,-.091]` (`<1e-16`) | `-0.0237` `[-.029,-.019]` (`<1e-16`) | `-0.0004` (`0.592`) | `-0.023` | `0.309` | **ANTI-REPAIR** | Baseline-Dep. | **GENUINE HYDRA** | Baseline-Dep. |
| 16 | `L0H0 → L1MLP` | `-0.0600` `[-.064,-.056]` (`<1e-16`) | `-0.0434` `[-.047,-.039]` (`<1e-16`) | `-0.0513` (`<1e-16`) | `-0.077` | `0.511` | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. | **ANTI-REPAIR** |
| 17 | `L0MLP → Pointer` | `-0.0661` `[-.071,-.061]` (`<1e-16`) | `-0.0608` `[-.066,-.057]` (`<1e-16`) | `-0.1266` (`<1e-16`) | `-0.084` | `0.324` | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. |
| 18 | `L0H0 → Pointer` | `-0.0771` `[-.084,-.071]` (`<1e-16`) | `-0.1047` `[-.113,-.097]` (`<1e-16`) | `-0.1829` (`<1e-16`) | `-0.165` | `0.452` | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** | Baseline-Dep. |
| 19 | **`L0H0 → L0MLP`** | **`-0.0957`** `[-.103,-.089]` (`<1e-16`) | **`-0.1360`** `[-.144,-.129]` (`<1e-16`) | **`-0.1798`** (`<1e-16`) | **`-0.181`** | `0.534` | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** | **ANTI-REPAIR** |

*\*On `EP` (`ext_full [punct]`), `L0H0 → L1H0` has strictly positive bootstrap 95% CIs across all 3 baselines (`+0.1059 / +0.0195 / +0.0193`), but Mean/Replacement paired Wilcoxon $q > 0.05$ due to poem-level skew; once `<unk>` tokens are eliminated (`EZ`), it is `GENUINE HYDRA` (`+0.1248 / +0.0583 / +0.0297`).*

### 3.2 Task-Specific Hydra Pairs Across Controlled Prompts & Repeated Tokens

- **Repeated Tokens (`gen_poems [repeat]` & `ext_full [repeat]`):** `L0H0 → L1H0` is **`GENUINE_ADAPTIVE_COMPENSATION`** on **both** generated repeats (`+0.0118 / +0.0598 / +0.0343` pure; all $q < 10^{-16}$) and external human repeats (`+0.0933 / +0.0443 / +0.0246` pure; all $q < 0.01$). Notably, **`L0H1 → Pointer`** on generated repeats is a textbook **`STATIC_REDUNDANCY`** pair (`meanSA = +0.0230`, `meanPure = -0.0140`).
- **Controlled Idiom Prompts (`ctrl_idiom`):** `4 / 19` pairs exhibit genuine Hydra repair — **`L0H0 → L0MLP`** (`meanPure = +0.0606`), **`L1H0 → L1MLP`** (`+0.0501`), **`L0H1 → L1MLP`** (`+0.0110`), and **`L1H1 → L1MLP`** (`+0.0089`) — showing that **MLPs compensate for attention-head ablation on memorized bigram idioms**, whereas `L0MLP → L1MLP` is **Anti-Repair** (`-0.0633 / -0.0432 / -0.0243`).
- **Controlled Refrain Prompts (`ctrl_refrain`):** `6 / 19` pairs exhibit genuine Hydra repair (`L1H1 → Pointer` `+0.1406`, `L0H1 → L0MLP` `+0.1212`, `L0H0 → L0MLP` `+0.0851`, `L0H1 → Pointer` `+0.0709`, `L0H1 → L1H0` `+0.0478`, `L0MLP → L1H0` `+0.0378`), while **`L0H0 → L1H1`** is a pure **`NORMALIZATION_ARTIFACT`** (`meanPure = +0.0046`, `meanSA = +0.0383`), and `L0MLP → Pointer` suffers massive **Anti-Repair** (`-0.2843 / -0.5381 / -0.4081` nats!).

![Figure H2: Complete 19-Pair Directed Upstream -> Downstream Hydra Repair Map](audit/figures/fig_hydra_all_19_pairs.svg)

---

## 4. Total Network Self-Repair (Joint Downstream Freeze) vs. Passive RMSNorm Amplification

Freezing **all components strictly downstream of $U$ simultaneously** (`C_freeze_all_down`) reveals whether the *entire downstream subnetwork* repairs or amplifies upstream ablation, and separating `NormFinAll` (global `final RMSNorm` freeze) from `NormUnembOnly` (linear unembed-only freeze) isolates Daughter's dual linear-unembed vs. quadratic-Pointer RMSNorm pathways:

| Dataset & Slice | Upstream $U$ | $U$ Damage `C1−C0` (Mean) | **Joint Network Pure Repair (Z / M / R)** | **Global `final` Norm Effect (Z / M / R)** | **Linear Unembed-Only Norm Effect (Z / M / R)** | Interpretation |
|---|---|---:|---:|---:|---:|---|
| **Gen Overall** (`47k`) | `L0H0` | `+0.1419` | `-0.095 / -0.094 / -0.182` | `+0.027 / +0.032 / +0.020` | `+0.007 / +0.006 / +0.001` | Net cascading disruption; mild norm buffer |
| **Gen Overall** (`47k`) | `L0MLP` | `+0.1033` | `-0.024 / -0.048 / -0.099` | **`+0.089 / +0.109 / +0.072`** | **`+0.037 / +0.047 / +0.028`** | Strong passive RMSNorm buffer (`+0.047` unembed + `+0.062` ptr) |
| **Gen Overall** (`47k`) | `L1MLP` | `+0.0441` | `-0.019 / -0.015 / -0.027` | `+0.041 / +0.041 / +0.031` | `+0.012 / +0.016 / +0.011` | Passive RMSNorm buffers `~93%` of `L1MLP` loss! |
| **Gen Punct** (`9.4k`) | `L0H0` | `+0.3197` | **`-0.231 / -0.192 / -0.282`** | `+0.001 / +0.005 / -0.003` | `-0.015 / -0.042 / -0.029` | `L0MLP`+`Pointer` anti-repair overwhelms `L1H0` Hydra (`+0.164`) |
| **Gen Punct** (`9.4k`) | `L0MLP` | `+0.0920` | `+0.073 / -0.006 / -0.092` | `+0.040 / +0.066 / +0.035` | `-0.010 / -0.005 / -0.011` | `L1H0`+`L1H1` repair offset by `Pointer` anti-repair |
| **Ext Punct** (`2.3k`) | `L0H0` | `+0.2290` | **`-0.193 / -0.131 / -0.194`** | `+0.031 / +0.019 / -0.018` | `-0.001 / -0.006 / -0.027` | Replicates net cascading disruption on human poetry |
| **Ext 0-`<unk>` Punct** | `L0H0` | `+0.1564` | **`-0.188 / -0.117 / -0.102`** | `-0.041 / -0.045 / -0.004` | `-0.015 / -0.016 / -0.004` | Replicates cleanly with 0% OOV |
| **Ext 0-`<unk>` Punct** | `L0MLP` | `-0.0516` | `-0.032 / +0.076 / +0.057` | `-0.105 / -0.034 / -0.026` | `-0.068 / +0.009 / -0.012` | Net positive downstream repair (`L1MLP` Hydra) |
| **Ctrl Refrain** (`400`) | `L0H0` | `+0.1737` | `-0.122 / -0.165 / -0.238` | **`+0.459 / +0.324 / +0.070`** | **`-0.117 / -0.101 / -0.009`** | Quadratic `γ_final²` Pointer scaling dominates global freeze! |
| **Ctrl Refrain** (`400`) | `L0MLP` | `+0.2940` | **`-0.448 / -0.482 / -0.355`** | **`+0.687 / +0.534 / +0.300`** | **`-0.137 / -0.116 / -0.060`** | Massive Pointer cascading disruption + `γ_final²` scaling |

![Figure H3: Total Network Self-Repair vs. Passive RMSNorm Amplification](audit/figures/fig_hydra_network_vs_norm.svg)

---

## 5. Scientific Conclusions & Revisions to Paper I Framing

1. **Paper I's "Hydra-like backup" claim for `L0H0 → L1H0` on punctuation is *confirmed as genuine adaptive self-repair* — not merely static redundancy or an RMSNorm artifact — under Mean and Replacement ablations (`+0.164` / `+0.115` nats norm-controlled, `+0.138` / `+0.112` with all 4 downstream RMSNorms frozen) and on zero-`<unk>` external human couplets (`+0.058` Mean, `+0.125` Zero).**
2. **However, the claim must be qualified in three essential ways for peer-review rigor:**
   - **Baseline Sensitivity:** Under Zero ablation on generated punctuation, `L1H0`'s adaptive share drops from `60%` to `22%` (`9%` norm-controlled), while static redundancy (`43%`) and RMSNorm rescaling (`36%`) account for `78%` of observed super-additivity.
   - **Scope Limitation:** Across all tokens overall (`gen_poems [overall]`), static redundancy (`+0.046` mean) exceeds `L1H0`'s adaptive repair (`+0.020` mean) by more than `2×`, and **network-wide**, downstream cascading disruption (`L0MLP`, `L1MLP`, `Pointer`) completely overwhelms `L1H0`'s self-repair (net network repair `-0.192` nats on punctuation, `-0.094` overall).
   - **RMSNorm Confound on MLPs & Refrains:** On `L0MLP` and `L1MLP` ablations, passive `final RMSNorm` amplification buffers loss by `+0.031` to `+0.109` nats overall — and on refrain copying, `final RMSNorm`'s quadratic effect on Pointer QK (`+0.324` to `+0.687` nats) must be separated from linear unembed rescaling (`-0.101` to `-0.116` nats).

---

## 6. Exact Reproduction Command

```bash
python3 \
  ./audit/ws4_hydra_effect.py
```

Runs end-to-end in `~31 seconds` on an RTX 5090 in `torch.float64`, strictly read-only on `checkpoint/` and all pre-existing Paper I files, writing only `audit/ws4_hydra_results.json` and the three SVG figures under `audit/figures/fig_hydra_*.svg`.
