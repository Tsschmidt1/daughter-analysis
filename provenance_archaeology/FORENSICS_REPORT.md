# Passive Model Forensics Report — Daughter (Step 400)

This report documents a strictly **passive, non-executing** structural, statistical, spectral, and IEEE-754 bit-level forensic audit of all **31 tensors** (`638,976` `float32` values = `2,555,904` bytes) in `daughter-eim1/model.safetensors`, verified bit-for-bit identical against OpenAI's live CDN poetry sampler HTML (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`).

---

## 1. Executive Forensics Verdict

**No evidence of steganographic payloads, hidden executable metadata, covert side-channels, dead-parameter storage banks, or unexplained numerical anomalies was found.** Every major statistical flag—including two previously reported scanner alerts (`bias` rank-1 collapse, `position.{0,1,2}` LSB bias) and **two newly discovered, highly significant anomalies** (a universal `z = -33.45` bit-0 LSB deficit across all 26 trainable tensors, and a `+0.757` cosine alignment between zero-count tokens `貓` and `幸` in `output.word`)—was **mechanistically accounted for and replicated by conventional numerical or optimization controls**.

---

## 2. Artifact Integrity & Completeness

| Check | Observed Value | Verdict |
|---|---:|---|
| Primary CDN HTML parity (`uint32` bit-exact) | `638,976 / 638,976` (`0` diffs) | **Exact match** |
| Parity vs. `analysis-of-daughter/checkpoint/model.safetensors` | `0` bit diffs (diff file SHA-256 is safetensors header key order only) | **Exact match** |
| `NaN` / `Inf` / IEEE-754 subnormals | `0` / `0` / `0` | **Clean** |
| Negative zero (`-0.0`, `0x80000000`) | `254` total (`127` in `position.0` + `127` in `position.1`) | **Explained:** `-2.5 * ln(1)` and `-0.7 * ln(1)` yield IEEE-754 `-0.0` along the `d=1` subdiagonal (`127 × 2 = 254`) |
| Exact `bias` row replication (`bias[0..127]`) | `max_row_diff = 0.0` | **Explained:** uniform 2D tensor convention (`128×128` / `128×384`), zero hidden data in rows `1..127` |
| `position.{0,1,2}` upper-triangle mask | `100%` exact `-100000.0` (`8,128` entries/matrix) | **Explained:** causal attention mask, zero hidden data |
| Trainable unique `uint32` bit patterns | `490,058 / 491,520` (`max collision = 3`) | **Consistent with continuous `float32` weights** |
| Trainable heavy tails (`|excess kurtosis| > 1.0`) | `0 / 26` tensors (`range -0.07 to +0.22`) | **Near-Gaussian trained weights, no extreme outlier spikes** |
| Dead or saturated MLP ReLU neurons | `0 / 256` dead (`fire rate 3.8%–53.7%`), `0 / 256` saturated (`>95%`) | **100% of MLP neurons functionally active** |

---

## 3. Resolution of the Universal Trainable-Tensor LSB Bias (`z = -33.45`)

A passive bit-plane scan across all `491,520` trainable `float32` parameters immediately flagged **26 out of 26 trainable tensors** under BH-FDR $q < 0.05$ for a deficit of `1` bits in **mantissa bit 0 (LSB)**:

- **Observation:** Across all `491,520` trainable weights, `bit 0` is `1` only **`47.614%`** of the time (`257,487` zeros vs. `234,033` ones; **$z = -33.45$**, $p < 10^{-240}$), while **mantissa bits `1..16`** are statistically uniform (`bit 1 = 49.998%`, $z = -0.03$; `bits 2..16` within `49.81%–50.07%`).
- **Exponent dependence:** The `bit 0 = 0` bias intensifies sharply at smaller magnitudes: `48.1%` at `exp = 121` ($2^{-6}$), dropping monotonically to `45.9%` (`exp = 117`), `42.5%` (`exp = 116`), and **`36.8%`** (`exp = 115`, $2^{-12}$).
- **Conventional hypothesis & synthetic control:** Under IEEE-754 round-to-nearest-even arithmetic, adding or subtracting `float32` updates (where shifted lower bits frequently land on exact half-ULP ties, especially for small exponents) deterministically resolves every tie to **`bit 0 = 0` (even)**.
- **Experimental falsification of steganography (`scripts/track_e_forensics.py`):**
  - Pure `N(0, 0.02)` `float32` control (`n = 491,520`): `bit 0 = 50.075%`.
  - **20 steps of standard PyTorch `float32` `AdamW(lr=3e-3, wd=0.01)`** on random Gaussian gradients: **`bit 0 = 46.330%`**, `bit 1 = 49.998%`!
- **Conclusion (Evidence Level 2 → Conventional Artifact):** The universal `47.6%` LSB bias across all 26 trainable tensors is a textbook numerical fingerprint of `float32` `AdamW` round-to-nearest-even updates—not covert data embedding. Furthermore, even zero-occurrence tokens `貓` (`bit 0 = 42.2%`) and `幸` (`bit 0 = 43.8%`) exhibit this bias in `input.word`, providing passive forensic evidence that **decoupled weight decay (AdamW-style) was applied across all embedding columns** regardless of token occurrence.

---

## 4. Zero-Exposure Fossil Archaeology (`貓` and `幸`)

Under the Track A Laplace `+1` corpus count reconstruction (`N_raw = 57,330`), exactly two tokens—`貓` (`id=258`, "cat") and `幸` (`id=376`, "fortune")—have **zero raw training occurrences** (`c_smooth = 1`). This yields two independent forensic insights:

1. **Pre-Training Initialization Scale Fossil:** Because `input.word[:, 258]` and `input.word[:, 376]` never received positive input-lookup gradients, their weight standard deviations remain frozen near the decayed initialization floor: **`std = 0.01827`** (`in_norm = 0.2089` and `0.2056`, both passing Shapiro-Wilk normality $p > 0.3$), whereas `input.word` column std grows monotonically with corpus frequency (`0.0183` at $c=1$ → `0.0267` at $c \in [5,10]$ → `0.0305` → `0.0339` → `0.0356` → `0.0372` at $c > 500$; Spearman $\rho = +0.6464$, $p = 8.26 \times 10^{-47}$). Assuming standard $\sigma_0 = 0.02$ initialization, a decay factor of `0.01827 / 0.02 = 0.9135` over 400 steps corresponds to an effective per-step decoupled decay of `~2.26 × 10⁻⁴` (e.g., `lr × wd ≈ 2.3e-4`, fully consistent with AdamW!).
2. **Resolution of the `貓–幸` `output.word` Alignment (`cos = +0.7566`):** Initially, `貓` and `幸` ranked `#2` out of >50,000 zero-descriptor-overlap pairs in `output.word` cosine similarity (`+0.7566`), which could superficially look like a hidden commemorative link. Testing against the empirical negative mean final hidden state `-mean(h_final)` directly falsifies that interpretation: **`cos(U_word[貓], -mean_h) = +0.7735`** and **`cos(U_word[幸], -mean_h) = +0.7333`**. Both vectors were pushed along the exact same negative softmax gradient direction (`-p_j · h_t`) at every training step because neither token ever appeared as a positive target.

---

## 5. Spectral Forensics (Marchenko-Pastur Bulk vs. Learned Spikes)

Fitting each trainable matrix's singular value bulk to the Marchenko-Pastur (MP) random-matrix upper edge $\sigma_+ = \hat{\sigma}_{\text{bulk}}(\sqrt{m}+\sqrt{n})$ reveals a sharp architectural hierarchy of gradient learning over 400 steps:

| Matrix Group | Spikes Above MP Edge | Signal Energy in Spikes | Max Singular Value / MP Edge | Interpretation |
|---|---:|---:|---:|---|
| Attention output projections (`*.o`) | `30–37` | **`87.5%–92.7%`** | `3.37×–4.29×` | Strongly structured low-rank residual writers |
| MLP second layers (`layers.{0,1}.second`) | `30–33` | **`84.2%–87.0%`** | `3.18×–3.21×` | Strongly structured residual writers |
| Output embeddings (`output.word`, `output.meaning`) | `33–39` | **`82.3%–83.2%`** | `2.46×–3.13×` | Heavily shaped by 384-way softmax gradients |
| Pointer `Q/K` (`pointer.q`, `pointer.k`) | `24–25` | **`77.5%–82.1%`** | `2.28×–2.61×` | Strongly learned split-key induction circuit |
| Transformer `Q/K` (`layers.*.heads.*.q/k`) | `7–14` | `35.0%–53.5%` | `1.84×–2.16×` | Moderate learned structure over frozen `position.*` priors |
| Input projections (`input.meaning`, `layers.*.first`, `*.v`) | `5–11` | `20.4%–37.1%` | `1.17×–2.49×` | Mostly near-MP random-matrix bulk (yet functionally vital via distributed projections) |

---

## 6. Split-Key Half-Space Asymmetry (`:64` vs. `64:`)

Because Daughter shifts the first 64 key coordinates (`:64`) by one position (`k[t-1, :64]`) and keeps the last 64 (`64:`) unshifted (`k[t, 64:]`), we measured the bilinear energy share $\|Q_{\text{prev}}^\top K_{\text{prev}}\|_F^2 / (\|Q_{\text{prev}}^\top K_{\text{prev}}\|_F^2 + \|Q_{\text{curr}}^\top K_{\text{curr}}\|_F^2)$:

- **`layers.0.heads.0` (`45.9%`)** and **`layers.0.heads.1` (`44.0%`)** lean slightly toward the unshifted current-token half (`64:`).
- **`layers.1.heads.0` (`53.2%`)** is balanced.
- **`pointer` (`62.7%`, with `||k_prev||_F = 4.047` vs `||k_curr||_F = 3.288`)** strongly concentrates energy in the shifted previous-token half—independently confirming Paper I's causal isolation of hardware induction in the Pointer head.
- **`layers.1.heads.1` (`68.3%`!!)** shows the **highest previous-token bilinear share of any head in the entire model** (`q_prev = 2.308 vs 2.056`, `k_prev = 2.303 vs 2.127`), despite its still-enigmatic functional role—logged as a targeted entry in the Anomaly Register (`ANOM-04`).
