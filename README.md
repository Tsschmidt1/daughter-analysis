# Analysis of Daughter: Exhaustive Component Attribution and Copying Mechanisms in an Agent-Designed Language Model

A reproducible mechanistic interpretability study of **Daughter** (OpenAI's EIM-1 character-level Traditional Chinese poetry model: `638,976` `float32` parameters & buffers; `491,520` trainable weights + `147,456` frozen buffers).

- **Start here — Main Essay:** [ESSAY.md](ESSAY.md) *(narrative walkthrough of the investigation, from the initial weight scan to the 128-coalition ablation, Pointer split-key copying, `L0H0 -> L1H0` self-repair check, and vocabulary reconstruction)*
- **Plain-language technical overview:** [PLAIN_LANGUAGE_SUMMARY.md](PLAIN_LANGUAGE_SUMMARY.md)
- **Full Technical Report (Paper I):** [PAPER_I_REPORT.md](PAPER_I_REPORT.md) · [Figures 1–15 Gallery](figures/index.html)
- **Standalone Exploratory Study (Self-Repair / QK Re-Routing):** [self_repair_study/SELF_REPAIR_REPORT.md](self_repair_study/SELF_REPAIR_REPORT.md) · [Self-Repair Figures 1–5](self_repair_study/figures/index.html)
- **Audit Trail & Resolution Ledger:** [AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md) *(reconciling [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md), [CONSISTENCY_AUDIT.md](CONSISTENCY_AUDIT.md), [EXTERNAL_ROBUSTNESS.md](EXTERNAL_ROBUSTNESS.md), [HYDRA_EFFECT.md](HYDRA_EFFECT.md), and [LINGUISTIC_REVIEW.md](LINGUISTIC_REVIEW.md))*

---

## Core Findings (Paper I)

1. **Bit-Exact Reconstruction & Independent Equivalence:** All `638,976 / 638,976` `float32` weights unpack directly from OpenAI's public CDN sampler HTML (`SHA-256: b64b573c...`), and our clean-room Node.js `Float64Array` and PyTorch (`src/daughter.py`) implementations agree to **`7.11 × 10⁻¹⁵`** across `1,100` stratified prompts and **`20/20` true 48-token autoregressive greedy rollouts** (`8.88 × 10⁻¹⁵`).
2. **Exact $2^7 = 128$ Shapley Lattice & Baseline Sensitivity:** Evaluating every coalition of all 7 computational components without coalition-sampling error (`efficiency residual <= 1.78e-15`) demonstrates dramatic baseline sensitivity on punctuation: under Zero ablation, `L1H0` collapses from strongly positive to near zero (**`+0.275 [+0.242,+0.306]` Mean → `-0.026 [-0.059,+0.007]` Zero** on generated poems; **`+0.607 [+0.585,+0.625]` → `-0.003 [-0.027,+0.021]`** on external Chinese poetry), while `L1H1` exhibits a statistically well-separated sign reversal on generated text (**`-0.053 [-0.074,-0.030]` → `+0.176 [+0.153,+0.202]`**).
3. **Single-Layer Hardware Induction Lives in the Pointer Head:** Disabling split-key shifting in the **Pointer head alone** accounts for **`97%`** of repetition collapse (`2.57 → 4.50` nats), slashes refrain copy probability `8.5×` (`7.4% → 0.9%`), and collapses bigram copy lift `7.2×–7.9×` (`30.6× → 3.9×` at $d=1$), while disabling shifting in all 4 transformer heads leaves synthetic repetition intact (`2.57 → 2.54` nats). On external human Chinese poetry, Pointer drops from `#1` to `#4` overall (exposing self-generation circularity) while remaining decisively `#1` on **content-only repeated characters** (`+1.170 [+1.065,+1.283]` Mean Shapley across `n = 563` non-structural repeats) and maintaining relatively stable absolute copy probability across frequency tiers (`14.74×` natural rare-word copy/vocab ratio).
4. **Exploratory Follow-Up — `L0H0 → L1H0` Self-Repair & Punctuation-Bias Audit (`self_repair_study/`):** Leading with **all-token** metrics and false-positive punctuation checks reveals a sharp in-distribution vs. out-of-distribution split: on **generated poems**, clamping `L1H0` when `L0H0` is ablated consistently worsens all-token NLL (`+0.0399` Pos-Mean, `+0.0191` Zero, `+0.0202` Repl. 3×), improves binary punctuation **AUROC by `+0.0212` to `+0.0241`** (`+4.35 pp` true-punct mass vs. `+0.52 pp` false-positive mass under Pos-Mean; FP mass *drops* under Zero/Repl.), survives all-RMSNorm freezing (`65%` of `+0.2082` punct protection), is driven by QK attention re-routing (`+0.2365`) overcoming a negative OV cascade (`-0.0078`), and localizes via KL-minimal `d=1` attention capping (`+0.0214` all-token NLL, `+0.0103` AUROC, `39%` necessity / `62%` sufficiency). On **external human poetry** (`~40%` `<unk>`), however, all-token protection collapses under Pos-Mean (`+0.0002`, AUROC `-0.0000`) and turns negative under Repl. (`-0.0092`, AUROC `-0.0036`), showing that modest external punctuation-subset gains reflect an indiscriminate punctuation bias (which also explains why `rand_L1H0_QK` lowers punct-only NLL while worsening all-token NLL `+0.021`/`+0.062` and AUROC `-0.007`/`-0.053`).

![Figure 9: Exact 128-Coalition Shapley Values, Baseline Sensitivity & Interactions](figures/fig09_lattice_interactions.svg)
![Figure 13: Split-Key Induction Isolation](figures/fig13_split_key_isolation.svg)

---

## On-Demand Primary-Source Assets & Licensing

No third-party model weights, HTML samplers, third-party model ports, or external poetry corpora are committed to git (see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Running `./reproduce.sh --fetch` retrieves and cryptographically verifies all required external inputs on demand:

- **OpenAI EIM-1 Daughter sampler HTML:** `https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html` (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`), unpacked directly into `.gitignore`d `checkpoint/model.safetensors` & `checkpoint/config.json`.
- **External Chinese poetry (`chinese-poetry/chinese-poetry`, MIT License):** Pinned to immutable commit `b8594f81a89752241442f2ce267d6f66f96704ee` with per-file SHA-256 verification for all 11 JSON files in `src/fetch_assets.py`.
- **Clean-Room Implementations:** Both `src/daughter.py` (PyTorch) and `src/daughter_js_ref.mjs` (Node.js) are independently authored under the root MIT License.

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.10+, Node.js 18+ for JS equivalence in Phase 1)
pip install -r requirements.txt

# 2. Fetch primary-source OpenAI CDN HTML & pinned MIT poetry corpus (SHA-256 verified)
./reproduce.sh --fetch

# 3. Verify hashes, bit-exact 638,976 weights, cross-study fingerprints, SVGs & invariants (~2s)
./reproduce.sh --verify

# 4. Regenerate all 20 SVG figures offline from cached verified JSON outputs (~2s)
./reproduce.sh --figures

# 5. Re-run the full Paper I pipeline (Phases 1–6C + Figures 1–15; ~80s on GPU)
./reproduce.sh --paper

# 6. Re-run the standalone Self-Repair Study (Exp A–D + 20-replica randomization; ~80s on GPU)
./reproduce.sh --self-repair
```

Set `PYTHON_BIN=/path/to/venv/bin/python` if running from a specific virtual environment. `results/heldout_poems_1000.json` is preserved as an immutable evaluation fixture for cross-device reproducibility (pass `--regenerate-poems` to `src/phase1_provenance.py` to resample).

---

## Repository Structure

```text
analysis-of-daughter/
├── LICENSE                        # MIT (code) + CC BY 4.0 (manuscripts & figures)
├── THIRD_PARTY_NOTICES.md         # Provenance & licensing for on-demand external assets
├── README.md                      # This guide
├── ESSAY.md                       # Main narrative essay (start here; figures in figures/essay/)
├── PLAIN_LANGUAGE_SUMMARY.md      # Accessible overview of methods, findings & uncertainties
├── PAPER_I_REPORT.md              # Main technical manuscript (Contributions I–III, 31 references)
├── AUDIT_RESOLUTION_LEDGER.md     # Issue-by-issue reconciliation of historical audits
├── requirements.txt               # Python dependencies
├── reproduce.sh                   # One-command fetch, reproduction & verification runner
├── data/vocab_en.json             # English gloss table (external poetry fetched on demand)
├── manifest/                      # Phase 0 checksums & prospectively specified hypotheses
├── src/                           # Clean-room daughter.py, fetch_assets.py, phase0–6c, figures, verifier
├── results/                       # Verified JSON outputs + immutable heldout_poems_1000.json fixture
├── figures/                       # 15 SVG figures + figures/index.html gallery + figures/essay/ PNGs
├── audit/                         # Independent audit scripts, claim manifest & blinded linguistic sheets
└── self_repair_study/             # Separate exploratory study of L0H0 -> L1H0 punctuation self-repair
    ├── SELF_REPAIR_REPORT.md      # Standalone report (Exp A–D + 20-replica controls + QK/OV surgery)
    ├── src/                       # Portable self-repair experiment & data-derived figure scripts
    ├── results/                   # Fingerprint-matched JSON outputs
    └── figures/                   # 5 SVG figures + index.html gallery
```
