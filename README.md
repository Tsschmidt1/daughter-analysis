# Analysis of Daughter: Exhaustive Component Attribution and Copying Mechanisms in an Agent-Designed Language Model

A reproducible mechanistic interpretability study of **Daughter** (OpenAI's EIM-1 character-level Traditional Chinese poetry model: `638,976` `float32` parameters & buffers; `491,520` trainable weights + `147,456` frozen buffers).

*Workflow note: I used AI coding and research agents heavily throughout this project to write experiment scripts, build the interactive web atlas, and help draft the writeups, while I steered the questions, designed follow-up checks, and verified the runs against the model weights.*

- **Interactive Atlas (Live Web App):** [https://tsschmidt1.github.io/daughter-analysis/](https://tsschmidt1.github.io/daughter-analysis/) *(hosted from [docs/index.html](docs/index.html) — works offline via `file://` too; includes Technical Atlas, dwell-hover jargon glossary, and Plain-Language Guide)*
- **Start here — Part 1 Essay:** [ESSAY.md](ESSAY.md) *(initial weight scan → 128-coalition ablation → Pointer split-key copying → `L0H0 -> L1H0` self-repair → vocabulary reconstruction)*
- **Part 2 Research Notes:** [ESSAY_PART2.md](ESSAY_PART2.md) *(structured working notes covering descriptor inversion, `L1H1`, Jianing replication, Tang-meter surgery, forensics controls, and open architectural questions, with direct script/result links)*
- **Plain-language technical overview (Paper I):** [PLAIN_LANGUAGE_SUMMARY.md](PLAIN_LANGUAGE_SUMMARY.md)
- **Full Technical Report (Paper I):** [PAPER_I_REPORT.md](PAPER_I_REPORT.md) · [Figures 1–15 Gallery](figures/index.html)
- **Standalone Exploratory Study (Self-Repair / QK Re-Routing):** [self_repair_study/SELF_REPAIR_REPORT.md](self_repair_study/SELF_REPAIR_REPORT.md) · [Self-Repair Figures 1–5](self_repair_study/figures/index.html)
- **Public-Thread Replication & Descriptor/OOV Surgery:** [experiments/replication_1228/REPORT.md](experiments/replication_1228/REPORT.md) · [Follow-Up Report](experiments/replication_1228/FOLLOWUP_REPORT_1228.md)
- **Untrained-Init & Structural-Prior Ablation Study (100 seeds × B–F + Trained Controls):** [experiments/init_priors_study/REPORT.md](experiments/init_priors_study/REPORT.md)
- **Final Mechanistic Pass (Pre-Softmax Decomposition & `{0,1,127}` Pathway Trace):** [experiments/final_mechanistic_pass/REPORT.md](experiments/final_mechanistic_pass/REPORT.md)
- **6-Track Provenance Archaeology & Phase 2 Deep Probes:** [provenance_archaeology/REPORT.md](provenance_archaeology/REPORT.md) · [Phase 2 Probes](provenance_archaeology/PHASE2_DEEP_PROBES.md) · [Figures Gallery](provenance_archaeology/figures/index.html)
- **Audit Trail & Resolution Ledger (Paper I):** [AUDIT_RESOLUTION_LEDGER.md](AUDIT_RESOLUTION_LEDGER.md) *(reconciling [INDEPENDENT_AUDIT.md](INDEPENDENT_AUDIT.md), [CONSISTENCY_AUDIT.md](CONSISTENCY_AUDIT.md), [EXTERNAL_ROBUSTNESS.md](EXTERNAL_ROBUSTNESS.md), [HYDRA_EFFECT.md](HYDRA_EFFECT.md), and [LINGUISTIC_REVIEW.md](LINGUISTIC_REVIEW.md))*

---

## Core Findings (Paper I)

1. **Bit-Exact Reconstruction & Independent Equivalence:** All `638,976 / 638,976` `float32` weights unpack directly from OpenAI's public CDN sampler HTML (`SHA-256: b64b573c...`), and our clean-room Node.js `Float64Array` and PyTorch (`src/daughter.py`) implementations agree to **`7.11 × 10⁻¹⁵`** across `1,100` stratified prompts and **`20/20` true 48-token autoregressive greedy rollouts** (`8.88 × 10⁻¹⁵`).
2. **Exact $2^7 = 128$ Shapley Lattice & Baseline Sensitivity:** Evaluating every coalition of all 7 computational components without coalition-sampling error (`efficiency residual <= 1.78e-15`) demonstrates dramatic baseline sensitivity on punctuation: under Zero ablation, `L1H0` collapses from strongly positive to near zero (**`+0.275 [+0.242,+0.306]` Mean → `-0.026 [-0.059,+0.007]` Zero** on generated poems; **`+0.607 [+0.585,+0.625]` → `-0.003 [-0.027,+0.021]`** on external Chinese poetry), while `L1H1` exhibits a statistically well-separated sign reversal on generated text (**`-0.053 [-0.074,-0.030]` → `+0.176 [+0.153,+0.202]`**).
3. **Single-Layer Hardware Induction Lives in the Pointer Head:** Disabling split-key shifting in the **Pointer head alone** accounts for **`97%`** of repetition collapse (`2.57 → 4.50` nats), slashes refrain copy probability `8.5×` (`7.4% → 0.9%`), and collapses single-cue (`的/不`) bigram copy lift `7.2×–7.9×` (`30.6× → 3.9×` at $d=1$; vocabulary-wide counterbalanced 376-char lift is **`4.89×–6.59×`**), while disabling shifting in all 4 transformer heads leaves synthetic repetition intact (`2.57 → 2.54` nats). On external human Chinese poetry, Pointer drops from `#1` to `#4` overall (exposing self-generation circularity) while remaining decisively `#1` on **content-only repeated characters** (`+1.170 [+1.065,+1.283]` Mean Shapley across `n = 563` non-structural repeats) and maintaining relatively stable absolute copy probability across frequency tiers (`14.74×` natural rare-word copy/vocab ratio), with a clean counterexample on immediate adjacent repeats (`d = 0`, `-1.531` nats when unshifted).
4. **Exploratory Follow-Up — Conditional `L0H0 → L1H0` Punctuation Coupling at Step 400 (`self_repair_study/`):** Leading with **all-token** metrics and false-positive punctuation checks reveals a sharp in-distribution vs. out-of-distribution split on this `N = 1` Step-400 checkpoint: on **generated poems**, clamping `L1H0` when `L0H0` is ablated consistently worsens all-token NLL (`+0.0399` Pos-Mean, `+0.0191` Zero, `+0.0202` Repl. 3×), improves binary punctuation **AUROC by `+0.0212` to `+0.0241`** (`+4.35 pp` true-punct mass vs. `+0.52 pp` false-positive mass under Pos-Mean; replicated on 200 fresh unseen poems at `+0.0235`), is driven by QK attention re-routing (`+0.2365` / `+0.2440`) overcoming a negative OV cascade (`-0.0078` / `-0.0003`), and localizes via KL-minimal `d=1` attention capping (`+0.0214` all-token NLL, `+0.0103` AUROC). *(Note: later untrained random-scale controls showed freezing all 5 RMSNorm denominators creates a `+0.290` spurious artifact in high-scale random models; `RMSNorm1`-only freezing remains clean.)* On **external human poetry** (`~40%` `<unk>`), net all-token and AUROC protection collapses under Pos-Mean (`+0.0002`, AUROC `-0.0000`) and turns negative under Repl. (`-0.0092`, AUROC `-0.0036`).

![Figure 9: Exact 128-Coalition Shapley Values, Baseline Sensitivity & Interactions](figures/fig09_lattice_interactions.svg)
![Figure 13: Split-Key Induction Isolation](figures/fig13_split_key_isolation.svg)

## Follow-Up Findings (Part 2: Provenance Archaeology, Replication, Controls & Release Audit)

5. **Exact Inversion of All 128 Frozen Descriptors (`provenance_archaeology/`):** All `49,152` floats in `descriptors` invert to float32 rounding error (`≤ 1.19 × 10⁻⁷`): 96 exact binary semantic/grammatical tags (`1,245` memberships, `L2 = 2.0`; English tag names provisional pending blinded Chinese linguist review) plus 32 exact 2-decimal Mandarin phonology/tone/non-Han features (`25` constants, `L2 = 0.5`, 375/376 tone match with heteronym `重` encoded as *chóng*). All `590 KB` of frozen buffers round-trip losslessly from a verified **`4,061 B` serialized payload upper bound** (`145.2×`; `~5 KB` with decoder). Projected descriptors supply `78.2%` / `74.7%` of input/output variance; learned `W_word` strongly repels identical-descriptor non-Han punctuation twins (`E_word -0.143`; `，–␣` reaches `-0.491` in `output.word`), while Han-only `E_word` twin separation is null under vertex permutation (`p = 0.133`).
6. **Resolving `L1H1` & Conditional Step-400 Punctuation Coupling (`experiments/`, `provenance_archaeology/PHASE2_DEEP_PROBES.md`):** `L1H1` places `68.3%` of its QK bilinear energy in the shifted `[:64]` half and predicts non-repeat clause openings (`+0.212` nats gen, `+0.262` clean shuffled S→T classical when unshifted). For `L0H0 -> L1H0` coupling, pre-softmax dissection and independent verification show that intact `L1H0` favors non-Han (`-1.504`), pos-mean `L0H0` ablation shrinks QK score std by `31.9%` (pure rowwise scale contraction reproduces **`64.4%–69.4%`** of `C_A_p` alongside directional rotation `70%–79%`), trained `L1H0` weights are strictly required (`H1` random `L1H0` recovers `0.2%` vs `40.9%`), `{d0, d1, d127}` act additively (`d0 > d1 >> d127`), and zero-splicing `0% <unk>` phase-jittered cadence surgery shows positive AUROC lift only for short regular `2–3` char clauses (`+0.060 / +0.078`), collapsing on `4–7` char clauses (`-0.003` to `-0.017`) and irregular spacing (`-0.001` to `-0.006`).
7. **Forensics Controls & Functional Capacity:** Cultural bigram controls show no overall EIM-1 advantage over ordinary classical bigrams (`+3.62` vs. `+3.55` nats excess lift, `p = 0.897`), a universal bit-0 LSB deficit (`47.61%`, `z = -33.45`) is reproduced by generic float32 iterative weight decay/updates (`46.3%`, clearing steganography without uniquely identifying one optimizer), and zero-count `貓`/`幸` alignment (`+0.757`) is explained by shared negative softmax drift toward `-mean(h_final)` (`+0.774` / `+0.733`). Symmetric `int4` quantization (`~250 KB` total) adds `+0.0126` nats on Gen-200 (`+0.0143` Fresh-200) and `+0.0509` nats (`4×` larger) on Archival EIM-1 Passages A+B; Marchenko–Pastur spectra show residual writers (`*.o`, `*.second`, `output.*`) pack `82%–93%` of Frobenius energy into 30–39 spikes vs. `63%–80%` bulk in input readers. See [ESSAY_PART2.md](ESSAY_PART2.md) for the consolidated Part 2 findings and corrected/retired claims.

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

# 7. Re-run Part 2 suites (Provenance Archaeology, Replication 1228, Init Priors, Final Mech Pass)
./reproduce.sh --part2
```

Set `PYTHON_BIN=/path/to/venv/bin/python` if running from a specific virtual environment. `results/heldout_poems_1000.json` is preserved as an immutable evaluation fixture for cross-device reproducibility (pass `--regenerate-poems` to `src/phase1_provenance.py` to resample).

---

## Repository Structure

```text
analysis-of-daughter/
├── LICENSE                        # MIT (code) + CC BY 4.0 (manuscripts & figures)
├── THIRD_PARTY_NOTICES.md         # Provenance & licensing for on-demand external assets
├── README.md                      # This guide
├── ESSAY.md                       # Part 1 narrative essay (figures in figures/essay/)
├── ESSAY_PART2.md                 # Part 2 structured research notes (figures in figures/essay_part2/)
├── docs/                          # GitHub Pages standalone interactive atlas (index.html, zero-build)
├── PLAIN_LANGUAGE_SUMMARY.md      # Accessible overview of methods, findings & uncertainties
├── PAPER_I_REPORT.md              # Main technical manuscript (Contributions I–III, 31 references)
├── AUDIT_RESOLUTION_LEDGER.md     # Issue-by-issue reconciliation of historical audits
├── requirements.txt               # Python dependencies
├── reproduce.sh                   # One-command fetch, reproduction & verification runner
├── data/vocab_en.json             # English gloss table (external poetry fetched on demand)
├── manifest/                      # Phase 0 checksums & prospectively specified hypotheses
├── src/                           # Clean-room daughter.py, fetch_assets.py, phase0–6c, figures, verifier
├── results/                       # Verified JSON outputs + immutable heldout_poems_1000.json fixture
├── figures/                       # 15 SVG figures + figures/index.html + essay/ & essay_part2/ figures
├── audit/                         # Independent audit scripts, claim manifest & blinded linguistic sheets
├── self_repair_study/             # Separate exploratory study of L0H0 -> L1H0 punctuation coupling
│   ├── SELF_REPAIR_REPORT.md      # Standalone report (Exp A–D + 20-replica controls + QK/OV surgery)
│   ├── src/                       # Portable self-repair experiment & data-derived figure scripts
│   ├── results/                   # Fingerprint-matched JSON outputs
│   └── figures/                   # 5 SVG figures + index.html gallery
├── experiments/replication_1228/  # Public-thread replication, descriptor surgery & OOV/reference sweeps
├── experiments/init_priors_study/ # Zero-training 100-seed random-init & structural-prior ablation study
├── experiments/final_mechanistic_pass/ # Final pre-softmax decomposition, 2^3 descriptor factorial & patching trace
└── provenance_archaeology/        # 6-track provenance audit (Tracks A–F) + Phase 2 deep causal probes
```
