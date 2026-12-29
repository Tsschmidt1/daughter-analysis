# AGENTS.md — Guide for Exploring & Verifying `analysis-of-daughter`

This guide helps coding agents and automated reviewers navigate, verify, and extend **Analysis of Daughter** quickly without tripping over third-party asset boundaries, immutable fixtures, or historical audit files.

---

## 1. Repository Map (What Lives Where)

| Path | Role | Mutability / Rules |
|---|---|---|
| `README.md` | High-level overview & verified headline claims | Keep strictly calibrated to JSON outputs |
| `PLAIN_LANGUAGE_SUMMARY.md` | Accessible summary of methods, findings & uncertainties | Keep synced with latest verified experiments |
| `PAPER_I_REPORT.md` | Main technical manuscript (Contributions I–III, 31 refs) | Separate from exploratory `self_repair_study/` |
| `AUDIT_RESOLUTION_LEDGER.md` | Issue-by-issue reconciliation of historical audits | Read this **before** treating older audit `.md` flags as open |
| `INDEPENDENT_AUDIT.md`, `CONSISTENCY_AUDIT.md`, `EXTERNAL_ROBUSTNESS.md`, `HYDRA_EFFECT.md`, `LINGUISTIC_REVIEW.md` | Historical adversarial audit reports | Preserved verbatim for transparency; check ledger for current status |
| `src/` | Clean-room `daughter.py` (PyTorch), `daughter_js_ref.mjs` (Node.js), `fetch_assets.py`, `phase0`–`phase6c`, figure generators, `verify_reproducibility.py` | Root MIT License; zero hardcoded absolute paths |
| `results/` | Verified Paper I JSON outputs + immutable `heldout_poems_1000.json` fixture | Do **not** overwrite `heldout_poems_1000.json` during routine verification |
| `figures/` | 15 Paper I SVGs + `index.html` gallery | Deterministic output of `generate_figures.py` & `generate_figures_v2.py` |
| `self_repair_study/` | Standalone exploratory study (`SELF_REPAIR_REPORT.md`, `src/`, `results/`, `figures/`) | Kept structurally separate from `PAPER_I_REPORT.md` |
| `audit/` | Adversarial audit scripts (`ws1`–`ws5`), JSONs, 6 SVGs, `claim_evidence_manifest.json`, blinded Chinese review sheets | Never commit `audit/ws5_unblinding_key.json` (`.gitignore`d) |
| `manifest/` | `phase0_manifest.json` & `preregistered_hypotheses.json` | Historical provenance record |
| `data/vocab_en.json` | English gloss table for the 384-token vocabulary | Tracked in git |
| `archive/`, `checkpoint/`, `data/external_poetry/` | On-demand third-party primary-source assets fetched by `src/fetch_assets.py` | **Strictly `.gitignore`d** — never commit |

---

## 2. Fast Orientation Commands

Run from the repository root (set `PYTHON_BIN=/path/to/venv/bin/python` if using a virtual environment):

```bash
# 1. Fetch & SHA-256-verify OpenAI CDN sampler HTML, unpack checkpoint, fetch pinned MIT poetry
./reproduce.sh --fetch

# 2. Fast integrity & regression check (~2s): hashes, 638,976/638,976 bit-exact weights,
#    cross-study fingerprints, float64 q-values, SVG XML, zero local paths, report numbers
./reproduce.sh --verify

# 3. Regenerate all 20 SVGs offline from cached verified JSONs (~2s)
./reproduce.sh --figures

# 4. Full Paper I rerun (Phases 1–6C + Figures 1–15; requires Node.js 18+ for Phase 1 JS check)
./reproduce.sh --paper

# 5. Full standalone Self-Repair Study rerun (Exp A–D + 20-replica controls + d=1 localization)
./reproduce.sh --self-repair

# 6. Full Part 2 rerun (Provenance Archaeology + Replication 1228 + Init Priors + Final Mech Pass)
./reproduce.sh --part2
```

---

## 3. Canonical Claim → Script → JSON → Figure Map

Use this table to trace any claim directly to its source code and raw numerical evidence:

| Research Area | Primary Script(s) | Output JSON(s) | Figures |
|---|---|---|---|
| **Provenance & JS/PyTorch equivalence (`7.11e-15`, `20/20` rollouts)** | `src/fetch_assets.py`, `src/phase1_provenance.py`, `src/daughter.py`, `src/daughter_js_ref.mjs` | `results/phase1_results.json`, `results/heldout_poems_1000.json` | `fig01`, `fig02` |
| **Frozen vocab bias (`384/384` within 1 ULP, `10,000` null controls)** | `src/phase2_corpus_freq.py` | `results/phase2_results.json` | `fig03`, `fig04` |
| **Exact log positional laws & order interventions** | `src/phase3_positional.py` | `results/phase3_results.json` | `fig05` |
| **Factored embedding geometry & idiom test (`V3/H6` unsupported)** | `src/phase4_geometry.py` | `results/phase4_results.json`, `results/vocab_384_annotated.json` | `fig06` |
| **Mechanistic attribution, ablations & initial 128-lattice** | `src/phase5_mechanistic.py`, `src/phase5_supplement.py` | `results/phase5_results.json`, `results/phase5_supplement.json` | `fig07`–`fig12` |
| **Bootstrapped 128-Shapley CIs & float64 patching sensitivity** | `src/phase6a_stats_patching_shapley.py` | `results/phase6a_stats_patching_shapley.json` | `fig08`, `fig09` |
| **Split-key isolation (`97%` Pointer), redundancy & `L1H1` diversity** | `src/phase6b_experiments_abc.py` | `results/phase6b_experiments_abc.json` | `fig13`, `fig14` |
| **External human Chinese poetry (`400` poems, content-only repeats `+1.170`)** | `src/phase6c_cdn_and_external_corpus.py`, `audit/ws2_external_robustness.py` | `results/phase6c_cdn_and_external_corpus.json`, `audit/ws2_external_robustness.json` | `fig15`, `audit/figures/fig_ext_*` |
| **Exploratory self-repair Exp A–D (`19` causal pairs, RMSNorm controls)** | `self_repair_study/src/run_self_repair_study.py`, `run_l0mlp_l1h1_supplement.py` | `self_repair_study/results/self_repair_results.json`, `l0mlp_l1h1_supplement.json` | `sr_fig1`–`sr_fig3` |
| **20-replica randomization battery & runtime QK/OV surgery** | `self_repair_study/src/run_randomization_screen.py`, `run_rigorous_randomization.py` | `self_repair_study/results/randomization_screening.json`, `rigorous_randomization_and_anatomy.json` | `sr_fig4`, `sr_fig5` |
| **Selective KL-minimal `d = 1` attention localization** | `self_repair_study/src/run_d1_localization.py` | `self_repair_study/results/d1_localization_results.json` | Reported in `SELF_REPAIR_REPORT.md` §5.1 |
| **All-token, false-positive punct & AUROC discrimination audit** | `self_repair_study/src/run_punct_bias_audit.py` | `self_repair_study/results/punct_bias_audit.json` | Reported in `SELF_REPAIR_REPORT.md` §5.2 |

---

## 4. Model Internals Quick Reference (`src/daughter.py`)

* **Dimensions:** `vocab_size = 384`, `d_model = 128`, `n_layers = 2`, `n_heads = 2` (`d_head = 128`, 64 shifted / 64 unshifted), `d_ff = 128`, `max_seq_len = 128`, pre-RMSNorm, ReLU MLP.
* **7 computational components:** `L0H0`, `L0H1`, `L0MLP`, `L1H0`, `L1H1`, `L1MLP`, `Pointer`.
* **5 frozen buffers (`147,456` floats):** `bias` (`[128, 384]` tiled 1D unigram prior), `descriptors` (`[128, 384]`), `position.0` (`-2.5 ln d_eff`), `position.1` (`-0.7 ln d_eff`), `position.2` (`+0.7 - 0.45 ln d_eff`), with `d_eff = 2` at `d = 0`.
* **Split-key shifting:** In every attention head and the Pointer head, the first half of each key (`[:d_head//2]`) is shifted right by 1 position so key `j` encodes `(token_{j-1}, token_j)`.
* **Joint output head:** Vocabulary logits (`384`) and causal Pointer copy logits (`T`) share a single softmax; copy probability for token `x` sums over all prior positions `i` where `input[i] == x`.
* **Ready-to-hook wrapper:** For causal interventions (clamping, RMSNorm freezing, QK/OV surgery), reuse `SelfRepairDaughter` in `self_repair_study/src/run_self_repair_study.py` and `forward_with_l1h0_qk_ov_control` in `self_repair_study/src/run_rigorous_randomization.py` rather than editing `src/daughter.py`.

---

## 5. Guardrails & Verification Checklist for Agents

When auditing or extending this repository, enforce these invariants:

1. **Treat weights & fixtures as read-only:** Never mutate `checkpoint/model.safetensors` or overwrite `results/heldout_poems_1000.json` (its SHA-256 `0c8e79a8...` ensures cross-device reproducibility because PyTorch RNG streams differ between CPU and GPU). Pass `--regenerate-poems` to `src/phase1_provenance.py` only when explicitly running a resampling robustness test.
2. **Use `float64` for statistical tests:** Always cast differences to `np.float64` before `scipy.stats.wilcoxon` or bootstrap aggregations (`float32` differences previously caused exact `0.0` BH-FDR $q$-value underflow).
3. **Preserve external-corpus hygiene:** Any new external-poetry experiment must deduplicate truncated token sequences *before* splitting eval vs. reference (`n_eval_ref_overlap == 0`), mask padded positions when computing position-matched means (`compute_masked_pos_mean`), and length-match replacement donors.
4. **Verify dataset fingerprint parity:** All self-repair JSONs must report matching `dataset_fingerprint` values (`c32ce3f73f2ddd43` Gen / `382c3f96364eaee2` Ext) when run on the standard splits.
5. **Respect licensing & privacy boundaries:**
   * Never commit `checkpoint/`, `archive/`, `data/external_poetry/`, or `audit/ws5_unblinding_key.json`.
   * Never write absolute local paths (e.g., user home directories or local `file:` URIs) into any tracked script, manifest, or markdown file.
6. **Keep claims calibrated:**
   * This is a single-checkpoint (`n = 1`, Step 400) study — do not infer training-trajectory dynamics from final weights alone.
   * External Chinese poetry has a `~40%` `<unk>` rate; always check `<unk>`-filtered controls (`audit/ws2_external_robustness.json`) before generalizing external magnitudes.
   * Keep `self_repair_study/` framed as exploratory and separate from `PAPER_I_REPORT.md`.
7. **Always finish with `./reproduce.sh --verify`:** Any edit to scripts, JSONs, SVGs, or markdown reports should pass `./reproduce.sh --verify` cleanly before committing.
