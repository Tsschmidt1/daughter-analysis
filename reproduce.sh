#!/usr/bin/env bash
# One-command reproduction script for "Analysis of Daughter" + standalone Self-Repair Study.
# Usage:
#   ./reproduce.sh --fetch        # Download OpenAI CDN sampler HTML (SHA-256 verified) & unpack weights
#   ./reproduce.sh --verify       # Fast (~2s): fetch assets if missing, check hashes, weights, SVGs & invariants
#   ./reproduce.sh --figures      # Fast (~2s): regenerate all 20 SVG figures from cached JSON results (offline)
#   ./reproduce.sh --paper        # Full Paper I pipeline (Phases 1-6C + Figures 1-15)
#   ./reproduce.sh --self-repair  # Standalone Self-Repair Study (Exp A-D + 20-replica randomization + Figures)
#   ./reproduce.sh --part2        # Part 2 suites (Provenance Tracks A-F, Probes, Rep 1228, Init Priors, Final Pass)
#   ./reproduce.sh --all          # Everything + verification

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${1:---verify}"

run_fetch() {
  echo "==> Ensuring primary-source OpenAI CDN HTML & unpacked checkpoint..."
  "$PYTHON_BIN" "$REPO_ROOT/src/fetch_assets.py"
}

run_paper() {
  run_fetch
  echo "==> Running Paper I pipeline (Phases 1–6C)..."
  "$PYTHON_BIN" "$REPO_ROOT/src/phase1_provenance.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase2_corpus_freq.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase3_positional.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase4_geometry.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase5_mechanistic.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase5_supplement.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase6a_stats_patching_shapley.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase6b_experiments_abc.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/phase6c_cdn_and_external_corpus.py"
}

run_figures() {
  echo "==> Regenerating Paper I figures (Figures 1–15)..."
  "$PYTHON_BIN" "$REPO_ROOT/src/generate_figures.py"
  "$PYTHON_BIN" "$REPO_ROOT/src/generate_figures_v2.py"
  echo "==> Regenerating Self-Repair Study figures (Figures 1–5)..."
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/generate_self_repair_figures.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/generate_rigorous_figures.py"
}

run_self_repair() {
  run_fetch
  echo "==> Running standalone Self-Repair Study (Exp A–D + 20-replica randomization + d=1 localization + punct-bias audit)..."
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_self_repair_study.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_l0mlp_l1h1_supplement.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_randomization_screen.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_rigorous_randomization.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_d1_localization.py"
  "$PYTHON_BIN" "$REPO_ROOT/self_repair_study/src/run_punct_bias_audit.py"
}

run_part2() {
  run_fetch
  echo "==> Running Part 2 suites (Provenance Archaeology, Phase 2 Probes, Replication 1228, Init Priors, Final Pass)..."
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_a_provenance.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_b_descriptor_atlas.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_c_inherited_vs_acquired.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_d_cultural_archaeology.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_e_forensics.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/track_f_capacity.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/export_catalogs.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/phase2_deep_probes.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/generate_figures.py"
  "$PYTHON_BIN" "$REPO_ROOT/provenance_archaeology/scripts/generate_phase2_figure.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/replication_1228/src/phaseC_corpus_corruption.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/init_priors_study/run_init_priors_study.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/init_priors_study/run_followup_135.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/final_mechanistic_pass/run_exp1_presoftmax.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/final_mechanistic_pass/run_exp2_descriptors.py"
  "$PYTHON_BIN" "$REPO_ROOT/experiments/final_mechanistic_pass/generate_figures.py"
}

run_verify() {
  run_fetch
  echo "==> Running automated reproducibility & integrity verification..."
  "$PYTHON_BIN" "$REPO_ROOT/src/verify_reproducibility.py"
}

case "$MODE" in
  --fetch)
    run_fetch
    ;;
  --verify)
    run_verify
    ;;
  --figures)
    run_figures
    "$PYTHON_BIN" "$REPO_ROOT/src/verify_reproducibility.py" --offline
    ;;
  --paper)
    run_paper
    run_figures
    run_verify
    ;;
  --self-repair)
    run_self_repair
    run_figures
    run_verify
    ;;
  --part2)
    run_part2
    run_verify
    ;;
  --all)
    run_paper
    run_self_repair
    run_part2
    run_figures
    run_verify
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Usage: $0 [--fetch | --verify | --figures | --paper | --self-repair | --part2 | --all]"
    exit 1
    ;;
esac
