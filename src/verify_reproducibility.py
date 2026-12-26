#!/usr/bin/env python3
"""Automated reproducibility, provenance, portability, hygiene, and regression checker."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from fetch_assets import (
    EXPECTED_CDN_SHA256,
    EXTERNAL_POETRY_MANIFEST,
    POETRY_COMMIT,
    ensure_assets,
)
from paths import ARCHIVE_DIR, DATA_DIR, FIGURES_DIR, REPO_ROOT, RESULTS_DIR, SEED_DIR, SELF_REPAIR_ROOT, SRC_DIR

EXPECTED_FIXTURE_SHA256 = "0c8e79a884a3129e6b4f6a1844b7c4c5f18c82c92bb17cf29a22b9bac11d2f1e"


def check_hashes_and_cdn_bit_exact() -> None:
    html_path = ARCHIVE_DIR / "cdn_sampler_index.html"
    st_path = SEED_DIR / "model.safetensors"
    cfg_path = SEED_DIR / "config.json"
    ext_dir = DATA_DIR / "external_poetry"
    if not (html_path.exists() and st_path.exists() and cfg_path.exists() and ext_dir.exists()):
        ensure_assets(include_poetry=True)

    got_cdn = hashlib.sha256(html_path.read_bytes()).hexdigest()
    assert got_cdn == EXPECTED_CDN_SHA256, f"CDN HTML SHA-256 mismatch: {got_cdn}"

    for local_name, _, exp_sha in EXTERNAL_POETRY_MANIFEST:
        p = ext_dir / local_name
        assert p.exists(), f"Missing pinned external poetry file: {p}"
        got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"External poetry SHA-256 mismatch for {local_name}: {got_sha}"
    print(f"[PASS] CDN HTML & all {len(EXTERNAL_POETRY_MANIFEST)} pinned external poetry files (commit {POETRY_COMMIT[:10]}) SHA-256 verified.")

    text = html_path.read_text(encoding="utf-8", errors="replace")
    m_meta = re.search(r'(\{"page":".*?"weights":\[\[.*?\]\]\})', text)
    assert m_meta is not None, "Could not locate metadata JSON in CDN HTML"
    meta = json.loads(m_meta.group(1))
    b64 = re.findall(r"[A-Za-z0-9+/=]{1000000,}", text)[0]
    w_bytes = base64.b64decode(b64)
    local_w = load_file(str(st_path))
    local_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    offset, total, exact = 0, 0, 0
    for name, shape in meta["weights"]:
        numel = int(np.prod(shape))
        cdn_arr = np.frombuffer(w_bytes, dtype="<f4", count=numel, offset=offset).reshape(shape)
        offset += numel * 4
        loc_arr = local_w[name].numpy().astype("<f4")
        exact += int(np.sum(cdn_arr.view(np.uint32) == loc_arr.view(np.uint32)))
        total += numel
    assert total == 638976 and exact == 638976, f"CDN mismatch: {exact}/{total}"
    assert "".join(local_cfg["vocab"]) == meta["page"], "Vocab mismatch vs CDN HTML"
    assert local_cfg["config"] == meta["c"], "Config mismatch vs CDN HTML"
    print("[PASS] Bit-exact weight verification: 638,976 / 638,976 float32 values match CDN HTML.")


def check_hygiene_and_portability() -> None:
    assert (REPO_ROOT / "LICENSE").is_file(), "Missing root LICENSE"
    assert (REPO_ROOT / "THIRD_PARTY_NOTICES.md").is_file(), "Missing THIRD_PARTY_NOTICES.md"
    assert (SRC_DIR / "daughter.py").is_file(), "Missing clean-room src/daughter.py"
    assert not (SEED_DIR / "daughter.py").exists(), "Third-party checkpoint/daughter.py must not be present"
    assert not (REPO_ROOT / "audit" / "ws5_unblinding_key.json").exists(), "Confidential ws5_unblinding_key.json must be withheld"

    fix_sha = hashlib.sha256((RESULTS_DIR / "heldout_poems_1000.json").read_bytes()).hexdigest()
    assert fix_sha == EXPECTED_FIXTURE_SHA256, f"heldout_poems_1000.json fixture altered: {fix_sha}"

    bad = []
    pat = re.compile(r"(/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|file:///)")
    check_files = (
        list(SRC_DIR.glob("*.py"))
        + list((SELF_REPAIR_ROOT / "src").glob("*.py"))
        + list((REPO_ROOT / "audit").glob("*.py"))
        + list(REPO_ROOT.glob("*.md"))
        + list(SELF_REPAIR_ROOT.glob("*.md"))
    )
    for fpath in sorted(check_files):
        if fpath.name == Path(__file__).name:
            continue
        txt = fpath.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if pat.search(line):
                bad.append(f"{fpath.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not bad, "Hardcoded local user paths remain:\n" + "\n".join(bad)
    print("[PASS] Licensing, blinding, fixture SHA-256, and zero hardcoded local paths verified.")


def check_svgs() -> None:
    svgs = sorted(FIGURES_DIR.glob("*.svg")) + sorted((SELF_REPAIR_ROOT / "figures").glob("*.svg"))
    assert len(svgs) == 20, f"Expected 20 SVGs, found {len(svgs)}"
    for s in svgs:
        ET.parse(s)
    print(f"[PASS] All {len(svgs)} SVG figures (15 Paper I + 5 Self-Repair) are well-formed XML.")


def check_numerical_and_report_invariants() -> None:
    p1 = json.loads((RESULTS_DIR / "phase1_results.json").read_text(encoding="utf-8"))
    js_max = max(v["max_abs_logprob_diff"] for v in p1["independent_nodejs_f64_vs_pytorch_f64"].values())
    assert js_max < 1e-13, f"JS vs PyTorch diff too large: {js_max}"
    gt = p1["greedy_trajectory_verification"]
    assert gt["autoregressive_js"] is True and gt["total_tokens"] == 48 and gt["exact_match"] == 20

    p2 = json.loads((RESULTS_DIR / "phase2_results.json").read_text(encoding="utf-8"))
    assert p2["observed_reconstruction"]["within_1ulp_float32_bound"] == 384

    p5 = json.loads((RESULTS_DIR / "phase5_results.json").read_text(encoding="utf-8"))
    d_rows = {r["distance"]: r for r in p5["5_5_pointer_copy_factorial"]["distance_and_bigram_match"]}
    assert 0 in d_rows and 1 in d_rows and d_rows[1]["bigram_lift"] > 20.0
    assert p5["5_5_pointer_copy_factorial"]["frequency_tiers"]["rare_bottom50"]["actual_distance"] == 5

    p6a = json.loads((RESULTS_DIR / "phase6a_stats_patching_shapley.json").read_text(encoding="utf-8"))
    assert p6a["global_max_shapley_efficiency_err"] < 1e-13
    # Regression test against float32 Wilcoxon underflow (zero q-values)
    for cat, d in p6a["problem4_patching_sensitivity"].items():
        for comp, v in d["unnormalized_all400"].items():
            assert v["q_bh_fdr"] > 0.0, f"Exact 0.0 BH-FDR q-value underflow in {cat}/{comp}"
    ord_u = p6a["problem4_patching_sensitivity"]["order_sensitivity"]["unnormalized_all400"]
    assert ord_u["L0H0"]["fwd_delta_logp_all400"]["mean"] > ord_u["L1H0"]["fwd_delta_logp_all400"]["mean"]

    p6b = json.loads((RESULTS_DIR / "phase6b_experiments_abc.json").read_text(encoding="utf-8"))
    ea = p6b["experiment_A_split_key_isolation"]
    assert ea["B_no_ptr_shift"]["rep_nll_mean"] - ea["baseline"]["rep_nll_mean"] > 1.5

    p6c = json.loads((RESULTS_DIR / "phase6c_cdn_and_external_corpus.json").read_text(encoding="utf-8"))
    assert p6c["external_eval_set"]["poetry_commit"] == POETRY_COMMIT
    cc_ptr = p6c["D1_external_128_shapley_mean"]["ext_content_copy_neg_nll"]["shapley"]["Pointer"]["point"]
    assert cc_ptr > 1.0, f"Expected strong content-only repeat Pointer Shapley, got {cc_ptr}"

    # Cross-study self-repair dataset fingerprint & zero-overlap checks
    sr = json.loads((SELF_REPAIR_ROOT / "results" / "self_repair_results.json").read_text(encoding="utf-8"))
    sup = json.loads((SELF_REPAIR_ROOT / "results" / "l0mlp_l1h1_supplement.json").read_text(encoding="utf-8"))
    rig = json.loads((SELF_REPAIR_ROOT / "results" / "rigorous_randomization_and_anatomy.json").read_text(encoding="utf-8"))
    d1 = json.loads((SELF_REPAIR_ROOT / "results" / "d1_localization_results.json").read_text(encoding="utf-8"))
    pb = json.loads((SELF_REPAIR_ROOT / "results" / "punct_bias_audit.json").read_text(encoding="utf-8"))
    for ds_name in ("generated", "external"):
        fp_sr = sr[ds_name]["dataset_fingerprint"]
        fp_sup = sup[ds_name]["dataset_fingerprint"]
        fp_rig = rig[ds_name]["dataset_fingerprint"]
        fp_d1 = d1[ds_name]["dataset_fingerprint"]
        fp_pb = pb[ds_name]["dataset_fingerprint"]
        assert fp_sr and fp_sr == fp_sup == fp_rig == fp_d1 == fp_pb, (
            f"Self-repair dataset fingerprint mismatch ({ds_name}): {fp_sr}/{fp_sup}/{fp_rig}/{fp_d1}/{fp_pb}"
        )
    assert (
        sr["external"]["n_eval_ref_overlap"] == 0
        and rig["external"]["n_eval_ref_overlap"] == 0
        and d1["external"]["n_eval_ref_overlap"] == 0
        and pb["external"]["n_eval_ref_overlap"] == 0
    )

    # Exact consistency between self_repair_results.json, rigorous_randomization_and_anatomy.json, d1_localization, and punct_bias_audit
    for ds_name in ("generated", "external"):
        v_sr = sr[ds_name]["exp_AB_compensation_map"]["pos_mean"]["pairs"]["L0H0->L1H0"]["punct"]["clamp_delta_nll"]["mean"]
        v_rig = rig[ds_name]["randomization_battery"]["original"]["clamp_free_punct"]
        v_d1 = d1[ds_name]["free_rms"]["ref_total_clamp_AV"]["mean"]
        v_pb = pb[ds_name]["modes"]["pos_mean"]["clampAV_deltas"]["nll_punct"]["mean"]
        assert abs(v_sr - v_rig) < 1e-4, f"Self-repair A-D vs rigorous mismatch ({ds_name}): {v_sr} vs {v_rig}"
        assert abs(v_sr - v_d1) < 1e-4, f"Self-repair A-D vs d1_localization mismatch ({ds_name}): {v_sr} vs {v_d1}"
        assert abs(v_sr - v_pb) < 1e-4, f"Self-repair A-D vs punct_bias_audit mismatch ({ds_name}): {v_sr} vs {v_pb}"
        # Verify all-token parity for pos_mean & matched_replace_3x
        all_sr_pm = sr[ds_name]["exp_AB_compensation_map"]["pos_mean"]["pairs"]["L0H0->L1H0"]["all"]["clamp_delta_nll"]["mean"]
        all_pb_pm = pb[ds_name]["modes"]["pos_mean"]["clampAV_deltas"]["nll_all"]["mean"]
        all_sr_rp = sr[ds_name]["exp_AB_compensation_map"]["matched_replace"]["pairs"]["L0H0->L1H0"]["all"]["clamp_delta_nll"]["mean"]
        all_pb_rp = pb[ds_name]["modes"]["matched_replace_3x"]["clampAV_deltas"]["nll_all"]["mean"]
        assert abs(all_sr_pm - all_pb_pm) < 1e-4, f"All-token pos_mean mismatch ({ds_name}): {all_sr_pm} vs {all_pb_pm}"
        assert abs(all_sr_rp - all_pb_rp) < 1e-4, f"All-token repl mismatch ({ds_name}): {all_sr_rp} vs {all_pb_rp}"
        # Verify KL-minimal projection leaves non-d1 conditional distribution invariant
        assert d1[ds_name]["free_rms"]["interventions"]["cap_d1_le_clean"]["diagnostics"]["non_d1_cond_tv_vs_abl"] == 0.0
        # Verify rand_L1H0_QK worsens all-token NLL and drops AUROC (resolving punct-only NLL paradox)
        assert pb[ds_name]["rand_L1H0_QK_svd_20rep"]["delta_vs_clean"]["nll_all"] > 0.0
        assert pb[ds_name]["rand_L1H0_QK_svd_20rep"]["delta_vs_clean"]["dAUROC"] < 0.0

    # Manuscript-vs-JSON consistency checks
    paper_txt = (REPO_ROOT / "PAPER_I_REPORT.md").read_text(encoding="utf-8")
    assert "<10^{-100}" not in paper_txt, "Stale <10^{-100} underflow claim still present in PAPER_I_REPORT.md"
    assert "+1.170" in paper_txt, "Content-only repeat Pointer Shapley missing from PAPER_I_REPORT.md"
    sr_txt = (SELF_REPAIR_ROOT / "SELF_REPAIR_REPORT.md").read_text(encoding="utf-8")
    assert sr["external"]["dataset_fingerprint"] in sr_txt, "External dataset fingerprint missing from SELF_REPAIR_REPORT.md"
    assert f"{rig['external']['randomization_battery']['original']['clamp_free_punct']:+.4f}" in sr_txt
    assert f"{rig['generated']['circuit_anatomy']['runtime_qk_ov_clamping']['free_rms']['clamp_V_only_OV_part']['ci95_hi']:+.4f}".replace("+0.", "+.").replace("-0.", "-.") in sr_txt
    assert f"{d1['generated']['free_rms']['interventions']['cap_d1_le_clean']['loss_vs_abl_vfree']['mean']:+.4f}" in sr_txt
    assert f"{d1['external']['free_rms']['interventions']['cap_d1_le_clean']['loss_vs_abl_vfree']['mean']:+.4f}" in sr_txt
    assert f"{pb['generated']['modes']['pos_mean']['clampAV_deltas']['dAUROC']:+.4f}" in sr_txt
    assert f"{pb['external']['modes']['matched_replace_3x']['clampAV_deltas']['nll_all']['mean']:+.4f}" in sr_txt

    print("[PASS] All Paper I, Self-Repair, cross-study fingerprint, float64 q-value, and manuscript invariants verified.")


def main() -> None:
    offline = "--offline" in sys.argv
    if not offline:
        check_hashes_and_cdn_bit_exact()
    else:
        print("[SKIP] Offline mode: skipping CDN/poetry hash check.")
    check_hygiene_and_portability()
    check_svgs()
    check_numerical_and_report_invariants()
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
