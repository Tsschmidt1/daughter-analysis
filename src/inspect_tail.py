import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
p4 = json.loads((RES / "phase4_results.json").read_text())
p5 = json.loads((RES / "phase5_results.json").read_text())

print("=== P4 REMAINING PROBES ===")
for k in ("5_output_word", "6_output_proj_desc", "7_unembed_combined"):
    print(k, json.dumps(p4["linear_probes"]["by_space"][k]))

print("\n=== P5.2 REMAINING SINGLE + DESCRIPTOR ABLATIONS ===")
for k in ("L0MLP", "L1MLP", "Pointer"):
    if k in p5["5_2_single_ablations"]:
        print(k, json.dumps(p5["5_2_single_ablations"][k]))
print("descriptor_ablations:", json.dumps(p5.get("5_2_descriptor_ablations", {}), indent=2))

print("\n=== P5.3 ALL 7 PATCHING CATEGORIES ===")
for cat, data in p5["5_3_activation_patching"].items():
    print(f"CAT={cat}: n_total={data['n_total']} n_valid={data['n_valid']} excl={data['exclusion_rate']:.3f} gap={data['mean_clean_corrupt_gap']:.3f}")
    for comp, cd in data["components"].items():
        print(f"  {comp:7s}: fwd={cd['fwd_recovery']['mean']:+.3f} [{cd['fwd_recovery']['ci95_lo']:+.3f},{cd['fwd_recovery']['ci95_hi']:+.3f}] rev={cd['rev_disruption']['mean']:+.3f} ctrl={cd['unrelated_ctrl_recovery']:+.3f} p={cd['wilcoxon_p_vs_ctrl']:.2e}")

print("\n=== P5.4 EXTRA KEYS & MINIMAL CIRCUITS ===")
for base in ("5_4_exhaustive_128_zero_baseline", "5_4_exhaustive_128_mean_baseline"):
    d = p5[base]
    print(base, "keys:", list(d.keys()))
    for k in d:
        if k not in ("exact_shapley", "exact_pairwise_interactions", "all_128_configs"):
            print(f"  {k}:", json.dumps(d[k], ensure_ascii=False)[:1500])
