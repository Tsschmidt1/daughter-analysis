import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
p4 = json.loads((RES / "phase4_results.json").read_text())
p5 = json.loads((RES / "phase5_results.json").read_text())

print("=== PHASE 4 ===")
for k, v in p4.items():
    if k == "idiom_analysis":
        print("idiom_analysis:")
        for ik, iv in v.items():
            if isinstance(iv, list) and len(iv) > 15:
                print(f"  {ik}: list len={len(iv)} top5={iv[:5]}")
            else:
                print(f"  {ik}: {json.dumps(iv, ensure_ascii=False)}")
    elif isinstance(v, dict) and len(json.dumps(v)) > 4000:
        print(f"--- {k} ---")
        for sk, sv in v.items():
            print(f"  {sk}: {json.dumps(sv, ensure_ascii=False)[:350]}")
    else:
        print(f"--- {k} ---")
        print(json.dumps(v, indent=2, ensure_ascii=False)[:3500])

print("\n=== PHASE 5 ===")
for k, v in p5.items():
    print(f"*** {k} ***")
    if k == "section_5_4_lattice":
        for lk, lv in v.items():
            if lk in ("configs", "raw_configs", "all_128_zero", "all_128_mean"):
                print(f"  {lk}: len={len(lv)}")
            else:
                print(f"  {lk}: {json.dumps(lv, ensure_ascii=False)}")
    elif k == "section_5_2_ablations":
        for ak, av in v.items():
            if ak == "pairwise":
                print(f"  pairwise: {len(av)} pairs")
                for pk, pv in sorted(av.items(), key=lambda x: x[1].get("delta_poem_nll", x[1].get("poem_nll", 0)), reverse=True)[:10]:
                    print(f"    {pk}: {json.dumps(pv)}")
            else:
                print(f"  {ak}: {json.dumps(av, ensure_ascii=False)}")
    else:
        print(json.dumps(v, indent=2, ensure_ascii=False)[:5000])
