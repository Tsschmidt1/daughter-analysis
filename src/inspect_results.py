import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
def load(name):
    return json.loads((RES / name).read_text())

p1 = load("phase1_results.json")
p2 = load("phase2_results.json")
p3 = load("phase3_results.json")
p4 = load("phase4_results.json")
p5 = load("phase5_results.json")

print("=== PHASE 1 ===")
print(json.dumps({k: v for k, v in p1.items() if k != "tensors"}, indent=2))
print("Tensors count:", len(p1.get("tensors", [])))
for t in p1.get("tensors", []):
    print(f"  {t['name']:24s} shape={str(t['shape']):14s} numel={t['numel']:7d} cat={t.get('category','')} std={t.get('std',0):.4f}")

print("\n=== PHASE 2 ===")
for k, v in p2.items():
    if k in ("tokens", "recovered_counts", "sensitivity_curve"):
        print(f"  {k}: len={len(v) if isinstance(v, (list, dict)) else '?'}")
        if k == "sensitivity_curve":
            print("   ", json.dumps(v))
    elif isinstance(v, list) and len(v) > 15:
        print(f"  {k}: list len={len(v)} sample={v[:5]}")
    else:
        print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")

print("\n=== PHASE 3 ===")
print(json.dumps(p3, indent=2, ensure_ascii=False))
