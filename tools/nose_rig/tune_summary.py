"""tune.json ozetini yazdirir. Kullanim: python tune_summary.py out/validation/tune.json"""
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))


def f(a):
    return (f"flipKafa={a['flipHeads']:2d} flipMax={a['flipsMax']} kenar={a['minEdge']:.3f}/{a['maxEdge']:.3f} "
            f"grad={a['maxGrad']:.3f} kesisimKafa={a['interHeads']} en_kotu={a['worst']}")


for k, a in d["singles"].items():
    print(f"{k:24s}", f(a))
print("KOSELER", f(d["corners"]))
for k, a in d["badPairs"].items():
    print("CIFT", k, f(a))
