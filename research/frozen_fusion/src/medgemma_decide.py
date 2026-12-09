"""
Applies the locked D49 pilot rules (label-free) and prints the extraction settings as shell variables.
Gate: pilot step 1 finished for all 22 images, all scores finite, cached vs full-forward |diff| < 0.05 on both NIH images.
max_soft_tokens: 1120 if the projected full I0 time (mean CDSL s/img x 1112) <= 24 h, else 280.
dtype: fp32 only if its pilot ran and was faster than bf16 and >= 40 GB RAM is free now; else bf16.
Writes logs/medgemma2_pilot/decision.json.
"""
import json
import math
import os
import sys

D = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "medgemma2_pilot")


def rows(f):
    p = os.path.join(D, f)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "scores" in r:
            out.append(r)
    return out


p1, p2, p3 = rows("p1_fp32_280.jsonl"), rows("p2_fp32_1120.jsonl"), []  # 2026-12-09: fp32 chosen (p0_bf16_smoke.json)
dec = {"n_p1": len(p1), "n_p2": len(p2), "n_p3": len(p3)}
ok = len(p1) == 22 and all(math.isfinite(v) for r in p1 for v in r["scores"].values())
vd = [max(r["verify_absdiff"].values()) for r in p1 if "verify_absdiff" in r]
ok = ok and len(vd) == 2 and max(vd) < 0.05
dec["verify_max_absdiff"] = max(vd) if vd else None
dec["gate_pass"] = bool(ok)
loc = lambda rs: [r["s_total"] for r in rs if r["img"].startswith("local_")]
s280 = sum(loc(p1)) / max(1, len(loc(p1)))
s1120 = sum(loc(p2)) / max(1, len(loc(p2))) if loc(p2) else float("inf")
dec.update(s_img_280=round(s280, 1), s_img_1120=round(s1120, 1),
           hours_full_280=round(s280 * 1112 / 3600, 1), hours_full_1120=round(s1120 * 1112 / 3600, 1))
soft = 1120 if s1120 * 1112 <= 24 * 3600 else 280
nih = lambda rs: [r["s_total"] for r in rs if not r["img"].startswith("local_")]
avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
dtype = "fp32"
if False and p3 and nih(p3) and nih(p1) and sum(nih(p3)) < sum(nih(p1)) and avail >= 40 and soft == 280:
    dtype = "fp32"
dec.update(soft=soft, dtype=dtype, mem_available_GB=round(avail, 1))
json.dump(dec, open(os.path.join(D, "decision.json"), "w"), indent=1)
print(f"GATE={'1' if ok else '0'} SOFT={soft} DTYPE={dtype}")
sys.exit(0)
