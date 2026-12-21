import json, numpy as np
from runs import L, BASE, DEC8
IDS = [8,7,6,5,4,3,2,1]   # vin_v order follows servo index (L roll..R ankle) -> IDs
def run(name, fn):
    d = json.load(open(L+fn)); T = d["ticks"]
    pre = d.get("precheck", {}).get("temps_vin", {})
    prev = T[0]["vin_v"]; ev = []
    for x in T[1:]:
        v = x["vin_v"]
        if v is None or prev is None: prev = v; continue
        for i,(a,b) in enumerate(zip(prev, v)):
            if a != b: ev.append((round(x["t"],2), IDS[i], a, b))
        prev = v
    t_end = T[-1]["t"]
    tick0 = T[0]["vin_v"]
    pv = [pre[str(i)][1] for i in IDS] if pre else None
    w3 = [e for e in ev if e[0] <= 3.0]
    gaps = np.diff([0]+[e[0] for e in w3]+[min(3.0,t_end)]) if True else []
    allv = [e[3] for e in w3]
    left = [e[3] for e in w3 if e[1] in (5,6,7,8)]; right=[e[3] for e in w3 if e[1] in (1,2,3,4)]
    print(f"\n== {name}  walked {t_end:.2f}s  ticks {len(T)}")
    print("  precheck vin  :", pv, " min", min(pv) if pv else None)
    print("  tick0 vin     :", tick0, " min", min(tick0))
    print("  changed samples <=3s:", len(w3), " min", min(allv) if allv else None, " L-min", min(left) if left else None, " R-min", min(right) if right else None, " max gap between changes %.2fs"%max(gaps))
    for e in w3: print("    t=%5.2f ID%d %.3f -> %.3f (%+.3f)"%(e[0],e[1],e[2],e[3],e[3]-e[2]))
for n,f in {**BASE, **DEC8}.items(): run(n,f)
