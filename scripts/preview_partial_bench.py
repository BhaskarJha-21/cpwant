import json, numpy as np
from eval.evaluate import summarise
d = json.load(open("results/bench/benchmark.json"))
ms = []
for s in d["per_spec"].values():
    for m in s:
        if m not in ms: ms.append(m)
S = summarise(d, ms, [0,1,2])
json.dump(S, open(__import__("sys").argv[1], "w"), indent=1, default=float)
for tier in S:
    print("==", tier, "n_specs", S[tier]["n_specs"], "feasible", S[tier]["n_feasible_in_data"], "oracle", S[tier].get("oracle_success"))
    for m in ms:
        r = S[tier].get(m, {}); sel = "own" if m == "retrieval" else "sur"
        if sel not in r: continue
        x = r[sel]
        print(f"  {m:15s} succ {x['success']}  shift {x['success_shift30']}  gap {x['optimism_gap_db']:+.2f} nov {x['novelty']:.3f} div {r.get('diversity_verified_common', float('nan')):.3f}")
