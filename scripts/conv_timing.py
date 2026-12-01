"""Re-time selected convergence configurations (3 concurrent sims, as in dataset generation).

Used when the host slept during the convergence study and wall-clock runtimes are contaminated.

    PYTHONPATH=src python scripts/conv_timing.py --configs "l/60 g4 s8,l/30 g3 s6 margin50,..."
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mesh_convergence import _run, settings  # noqa: E402
from models.data import load_design_space  # noqa: E402

CONFIGS = {"l/20 g2 s4": (20, 2, 4, 25, False), "l/30 g2 s4": (30, 2, 4, 25, False),
           "l/30 g3 s6 (dataset)": (30, 3, 6, 25, False), "l/30 g3 s6 thirds": (30, 3, 6, 25, True),
           "l/40 g4 s8 (verification)": (40, 4, 8, 50, False), "l/40 g4 s8 thirds": (40, 4, 8, 50, True),
           "l/50 g5 s10": (50, 5, 10, 50, False), "l/60 g4 s8": (60, 4, 8, 50, False),
           "l/30 g3 s6 margin50": (30, 3, 6, 50, False), "l/30 g3 s6 margin75": (30, 3, 6, 75, False),
           "l/80 g6 s12 edges (ref)": (80, 6, 12, 50, False), "l/80 g6 s12 thirds (ref)": (80, 6, 12, 50, True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--conv", default="results/convergence/convergence.json")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default="results/convergence/timing.json")
    a = ap.parse_args()
    ds = load_design_space(a.data)
    d = np.load(os.path.join(a.data, "dataset.npz"))
    idx = json.load(open(a.conv))["design_idx"][:a.n]
    toks = d["tokens"][idx].astype(np.uint8)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    with ProcessPoolExecutor(3) as ex:
        for name in a.configs.split(","):
            nl, g, s, mg, th = CONFIGS[name]
            st = settings(ds, nl, g, s, margin=float(mg), thirds=th)
            rts = [r[1] for r in ex.map(_run, [(ds.to_dict(), t, st) for t in toks])]
            out[name] = float(np.mean(rts))
            print(name, "%.1fs" % out[name], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
