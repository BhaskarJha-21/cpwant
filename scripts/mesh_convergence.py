"""Mesh / domain convergence study (reproducible; replaces the ad-hoc pilot run).

N resonant dataset designs are simulated at every mesh setting and compared to TWO lambda/80
references (6 slot cells, 12 substrate cells): mesh lines on the metal edges and the FDTD
"thirds" rule. Their disagreement brackets the remaining edge-treatment uncertainty. All curves are
saved (curves.npz) so metrics can be recomputed without re-simulation. Metrics per
design: clipped MAE (dB, at -30 dB), resonance shift (MHz) of every reference -10 dB band
centre, band-edge error, and band IoU on resonant designs (no 0/0 convention). A domain study
compares 25 / 50 / 75 mm air margins.

    PYTHONPATH=src python scripts/mesh_convergence.py --data data/v1 --n 30 --out results/convergence
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cpwgen.simulate import SimSettings, simulate, s11_db
from models.data import load_design_space

C0 = 299_792_458.0


def _bands(f, db):
    m = db < -10; out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            out.append((f[i], f[j])); i = j + 1
        else:
            i += 1
    return out


def compare(f, ref, x):
    mae = float(np.abs(np.clip(ref, -30, 0) - np.clip(x, -30, 0)).mean())
    rb, xb = _bands(f, ref), _bands(f, x)
    shifts, edges = [], []
    for lo, hi in rb:                        # match each reference band to the nearest band in x
        if not xb:
            shifts.append(np.nan); edges.append(np.nan); continue
        c = 0.5 * (lo + hi)
        lo2, hi2 = min(xb, key=lambda b: abs(0.5 * (b[0] + b[1]) - c))
        shifts.append(1e3 * (0.5 * (lo2 + hi2) - c)); edges.append(1e3 * max(abs(lo2 - lo), abs(hi2 - hi)))
    pm, tm = x < -10, ref < -10
    iou = float((pm & tm).sum() / max((pm | tm).sum(), 1)) if tm.any() else float("nan")
    return {"mae30_db": mae, "res_shift_mhz": shifts, "edge_err_mhz": edges, "iou": iou}


def _run(args):
    ds_dict, tok, st = args
    from cpwgen.geometry import DesignSpace
    r = simulate(DesignSpace(**ds_dict), tok, st)
    if not r.get("converged", True):
        print("WARNING: end criterion not reached", st, flush=True)
    return s11_db(r["s11_fine"]) if st.fine_df else s11_db(r["s11"]), r["runtime_s"]


def settings(ds, n_lam, g, s, margin=25.0, thirds=False):
    lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    return SimSettings(res_board=lam / n_lam, gap_cells=g, sub_cells=s, margin=margin, threads=1, fine_df=10e6,
                       thirds=thirds, z_refine=0, max_ts=200000)  # v2: no z-refinement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/convergence")
    a = ap.parse_args()
    ds = load_design_space(a.data)
    d = np.load(os.path.join(a.data, "dataset.npz"))
    rng = np.random.default_rng(0)
    res_idx = np.where((d["s11_db"] < -10).any(1))[0]
    idx = rng.choice(res_idx, size=min(a.n, len(res_idx)), replace=False)
    toks = d["tokens"][idx].astype(np.uint8)
    # (n_lambda, slot cells, substrate cells, margin mm, thirds rule); every config on the same designs
    configs = {"l/20 g2 s4": (20, 2, 4, 25, False), "l/30 g2 s4": (30, 2, 4, 25, False),
               "l/30 g3 s6 (dataset)": (30, 3, 6, 25, False), "l/30 g3 s6 thirds": (30, 3, 6, 25, True),
               "l/40 g4 s8 (verification)": (40, 4, 8, 50, False), "l/40 g4 s8 thirds": (40, 4, 8, 50, True),
               "l/50 g5 s10": (50, 5, 10, 50, False), "l/60 g4 s8": (60, 4, 8, 50, False),
               "l/30 g3 s6 margin50": (30, 3, 6, 50, False), "l/30 g3 s6 margin75": (30, 3, 6, 75, False),
               "l/80 g6 s12 edges (ref)": (80, 6, 12, 50, False), "l/80 g6 s12 thirds (ref)": (80, 6, 12, 50, True)}
    sims = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, (nl, g, s, mg, th) in configs.items():
            st = settings(ds, nl, g, s, margin=float(mg), thirds=th)
            sims[name] = list(ex.map(_run, [(ds.to_dict(), t, st) for t in toks]))
            print(name, "done, mean runtime %.1fs" % np.mean([r[1] for r in sims[name]]), flush=True)
    f = np.arange(ds.f_min, ds.f_max + 5e6, 10e6) / 1e9
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "curves.npz"), f_ghz=f, design_idx=idx,
                        **{k: np.stack([r[0] for r in v]) for k, v in sims.items()},
                        **{"runtime/" + k: np.array([r[1] for r in v]) for k, v in sims.items()})

    def summary(rs, refs):
        cmp = [compare(f, refs[i], rs[i]) for i in range(len(rs))]
        sh = np.abs(np.concatenate([c["res_shift_mhz"] for c in cmp]))
        ed = np.concatenate([c["edge_err_mhz"] for c in cmp])
        return {"mae30_db_mean": float(np.mean([c["mae30_db"] for c in cmp])),
                "res_shift_mhz_median": float(np.nanmedian(sh)), "res_shift_mhz_p90": float(np.nanpercentile(sh, 90)),
                "edge_err_mhz_median": float(np.nanmedian(ed)), "band_missing_frac": float(np.isnan(sh).mean()),
                "iou_resonant_mean": float(np.nanmean([c["iou"] for c in cmp]))}

    C = {k: [r[0] for r in v] for k, v in sims.items()}
    out = {"n_designs": int(len(toks)), "design_idx": idx.tolist(), "configs": {}}
    for name in configs:
        out["configs"][name] = {"vs_l80_edges": summary(C[name], C["l/80 g6 s12 edges (ref)"]),
                                "vs_l80_thirds": summary(C[name], C["l/80 g6 s12 thirds (ref)"]),
                                "runtime_s_mean": float(np.mean([r[1] for r in sims[name]]))}
        if "margin" in name:
            out["configs"][name]["vs_dataset_margin25"] = summary(C[name], C["l/30 g3 s6 (dataset)"])
        print(name, json.dumps(out["configs"][name]), flush=True)
    json.dump(out, open(os.path.join(a.out, "convergence.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
