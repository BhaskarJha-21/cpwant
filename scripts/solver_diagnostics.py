"""Solver-setup diagnostics (EM review round 2: EM-1..EM-4). Run BEFORE the final dataset.

A. CPW line check: 40 mm uniform CPW (3.0/0.30 mm, 1.6 mm FR4) between a lumped source and a
   matched 2x100 ohm lumped load. With Z_L = 50 ohm, Re Zin(f) oscillates between 50 and Z0^2/50,
   so Z0 = sqrt(Rmin * Rmax); successive extrema are c / (4 l sqrt(eps_eff)) apart, giving eps_eff.
   Compared with conformal mapping, for slot resolutions 3..12 cells, edges-on-lines vs thirds rule.
B. Domain: S11 of 6 resonant pilot designs at air margins 25 / 50 / 75 mm (PML clearance), each vs 75.
C. Thirds rule on real designs: S11 shift (resonance, MAE) of the same designs, thirds vs edges.

Every run records its FDTD time window; windows < 15 ns are flagged (silent truncation).

    PYTHONPATH=src python scripts/solver_diagnostics.py --data data/v1 --out results/solver_diag
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from cpwgen.geometry import DesignSpace, cpw_z0
from cpwgen.simulate import SimSettings, simulate, s11_db

C0 = 299_792_458.0


def through_line(ds, st, L=40.0):
    rects = [(-ds.W_sub / 2, 0, -ds.w_feed / 2 - ds.gap, L), (ds.w_feed / 2 + ds.gap, 0, ds.W_sub / 2, L),
             (-ds.w_feed / 2, 0, ds.w_feed / 2, L)]
    r = simulate(ds, None, st, rects=rects, load_y=L)
    f = r["freqs_fine"]; z = r["zin_fine"] if "zin_fine" in r else None
    if z is None:                                       # derive Zin from S11 on the fine grid
        g = r["s11_fine"]; z = 50 * (1 + g) / (1 - g)
    R = np.real(z)
    # extrema of Re Zin (ignore the first/last 3% of the band)
    k0, k1 = int(0.03 * len(f)), int(0.97 * len(f))
    Rs, fs = R[k0:k1], f[k0:k1]
    ext = [i for i in range(1, len(Rs) - 1) if (Rs[i] - Rs[i - 1]) * (Rs[i + 1] - Rs[i]) < 0]
    z0 = float(np.sqrt(Rs.min() * Rs.max()))
    eeff = float("nan")
    if len(ext) >= 2:
        df = np.median(np.diff(fs[ext]))                # spacing between successive extrema
        eeff = float((C0 / (4 * L * 1e-3 * df)) ** 2)
    return {"z0_fdtd": z0, "eps_eff_fdtd": eeff, "R_min": float(Rs.min()), "R_max": float(Rs.max()),
            "max_s11_db": float(s11_db(r["s11_fine"]).max()), "t_window_ns": r["t_window_ns"],
            "dt_ps": r["dt_ps"], "runtime_s": r["runtime_s"], "n_cells": r["n_cells"]}


def res_shift(f, a, b):
    """Shift (MHz) of the deepest -10 dB dip of b relative to a; NaN if a has no -10 dB band."""
    if a.min() > -10:
        return float("nan")
    return float(1e3 * (f[np.argmin(b)] - f[np.argmin(a)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="results/solver_diag")
    ap.add_argument("--n_designs", type=int, default=6)
    ap.add_argument("--parts", default="A,B,C")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = DesignSpace()
    lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    z0_cm, ee_cm = cpw_z0(ds.w_feed, ds.gap, ds.h, ds.er)
    res = {"conformal": {"z0": z0_cm, "eps_eff": ee_cm}, "A": {}, "B": {}, "C": {}}
    path = os.path.join(a.out, "solver_diag.json")
    print(f"conformal mapping: Z0 {z0_cm:.1f} ohm, eps_eff {ee_cm:.3f}", flush=True)

    if "A" in a.parts:
        for thirds in (False, True):
            for g in (3, 4, 6, 8, 12):
                st = SimSettings(z_refine=0, res_board=lam / 40, gap_cells=g, sub_cells=8, fine_df=10e6, thirds=thirds, threads=2)
                r = through_line(ds, st)
                key = f"{'thirds' if thirds else 'edges'} g{g}"
                res["A"][key] = r
                flag = "  ** TRUNCATED WINDOW **" if r["t_window_ns"] < 15 else ""
                print(f"A {key:10s} Z0 {r['z0_fdtd']:5.1f} ohm  eps_eff {r['eps_eff_fdtd']:.3f}  "
                      f"maxS11 {r['max_s11_db']:6.1f} dB  window {r['t_window_ns']:.0f} ns  {r['runtime_s']:.0f}s{flag}", flush=True)
                json.dump(res, open(path, "w"), indent=1)

    # pilot designs with a -10 dB band
    files = sorted(glob.glob(os.path.join(a.data, "raw", "*.npz")))
    toks = []
    rng = np.random.default_rng(0)
    for fpath in rng.permutation(files):
        d = np.load(fpath)
        if s11_db(d["s11"]).min() < -12:
            toks.append(d["tokens"].astype(np.uint8))
        if len(toks) >= a.n_designs:
            break
    f = ds.freqs / 1e9

    if "B" in a.parts:
        curves = {}
        for m in (75.0, 50.0, 25.0):
            st = SimSettings(z_refine=0, res_board=lam / 30, gap_cells=3, sub_cells=6, margin=m, threads=2)
            curves[m] = []; rt = []
            for t in toks:
                r = simulate(ds, t, st); curves[m].append(s11_db(r["s11"])); rt.append(r["runtime_s"])
            res["B"][f"margin{int(m)}"] = {"runtime_s_mean": float(np.mean(rt))}
        for m in (50.0, 25.0):
            mae = [float(np.abs(np.clip(x, -30, 0) - np.clip(y, -30, 0)).mean()) for x, y in zip(curves[m], curves[75.0])]
            sh = [res_shift(f, y, x) for x, y in zip(curves[m], curves[75.0])]
            res["B"][f"margin{int(m)}"].update({"mae30_db_vs75": float(np.mean(mae)),
                                                "res_shift_mhz_vs75": sh})
            print(f"B margin {m:.0f} mm vs 75: MAE {np.mean(mae):.2f} dB, dip shift {np.round(sh, 0)} MHz, "
                  f"runtime {res['B'][f'margin{int(m)}']['runtime_s_mean']:.1f}s (75 mm: {res['B']['margin75']['runtime_s_mean']:.1f}s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)

    if "C" in a.parts:
        for n_lam in (30, 40):
            base, thr = [], []
            for t in toks:
                for th, lst in ((False, base), (True, thr)):
                    st = SimSettings(z_refine=0, res_board=lam / n_lam, gap_cells=3 if n_lam == 30 else 4,
                                     sub_cells=6 if n_lam == 30 else 8, thirds=th, threads=2)
                    lst.append(s11_db(simulate(ds, t, st)["s11"]))
            mae = [float(np.abs(np.clip(x, -30, 0) - np.clip(y, -30, 0)).mean()) for x, y in zip(thr, base)]
            sh = [res_shift(f, y, x) for x, y in zip(thr, base)]
            res["C"][f"l/{n_lam}"] = {"mae30_db_thirds_vs_edges": float(np.mean(mae)), "res_shift_mhz": sh}
            print(f"C l/{n_lam}: thirds vs edges MAE {np.mean(mae):.2f} dB, dip shift {np.round(sh, 0)} MHz", flush=True)
            json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
