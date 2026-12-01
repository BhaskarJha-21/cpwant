"""Radiation + robustness analysis of final (benchmark-verified) designs.

For each selected design:
  * far field at 2.45 / 3.5 / 5.8 GHz: directivity, radiation efficiency, total efficiency
    eta_tot = eta_rad (1 - |S11|^2), realized gain = D * eta_tot
  * finite copper (sigma = 5.8e7 S/m, 35 um conducting sheet) vs PEC
  * tolerance Monte Carlo: eps_r ~ U(4.2, 4.6), tan_d ~ U(0.015, 0.025), etch delta ~ U(-0.1, +0.1) mm
    applied to every metal edge: radiator dilated/eroded by delta (raster), CPW strip w + 2 delta and
    slot g - 2 delta (via the design space, so the lumped port follows the etched line; the 0.30 mm slot
    is the most sensitive dimension). Ground-band pixels shift with the slot edge by -delta (not eroded).
    -> spec still met? resonance shift? A slot-only MC isolates the CPW contribution.

    PYTHONPATH=src python scripts/postanalysis.py --bench results/bench/benchmark.json --data data/v1 --out results/post
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from cpwgen.pool import RecyclingPool

import numpy as np
from scipy import ndimage

from cpwgen.geometry import DesignSpace
from cpwgen.simulate import SimSettings, simulate, s11_db
from models.data import (load_design_space, benchmark_specs, user_specs, spec_satisfied, MUST_MATCH,
                         benchmark_spec_defs, user_spec_defs, band_spec)

C0 = 299_792_458.0
RES = 0.05  # mm raster for etch


def etched_ds(ds: DesignSpace, delta_mm: float) -> DesignSpace:
    """CPW etched by delta on every edge: strip w + 2 delta, slot g - 2 delta (port follows)."""
    if abs(delta_mm) < 1e-9:
        return ds
    return DesignSpace(**{**ds.to_dict(), "w_feed": ds.w_feed + 2 * delta_mm, "g_feed": ds.gap - 2 * delta_mm})


def etched_rects(ds: DesignSpace, tokens, delta_mm: float, ds_cpw: DesignSpace | None = None):
    """Metal rectangles with the radiator region (y > L_gnd + 0.5) eroded/dilated by delta.
    The region below (CPW line, slot, ground) is taken from ``ds_cpw`` (etched CPW, see etched_ds)."""
    rects = ds.metal_rects(tokens)
    if abs(delta_mm) < RES / 2:
        return rects if ds_cpw is None else ds_cpw.metal_rects(tokens)
    x0, y0 = -ds.W_sub / 2, ds.L_gnd + 0.5
    low = (ds_cpw or ds).metal_rects(tokens)
    keep = [r for r in low if r[3] <= y0]                           # ground / lower feed (etched CPW)
    keep += [(a, b, c, y0) for a, b, c, d in low if b < y0 < d]     # lower part of straddling rects
    rad = [r for r in rects if r[3] > y0]
    nx, ny = int(round(ds.W_sub / RES)), int(round((ds.L_sub - y0) / RES))
    img = np.zeros((ny, nx), bool)
    for a, b, c, d in rad:
        b = max(b, y0)
        img[int(round((b - y0) / RES)):int(round((d - y0) / RES)), int(round((a - x0) / RES)):int(round((c - x0) / RES))] = True
    n = int(round(abs(delta_mm) / RES))
    img2 = ndimage.binary_dilation(img, iterations=n) if delta_mm > 0 else ndimage.binary_erosion(img, iterations=n)
    img2[0, :] |= img[0, :]                                          # keep the feed connection row
    out, prev, start = [], None, 0                                    # rows -> runs -> merge identical rows
    for r in range(ny + 1):
        runs = []
        if r < ny:
            row = np.concatenate([[False], img2[r], [False]]).astype(int)
            e = np.diff(row); runs = list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))
        if runs != prev:
            if prev:
                for s_, e_ in prev:
                    out.append((x0 + s_ * RES, y0 + start * RES, x0 + e_ * RES, y0 + r * RES))
            prev, start = runs, r
    return keep + out


def _sim(args):
    ds_dict, tok, st, delta, mode = args
    ds = DesignSpace(**ds_dict)
    if not delta:
        r = simulate(ds, tok, st)
    elif mode == "slot":                  # CPW strip/slot etched only, radiator nominal
        dsc = etched_ds(ds, delta); r = simulate(dsc, tok, st)
    else:                                 # every metal edge etched
        dsc = etched_ds(ds, delta); r = simulate(dsc, tok, st, rects=etched_rects(ds, tok, delta, dsc))
    out = {"s11_db": s11_db(r["s11"]).tolist(), "farfield": r.get("farfield")}
    if "s11_fine" in r:
        out["s11_fine_db"] = s11_db(r["s11_fine"]).tolist()
    return out


def _band_centre(ds, spec):
    """Centre frequency (Hz) of the LOWEST must-match band of a 3-state spec (where the constant-kappa
    loss model is most over-lossy, EM-6); band centre of the sweep if the spec has no match band."""
    sp = np.asarray(spec).reshape(-1); f = np.asarray(ds.freqs, float)
    on = np.flatnonzero(sp == MUST_MATCH)
    if not len(on):
        return float(0.5 * (f[0] + f[-1]))
    end = on[0]
    while end + 1 < len(sp) and sp[end + 1] == MUST_MATCH:
        end += 1
    return float(0.5 * (f[on[0]] + f[end]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="results/bench/benchmark.json")
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--method", default="ar")
    ap.add_argument("--max_designs", type=int, default=10)
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/post")
    a = ap.parse_args()
    ds = load_design_space(a.data)
    B = json.load(open(a.bench))
    specs = {**{f"app/{k}": v for k, v in benchmark_specs(ds.freqs).items()},
             **{f"user/{k}": v for k, v in user_specs(ds.freqs, B["settings"].get("n_user_specs", 50)).items()}}
    defs = {**{f"app/{k}": v for k, v in benchmark_spec_defs().items()},
            **{f"user/{k}": v for k, v in user_spec_defs(B["settings"].get("n_user_specs", 50)).items()}}
    lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    base = dict(res_board=lam / 40, gap_cells=4, sub_cells=8, threads=1, margin=50.0, z_refine=3, max_ts=200000,
                fine_df=10e6)                                              # = verify_settings (10 MHz grid)
    f_fine = np.arange(ds.f_min, ds.f_max + 5e6, 10e6)
    specs_f = {k: band_spec(f_fine, b, u) for k, (b, u) in defs.items()}
    met_f = lambda r, name: bool(spec_satisfied(np.array(r["s11_fine_db"]), specs_f[name]))
    # specs (benchmark order) with a verified AR success (seed 0, surrogate top-k); the analysed design is the
    # first top-k candidate whose nominal re-simulation meets the spec on the 10 MHz verification grid
    cand = [(n, [np.array(t, np.uint8) for t in per[a.method][0]["sur"]["tokens"]]) for n, per in B["per_spec"].items()
            if n in specs and n in defs and a.method in per and per[a.method][0]["sur"]["success"]]
    import zlib
    outp = os.path.join(a.out, "postanalysis.json")
    out = {}
    if os.path.exists(outp):                      # resume: keep designs already analysed
        try:
            out = json.load(open(outp)); print(f"resuming: {len(out)} designs done", flush=True)
        except Exception:
            out = {}
    with RecyclingPool(a.workers) as ex:
        for name, toks in cand:
            if len(out) >= a.max_designs:
                break
            if name in out:
                continue
            tok, nominal, rank = None, None, None
            for i, t in enumerate(toks):
                r0 = ex.submit(_sim, (ds.to_dict(), t, SimSettings(**base), 0.0, "all")).result()
                if met_f(r0, name):
                    tok, nominal, rank = t, r0, i; break
            if tok is None:
                print(name, "no top-k design re-verifies; skipped", flush=True); continue
            rng = np.random.default_rng(zlib.crc32(name.encode()))   # per-design MC stream (resume-safe)
            # far field at the centre of every requested (must-match) band, loss matched at that frequency
            ffs = [0.5 * (lo + hi) * 1e9 for lo, hi in defs[name][0]]
            ffb = dict(base)
            jobs = [(f"pec_ff@{fr/1e9:.3f}", ds, SimSettings(**ffb, farfield=True, ff_freqs=(fr,), loss_f0=fr), 0.0)
                    for fr in ffs]
            jobs += [(f"copper_ff@{fr/1e9:.3f}", ds, SimSettings(**ffb, farfield=True, ff_freqs=(fr,), loss_f0=fr,
                                                               copper_sigma=5.8e7), 0.0) for fr in ffs]
            jobs = [(*j, "all") for j in jobs]
            for m in range(a.mc):
                er, td, dl = rng.uniform(4.2, 4.6), rng.uniform(0.015, 0.025), rng.uniform(-0.1, 0.1)
                jobs.append((f"mc{m}:er={er:.3f},tand={td:.4f},etch={dl:+.3f}",
                             DesignSpace(**{**ds.to_dict(), "er": er, "tan_d": td}), SimSettings(**base), dl, "all"))
            for dl in (-0.1, -0.05, 0.05, 0.1):           # slot-only sweep: CPW sensitivity in isolation
                jobs.append((f"slot:etch={dl:+.3f}", ds, SimSettings(**base), dl, "slot"))
            # loss model sensitivity (EM-6): FR4 loss matched at the LOWEST requested band centre instead of 4.25 GHz
            fc = _band_centre(ds, specs[name])
            jobs.append((f"loss@{fc/1e9:.2f}", ds, SimSettings(**base, loss_f0=fc), 0.0, "all"))
            res = list(ex.map(_sim, [(d.to_dict(), tok, st, dl, md) for _, d, st, dl, md in jobs]))
            rec = {"tokens": tok.tolist(), "chosen_rank": rank, "nominal": {**nominal, "spec_met": True},
                   "ff_freqs_hz": ffs, "runs": {}}
            for (lab, *_), r in zip(jobs, res):
                r["spec_met"] = met_f(r, name) if "s11_fine_db" in r else bool(spec_satisfied(np.array(r["s11_db"]), specs[name]))
                rec["runs"][lab] = r
            mc = [v["spec_met"] for k, v in rec["runs"].items() if k.startswith("mc")]
            rec["mc_yield"] = float(np.mean(mc)) if mc else float("nan")
            sl = [v["spec_met"] for k, v in rec["runs"].items() if k.startswith("slot:")]
            rec["slot_etch_pass_frac"] = float(np.mean(sl)) if sl else float("nan")
            rec["loss_matched_spec_met"] = next((v["spec_met"] for k, v in rec["runs"].items()
                                                 if k.startswith("loss@")), None)
            ffp, ffc = {}, {}
            for k, v in rec["runs"].items():
                if k.startswith("pec_ff@") and v["farfield"]:
                    ffp.update(v["farfield"])
                if k.startswith("copper_ff@") and v["farfield"]:
                    ffc.update(v["farfield"])
            for fr, v in (ffp or {}).items():
                run = rec["runs"][f"pec_ff@{float(fr)/1e9:.3f}"]          # S11 of the same run (same loss f0)
                s = np.array(run["s11_db"]); k = int(np.argmin(np.abs(ds.freqs - float(fr))))
                mis = 1 - 10 ** (s[k] / 10)
                v["tot_eff"] = v["rad_eff"] * mis
                v["realized_gain_dBi"] = v["Dmax_dBi"] + 10 * np.log10(max(v["tot_eff"], 1e-6))
            out[name] = rec
            print(name, "yield %.2f" % rec["mc_yield"],
                  {fr: (round(v["rad_eff"], 2), round(v["realized_gain_dBi"], 1)) for fr, v in (ffp or {}).items()},
                  "copper eta:", {fr: round(v["rad_eff"], 2) for fr, v in (ffc or {}).items()}, flush=True)
            os.makedirs(a.out, exist_ok=True)
            json.dump(out, open(outp + ".tmp", "w")); os.replace(outp + ".tmp", outp)


if __name__ == "__main__":
    main()
