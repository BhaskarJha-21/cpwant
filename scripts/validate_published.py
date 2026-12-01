"""Solver validation (substitute for in-house measurement).

1. CPW through-line: uniform 50-ohm CPW (our 3.0/0.30 mm on 1.6 mm FR4) terminated by a matched
   2x100 ohm lumped load. A consistent port/line model gives |S11| << -20 dB.
2. Manouare et al., J. Nano- Electron. Phys. 10(1):01009, 2018 (primary target): CPW-fed
   rectangular ring + vertical strip, every dimension tabulated, rectangles only. Measured
   2.30-2.95 / 3.40-5.86 GHz; CST and HFSS bands also published. The no-strip variant is the
   paper's CST-only "antenna (a)" (2.40-3.20 / 5.10-6.10 GHz) - checks the strip mode.
3. Manouare et al., J. Microw. Optoelectron. Electromagn. Appl. 16(2):564, 2017: CPW-fed
   stub/loop monopole, rectangles only; variants A/B bracket the one ambiguous offset (W1).
   Measured 2.62-2.73 / 3.02-7.30 GHz; CST 2.519-2.729 / 3.093-6.684 GHz.
4. Kim & Yoon, JICCE 13(3):159-166, 2015 (doi:10.6109/jicce.2015.13.3.159): tri-band CPW-fed
   monopole with two half-circular rings on FR4 (eps_r 4.4, h 1.0 mm). Geometry from the text
   and Fig. 1 (positions read from the figure are marked 'fig'). Variants bracket the
   ambiguous 0.5x2 mm projection position and the unstated loss tangent. Compared with the
   published measured and HFSS-simulated -10 dB bands.

    PYTHONPATH=src python scripts/validate_published.py --out results/validation
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from cpwgen.geometry import DesignSpace
from cpwgen.simulate import SimSettings, simulate, s11_db

C0 = 299_792_458.0

KY_MEASURED = [(1.63, 2.74), (3.22, 4.33), (4.51, 5.98)]
KY_HFSS = [(1.705, 2.755), (3.115, 4.045), (5.005, 6.085)]
KY_MEAS_RES = [2.02, 3.79, 5.59]


def half_annulus(cx, cy, r_in, r_out, n=48):
    """Upper half annulus polygon (y >= cy)."""
    a = np.linspace(0, np.pi, n)
    outer = [(cx + r_out * np.cos(t), cy + r_out * np.sin(t)) for t in a]
    inner = [(cx + r_in * np.cos(t), cy + r_in * np.sin(t)) for t in a[::-1]]
    return outer + inner


def kim_yoon(projection="none"):
    """Return (DesignSpace, rects, polys). x=0 on the feed axis, y=0 at the feed edge."""
    W1, L1, L6, w_strip, gap = 22.0, 30.0, 13.0, 2.0, 0.7
    ds = DesignSpace(er=4.4, tan_d=0.02, h=1.0, W_sub=W1, L_sub=L1, w_feed=w_strip, g_feed=gap,
                     L_gnd=L6, feed_gap_y=1.0, pix=1.0, R=10, Ch=5, G=1, Cg=5)
    yc = 19.0                         # ring centre height (fig): arms (L2=2) at y 17..19, L5=2, L3=1, L4=1
    rects = [
        (-W1 / 2, 0, -w_strip / 2 - gap, L6),            # left ground  (W2 = 9.3)
        (w_strip / 2 + gap, 0, W1 / 2, L6),               # right ground
        (-w_strip / 2, 0, w_strip / 2, yc + 0.5),         # feed strip = inner legs (0.5 mm overlap into rings)
        (-W1 / 2, yc - 2, -W1 / 2 + 6.8, yc),             # ring-1 open arm (W6 = 6.8, L2 = 2)
        (W1 / 2 - 5.8, yc - 2, W1 / 2, yc),               # ring-2 open arm (W11 = 5.8)
        (w_strip / 2, 15.0, w_strip / 2 + 6.5, 16.0),      # L-strip stub (W5 = 6.5, L3 = 1) on the feed
        (-W1 / 2, yc - 2, -W1 / 2 + 2.0, yc + 0.5),       # ring-1 outer leg (overlap -> galvanic contact)
        (W1 / 2 - 2.0, yc - 2, W1 / 2, yc + 0.5),         # ring-2 outer leg (overlap -> galvanic contact)
    ]
    if projection == "arm_end":       # 0.5 x 2 mm tab at the inner end of ring-2's arm (fig)
        x = W1 / 2 - 5.8
        rects.append((x - 0.5, yc - 2, x, yc))
    elif projection == "up":          # tab pointing up from the arm end into the ring
        x = W1 / 2 - 5.8
        rects.append((x, yc, x + 0.5, yc + 2))
    polys = [half_annulus(-5.0, yc, 4.0, 6.0), half_annulus(5.0, yc, 4.0, 6.0)]
    return ds, rects, polys


# ------------------------------------------------------------------ Manouare 2018 / 2017
MAN18 = {"measured": [(2.30, 2.95), (3.40, 5.86)], "cst": [(2.40, 2.97), (3.40, 6.27)],
         "hfss": [(2.39, 3.04), (3.40, 6.24)], "meas_res": [2.60, 3.61, 5.21]}
MAN17 = {"measured": [(2.62, 2.73), (3.02, 7.30)], "cst": [(2.519, 2.729), (3.093, 6.684)],
         "meas_res": [2.69, 4.28, 6.86]}


def manouare2018(with_strip=True):
    """x=0 on the feed axis, y=0 at the feed edge. All dimensions from the paper's table."""
    W, L, wf, g, Lg = 19.0, 36.0, 2.8, 0.4, 11.4
    W1, L1, W2, L2, W3, L3 = 6.35, 19.0, 2.6, 3.4, 1.1, 11.7
    ds = DesignSpace(er=4.2, tan_d=0.016, h=1.6, W_sub=W, L_sub=L, w_feed=wf, g_feed=g,
                     L_gnd=Lg, feed_gap_y=L2, pix=1.0, R=10, Ch=5, G=1, Cg=5)
    xo = wf / 2 + W1; y0 = Lg + L2; y1 = y0 + L1                   # 7.75, 14.8, 33.8
    rects = [(-W / 2, 0, -wf / 2 - g, Lg), (wf / 2 + g, 0, W / 2, Lg),
             (-wf / 2, 0, wf / 2, y0 + W2),                          # feed into the bottom bar
             (-xo, y0, xo, y0 + W2), (-xo, y1 - W2, xo, y1),          # bottom / top bars
             (-xo, y0, -xo + W2, y1), (xo - W2, y0, xo, y1)]          # ring sides
    if with_strip:
        rects.append((-W3 / 2, y0, W3 / 2, y0 + W2 + L3))           # vertical strip to y = 29.1
    return ds, rects, []


def manouare2017(variant="A"):
    """Variant A: W1 measured from the feed edge (satisfies d + W2 + d/2 = W1 + Wf/2); B: from the axis."""
    W, L, wf, g, Lg = 20.0, 37.0, 2.8, 0.4, 11.2
    L1, L2, L3, L4, W1, W2, d = 16.5, 10.5, 8.5, 3.3, 7.225, 5.625, 2.0
    ds = DesignSpace(er=4.3, tan_d=0.025, h=1.56, W_sub=W, L_sub=L, w_feed=wf, g_feed=g,
                     L_gnd=Lg, feed_gap_y=L4, pix=1.0, R=10, Ch=5, G=1, Cg=5, f_max=8.0e9)
    yb = Lg + L4; yt = yb + d                                         # 14.5, 16.5
    xo = W1 + wf / 2 if variant == "A" else W1
    xs3 = -xo + d + W2
    rects = [(-W / 2, 0, -wf / 2 - g, Lg), (wf / 2 + g, 0, W / 2, Lg),
             (-wf / 2, 0, wf / 2, yt),                                # feed into the bar
             (-xo, yb, xo, yt),                                       # bar (thickness d)
             (-xo, yb, -xo + d, yt + L2),                             # Stub2 outer arm
             (-xo, yt + L2 - d, xs3 + d, yt + L2),                    # loop top
             (xs3, yb, xs3 + d, yt + L2),                             # Stub3 / loop right side
             (xo - d, yb, xo, yt + L1)]                               # Stub1
    return ds, rects, []


def band_errors(sim_bands, ref_bands):
    """For each reference band: nearest simulated band (by centre) -> (dlo, dhi, dcentre) in MHz."""
    out = []
    for lo, hi in ref_bands:
        if not sim_bands:
            out.append(None); continue
        c = 0.5 * (lo + hi)
        lo2, hi2 = min(sim_bands, key=lambda b: abs(0.5 * (b[0] + b[1]) - c))
        out.append([round(1e3 * (lo2 - lo)), round(1e3 * (hi2 - hi)), round(1e3 * (0.5 * (lo2 + hi2) - c))])
    return out


def iou_bands(sim_bands, ref_bands, f):
    m1 = np.zeros(len(f), bool); m2 = np.zeros(len(f), bool)
    for lo, hi in sim_bands:
        m1 |= (f >= lo) & (f <= hi)
    for lo, hi in ref_bands:
        m2 |= (f >= lo) & (f <= hi)
    return float((m1 & m2).sum() / max((m1 | m2).sum(), 1))


def run_target(name, builder, variants, refs, res_key, n_lam=40):
    rec = {**{k: v for k, v in refs.items()}, "variants": {}}
    for vname, kw in variants:
        ds, rects, polys = builder(**kw)
        lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
        st = SimSettings(res_board=lam / n_lam, gap_cells=4, sub_cells=8, threads=2, fine_df=10e6, margin=50.0, z_refine=3)
        r = simulate(ds, None, st, rects=rects, polys=polys)
        f = r["freqs_fine"] / 1e9; db = s11_db(r["s11_fine"]); b = bands(f, db)
        v = {"bands_ghz": b, "runtime_s": r["runtime_s"], "freqs_ghz": f.round(3).tolist(), "s11_db": db.round(2).tolist()}
        for ref in ("measured", "cst", "hfss"):
            if ref in refs:
                v[f"band_err_mhz_vs_{ref}"] = band_errors(b, refs[ref])
                v[f"iou_vs_{ref}"] = iou_bands(b, refs[ref], f)
        rec["variants"][vname] = v
        print(f"{name} {vname}: bands {b} | vs meas {v.get('band_err_mhz_vs_measured')} IoU {v.get('iou_vs_measured', 0):.2f}"
              f" | vs CST {v.get('band_err_mhz_vs_cst')} | {r['runtime_s']:.1f}s", flush=True)
    return rec


def bands(f_ghz, db, thr=-10.0):
    m = db < thr; out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            out.append((round(float(f_ghz[i]), 3), round(float(f_ghz[j]), 3))); i = j + 1
        else:
            i += 1
    return out


def through_line(st):
    ds = DesignSpace()               # our 50-ohm CPW: 3.0 / 0.30 mm on 1.6 mm FR4
    L = ds.L_sub
    rects = [(-ds.W_sub / 2, 0, -ds.w_feed / 2 - ds.gap, L), (ds.w_feed / 2 + ds.gap, 0, ds.W_sub / 2, L),
             (-ds.w_feed / 2, 0, ds.w_feed / 2, L), (-0.1, L - st.port_len, 0.1, L - st.port_len + 1e-3)]
    r = simulate(ds, None, st, rects=rects, load_y=L)
    db = s11_db(r["s11"])
    return {"max_s11_db": float(db.max()), "mean_s11_db": float(db.mean()),
            "zin_mean_ohm": [float(np.real(r["zin"]).mean()), float(np.imag(r["zin"]).mean())],
            "freqs_ghz": (r["freqs"] / 1e9).round(3).tolist(), "s11_db": db.round(2).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/validation")
    ap.add_argument("--quick", action="store_true", help="base variant only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}

    ds0 = DesignSpace()
    lam = C0 / ds0.f_max * 1e3 / np.sqrt(ds0.er)
    st = SimSettings(res_board=lam / 40, gap_cells=4, sub_cells=8, threads=2, fine_df=10e6, margin=50.0, z_refine=3)
    res["through_line"] = through_line(st)
    print("through-line: max S11 %.1f dB, mean Zin %.1f%+.1fj ohm" %
          (res["through_line"]["max_s11_db"], *res["through_line"]["zin_mean_ohm"]), flush=True)

    res["manouare2018"] = run_target("Manouare2018", manouare2018,
                                     [("as published", {"with_strip": True}), ("no strip (antenna a)", {"with_strip": False})],
                                     MAN18, "measured")
    json.dump(res, open(os.path.join(a.out, "validation.json"), "w"))
    if not a.quick:
        res["manouare2017"] = run_target("Manouare2017", manouare2017,
                                         [("variant A", {"variant": "A"}), ("variant B", {"variant": "B"})], MAN17, "measured")
        json.dump(res, open(os.path.join(a.out, "validation.json"), "w"))
        res["kim_yoon"] = run_target("KimYoon2015", kim_yoon, [("base (geometry partly from figure)", {"projection": "none"})],
                                     {"measured": KY_MEASURED, "hfss": KY_HFSS}, "measured")
    json.dump(res, open(os.path.join(a.out, "validation.json"), "w"))

    print("figure: python scripts/make_figures.py (fig_validation)")

if __name__ == "__main__":
    main()
