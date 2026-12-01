"""Round-4 critique small solver checks on the 12 convergence designs, dataset mesh (l/30 g3 s6 thirds z2).
  S-8: end criterion -50 dB (1e-5) vs the production -40 dB (1e-4): max |dS11| and MAE30.
  S-7: air margin 25 / 50 / 75 mm on the 4 designs with the lowest deepest resonance.
Reference curves for -40 dB / 25 mm come from results/convergence/curves_z.npz.
    PYTHONPATH=src python scripts/solver_checks_r4.py [--workers 2]
Output: results/convergence/solver_checks_r4.json"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from mesh_convergence import _run, compare
from mesh_convergence_z import settings
from models.data import load_design_space

KEY = "l/30 g3 s6 z2 (dataset)"


def diff(f, a, b):
    d = np.abs(a - b)
    c = compare(f, a, b)
    return {"max_abs_db": float(d.max()), "mae30_db": c["mae30_db"],
            "res_shift_mhz": [float(x) for x in c["res_shift_mhz"]], "iou": c["iou"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1_edges_pilot")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/convergence")
    a = ap.parse_args()
    ds = load_design_space(a.data)
    cz = np.load(os.path.join(a.out, "curves_z.npz"))
    idx, f, base = cz["design_idx"], cz["f_ghz"], cz[KEY]
    toks = np.load(os.path.join(a.data, "dataset.npz"))["tokens"][idx].astype(np.uint8)
    ref = cz["l/60 g6 s12 z6 (ref C)"]
    low4 = np.argsort([f[np.argmin(r)] for r in ref])[:4]          # lowest deepest resonance (ref C)

    st_end = settings(ds, 30, 3, 6, 25.0, 2); st_end.end_criteria = 1e-5
    jobs = [(ds.to_dict(), t, st_end) for t in toks]
    margins = (50.0, 75.0)
    for mg in margins:
        st = settings(ds, 30, 3, 6, mg, 2)
        jobs += [(ds.to_dict(), toks[i], st) for i in low4]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_run, jobs))
    end = [r[0] for r in res[:len(toks)]]
    per = [diff(f, base[i], end[i]) for i in range(len(toks))]
    out = {"design_idx": idx.tolist(),
           "S8_end_criterion_1e-5_vs_1e-4": {
               "max_abs_db": max(p["max_abs_db"] for p in per),
               "mae30_db_mean": float(np.mean([p["mae30_db"] for p in per])),
               "max_abs_res_shift_mhz": float(np.nanmax(np.abs(np.concatenate([p["res_shift_mhz"] for p in per] or [[0]])))),
               "runtime_s_mean": float(np.mean([r[1] for r in res[:len(toks)]])), "per_design": per},
           "S7_margin_low_f": {"designs": low4.tolist(),
                               "deepest_res_ghz": [float(f[np.argmin(ref[i])]) for i in low4]}}
    k = len(toks)
    for mg in margins:
        cur = [r[0] for r in res[k:k + len(low4)]]; k += len(low4)
        pd = [diff(f, base[i], c) for i, c in zip(low4, cur)]
        lo = f < 2.5
        out["S7_margin_low_f"][f"25_vs_{mg:.0f}"] = {
            "max_abs_db": max(p["max_abs_db"] for p in pd),
            "mae30_db_mean": float(np.mean([p["mae30_db"] for p in pd])),
            "max_abs_db_below_2p5ghz": float(max(np.abs(base[i][lo] - c[lo]).max() for i, c in zip(low4, cur))),
            "per_design": pd}
    json.dump(out, open(os.path.join(a.out, "solver_checks_r4.json"), "w"), indent=1)
    s8 = out["S8_end_criterion_1e-5_vs_1e-4"]
    print("S-8: max|dS11| %.3f dB, MAE30 %.4f dB, max |shift| %.0f MHz" % (s8["max_abs_db"], s8["mae30_db_mean"], s8["max_abs_res_shift_mhz"]))
    for mg in margins:
        m = out["S7_margin_low_f"][f"25_vs_{mg:.0f}"]
        print("S-7 25 vs %.0f mm: max|dS11| %.3f dB (below 2.5 GHz %.3f), MAE30 %.4f dB" %
              (mg, m["max_abs_db"], m["max_abs_db_below_2p5ghz"], m["mae30_db_mean"]))


if __name__ == "__main__":
    main()
