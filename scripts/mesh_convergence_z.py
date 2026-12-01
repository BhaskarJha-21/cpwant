"""Convergence v3: z-refinement at the metal plane (critic round 4, S-1).
Re-runs the 12 convergence-v2 designs (same indices, pilot dataset) with z-refined meshes and a z-refined
reference, and compares against the stored v2 curves. Output: results/convergence/convergence_z.json, curves_z.npz."""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from mesh_convergence import _run, compare, C0
from models.data import load_design_space
from cpwgen.simulate import SimSettings

def settings(ds, n_lam, g, s, margin, zr):
    lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    return SimSettings(res_board=lam / n_lam, gap_cells=g, sub_cells=s, margin=margin, threads=1, fine_df=10e6,
                       thirds=True, z_refine=zr, max_ts=200000)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1_edges_pilot")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/convergence")
    a = ap.parse_args()
    ds = load_design_space(a.data)
    v2 = np.load(os.path.join(a.out, "curves.npz"))
    idx = v2["design_idx"]
    toks = np.load(os.path.join(a.data, "dataset.npz"))["tokens"][idx].astype(np.uint8)
    configs = {"l/30 g3 s6 z2 (dataset)": (30, 3, 6, 25, 2), "l/40 g4 s8 z3 (verification)": (40, 4, 8, 50, 3),
               "l/60 g6 s12 z6 (ref C)": (60, 6, 12, 50, 6)}
    sims = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, (nl, g, s, mg, zr) in configs.items():
            st = settings(ds, nl, g, s, float(mg), zr)
            sims[name] = list(ex.map(_run, [(ds.to_dict(), t, st) for t in toks]))
            print(name, "done, mean runtime %.1fs" % np.mean([r[1] for r in sims[name]]), flush=True)
    f = v2["f_ghz"]
    C = {k: [r[0] for r in v] for k, v in sims.items()}
    for k in ["l/30 g3 s6 thirds", "l/40 g4 s8 thirds", "l/80 g6 s12 edges (ref)", "l/80 g6 s12 thirds (ref)"]:
        C[k + " [v2]"] = list(v2[k])
    np.savez_compressed(os.path.join(a.out, "curves_z.npz"), f_ghz=f, design_idx=idx,
                        **{k: np.stack(v) for k, v in C.items()},
                        **{"runtime/" + k: np.array([r[1] for r in v]) for k, v in sims.items()})

    def summary(rs, refs):
        cmp = [compare(f, refs[i], rs[i]) for i in range(len(rs))]
        sh = np.concatenate([c["res_shift_mhz"] for c in cmp])
        return {"mae30_db_mean": float(np.mean([c["mae30_db"] for c in cmp])),
                "res_shift_mhz_mean": float(np.nanmean(sh)),
                "res_shift_mhz_median_abs": float(np.nanmedian(np.abs(sh))),
                "res_shift_mhz_p90_abs": float(np.nanpercentile(np.abs(sh), 90)),
                "band_missing_frac": float(np.isnan(sh).mean()),
                "iou_resonant_mean": float(np.nanmean([c["iou"] for c in cmp]))}
    ref = C["l/60 g6 s12 z6 (ref C)"]
    out = {"design_idx": idx.tolist(), "runtime_s": {k: float(np.mean([r[1] for r in v])) for k, v in sims.items()},
           "vs_refC": {k: summary(v, ref) for k, v in C.items() if "ref C" not in k},
           "dataset_to_verif": summary(C["l/30 g3 s6 z2 (dataset)"], C["l/40 g4 s8 z3 (verification)"]),
           "zrefine_effect_dataset": summary(C["l/30 g3 s6 thirds [v2]"], C["l/30 g3 s6 z2 (dataset)"])}
    json.dump(out, open(os.path.join(a.out, "convergence_z.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
