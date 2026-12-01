"""Table II v3 (mesh convergence incl. z-refinement at the metal plane), every configuration vs reference C
(l/60, 6 slot cells, 12 substrate cells, 6 z-lines either side of the sheet, thirds rule, 50 mm air).

Rows: all convergence-v2 meshes (no z-refinement; curves.npz) + the z-refined dataset / verification meshes
(curves_z.npz), all on the same 12 resonant designs. Columns: MAE30 with 95% bootstrap CI over designs, mean
signed resonance shift (bias), median / p90 |shift|, band IoU, runtime.

    PYTHONPATH=src python scripts/conv_table_z.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mesh_convergence import compare  # noqa: E402

D = "results/convergence"
LABEL = {
    "l/20 g2 s4": r"$\lambda/20$, 2, 4, edges", "l/30 g2 s4": r"$\lambda/30$, 2, 4, edges",
    "l/30 g3 s6 (dataset)": r"$\lambda/30$, 3, 6, edges", "l/30 g3 s6 thirds": r"$\lambda/30$, 3, 6, thirds",
    "l/40 g4 s8 (verification)": r"$\lambda/40$, 4, 8, edges", "l/40 g4 s8 thirds": r"$\lambda/40$, 4, 8, thirds",
    "l/50 g5 s10": r"$\lambda/50$, 5, 10, edges", "l/60 g4 s8": r"$\lambda/60$, 4, 8, edges",
    "l/30 g3 s6 margin50": r"$\lambda/30$, 3, 6, edges, 50\,mm", "l/30 g3 s6 margin75": r"$\lambda/30$, 3, 6, edges, 75\,mm",
    "l/80 g6 s12 edges (ref)": r"$\lambda/80$, 6, 12, edges (old ref.\ A)",
    "l/80 g6 s12 thirds (ref)": r"$\lambda/80$, 6, 12, thirds (old ref.\ B)",
    "l/30 g3 s6 z2 (dataset)": r"$\lambda/30$, 3, 6, thirds, $z$2 (\textbf{dataset})",
    "l/40 g4 s8 z3 (verification)": r"$\lambda/40$, 4, 8, thirds, $z$3 (\textbf{verif.})",
}


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stats(f, ref, X):
    c = [compare(f, ref[i], X[i]) for i in range(len(X))]
    sh = np.concatenate([x["res_shift_mhz"] for x in c])
    return {"mae": boot_ci([x["mae30_db"] for x in c]), "bias": float(np.nanmean(sh)),
            "med": float(np.nanmedian(np.abs(sh))), "p90": float(np.nanpercentile(np.abs(sh), 90)),
            "iou": float(np.nanmean([x["iou"] for x in c]))}


def main():
    v2, v3 = np.load(f"{D}/curves.npz"), np.load(f"{D}/curves_z.npz")
    assert (v2["design_idx"] == v3["design_idx"]).all()
    f = v2["f_ghz"]; ref = v3["l/60 g6 s12 z6 (ref C)"]
    cfg = {k: (v2[k], float(v2["runtime/" + k].mean())) for k in v2.files
           if not k.startswith("runtime/") and k not in ("f_ghz", "design_idx")}
    for k in ("l/30 g3 s6 z2 (dataset)", "l/40 g4 s8 z3 (verification)"):
        cfg[k] = (v3[k], float(v3["runtime/" + k].mean()))
    rows, js = [], {}
    for k, (X, rt) in cfg.items():
        s = stats(f, ref, X); js[k] = {**s, "runtime_s": rt}
        rt_s = "--" if rt > 600 else f"{rt:.0f}"           # sleep-contaminated v2 timings
        m, lo, hi = s["mae"]
        line = (f"{LABEL.get(k, k)} & {m:.2f} [{lo:.2f}, {hi:.2f}] & {s['bias']:+.0f} & {s['med']:.0f} / {s['p90']:.0f} & "
                f"{s['iou']:.2f} & {rt_s}\\\\")
        if "z2" in k:
            rows.append(r"\midrule")
        rows.append(line)
    dv = stats(f, v3["l/40 g4 s8 z3 (verification)"], v3["l/30 g3 s6 z2 (dataset)"]); js["dataset_to_verif"] = dv
    rc = float(v3["runtime/l/60 g6 s12 z6 (ref C)"].mean())
    foot = (r"\multicolumn{6}{l}{\footnotesize Dataset$\to$verification ($z$-refined): MAE$_{30}$ "
            f"{dv['mae'][0]:.2f}\\,dB, bias {dv['bias']:+.0f}\\,MHz, $|\\Delta f|$ {dv['med']:.0f} / {dv['p90']:.0f}\\,MHz. "
            f"Ref.\\ C: {rc:.0f}\\,s.}}\\\\")
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Mesh convergence on {len(ref)} resonant dataset designs against reference C ($\lambda/60$, 6 slot and 12 substrate cells, thirds rule, 6 extra $z$-lines either side of the metal plane, 50\,mm air). Bias: mean signed shift of the $-10$\,dB band centres; $|\Delta f|$: median / 90th percentile (MHz). MAE$_{{30}}$ with 95\% bootstrap CI over designs. Margins 25\,mm unless stated; verification and reference 50\,mm. Time: GPU wall-clock per simulation (--: not re-timed).}}",
        r"\label{tab:conv}", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{lccccc}", r"\toprule",
        r"Mesh (board, slot, subst.) & MAE$_{30}$ [dB] & Bias & $|\Delta f|$ & IoU & Time [s]\\", r"\midrule",
        *rows, r"\bottomrule", foot, r"\end{tabular}", r"\end{table}"])
    open(f"{D}/table_conv.tex", "w").write(tex + "\n")
    json.dump(js, open(f"{D}/convergence_vs_refC.json", "w"), indent=1)
    print(tex)


if __name__ == "__main__":
    main()
