"""Table II (mesh convergence) from results/convergence/convergence.json, every configuration.

Columns: MAE30 vs the lambda/80 edge-line reference and vs the lambda/80 thirds-rule reference,
median / p90 |resonance shift| vs the edge reference, band IoU on resonant designs, runtime.
Runtimes measured during a host sleep are replaced from --timing (re-timed runs) when given.

    PYTHONPATH=src python scripts/conv_table.py [--timing results/convergence/timing.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

LABEL = {
    "l/20 g2 s4": r"$\lambda/20$, 2, 4", "l/30 g2 s4": r"$\lambda/30$, 2, 4",
    "l/30 g3 s6 (dataset)": r"$\lambda/30$, 3, 6, edges",
    "l/30 g3 s6 thirds": r"$\lambda/30$, 3, 6, thirds (\textbf{dataset})",
    "l/40 g4 s8 (verification)": r"$\lambda/40$, 4, 8, edges",
    "l/40 g4 s8 thirds": r"$\lambda/40$, 4, 8, thirds (\textbf{verif.})",
    "l/50 g5 s10": r"$\lambda/50$, 5, 10", "l/60 g4 s8": r"$\lambda/60$, 4, 8",
    "l/30 g3 s6 margin50": r"$\lambda/30$, 3, 6, edges, 50\,mm air", "l/30 g3 s6 margin75": r"$\lambda/30$, 3, 6, edges, 75\,mm air",
    "l/80 g6 s12 edges (ref)": r"$\lambda/80$, 6, 12 (ref.\ A, edges)",
    "l/80 g6 s12 thirds (ref)": r"$\lambda/80$, 6, 12 (ref.\ B, thirds)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="results/convergence/convergence.json")
    ap.add_argument("--timing", default=None)
    ap.add_argument("--out", default="results/convergence/table_conv.tex")
    a = ap.parse_args()
    C = json.load(open(a.conv)); T = json.load(open(a.timing)) if a.timing else {}
    rows = []
    for k, v in C["configs"].items():
        e, t = v["vs_l80_edges"], v["vs_l80_thirds"]
        rt = T.get(k, v["runtime_s_mean"])
        rt_s = "--" if (k not in T and rt > 600) else f"{rt:.1f}"      # sleep-contaminated, not re-timed
        f = lambda x, p=2: "0" if abs(x) < 1e-12 else f"{x:.{p}f}"
        rows.append(f"{LABEL.get(k, k)} & {f(e['mae30_db_mean'])} & {f(t['mae30_db_mean'])} & "
                    f"{e['res_shift_mhz_median']:.0f} / {e['res_shift_mhz_p90']:.0f} & {e['iou_resonant_mean']:.2f} & {rt_s}\\\\")
    foot = ""
    try:
        import numpy as np
        from mesh_convergence import compare
        z = np.load(a.conv.replace("convergence.json", "curves.npz")); f = z["f_ghz"]
        A_, B_ = z["l/30 g3 s6 thirds"], z["l/40 g4 s8 thirds"]
        c = [compare(f, B_[i], A_[i]) for i in range(len(A_))]
        sh = np.abs(np.concatenate([x["res_shift_mhz"] for x in c]))
        foot = (r"\multicolumn{6}{l}{\footnotesize Dataset$\to$verification mesh: MAE$_{30}$ "
                f"{np.mean([x['mae30_db'] for x in c]):.2f}\\,dB, shift {np.nanmedian(sh):.0f} / {np.nanpercentile(sh, 90):.0f}\\,MHz; "
                r"air margins compared with 25\,mm: $\le$0.09\,dB.}\\")
    except Exception as ex:  # curves missing
        print("no footnote:", ex)
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Mesh and domain convergence on {C['n_designs']} resonant dataset designs against two $\lambda/80$ references (A: mesh lines on metal edges; B: thirds rule). Shift: median / 90th-percentile $|\Delta f|$ of the reference $-10$\,dB band centres (MHz). IoU: $-10$\,dB band IoU vs.\ A. Time: GPU wall-clock per simulation.}}",
        r"\label{tab:conv}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccc}", r"\toprule",
        r"Mesh (board, slot, subst.\ cells) & \multicolumn{2}{c}{MAE$_{30}$ [dB]} & Shift [MHz] & IoU & Time [s]\\",
        r" & vs.\ A & vs.\ B & vs.\ A & vs.\ A & \\", r"\midrule", *rows, r"\bottomrule", *([foot] if foot else []), r"\end{tabular}", r"\end{table}"])
    open(a.out, "w").write(tex + "\n")
    print(tex)


if __name__ == "__main__":
    main()
