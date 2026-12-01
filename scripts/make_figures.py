"""Generate all paper figures and LaTeX table rows from results on disk.

Every block is optional: it is skipped (with a note) if its inputs don't exist yet,
so this can be re-run at any stage of the project.

    PYTHONPATH=src python scripts/make_figures.py --data data/v1 --out paper/figs
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from cpwgen.geometry import DesignSpace
from cpwgen.sampler import sample

plt.rcParams.update({"font.size": 8, "font.family": "serif", "figure.dpi": 200,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})
COL1, COL2 = 3.5, 7.16   # IEEE column / page widths (in)


def _ds(data_dir):
    from models.data import load_design_space
    return load_design_space(data_dir)


def draw_layout(ax, ds, tokens, title=None):
    ax.add_patch(Rectangle((-ds.W_sub / 2, 0), ds.W_sub, ds.L_sub, fc="#d9c27a", ec="k", lw=0.4))
    for x0, y0, x1, y1 in ds.metal_rects(tokens):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#b87333", ec="none"))
    ax.set_xlim(-ds.W_sub / 2 - 1, ds.W_sub / 2 + 1); ax.set_ylim(-1, ds.L_sub + 1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    if title:
        ax.set_title(title, fontsize=7)


# ------------------------------------------------------------------ figures
def fig_geometry(ds, out):
    """Design-space figure: one example layout + grid overlay + token order."""
    rng = np.random.default_rng(3)
    tok, _ = sample(ds, rng)
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 2.4))
    draw_layout(axs[0], ds, tok, "example design")
    ax = axs[1]
    draw_layout(ax, ds, np.zeros(ds.n_tokens, np.uint8), "design grid & token order")
    p, y0 = ds.pix, ds.y_rad0
    for r in range(ds.R):
        for c in range(2 * ds.Ch):
            ax.add_patch(Rectangle((-ds.Ch * p + c * p, y0 + r * p), p, p, fc="none", ec="tab:blue", lw=0.25))
    for r in range(0, ds.R, 3):          # arrows: centre -> outward per row, rows bottom -> top
        ax.annotate("", xy=(ds.Ch * p - 1, y0 + r * p + 1), xytext=(0.5, y0 + r * p + 1),
                    arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.6))
    ax.annotate("", xy=(0, y0 + ds.R * p - 1), xytext=(0, y0 + 1),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.8))
    fig.savefig(os.path.join(out, "geometry.pdf")); plt.close(fig)


def fig_dataset(data_dir, out):
    p = os.path.join(data_dir, "dataset.npz")
    if not os.path.exists(p):
        return print("skip dataset stats (no dataset.npz)")
    d = np.load(p, allow_pickle=True)
    db, f = d["s11_db"], d["freqs"] / 1e9
    src = d["source"].astype(str)
    m = db < -10
    edges = np.diff(np.concatenate([np.zeros((len(m), 1), bool), m], 1).astype(int), axis=1) == 1
    nb = edges.sum(1)
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.9), layout="constrained")
    axs[0].hist(nb, bins=np.arange(-0.5, nb.max() + 1.5), color="tab:blue")
    axs[0].set_xlabel("# matched bands (< -10 dB)"); axs[0].set_ylabel("designs")
    axs[0].set_xticks(range(int(nb.max()) + 1))
    axs[1].plot(f, m.mean(0), color="tab:blue")
    axs[1].set_xlabel("frequency (GHz)"); axs[1].set_ylabel("fraction matched")
    for s in np.unique(src):
        axs[2].plot(f, np.median(db[src == s], 0), label=s, lw=0.9)
    axs[2].set_xlabel("frequency (GHz)"); axs[2].set_ylabel("median |S11| (dB)"); axs[2].legend(fontsize=6)
    fig.savefig(os.path.join(out, "dataset_stats.pdf")); plt.close(fig)
    stats = {"n": int(len(db)), "frac_resonant": float(m.any(1).mean()),
             "band_count_hist": np.bincount(nb).tolist(),
             "by_source_frac_resonant": {s: float(m[src == s].any(1).mean()) for s in np.unique(src)},
             "median_runtime_s": float(np.median(d["runtime_s"])) if "runtime_s" in d else None}
    json.dump(stats, open(os.path.join("results", "dataset_stats.json"), "w"), indent=1)
    print("dataset:", stats)
    # gallery of resonant designs
    ds = _ds(data_dir)
    idx = np.concatenate([np.where((nb >= 2) & (src == s))[0][:2] for s in np.unique(src)])[:6]   # 2 per family
    if len(idx):
        fig, axs = plt.subplots(2, len(idx), figsize=(COL2, 2.8), gridspec_kw={"height_ratios": [1.3, 1]},
                                layout="constrained")
        axs = np.atleast_2d(axs).reshape(2, -1)
        for j, i in enumerate(idx):
            draw_layout(axs[0, j], ds, d["tokens"][i])
            axs[1, j].plot(f, db[i], lw=0.8); axs[1, j].axhline(-10, ls="--", c="k", lw=0.5)
            axs[1, j].set_ylim(-35, 0); axs[1, j].set_xlabel("GHz")
            axs[0, j].set_title(str(src[i]), fontsize=7)
            if j == 0:
                axs[1, j].set_ylabel("$|S_{11}|$ (dB)")
            else:
                axs[1, j].tick_params(labelleft=False)
        fig.savefig(os.path.join(out, "dataset_gallery.pdf")); plt.close(fig)


def fig_surrogate_lc(runs, out):
    rows = []
    for p in glob.glob(os.path.join(runs, "sur_*", "test_metrics.json")):
        if "ood" in p:                    # OOD split has a different test set: not part of the learning curve
            continue
        r = json.load(open(p)); cfg = json.load(open(os.path.join(os.path.dirname(p), "config.json")))
        # single-member metrics so every training-set size is compared on equal terms (subsets use 1 member)
        rows.append((cfg["arch"], r["n_train"], r["single"]["mae_db"], r["single"]["band_iou"], os.path.dirname(p)))
    if not rows:
        return print("skip surrogate learning curve")
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.6), layout="constrained")
    for arch in sorted({r[0] for r in rows}):
        rr = sorted([r for r in rows if r[0] == arch], key=lambda r: r[1])
        axs[0].plot([r[1] for r in rr], [r[2] for r in rr], "o-", ms=3, label=arch)
        axs[1].plot([r[1] for r in rr], [r[3] for r in rr], "o-", ms=3, label=arch)
    for a in axs:
        a.set_xscale("log"); a.set_xlabel("# training designs")
    axs[0].set_ylabel("test MAE (dB)"); axs[1].set_ylabel("band IoU"); axs[0].legend(fontsize=6)
    fig.savefig(os.path.join(out, "surrogate_lc.pdf")); plt.close(fig)


def fig_active_learning(al_dir, out):
    curves = {m: json.load(open(p)) for m in ["al", "random"]
              for p in glob.glob(os.path.join(al_dir + "*", f"learning_curve_{m}.json"))}
    if not curves:
        return print("skip active learning")
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.6), layout="constrained")
    for m, c in curves.items():
        n = [r["n_sims"] for r in c]
        axs[0].plot(n, [r["all"]["mae_db"] for r in c], "o-", ms=3, label=m)
        axs[1].plot(n, [r["resonant"].get("mae_db", np.nan) for r in c], "o-", ms=3, label=m)
    axs[0].set_ylabel("test MAE, all (dB)"); axs[1].set_ylabel("test MAE, resonant (dB)")
    for a in axs:
        a.set_xlabel("# simulations")
    axs[0].legend(fontsize=6)
    fig.savefig(os.path.join(out, "active_learning.pdf")); plt.close(fig)


METHOD_ORDER = ["retrieval", "random_rank", "uniform_valid", "random_big", "ga", "bpso", "tandem", "cvae", "maskgit", "maskgit_filter", "maskgit_exact",
                "ar_uncond", "ar_nomask", "ar_corner", "ar_tm0", "ar"]
METHOD_NAMES = {"retrieval": "Retrieval", "random_rank": "Random + surrogate", "uniform_valid": "Uniform-valid + surrogate",
                "random_big": "Random ($100\\times$ budget)", "ga": "GA + surrogate", "bpso": "BPSO + surrogate", "tandem": "Tandem", "cvae": "cVAE",
                "maskgit": "MaskGIT + $\\Pi$", "maskgit_filter": "MaskGIT + filter", "maskgit_exact": "MaskGIT + automaton", "ar_uncond": "AR (unconditional)", "ar_nomask": "AR (no mask)",
                "ar_corner": "AR (corner mask)", "ar_tm0": "AR (trained w/o mask)", "ar": "\\textbf{AR (ours)}"}


# excluded from the Holm family: references, ablations, and the MaskGIT variants run only on the ablation subset
REFERENCE_AND_ABLATION = {"retrieval", "random_big", "ar_uncond", "ar_nomask", "ar_corner", "ar_tm0", "maskgit", "maskgit_filter"}
ABLATION_ORDER = ["ar_corner", "ar_nomask", "ar_tm0", "ar_uncond", "maskgit", "maskgit_filter"]
ABLATIONS = set(ABLATION_ORDER)


def _boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    bs = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(1)
    return (float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test on paired binary outcomes. Returns (n01, n10, p)."""
    from scipy.stats import binomtest
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n10, n01 + n10, 0.5).pvalue)
    return n01, n10, p


def _per_spec_seed0(B, tier, m, sel="sur"):
    """{spec: success} of the seed-0 record only (ablations decode the seed-0 checkpoint once)."""
    out = {}
    for s, per in B["per_spec"].items():
        if s.startswith(tier + "/") and m in per:
            r = next((r for r in per[m] if r.get("seed", 0) == 0), per[m][0])
            if sel in r:
                out[s] = float(bool(r[sel]["success"]))
    return out


def _per_spec(B, tier, m, sel="sur"):
    """{spec: mean success over generation seeds} for one method/selection in one tier.
    Seeds are averaged *within* a spec: (spec, seed) pairs are not independent."""
    out = {}
    for s, per in B["per_spec"].items():
        if s.startswith(tier + "/") and m in per:
            v = [bool(r[sel]["success"]) for r in per[m] if sel in r]
            if v:
                out[s] = float(np.mean(v))
    return out


def paired_spec_test(a: dict, b: dict, n_boot=5000, seed=0):
    """Paired comparison over specs. Exact sign test on specs where the per-spec success rates
    differ (= exact McNemar when there is one seed) + paired bootstrap 95% CI of the mean difference."""
    from scipy.stats import binomtest
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    p = 1.0 if pos + neg == 0 else float(binomtest(pos, pos + neg, 0.5).pvalue)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, size=(n_boot, len(d))).mean(1) if len(d) else np.array([np.nan])
    return {"n_specs": len(keys), "mean_diff": float(d.mean()) if len(d) else float("nan"),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "ar_better": pos, "other_better": neg, "ties": int(len(d) - pos - neg), "p_sign": p}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (family = all baselines compared with AR in one tier)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); adj[k] = run
    return adj


def fig_benchmark(bench_json, data_dir, out):
    """Per-tier LaTeX table rows (success with 95% CI for each selection protocol, coverage,
    optimism gap, novelty, validity, time) + paired per-spec tests AR vs each baseline + example figure."""
    if not os.path.exists(bench_json):
        return print("skip benchmark")
    B = json.load(open(bench_json))
    if "summary" not in B:
        return print("skip benchmark (no summary yet: run still in progress)")
    ds = _ds(data_dir); f = ds.freqs / 1e9
    os.makedirs("paper/tables", exist_ok=True)
    fmt = lambda c: "--" if c is None else f"{100 * c[0]:.0f} [{100 * c[1]:.0f},{100 * c[2]:.0f}]"   # success in %
    stats = {}
    for tier, S in B["summary"].items():
        lines = []
        for m in METHOD_ORDER:
            if m not in S or not S[m] or m in ABLATIONS:     # ablations: own table on their spec subset
                continue
            r = S[m]; g = lambda sel, key="success": r[sel][key] if sel in r else None
            sel_main = "own" if m == "retrieval" else "sur"
            succ = lambda sel: fmt(tuple(g(sel)) if g(sel) is not None else None)
            lines.append(" & ".join([METHOD_NAMES[m], succ(sel_main), succ("rand"), succ("logp"),
                                     f"{r.get('bands_met', float('nan')):.2f}",
                                     f"{g(sel_main, 'coverage'):.2f}", f"{g(sel_main, 'optimism_gap_db'):+.1f}",
                                     f"{g(sel_main, 'novelty'):.3f}",
                                     f"{r['valid_before_repair']:.2f}" if "valid_before_repair" in r else "--",
                                     f"{r['gen_time_s']:.1f}"]) + "\\\\")
        open(f"paper/tables/bench_{tier}.tex", "w").write("\n".join(lines) + "\n")
        # robustness of verified success (S-3c): strict, +/-30 MHz shift-robust, 0.5 dB tolerance (main selection)
        rob = []
        for m in METHOD_ORDER:
            if m not in S or not S[m]:
                continue
            sm = "own" if m == "retrieval" else "sur"
            if sm not in S[m]:
                continue
            c = lambda key: fmt(tuple(S[m][sm][key])) if key in S[m][sm] else "--"
            rob.append(" & ".join([METHOD_NAMES[m], c("success"), c("success_shift30"), c("success_tol05")]) + "\\\\")
        open(f"paper/tables/bench_robust_{tier}.tex", "w").write("\n".join(rob) + "\n")
        # ablations (run on the app specs and the first n_subset user specs): AR scored on the SAME specs
        ar_ps = _per_spec_seed0(B, tier, "ar")
        abl = []
        for m in ABLATION_ORDER:
            o = _per_spec(B, tier, m)
            keys = sorted(set(o) & set(ar_ps))
            if not keys:
                continue
            ci = lambda v: fmt(_boot([v[k] for k in keys]))
            t = paired_spec_test(ar_ps, o)
            vb = [r.get("valid_before_repair") for s_, per in B["per_spec"].items() if s_.startswith(tier + "/")
                  for r in per.get(m, []) if r.get("valid_before_repair") is not None]
            abl.append(" & ".join([METHOD_NAMES[m], ci(o), ci(ar_ps), f"{100 * (0.0 - t['mean_diff']) + 0.0:+.0f} [{100 * (0.0 - t['ci95'][1]) + 0.0:+.0f},{100 * (0.0 - t['ci95'][0]) + 0.0:+.0f}]".replace("-0 ", "+0 ").replace("[-0,", "[+0,").replace(",-0]", ",+0]"),
                                   f"{t['p_sign']:.3f}", f"{np.mean(vb):.2f}" if vb else "--", str(len(keys))]) + "\\\\")
        open(f"paper/tables/abl_{tier}.tex", "w").write("\n".join(abl) + "\n")
        # AR (sur) vs every other method (sur / own), paired over specs (seeds averaged per spec)
        ar = _per_spec(B, tier, "ar")
        stats[tier] = {"n_specs": S.get("n_specs"), "n_feasible_in_data": S.get("n_feasible_in_data"),
                       "oracle_success": S.get("oracle_success"), "ar_vs": {}}
        for m in METHOD_ORDER:
            if m == "ar" or not ar:
                continue
            other = _per_spec(B, tier, m, "own" if m == "retrieval" else "sur")
            if set(ar) & set(other):
                stats[tier]["ar_vs"][m] = paired_spec_test(ar, other)
        # Holm correction over the budget-matched baselines (ablations and references reported unadjusted)
        fam = {m: v["p_sign"] for m, v in stats[tier]["ar_vs"].items() if m not in REFERENCE_AND_ABLATION}
        for m, pa in holm(fam).items():
            stats[tier]["ar_vs"][m]["p_holm"] = pa
    json.dump(stats, open(os.path.join("results", "bench_stats.json"), "w"), indent=1)
    print("wrote paper/tables/bench_<tier>.tex and results/bench_stats.json")

    # examples: AR verified successes on app / user specs, layout + verified S11 + spec mask
    from models.data import benchmark_specs, user_specs, spec_satisfied
    fq = ds.freqs
    specs = {**{f"app/{k}": v for k, v in benchmark_specs(fq).items()},
             **{f"user/{k}": v for k, v in user_specs(fq, B["settings"].get("n_user_specs", 50)).items()}}
    show = []
    for s, per in B["per_spec"].items():
        if s in specs and "ar" in per:
            r = per["ar"][0]["sur"]
            if r["success"] and "s11_db_top1" in r and spec_satisfied(np.array(r["s11_db_top1"]), specs[s]):   # top-1 itself passes
                show.append((s, np.array(r["tokens"][0], np.uint8), np.array(r["s11_db_top1"])))
    show = show[:4]
    if not show:
        return print("no AR successes with stored curves to plot")
    fig, axs = plt.subplots(2, len(show), figsize=(COL2, 2.8), gridspec_kw={"height_ratios": [1.3, 1]}, squeeze=False,
                            layout="constrained")
    for j, (s, tok, db) in enumerate(show):
        nm = s.split("/", 1)[1]
        pretty = {"WiFi2.4": "Wi-Fi 2.4 GHz", "n78": "5G n78", "WiFi5": "Wi-Fi 5 GHz", "dual_2.4_3.5": "Dual 2.4/3.5 GHz",
                  "wide_3_6": "3\u20136 GHz wideband"}.get(nm, nm.replace("user_", "User spec ").replace(" 0", " ").replace(" 0", " "))
        draw_layout(axs[0, j], ds, tok, pretty)
        ax = axs[1, j]; sp = specs[s]
        for v, c in [(2, "tab:green"), (1, "tab:red")]:
            ax.fill_between(f, -40, 0, where=sp == v, color=c, alpha=0.15, lw=0)
        ax.plot(f, db, lw=0.9); ax.axhline(-10, ls="--", c="k", lw=0.4)
        ax.set_ylim(-35, 0); ax.set_xlabel("Frequency (GHz)")
        if j == 0:
            ax.set_ylabel(r"$|S_{11}|$ (dB)")
    fig.savefig(os.path.join(out, "benchmark_examples.pdf")); plt.close(fig)


def fig_validation(val_json, out):
    """Solver validation: through-line S11 and published-antenna reproductions vs measured bands."""
    if not os.path.exists(val_json):
        return print("skip validation")
    V = json.load(open(val_json))
    # main paper: through-line + reproduced antennas; Kim & Yoon (not reproducible) -> supplement figure
    titles = {"manouare2018": "Manouare et al. 2018", "manouare2017": "Manouare et al. 2017",
              "kim_yoon": "Kim & Yoon 2015 (suppl.)"}
    vlabel = {"as published": "openEMS", "no strip (antenna a)": "openEMS, no strip",
              "variant A": "openEMS, reading A", "variant B": "openEMS, reading B"}
    for fname, targets in (("validation.pdf", ["manouare2018", "manouare2017"]), ("validation_suppl.pdf", ["kim_yoon"])):
        targets = [t for t in targets if isinstance(V.get(t), dict) and "variants" in V[t]]
        if not targets:
            continue
        main_fig = fname == "validation.pdf"
        ncol = len(targets) + (1 if main_fig else 0)
        fig, axs = plt.subplots(1, ncol, figsize=(max(COL1, 0.9 * COL1 * ncol), 2.1), squeeze=False, layout="constrained")
        j0 = 0
        tl = V.get("through_line")
        if main_fig and tl:
            ax = axs[0, 0]; j0 = 1
            ax.plot(tl["freqs_ghz"], tl["s11_db"], lw=0.9, c="tab:blue")
            ax.set_title("CPW through-line", fontsize=7); ax.set_ylim(-50, 0)
            ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel(r"$|S_{11}|$ (dB)")
        for j, t in enumerate(targets, j0):
            ax = axs[0, j]
            for i, (lo, hi) in enumerate(V[t].get("measured", [])):
                ax.axvspan(lo, hi, color="tab:green", alpha=0.15, lw=0, label="measured band" if i == 0 else None)
            for i, (k, v) in enumerate(V[t]["variants"].items()):
                ax.plot(v["freqs_ghz"], v["s11_db"], lw=0.9 if i == 0 else 0.8, c="tab:blue" if i == 0 else "tab:orange",
                        alpha=1.0 if i == 0 else 0.7, label=vlabel.get(k, k))
            for i, (lo, hi) in enumerate(V[t].get("cst", [])):
                ax.plot([lo, hi], [-11, -11], c="k", lw=1.5, label="authors' CST band" if i == 0 else None)
            ax.axhline(-10, ls="--", c="k", lw=0.4); ax.set_ylim(-40, 0); ax.set_xlim(1.5, 7.0)
            ax.set_title(titles.get(t, t), fontsize=7); ax.set_xlabel("Frequency (GHz)")
            if j == 0:
                ax.set_ylabel(r"$|S_{11}|$ (dB)")
            ax.legend(fontsize=5, loc="lower left", frameon=False)
        pass  # constrained layout set at creation
        fig.savefig(os.path.join(out, fname)); plt.close(fig)


def fig_patterns(post_json, out):
    """E-/H-plane directivity cuts of four verified application-tier AR designs (PEC, loss matched per frequency).
    Board in the x-y plane, monopole axis along y: H-plane = x-z (phi 0/180), E-plane = y-z (phi 90/270)."""
    if not os.path.exists(post_json):
        return print("skip patterns")
    P = json.load(open(post_json))
    want = [("app/WiFi2.4", "Wi-Fi 2.4 GHz design"), ("app/n78", "5G n78 design"),
            ("app/WiFi5", "Wi-Fi 5 GHz design"), ("app/wide_3_6", "3--6 GHz wideband design")]
    panels = []
    for name, lab in want:
        rec = P.get(name, {}); ff = {}
        for k, v in rec.get("runs", {}).items():
            if k.startswith("pec_ff@") and v.get("farfield"):
                ff.update({float(fr): x for fr, x in v["farfield"].items() if "D_dBi" in x})
        if ff:
            fr = sorted(ff)[0]; panels.append((lab.replace("--", "\u2013"), fr, ff[fr]))
    if not panels:
        return print("skip patterns (no stored cuts)")
    fig, axs = plt.subplots(1, len(panels), figsize=(COL2, 2.25), subplot_kw={"projection": "polar"},
                            squeeze=False, layout="constrained")
    for j, (lab, fr, v) in enumerate(panels):
        th = np.radians(v["theta_deg"]); ph = np.array(v["phi_deg"]); D = np.array(v["D_dBi"])
        ax = axs[0, j]
        for (p0, p1), ll, c in (((0, 180), "H-plane ($xz$)", "tab:blue"), ((90, 270), "E-plane ($yz$)", "tab:orange")):
            i0, i1 = int(np.argmin(np.abs(ph - p0))), int(np.argmin(np.abs(ph - p1)))
            ang = np.concatenate([th, 2 * np.pi - th[::-1]]); r = np.concatenate([D[:, i0], D[::-1, i1]])
            ax.plot(ang, np.maximum(r, -30), lw=0.9, c=c, label=ll)
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.set_rlim(-30, 5); ax.set_rticks([-20, -10, 0]); ax.set_rlabel_position(112.5)
        ax.set_thetagrids(range(0, 360, 45)); ax.tick_params(labelsize=5, pad=1)
        ax.set_title(f"{lab}\n{fr/1e9:.2f} GHz", fontsize=6.5, pad=6)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=6, frameon=False)
    fig.savefig(os.path.join(out, "patterns.pdf")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--bench", default="results/bench/benchmark.json")
    ap.add_argument("--al", default="data/al")
    ap.add_argument("--val", default="results/validation_z/validation.json")
    ap.add_argument("--post", default="results/post/postanalysis.json")
    ap.add_argument("--out", default="paper/figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs("results", exist_ok=True)
    ds = _ds(a.data)
    fig_geometry(ds, a.out)
    fig_dataset(a.data, a.out)
    fig_surrogate_lc(a.runs, a.out)
    fig_active_learning(a.al, a.out)
    fig_benchmark(a.bench, a.data, a.out)
    fig_validation(a.val, a.out)
    fig_patterns(a.post, a.out)


if __name__ == "__main__":
    main()
