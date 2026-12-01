"""Compute every \\R{key} number in paper/main.tex from the result files and write paper/results_macros.tex.

Run after the pipeline (and again whenever a result changes):
    python scripts/fill_results.py            # writes paper/results_macros.tex + results/fill_report.txt
Keys that cannot be computed (missing file / run) are left undefined, so LaTeX shows them in red as [key].
Each group is wrapped in try/except: one missing result never blocks the others.
"""
from __future__ import annotations

import json
import os
import re
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

ROOT = os.environ.get("FILL_ROOT", os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
V: dict[str, str] = {}
LOGS: list[str] = []
MAIN_BASELINES = ["maskgit_exact", "cvae", "tandem", "ga", "bpso", "random_rank", "uniform_valid"]   # budget-matched
OPTIMISERS = ["ga", "bpso", "tandem"]


def J(p):
    return json.load(open(p))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def f(x, d=2):
    return f"{x:.{d}f}"


def pfmt(p):
    """p-value for use inside $...$: 0.034, or 3\\times10^{-5} below 0.001."""
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.0e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def group(name):
    def deco(fn):
        try:
            fn(); LOGS.append(f"[ok  ] {name}")
        except Exception as e:  # noqa: BLE001
            LOGS.append(f"[skip] {name}: {type(e).__name__}: {e}")
            if os.environ.get("FILL_DEBUG"):
                traceback.print_exc()
        return fn
    return deco


# ------------------------------------------------------------------ dataset
@group("dataset")
def _():
    d = np.load("data/v1/dataset.npz", allow_pickle=True)
    db, fr = d["s11_db"], d["freqs"]
    m = db < -10
    edges = np.diff(np.concatenate([np.zeros((len(m), 1), bool), m], 1).astype(int), axis=1) == 1
    nb = edges.sum(1)
    V["N"] = f"{len(db):,}".replace(",", "{,}")
    V["n_converged"] = f"{int(np.sum(d['converged'])):,}".replace(",", "{,}") if "converged" in d else None
    V["frac_resonant"] = pct(m.any(1).mean())
    V["frac_multiband"] = pct((nb >= 2).mean())
    V["frac_match_2g"] = pct(m[:, int(np.argmin(np.abs(fr - 2e9)))].mean())
    V["frac_match_5g"] = pct(m[:, int(np.argmin(np.abs(fr - 5e9)))].mean())
    if "runtime_s" in d:
        V["data_hours"] = f(float(np.sum(d["runtime_s"])) / 3600 / 3, 1)      # 3 concurrent runs -> wall-clock
        V["data_sec"] = f(float(np.median(d["runtime_s"])), 1)
    # near-duplicates under a RANDOM 80/10/10 split: test designs within 2 pixel flips of a training design
    t = d["tokens"].astype(np.uint8)
    perm = np.random.default_rng(0).permutation(len(t)); ntr = int(0.8 * len(t)); nva = int(0.1 * len(t))
    tr, te = np.packbits(t[perm[:ntr]], 1), np.packbits(t[perm[ntr + nva:]], 1)
    pop = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    close = 0
    for i in range(0, len(te), 64):
        x = te[i:i + 64, None, :] ^ tr[None]
        close += int((pop[x].sum(-1, dtype=np.int32).min(1) <= 2).sum())
    V["near_dup_random_pct"] = pct(close / len(te), 0)


# ------------------------------------------------------------------ surrogates
@group("surrogates")
def _():
    for arch, key in (("cnn", "sur_cnn"), ("tf", "sur_tf")):
        p = f"runs/{key}/test_metrics.json"
        if not os.path.exists(p):
            continue
        r = J(p)
        for tag, sub in (("1", "single"), ("5", "ensemble")):
            V[f"{arch}{tag}_mae"] = f(r[sub]["mae_db"]); V[f"{arch}{tag}_iou"] = f(r[sub]["band_iou"])
            V[f"{arch}{tag}_acc"] = f(r[sub]["match_bin_acc"])
        V[f"{arch}5_rho"] = f(r["unc_err_spearman"])
    r = J("runs/sur_cnn/test_metrics.json")["single"]
    V["id_mae"], V["id_iou"] = f(r["mae_db"]), f(r["band_iou"])
    V["lc_mae_full"], V["lc_iou_full"] = f(r["mae_db"]), f(r["band_iou"])


@group("surrogate OOD")
def _():
    r = J("runs/sur_cnn_ood/test_metrics.json")["single"]
    V["ood_mae"], V["ood_iou"] = f(r["mae_db"]), f(r["band_iou"])


@group("learning curve")
def _():
    r = J("runs/sur_cnn_n1000/test_metrics.json")["single"]
    V["lc_mae_first"], V["lc_iou_first"] = f(r["mae_db"]), f(r["band_iou"])


# ------------------------------------------------------------------ analysis_extra (surrogate-only)
@group("analysis_extra")
def _():
    A = J("results/post/analysis_extra.json")
    g0 = A["tuned_guidance"]; V["tuned_gamma"] = f"{g0:g}"
    R = A["runs"]
    full = R["ar_s0"]
    V["ar_params_M"] = f(full["n_params_M"], 1); V["ar_nll"] = f(full["test_nll_per_token"], 3)
    for g in ("0", "1", "2", "3", "5"):
        s = full["sweep"].get(g)
        if s:
            V[f"guid_{g}_succ"] = f(s["pred_success_frac"]); V[f"guid_{g}_div"] = f(s["diversity_pred_success"])
            V[f"guid_{g}_uniq"] = f(s["unique_frac"])
    V["ar_pred"] = f(full["sweep"][f"{g0:g}"]["pred_success_frac"])
    st = full["sweep"][f"{g0:g}"]
    V["guid_t_succ"], V["guid_t_div"], V["guid_t_uniq"] = f(st["pred_success_frac"]), f(st["diversity_pred_success"]), f(st["unique_frac"])
    tv = full.get("tm0_validity")
    if tv:
        V["tm0_valid_corner"], V["tm0_valid_none"] = pct(tv["corner"]), pct(tv["none"])
    for run, k in (("ar_small", "arsmall"), ("ar_n3000", "arn3000")):
        if run in R:
            V[f"{k}_nll"] = f(R[run]["test_nll_per_token"], 3)
            V[f"{k}_pred"] = f(list(R[run]["sweep"].values())[0]["pred_success_frac"])
            if k == "arsmall":
                V["arsmall_params"] = f(R[run]["n_params_M"], 1)
    ph = full.get("physics")
    if ph:
        V["phys_n"] = str(ph["n_designs"]); V["phys_rho"] = f(ph["spearman_flo_vs_L"])
        V["phys_p"] = pfmt(ph["p"])
        L = ph["L_mm_by_flo_tercile"]
        V["phys_L1"], V["phys_L2"], V["phys_L3"] = (f(x, 0) for x in L)
        V["phys_ratio"] = f(ph["median_ratio_fqw_over_flo"])
        for tag, key in (("spec", "filtered_ar"), ("unf", "unfiltered_ar"), ("ctrl", "uniform_valid_filtered")):
            r_ = (ph.get("spec_level") or {}).get(key)
            if r_:
                V[f"phys_rho_{tag}"], V[f"phys_p_{tag}"] = f(r_["rho"]), pfmt(r_["p"])
                V[f"phys_nspec_{tag}"] = str(r_["n_specs"])


# ------------------------------------------------------------------ benchmark
@group("benchmark")
def _():
    import make_figures as MF
    B = J("results/bench/benchmark.json"); S = B["summary"]; U = S["user"]
    def succ(m, sel=None, tier=U):
        sel = sel or ("own" if m == "retrieval" else "sur")
        return tier[m][sel]["success"]
    a = succ("ar")
    V["ar_succ_user"] = pct(a[0]); V["ar_succ_user_ci"] = f"[{pct(a[1])}, {pct(a[2])}]"
    best = max((m for m in MAIN_BASELINES if m in U and U[m]), key=lambda m: succ(m)[0])
    V["best_succ_user"] = pct(succ(best)[0])
    V["best_method"] = MF.METHOD_NAMES[best]
    V["ar_nsucc_user"] = f(U["ar"]["n_verified_successes"])
    if "retrieval" in U and U["retrieval"]:
        V["retrieval_succ_user"] = pct(succ("retrieval")[0]); V["retrieval_novelty"] = f(U["retrieval"]["own"]["novelty"], 3)
    if "random_big" in U and U["random_big"]:
        V["randbig_succ_user"] = pct(succ("random_big")[0])
    if "rand" in U["ar"]:
        V["ar_rand_succ_user"] = pct(U["ar"]["rand"]["success"][0])
    if "logp" in U["ar"]:
        V["ar_logp_succ_user"] = pct(U["ar"]["logp"]["success"][0])
    V["ar_gap"] = f"{U['ar']['sur']['optimism_gap_db']:+.1f}"
    gaps = [U[m]["sur"]["optimism_gap_db"] for m in OPTIMISERS if m in U and U[m]]
    if gaps:
        V["opt_gap_min"], V["opt_gap_max"] = f"{min(gaps):+.1f}", f"{max(gaps):+.1f}"
    V["ar_div_verified"] = f(U["ar"].get("diversity_verified_common", float("nan")), 3)   # specs where every method has >=2
    V["n_div_common"] = str(U.get("n_specs_diversity_common", 0))
    V["ar_novelty"] = f(U["ar"]["sur"]["novelty"], 3)
    # success of each independently trained AR model (seed i record), user tier
    rates = []
    for i in range(3):
        v = [bool(r["sur"]["success"]) for s_, per in B["per_spec"].items() if s_.startswith("user/")
             for r in per.get("ar", []) if r.get("seed") == i and "sur" in r]
        if v:
            rates.append(pct(np.mean(v)))
    if rates:
        V["ar_succ_user_models"] = ", ".join(rates[:-1]) + (" and " if len(rates) > 1 else "") + rates[-1]
    for m, k in (("ar_corner", "corner"), ("ar_nomask", "nomask")):
        if m in U and U[m]:
            V[f"valid_{k}_pct"] = pct(U[m]["valid_before_repair"]); V[f"edit_{k}"] = f(U[m]["repair_edit"], 1)
    def surv(m):
        r = U[m]["own" if m == "retrieval" else "sur"]
        return pct(r["success_shift30"][0] / r["success"][0], 0) if r["success"][0] > 0 else "--"
    V["ar_shift_survive_pct"] = surv("ar"); V["best_shift_survive_pct"] = surv(best)
    def ps_key(m, key):
        out = {}
        for s_, per in B["per_spec"].items():
            if s_.startswith("user/") and m in per:
                v = [bool(r["sur"].get(key, False)) for r in per[m] if "sur" in r]
                if v:
                    out[s_] = float(np.mean(v))
        return out
    ts = MF.paired_spec_test(ps_key("ar", "success_shift30"), ps_key(best, "success_shift30"))
    V["p_shift_best"] = pfmt(ts["p_sign"]); V["diff_shift_best"] = f"{100 * ts['mean_diff']:+.1f}"
    # paired tests: AR vs best baseline (Holm within the budget-matched family), recomputed here
    ar_ps = MF._per_spec(B, "user", "ar")
    fam = {m: MF.paired_spec_test(ar_ps, MF._per_spec(B, "user", m))["p_sign"] for m in MAIN_BASELINES if m in U and U[m]}
    t = MF.paired_spec_test(ar_ps, MF._per_spec(B, "user", best))
    V["ar_wins"], V["ar_losses"], V["ar_ties"] = str(t["ar_better"]), str(t["other_better"]), str(t["ties"])
    ph = MF.holm(fam)[best]
    V["p_holm_best"] = pfmt(ph)
    V["diff_best"] = f"{100 * t['mean_diff']:+.1f}"
    V["diff_best_lo"], V["diff_best_hi"] = [("0.0" if abs(x) < 0.05 else f"{x:+.1f}") for x in (100 * t['ci95'][0], 100 * t['ci95'][1])]
    # ablations: paired on the specs each variant ran on (user tier, as in Table abl)
    ar0 = MF._per_spec_seed0(B, "user", "ar")          # ablations decode the seed-0 checkpoint once: pair with it
    for m, k in (("ar_corner", "corner"), ("ar_nomask", "nomask"), ("ar_tm0", "tm0")):
        o = MF._per_spec_seed0(B, "user", m)
        if o:
            tt = MF.paired_spec_test(ar0, o)
            V[f"abl_{k}_d"] = f"{-100 * tt['mean_diff'] + 0.0:+.1f}"; V[f"abl_{k}_p"] = pfmt(tt["p_sign"])
    o = MF._per_spec_seed0(B, "user", "ar_uncond")
    if o:
        ks = sorted(set(o) & set(ar0))
        V["uncond_succ"] = pct(np.mean([o[s] for s in ks])); V["ar_succ_subset"] = pct(np.mean([ar0[s] for s in ks]))
    for m, k in (("maskgit", "mg_proj_succ"), ("maskgit_filter", "mg_filter_succ")):
        o = MF._per_spec(B, "user", m)
        if o:
            V[k] = pct(np.mean(list(o.values())))
    if "maskgit_filter" in U and U["maskgit_filter"]:
        V["mg_filter_valid"] = pct(U["maskgit_filter"]["valid_before_repair"])
    if "maskgit_exact" in U and U["maskgit_exact"]:
        V["mgexact_time"] = f(U["maskgit_exact"]["gen_time_s"], 1)
    V["ar_time"] = f(U["ar"]["gen_time_s"], 1)
    # application / held-out tiers
    if "app" in S:
        app_ps = MF._per_spec(B, "app", "ar")
        met = [s for s, v in app_ps.items() if v >= 0.5]               # met by the majority of trained models
        V["app_met_ar"] = str(len(met))
        V["app_open_met"] = str(sum(B["feasibility"][s] == 0 for s in met))
    if "heldout" in S:
        V["ar_succ_heldout"] = pct(S["heldout"]["ar"]["sur"]["success"][0])
        if "oracle_success" in S["heldout"]:
            V["oracle_heldout"] = pct(S["heldout"]["oracle_success"])
    # verification count: unique designs verified (selections of all methods + oracle sources)
    seen = set()
    for per in B["per_spec"].values():
        for recs in per.values():
            for r in recs:
                for sel in ("sur", "rand", "logp", "pmi", "own"):
                    for tok in r.get(sel, {}).get("tokens", []):
                        seen.add(bytes(tok))
    V["n_verif"] = f"{len(seen) + len(B.get('oracle', {})):,}".replace(",", "{,}")


# ------------------------------------------------------------------ calibration (AUROC)
@group("calibration")
def _():
    C = J("results/calibration/calibration.json")
    a = C["auroc_within_spec_rank"] if C.get("auroc_within_spec_rank") else C["auroc_pooled"]
    V["auroc_logp"], V["auroc_pmi"] = f(a["logp"]), f(a["pmi"])


# ------------------------------------------------------------------ post-analysis (far field, MC, loss)
@group("postanalysis")
def _():
    P = J("results/post/postanalysis.json")
    V["post_n"] = str(len(P))
    eff, effc, gain, mc, loss, slot = [], [], [], [], [], []
    for rec in P.values():
        for k, v in rec["runs"].items():
            if k.startswith("pec_ff@") and v.get("farfield"):
                for ff in v["farfield"].values():
                    eff.append(ff["rad_eff"])
                    if ff.get("realized_gain_dBi") is not None:
                        gain.append(ff["realized_gain_dBi"])
            if k.startswith("copper_ff@") and v.get("farfield"):
                effc += [ff["rad_eff"] for ff in v["farfield"].values()]
        mc.append(rec.get("mc_yield", np.nan)); slot.append(rec.get("slot_etch_pass_frac", np.nan))
        if rec.get("loss_matched_spec_met") is not None:
            loss.append(bool(rec["loss_matched_spec_met"]))
    eff = [e for e in eff if np.isfinite(e)]
    if eff:
        V["eff_min"], V["eff_max"], V["eff_med"] = f(min(eff)), f(max(eff)), f(float(np.median(eff)))
    if gain:
        V["gain_min"], V["gain_max"] = f(min(gain), 1), f(max(gain), 1)
    V["mc_yield_med"] = pct(float(np.nanmedian(mc)), 0); V["slot_yield_med"] = pct(float(np.nanmedian(slot)), 0)
    effc = [e for e in effc if np.isfinite(e)]
    if effc:
        V["eff_cu_min"], V["eff_cu_max"], V["eff_cu_med"] = f(min(effc)), f(max(effc)), f(float(np.median(effc)))
    if loss:
        V["loss_survive"] = str(sum(loss)); V["loss_survive_pct"] = pct(np.mean(loss), 0)


# ------------------------------------------------------------------ compute budget from the pipeline log
@group("timings")
def _():
    mins = {}
    for line in open("logs/pipeline.log"):
        mm = re.search(r"\[ok  \] (\S+?)(?: \(resumed\))? \((\d+) min\)", line)
        if mm:
            mins[os.path.basename(mm.group(1))] = int(mm.group(2))
        mt = re.search(r"\[ok  \] tune (\w+) \((\d+) min\)", line)
        if mt:
            mins[f"tune_{mt.group(1)}"] = int(mt.group(2))
    h = lambda keys: f(sum(mins.get(k, 0) for k in keys) / 60, 1)
    V["sur_hours"] = h(["sur_cnn", "sur_tf"]); V["ar_hours"] = h(["ar_s0", "ar_s1", "ar_s2"])
    V["mg_hours"] = h(["maskgit"]); V["tune_hours"] = h([k for k in mins if k.startswith("tune_")])
    if "benchmark" in mins:
        V["verif_hours"] = h(["benchmark"])


def main():
    tex = open("paper/main.tex").read()
    keys = sorted(set(re.findall(r"\\R\{([^}]+)\}", tex)))
    vals = {k: v for k, v in V.items() if v is not None}
    lines = ["% AUTO-GENERATED by scripts/fill_results.py; do not edit by hand"]
    lines += [f"\\defres{{{k}}}{{{vals[k]}}}" for k in keys if k in vals]
    open("paper/results_macros.tex", "w").write("\n".join(lines) + "\n")
    missing = [k for k in keys if k not in vals]
    rep = "\n".join(LOGS) + f"\n\nfilled {len(keys) - len(missing)}/{len(keys)} keys\nmissing: {' '.join(missing)}\n"
    os.makedirs("results", exist_ok=True)
    open("results/fill_report.txt", "w").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
