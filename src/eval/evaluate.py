"""End-to-end inverse-design benchmark with full-wave verification.

For every spec, method and generation seed:
  1. generate N candidates (projected to the valid set, de-duplicated)
  2. score them with the surrogate ensemble (predicted spec violation)
  3. verify with openEMS at the *verification* mesh (lambda/40, plus a 10 MHz post-processing grid):
       * ``sur``  - the surrogate-ranked top-k             (the deployable pipeline)
       * ``rand`` - k candidates chosen uniformly at random (the generator alone, no surrogate)
       * ``logp`` - AR only: top-k by model log-probability (no surrogate at all)

Spec tiers (reported separately, never averaged together):
  * ``app``     - application specs (WiFi, n78, multi-band, wideband, notch)
  * ``heldout`` - bands achieved by group-split *test* designs (in-distribution recall; known
                  feasible; the source design re-simulated at the verification mesh = oracle)
  * ``user``    - random user-style band specs not derived from any design

Also recorded: surrogate optimism gap (verified - predicted violation; > 0 = over-optimistic), validity before
projection and projection edit distance (generative methods), diversity (NaN if <2 designs)
and novelty vs the training set, dataset feasibility of each spec, wall-clock time.

    python -m eval.evaluate --data data/v1 --sur runs/sur_cnn --ar runs/ar --out results/bench
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from cpwgen.pool import RecyclingPool

import numpy as np
import torch

from cpwgen.geometry import DesignSpace, is_valid, repair
from cpwgen.simulate import SimSettings, simulate, s11_db
from models.data import (load_dataset, benchmark_spec_defs, user_spec_defs, band_spec, band_success,
                         spec_from_s11_db, spec_satisfied, spec_coverage, spec_violation, spec_feasibility,
                         split_hash, DONT_CARE, MUST_MATCH)
from models.train_surrogate import Ensemble
from models.train_surrogate import device, load_ensemble
from models.train_ar import load_ar
from models import baselines as B

C0 = 299_792_458.0
GENERATIVE = {"ar", "ar_corner", "ar_nomask", "ar_uncond", "ar_tm0", "maskgit", "maskgit_filter", "maskgit_exact", "cvae", "tandem"}
AR_MODES = {"ar": "exact", "ar_corner": "corner", "ar_nomask": "none", "ar_uncond": "exact",
            "ar_tm0": "exact"}   # ar_tm0: separate checkpoint trained WITHOUT the mask, decoded with it (A1)


def verify_settings(ds):
    lam = C0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    # finer mesh than the dataset (lambda/30, g3, s6) and a 50 mm air margin (solver_diagnostics B:
    # 50 vs 75 mm differ by 0.04 dB MAE; 25 vs 75 mm by 0.10 dB)
    return SimSettings(res_board=lam / 40, gap_cells=4, sub_cells=8, fine_df=10e6, margin=50.0, z_refine=3, max_ts=200000)


def _sim(args):
    ds_dict, tokens, st = args
    ds = DesignSpace(**ds_dict)
    r = simulate(ds, tokens, st)
    return s11_db(r["s11"]), s11_db(r["s11_fine"])


def spec_to_grid(spec, f_coarse, f_fine):
    """Map a coarse-grid spec onto a fine grid (nearest coarse bin). Used ONLY for held-out specs,
    which are themselves defined on the coarse dataset grid; band-defined specs (app, user) are
    rasterised exactly on each grid with band_spec."""
    j = np.abs(f_fine[:, None] - f_coarse[None]).argmin(1)
    return spec[j]


def _fshift(x: np.ndarray, k: int) -> np.ndarray:
    """Shift curves along frequency by k bins (k>0: towards higher f), edge-padded (no wrap-around)."""
    if k > 0:
        return np.concatenate([np.repeat(x[:, :1], k, 1), x[:, :-k]], 1)
    k = -k
    return np.concatenate([x[:, k:], np.repeat(x[:, -1:], k, 1)], 1)


def diversity(tokens: np.ndarray) -> float:
    """Mean pairwise normalised Hamming distance; NaN if fewer than two designs."""
    if len(tokens) < 2:
        return float("nan")
    t = tokens.astype(np.int8)
    d = (t[:, None, :] != t[None, :, :]).mean(-1)
    return float(d[np.triu_indices(len(t), 1)].mean())


def novelty(tokens: np.ndarray, train_tokens: np.ndarray) -> float:
    """Mean normalised Hamming distance to the nearest training design."""
    if len(tokens) == 0:
        return float("nan")
    tt = torch.as_tensor(train_tokens, dtype=torch.float32)
    q = torch.as_tensor(tokens, dtype=torch.float32)
    return float((torch.cdist(q, tt, p=1) / tokens.shape[1]).min(1).values.mean())


def _ar_model(ctx, method, seed):
    """AR checkpoint for a method; with --ar_seed_dirs, method 'ar' at sampling seed i uses training seed i."""
    if method == "ar_tm0":
        return ctx["ar_tm0"]
    if method == "ar" and ctx.get("ar_by_seed"):
        return ctx["ar_by_seed"][seed % len(ctx["ar_by_seed"])]
    return ctx["ar"]


def generate(method, ds, spec, n, ctx, seed):
    """Return dict(cand (m,T) uint8 valid+unique, logp (m,) or None, valid0, edit, repair_fail, secs)."""
    t0 = time.time(); logp = None; filt_valid0 = None; mask_diag = None
    torch.manual_seed(seed); np.random.seed(seed)
    if method in AR_MODES:
        m = _ar_model(ctx, method, seed); m.mask_mode = AR_MODES[method]
        if method == "ar_uncond":       # ML-8: is conditioning needed? unconditional AR + surrogate ranking
            raw, _ = m.sample(torch.zeros(len(spec), dtype=torch.long), n, temperature=ctx["temp"], guidance=1.0)
        else:
            raw, _ = m.sample(torch.as_tensor(spec), n, temperature=ctx["temp"], guidance=ctx["cfg"])
        if AR_MODES[method] == "exact" and getattr(m, "last_stats", None) is not None:
            st = m.last_stats; lw = st["log_w"].detach().cpu().double()   # MPS has no float64
            w = torch.exp(lw - lw.max())                       # SIR weights towards p(x | V), self-normalised
            mask_diag = {"removed_mean": float(st["mask_removed_mean"].mean()),
                         "removed_max": float(st["mask_removed_max"].max()),
                         "sir_ess_frac": float(w.sum() ** 2 / (w ** 2).sum() / len(w))}
            m.last_stats = None
        m.mask_mode = m.default_mode
        # surrogate-free ranking score: conditional log-likelihood (no guidance / temperature),
        # computed after projection so it scores the designs actually verified (see below)
        raw = raw.cpu().numpy().astype(np.uint8); logp = "ar"
    elif method.startswith("maskgit"):   # ML-7: masked generator, same backbone/CFG; repair | filter | exact
        raw, _ = ctx["maskgit"].sample(torch.as_tensor(spec), n, steps=ctx["mg_steps"], temperature=ctx["mg_temp"],
                                       guidance=ctx["mg_cfg"], exact=(method == "maskgit_exact"))
        raw = raw.cpu().numpy().astype(np.uint8)
        if method == "maskgit_filter":    # rejection: keep only samples that are already valid (no repair)
            ok0 = np.array([is_valid(ds, t)["valid"] for t in raw], bool)
            filt_valid0 = float(ok0.mean())
            raw = raw[ok0] if ok0.any() else raw[:0]
    elif method == "cvae":
        raw = ctx["cvae"].sample(torch.as_tensor(spec).to(ctx["dev"]), n).cpu().numpy().astype(np.uint8)
    elif method == "tandem":       # deterministic net + logit noise for n variants (fair budget)
        raw = B.tandem_generate(ds, ctx["tandem"], spec, ctx["dev"], n=n, noise=ctx["tandem_noise"], seed=seed)
    elif method == "ga":
        init = B.random_rank(ds, ctx["ga_pop"], seed=20_000 + seed, exclude=ctx["data_keys"])
        raw = B.ga(ds, ctx["ens_opt"], spec, ctx["dev"], pop=ctx["ga_pop"], gens=ctx["ga_gens"], seed=seed, init=init,
                   n_return=n, **ctx["ga_kw"])
    elif method == "bpso":
        init = B.random_rank(ds, ctx["ga_pop"], seed=20_000 + seed, exclude=ctx["data_keys"])
        raw = B.bpso(ds, ctx["ens_opt"], spec, ctx["dev"], pop=ctx["ga_pop"], iters=ctx["ga_gens"], seed=seed,
                     init=init, n_return=n, **ctx["bpso_kw"])
    elif method == "random_rank":
        raw = B.random_rank(ds, n, seed=10_000 + seed, exclude=ctx["data_keys"])
    elif method == "uniform_valid":    # exactly uniform over the valid set (automaton counts)
        from models.automaton import get_automaton
        raw = get_automaton(ds).sample_uniform(n, np.random.default_rng(30_000 + seed))
    elif method == "random_big":       # ML-3: large surrogate budget (n * big_mult calls), pre-ranked by ens_opt
        pool = B.random_rank(ds, n * ctx["big_mult"], seed=40_000 + seed, exclude=ctx["data_keys"])
        sc, _, _ = B.surrogate_score(ctx["ens_opt"], ds, pool, spec, ctx["dev"])
        raw = pool[np.argsort(sc, kind="stable")[:n]]
    elif method == "retrieval":    # ordered by *simulated* violation on the training set
        raw = B.retrieval(ctx["train_tokens"], ctx["train_db"], spec, n)
    else:
        raise ValueError(method)
    secs = time.time() - t0
    if len(raw) == 0:                     # filtering removed everything
        return {"cand": np.zeros((0, ds.n_tokens), np.uint8), "logp": None, "valid0": filt_valid0,
                "edit": 0.0, "repair_fail": 0.0, "secs": secs}
    valid0 = filt_valid0 if method == "maskgit_filter" else float(np.mean([is_valid(ds, t)["valid"] for t in raw]))
    rng = np.random.default_rng(seed)
    rep = [repair(ds, t, rng) for t in raw]
    edit = float(np.mean([int((a != b).sum()) for a, b in zip(raw, rep)]))
    ok = [is_valid(ds, t)["valid"] for t in rep]
    keep, seen = [], set()
    for i, t in enumerate(rep):                       # unique, valid, order-preserving
        if ok[i] and t.tobytes() not in seen:
            seen.add(t.tobytes()); keep.append(i)
    keep = np.array(keep, int)
    cand = np.stack(rep)[keep]
    if logp == "ar":
        m = _ar_model(ctx, method, seed)
        t = torch.as_tensor(cand, dtype=torch.long, device=ctx["dev"])
        sp = torch.as_tensor(spec, device=ctx["dev"])[None].expand(len(cand), -1)
        masked = m.auto is not None
        lc = m.log_likelihood(t, sp, masked=masked).cpu().numpy()
        lu = m.log_likelihood(t, torch.zeros_like(sp), masked=masked).cpu().numpy()
        logp = {"logp": lc, "pmi": lc - lu}
        keep = np.arange(len(cand))
    return {"cand": cand, "logp": logp, "valid0": valid0, "mask_diag": mask_diag,
            "edit": edit, "repair_fail": float(1 - np.mean(ok)), "secs": secs}


class SimCache:
    """Verification sims keyed by design, shared across methods/selections/seeds."""

    def __init__(self, ds, st, workers):
        self.ds, self.st, self.workers, self.c = ds, st, workers, {}

    def __call__(self, toks):
        todo = list({t.tobytes(): t for t in toks if t.tobytes() not in self.c}.values())
        if todo:
            with RecyclingPool(self.workers) as ex:
                for t, r in zip(todo, ex.map(_sim, [(self.ds.to_dict(), t, self.st) for t in todo])):
                    self.c[t.tobytes()] = r
        return (np.stack([self.c[t.tobytes()][0] for t in toks]), np.stack([self.c[t.tobytes()][1] for t in toks]))


def _dump_atomic(obj, path):
    """Write JSON via a temp file + rename, so a crash never leaves a truncated results file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def run(a):
    dev = device()
    D = load_dataset(a.data, mode=a.split)
    ds = D["ds"]; f = D["freqs"]
    tr = D["idx"]["train"]
    seeds = [int(s) for s in a.seeds.split(",")]
    ctx = {"dev": dev, "train_tokens": D["tokens"][tr].astype(np.uint8), "train_db": D["s11_db"][tr],
           "cfg": a.cfg, "temp": a.temp, "ga_pop": a.ga_pop, "ga_gens": a.ga_gens,
           "tandem_noise": a.tandem_noise, "big_mult": a.big_mult,
           "data_keys": {t.astype(np.uint8).tobytes() for t in D["tokens"]}}
    # Two-surrogate protocol: optimisers (GA fitness, tandem training) use ens_opt; the top-k
    # selection uses ens (ens_sel), so no method is ranked by the model it was optimised against.
    ctx["ens"] = load_ensemble(a.sur, D, dev)
    if a.sur_opt:
        ctx["ens_opt"] = load_ensemble(a.sur_opt, D, dev)
    elif len(ctx["ens"].members) >= 2:
        M = len(ctx["ens"].members); h = M // 2
        ctx["ens_opt"] = Ensemble(list(ctx["ens"].members[:h]), ctx["ens"].arch)
        ctx["ens"] = Ensemble(list(ctx["ens"].members[h:]), ctx["ens"].arch)
        print(f"two-surrogate protocol: {h} members for optimisers, {M - h} for selection")
    else:
        ctx["ens_opt"] = ctx["ens"]; print("WARNING: single-member ensemble, optimiser = selector")
    for run_dir in [a.sur, a.sur_opt, a.ar, a.maskgit]:          # all models must share the evaluation split
        cfgp = os.path.join(run_dir, "config.json") if run_dir else None
        if cfgp and os.path.exists(cfgp):
            h_run = json.load(open(cfgp)).get("split_hash")
            if h_run and h_run != D["split_hash"] and not a.allow_split_mismatch:
                raise SystemExit(f"split mismatch: {run_dir} trained on {h_run}, evaluating on {D['split_hash']}")
    methods = a.methods.split(",")
    if a.ar_tm0 and "ar_tm0" not in methods:
        methods.append("ar_tm0")
    if "ar_tm0" in methods and not a.ar_tm0:
        print("ar_tm0 requested without --ar_tm0; dropped"); methods.remove("ar_tm0")
    tuned = {}                                    # frozen validation-tuned settings (scripts/tune.py, P-4)
    if a.tuned_dir:
        for mth in ["ar", "maskgit", "ga", "bpso", "tandem"]:
            fp = os.path.join(a.tuned_dir, f"{mth}.json")
            if os.path.exists(fp):
                tj = json.load(open(fp))
                if tj.get("split_hash") not in (None, D["split_hash"]) and not a.allow_split_mismatch:
                    raise SystemExit(f"tuning {fp} used a different split")
                tuned[mth] = tj["best"]
        print("tuned settings:", {k: {kk: v for kk, v in b.items() if kk in
                                      ("guidance", "temp", "steps", "p_mut", "elite", "w", "vmax", "noise")}
                                  for k, b in tuned.items()})
    ctx["ga_kw"] = {k: tuned["ga"][k] for k in ("p_mut", "elite")} if "ga" in tuned else {}
    ctx["bpso_kw"] = {k: tuned["bpso"][k] for k in ("w", "vmax")} if "bpso" in tuned else {}
    if "tandem" in tuned:
        ctx["tandem_noise"] = tuned["tandem"]["noise"]
    if any(m.startswith("ar") for m in methods):
        ctx["ar"] = load_ar(a.ar, ds, dev)
        if "ar" in tuned:
            ctx["cfg"], ctx["temp"] = tuned["ar"]["guidance"], tuned["ar"]["temp"]
        print(f"ar: cfg {ctx['cfg']} T {ctx['temp']}")
    if a.ar_seed_dirs:                # training-seed variance: sampling seed i -> checkpoint i
        ctx["ar_by_seed"] = [load_ar(d_, ds, dev) for d_ in a.ar_seed_dirs.split(",")]
        print("ar seeds from", a.ar_seed_dirs)
    if "ar_tm0" in methods:           # A1 ablation: same settings as ar, model trained without the mask
        ctx["ar_tm0"] = load_ar(a.ar_tm0, ds, dev)
    if any(m.startswith("maskgit") for m in methods):
        ctx["maskgit"] = load_ar(a.maskgit, ds, dev)
        ctx["mg_steps"], ctx["mg_cfg"], ctx["mg_temp"] = a.mg_steps, a.cfg, a.temp
        if "maskgit" in tuned:
            b = tuned["maskgit"]; ctx["mg_steps"], ctx["mg_cfg"], ctx["mg_temp"] = b["steps"], b["guidance"], b["temp"]
        print(f"maskgit: steps {ctx['mg_steps']} cfg {ctx['mg_cfg']} T {ctx['mg_temp']}")
    if "cvae" in methods:
        ctx["cvae"] = B.train_cvae(ds, D, dev, epochs=a.cvae_epochs)
    if "tandem" in methods:
        assert ctx["ens"].arch == "cnn", "tandem needs a differentiable (CNN) surrogate"
        ctx["tandem"] = B.train_tandem(ds, D, ctx["ens_opt"].members[0], dev, epochs=a.tandem_epochs)

    vst = verify_settings(ds)
    sims = SimCache(ds, vst, a.workers)
    f_fine = np.arange(ds.f_min, ds.f_max + vst.fine_df / 2, vst.fine_df)

    # ---- spec suite: coarse (conditioning / surrogate) and fine (verification) versions
    defs = {**{f"app/{k}": v for k, v in benchmark_spec_defs().items()},
            **{f"user/{k}": v for k, v in user_spec_defs(a.n_user_specs).items()}}
    specs = {k: band_spec(f, b, u, cover=True) for k, (b, u) in defs.items() if k.startswith("app/")}
    specs_f = {k: band_spec(f_fine, b, u) for k, (b, u) in defs.items()}
    te = D["idx"]["test"]; rng = np.random.default_rng(0); oracle_src = {}
    for j in rng.permutation(te):
        if sum(k.startswith("heldout/") for k in specs) >= a.n_test_specs:
            break
        full = spec_from_s11_db(D["s11_db"][j])
        if (full == MUST_MATCH).sum() == 0:
            continue
        sp = np.full_like(full, DONT_CARE); sp[full == MUST_MATCH] = MUST_MATCH
        specs[f"heldout/{j}"] = sp; oracle_src[f"heldout/{j}"] = D["tokens"][j].astype(np.uint8)
        specs_f[f"heldout/{j}"] = spec_to_grid(sp, f, f_fine)
    specs.update({k: band_spec(f, b, u, cover=True) for k, (b, u) in defs.items() if k.startswith("user/")})
    feas = spec_feasibility(D["s11_db"], specs)

    # oracle: re-simulate held-out source designs at the verification mesh
    oracle = {}
    if oracle_src:
        names = list(oracle_src)
        c_db, f_db = sims(np.stack([oracle_src[k] for k in names]))
        for i, k in enumerate(names):
            oracle[k] = {"coarse": bool(spec_satisfied(c_db[i], specs[k])),
                         "fine": bool(spec_satisfied(f_db[i], specs_f[k]))}

    os.makedirs(a.out, exist_ok=True)
    out = {"settings": vars(a), "effective": {k: ctx.get(k) for k in ["cfg", "temp", "mg_steps", "mg_cfg", "mg_temp", "ga_kw", "bpso_kw", "tandem_noise"]},
           "split_hash": D["split_hash"], "feasibility": feas, "oracle": oracle,
           "spec_defs": {k: v for k, v in defs.items()}, "per_spec": {}}
    # resume after a crash / power loss: reuse specs already completed by an unfinished run with the same
    # split and method list (each spec is written only after all its methods finish; seeds are per call)
    prev, bj = {}, os.path.join(a.out, "benchmark.json")
    if not a.no_resume and os.path.exists(bj):
        try:
            P = json.load(open(bj))
        except Exception:
            P = {}
        if (P.get("split_hash") == D["split_hash"] and "summary" not in P
                and P.get("settings", {}).get("methods") == a.methods):
            prev = P.get("per_spec", {})
            print(f"resuming: {len(prev)} specs already done", flush=True)
    k = a.k
    seed_m = set(methods) if a.seed_methods == "all" else set(a.seed_methods.split(","))
    xsel_m = set(methods) if a.extra_sel_methods == "all" else set(filter(None, a.extra_sel_methods.split(",")))
    sub_m = set(filter(None, a.subset_methods.split(",")))
    user_names = [s for s in specs if s.startswith("user/")]
    sub_specs = set(s for s in specs if not s.startswith("user/")) - set(s for s in specs if s.startswith("heldout/"))
    sub_specs |= set(user_names[:a.n_subset_specs])
    for name, spec in specs.items():
        if name in prev and all(m in prev[name] or (m in sub_m and name not in sub_specs) for m in methods):
            out["per_spec"][name] = prev[name]
            continue
        out["per_spec"][name] = {}
        spec_f = specs_f[name]
        for mth in methods:
            if mth in sub_m and name not in sub_specs:
                continue
            recs = []
            for sd in (seeds if mth in seed_m else seeds[:1]):
                g = generate(mth, ds, spec, a.n, ctx, sd)
                cand = g["cand"]
                if len(cand) == 0:                         # e.g. maskgit_filter with no valid sample: a failure
                    fail = {"success": False, "success_coarse": False, "success_tol05": False, "success_rate": 0.0,
                            "n_verified_successes": 0, "coverage_best": 0.0, "violation_best_db": float("nan"),
                            "optimism_gap_db": float("nan"), "diversity_verified": float("nan"), "bands_met": 0.0,
                            "novelty": float("nan"), "tokens": []}
                    recs.append({"seed": sd, "n_cand": 0, "valid_before_repair": g["valid0"], "repair_edit": 0.0,
                                 "repair_fail": 0.0, "gen_time_s": g["secs"], "surrogate_success_frac": 0.0,
                                 "diversity_surrogate_successes": float("nan"), "n_surrogate_successes": 0,
                                 "sur": dict(fail), "rand": dict(fail)})
                    print(f"{name:22s} {mth:11s} s{sd} no valid candidates", flush=True)
                    continue
                score, mu, sdv = B.surrogate_score(ctx["ens"], ds, cand, spec, dev)
                sel = {"sur": np.argsort(score, kind="stable")[:k]}
                if mth in xsel_m:
                    sel["rand"] = np.random.default_rng(sd).permutation(len(cand))[:k]
                if mth == "retrieval":                     # its own (ground-truth) ordering
                    sel["own"] = np.arange(min(k, len(cand)))
                if g["logp"] is not None and mth != "ar_uncond" and mth in xsel_m:
                    sel["logp"] = np.argsort(-g["logp"]["logp"], kind="stable")[:k]
                    sel["pmi"] = np.argsort(-g["logp"]["pmi"], kind="stable")[:k]
                sur_sat = spec_satisfied(mu, spec[None])
                rec = {"seed": sd, "n_cand": int(len(cand)), "valid_before_repair": g["valid0"] if mth in GENERATIVE else None,
                       "repair_edit": g["edit"] if mth in GENERATIVE else None, "repair_fail": g["repair_fail"],
                       "gen_time_s": g["secs"], "surrogate_success_frac": float(sur_sat.mean()),
                       "diversity_surrogate_successes": diversity(cand[sur_sat][:200]),
                       "n_surrogate_successes": int(sur_sat.sum()), "mask_diag": g.get("mask_diag")}
                for sname, ix in sel.items():
                    top = cand[ix]
                    c_db, f_db = sims(top)
                    sat_c = spec_satisfied(c_db, spec[None]); sat_f = spec_satisfied(f_db, spec_f[None])
                    vio = spec_violation(c_db, spec[None])
                    sat_t = spec_satisfied(f_db, spec_f[None], tol_db=0.5)
                    # S-3c: success robust to a +/-30 MHz shift of the verified curve (verif->ref C p90 |shift| 30 MHz)
                    ks = max(1, int(round(30e6 / float(f_fine[1] - f_fine[0]))))   # f in Hz
                    sat_s = sat_f & spec_satisfied(_fshift(f_db, ks), spec_f[None]) & spec_satisfied(_fshift(f_db, -ks), spec_f[None])
                    rec[sname] = {"success": bool(sat_f.any()), "success_coarse": bool(sat_c.any()),
                                  "success_tol05": bool(sat_t.any()), "success_shift30": bool(sat_s.any()),
                                  "success_rate": float(sat_f.mean()), "n_verified_successes": int(sat_f.sum()),
                                  "coverage_best": float(spec_coverage(f_db, spec_f[None]).max()),
                                  "violation_best_db": float(vio.min()),
                                  "optimism_gap_db": float(np.mean(vio - score[ix])),
                                  "diversity_verified": diversity(top[sat_f]),
                                  "bands_met": (band_success(f_db, f_fine, defs[name][0]).any(0).mean().item()
                                                if name in defs else None),
                                  "novelty": novelty(top, ctx["train_tokens"]),
                                  "tokens": top.tolist()}
                    if sname == "sur":                     # top-1 verified curve for figures (coarse grid)
                        rec[sname]["s11_db_top1"] = np.round(c_db[0], 2).tolist()
                recs.append(rec)
                r0 = rec["sur"]
                print(f"{name:22s} {mth:11s} s{sd} succ@{k} sur {r0['success']!s:5s} rand {rec['rand']['success'] if 'rand' in rec else '-'!s:5s}"
                      f"{' logp ' + str(rec['logp']['success']) if 'logp' in rec else ''} cov {r0['coverage_best']:.2f} "
                      f"gap {r0['optimism_gap_db']:+.2f} nov {r0['novelty']:.3f} t {g['secs']:.1f}s", flush=True)
            out["per_spec"][name][mth] = recs
        _dump_atomic(out, os.path.join(a.out, "benchmark.json"))
    out["summary"] = summarise(out, methods, seeds)
    _dump_atomic(out, os.path.join(a.out, "benchmark.json"))
    print(json.dumps(out["summary"], indent=1))


def summarise(out, methods, seeds):
    """Per tier x method x selection: mean success over (spec, seed) with 95% bootstrap CI."""
    S = {}
    tiers = sorted({s.split("/")[0] for s in out["per_spec"]})
    for tier in tiers:
        names = [s for s in out["per_spec"] if s.startswith(tier + "/")]
        S[tier] = {"n_specs": len(names),
                   "n_feasible_in_data": int(sum(out["feasibility"][s] > 0 for s in names))}
        if tier == "heldout" and out["oracle"]:
            S[tier]["oracle_success"] = float(np.mean([out["oracle"][s]["fine"] for s in names]))
        for m in methods:
            S[tier][m] = {}
            for sel in ["sur", "rand", "logp", "pmi", "own"]:
                vals = [[r[sel]["success"] for r in out["per_spec"][s].get(m, []) if sel in r] for s in names]
                if not any(vals):
                    continue
                per_spec = [np.mean(v) for v in vals if v]
                feas_sp = [np.mean(v) for s_, v in zip(names, vals) if v and out["feasibility"][s_] > 0]
                infeas_sp = [np.mean(v) for s_, v in zip(names, vals) if v and out["feasibility"][s_] == 0]
                vs = [[r[sel].get("success_shift30", False) for r in out["per_spec"][s].get(m, []) if sel in r] for s in names]
                vt = [[r[sel].get("success_tol05", False) for r in out["per_spec"][s].get(m, []) if sel in r] for s in names]
                S[tier][m][sel] = {"success": bootstrap_ci(per_spec),
                                   "success_shift30": bootstrap_ci([np.mean(v) for v in vs if v]),
                                   "success_tol05": bootstrap_ci([np.mean(v) for v in vt if v]),
                                   # specs met by >=1 dataset design vs specs no dataset design meets
                                   "success_feasible": bootstrap_ci(feas_sp), "n_feasible": len(feas_sp),
                                   "success_infeasible": bootstrap_ci(infeas_sp), "n_infeasible": len(infeas_sp),
                                   "coverage": float(np.mean([r[sel]["coverage_best"] for s in names for r in out["per_spec"][s].get(m, []) if sel in r])),
                                   "optimism_gap_db": float(np.nanmean([r[sel]["optimism_gap_db"] for s in names for r in out["per_spec"][s].get(m, []) if sel in r])),
                                   "novelty": float(np.nanmean([r[sel]["novelty"] for s in names for r in out["per_spec"][s].get(m, []) if sel in r]))}
            rows = [r for s in names for r in out["per_spec"][s].get(m, [])]
            if not rows:
                continue
            sel_main = "own" if m == "retrieval" else "sur"
            dv = [r[sel_main]["diversity_verified"] for r in rows if sel_main in r]
            S[tier][m]["diversity_verified"] = float(np.nanmean(dv)) if any(not np.isnan(x) for x in dv) else float("nan")
            S[tier][m]["n_verified_successes"] = float(np.mean([r[sel_main]["n_verified_successes"] for r in rows if sel_main in r]))
            bm = [r[sel_main].get("bands_met") for r in rows if sel_main in r and r[sel_main].get("bands_met") is not None]
            S[tier][m]["bands_met"] = float(np.mean(bm)) if bm else float("nan")
            dsur = [r["diversity_surrogate_successes"] for r in rows]       # secondary: surrogate-judged
            S[tier][m]["diversity_surrogate"] = float(np.nanmean(dsur)) if any(not np.isnan(x) for x in dsur) else float("nan")
            S[tier][m]["gen_time_s"] = float(np.mean([r["gen_time_s"] for r in rows]))
            md = [r["mask_diag"] for r in rows if r.get("mask_diag")]
            if md:                       # exact AR: mass removed by the automaton, SIR effective sample size
                S[tier][m]["mask_diag"] = {k: float(np.mean([d[k] for d in md])) for k in md[0]}
            if m in GENERATIVE:
                S[tier][m]["valid_before_repair"] = float(np.mean([r["valid_before_repair"] for r in rows]))
                S[tier][m]["repair_edit"] = float(np.mean([r["repair_edit"] for r in rows]))
        # P-7: verified diversity only on specs where EVERY method has >= 2 verified successes in every seed
        def _div(s, m):
            sm = "own" if m == "retrieval" else "sur"
            d = [r[sm]["diversity_verified"] for r in out["per_spec"][s].get(m, []) if sm in r]
            return d if d and not any(np.isnan(x) for x in d) else None
        full_m = [m for m in methods if all(m in out["per_spec"][s] for s in names)]   # methods run on every spec
        common = [s for s in names if all(_div(s, m) is not None for m in full_m)]
        S[tier]["n_specs_diversity_common"] = len(common)
        for m in full_m:
            if m not in S[tier]:
                continue
            S[tier][m]["diversity_verified_common"] = (float(np.mean([np.mean(_div(s, m)) for s in common]))
                                                       if common else float("nan"))
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sur", required=True, help="selection surrogate ensemble")
    ap.add_argument("--sur_opt", default=None, help="independent ensemble for GA/tandem (default: split --sur)")
    ap.add_argument("--allow_split_mismatch", action="store_true")
    ap.add_argument("--no_resume", action="store_true", help="ignore a partial benchmark.json in --out")
    ap.add_argument("--ar", default=None)
    ap.add_argument("--ar_seed_dirs", default=None, help="comma list of AR runs (training seeds); method 'ar' at "
                                                          "seed i uses the i-th (main results: mean over training seeds)")
    ap.add_argument("--ar_tm0", default=None, help="AR run trained with --train_mask 0 (adds method ar_tm0)")
    ap.add_argument("--maskgit", default=None, help="run dir of a --model maskgit training run")
    ap.add_argument("--mg_steps", type=int, default=12)
    ap.add_argument("--tuned_dir", default=None, help="dir with <method>.json from scripts/tune.py (frozen settings)")
    ap.add_argument("--split", default="group")
    ap.add_argument("--methods", default="ar,ar_corner,ar_nomask,ar_uncond,maskgit,maskgit_filter,maskgit_exact,cvae,tandem,ga,bpso,random_rank,"
                                         "uniform_valid,random_big,retrieval")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--ga_pop", type=int, default=64)
    ap.add_argument("--ga_gens", type=int, default=4, help="pop*gens ~= n surrogate calls (matched budget)")
    ap.add_argument("--tandem_noise", type=float, default=1.0)
    ap.add_argument("--big_mult", type=int, default=100, help="random_big: surrogate calls = big_mult * n")
    ap.add_argument("--n_test_specs", type=int, default=30)
    ap.add_argument("--n_user_specs", type=int, default=150, help="power: ~150 specs detect a 15-pt gap")
    ap.add_argument("--cvae_epochs", type=int, default=150)
    ap.add_argument("--tandem_epochs", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    # compute trimming (all default to the full protocol)
    ap.add_argument("--seed_methods", default="all", help="methods run for every --seeds entry; others use the first seed")
    ap.add_argument("--extra_sel_methods", default="all", help="methods that also get rand/logp/pmi selections "
                                                                "(others: surrogate selection only)")
    ap.add_argument("--subset_methods", default="", help="methods (e.g. ablations) run only on --n_subset_specs specs")
    ap.add_argument("--n_subset_specs", type=int, default=30, help="first N user specs (plus app specs) for --subset_methods")
    ap.add_argument("--out", required=True)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
