"""Cheap post-benchmark analyses (surrogate-only, no FDTD), run after the main pipeline.

  (a) guidance sweep: gamma in {0, 1, 2, 3, 5} for the main AR model on the first n user specs;
      fraction of unique samples the selection surrogate predicts to meet the spec, number of distinct
      predicted successes, diversity among them, uniqueness, validity of the raw samples (always 1).
  (b) model size / training-set size: same metrics at the tuned guidance for every AR run given,
      plus conditional test NLL (nats per token) on the group-split test set.
  (c) physical consistency: longest feed-to-pixel current path L in each predicted-successful sample
      vs the lowest requested band centre f_lo; Spearman rho and the quarter-wave estimate
      f_qw = c / (4 L sqrt(eps_eff)), eps_eff = (eps_r + 1) / 2.

All numbers are SURROGATE-PREDICTED; the paper labels them as such.

    python scripts/analysis_extra.py --data data/v1 --sur runs/sur_cnn --runs runs/ar_s0,runs/ar_small,runs/ar_n3000
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np
import torch
from scipy.stats import spearmanr

from cpwgen.geometry import radiator_with_feed, is_valid
from models.automaton import get_automaton
from models.data import load_dataset, user_spec_defs, band_spec, spec_from_s11_db, spec_satisfied
from models.train_surrogate import Ensemble, device, load_ensemble
from models.train_ar import load_ar
from models import baselines as B
from eval.evaluate import diversity

C0 = 299_792_458.0


def path_len_mm(ds, tokens) -> float:
    """Longest shortest 4-connected path (in pixels x pitch) from the feed contact through radiator metal."""
    rad, _ = ds.split(tokens)
    g = radiator_with_feed(ds, rad)
    H, W = g.shape
    dist = -np.ones((H, W), int); q = deque()
    for c in np.flatnonzero(g[0]):
        dist[0, c] = 0; q.append((0, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and g[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1; q.append((rr, cc))
    return float(dist.max() * ds.pix)


def sample_metrics(m, ds, ens, spec, n, gamma, temp, dev, seed=0):
    torch.manual_seed(seed)
    raw, _ = m.sample(torch.as_tensor(spec), n, temperature=temp, guidance=gamma)
    raw = raw.cpu().numpy().astype(np.uint8)
    uniq = np.unique(raw, axis=0)
    _, mu, _ = B.surrogate_score(ens, ds, uniq, spec, dev)
    sat = spec_satisfied(mu, spec[None])
    return {"unique_frac": len(uniq) / len(raw), "pred_success_frac": float(sat.mean()),
            "n_pred_success": int(sat.sum()), "diversity_pred_success": diversity(uniq[sat][:200]),
            "diversity_all": diversity(uniq[:200])}, uniq[sat], uniq


def test_nll(m, D, dev, max_n=2000):
    te = D["idx"]["test"][:max_n]
    tok = torch.as_tensor(D["tokens"][te], dtype=torch.long, device=dev)
    sp = torch.as_tensor(np.stack([spec_from_s11_db(D["s11_db"][j]) for j in te]), device=dev)
    ll = m.log_likelihood(tok, sp, masked=m.auto is not None).cpu().numpy()
    return float(-ll.mean() / tok.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--sur", default="runs/sur_cnn")
    ap.add_argument("--runs", default="runs/ar_s0,runs/ar_small,runs/ar_n3000")
    ap.add_argument("--tuned", default="runs/tuned/ar.json")
    ap.add_argument("--gammas", default="0,1,2,3,5")
    ap.add_argument("--n_specs", type=int, default=30)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default="results/post/analysis_extra.json")
    a = ap.parse_args()
    dev = device(); D = load_dataset(a.data); ds = D["ds"]; f = D["freqs"]
    ens = load_ensemble(a.sur, D, dev)
    if len(ens.members) >= 2:                      # same selection half as the benchmark
        h = len(ens.members) // 2; ens = Ensemble(list(ens.members[h:]), ens.arch)
    g0, t0 = 1.0, 1.0
    if os.path.exists(a.tuned):
        b = json.load(open(a.tuned))["best"]; g0, t0 = b["guidance"], b["temp"]
    defs = user_spec_defs(max(a.n_specs, 60))
    names = list(defs)[:a.n_specs]
    specs = {k: band_spec(f, *defs[k], cover=True) for k in names}
    runs = [r for r in a.runs.split(",") if os.path.exists(os.path.join(r, "best.pt"))]
    out = {"tuned_guidance": g0, "tuned_temp": t0, "n_specs": len(names), "n": a.n,
           "note": "surrogate-predicted metrics (selection half of the ensemble); no FDTD", "runs": {}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def agg(rows):
        keys = rows[0].keys()
        return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}

    for ri, run in enumerate(runs):
        m = load_ar(run, ds, dev); m.eval()
        res = {"test_nll_per_token": test_nll(m, D, dev),
               "n_params_M": sum(p.numel() for p in m.parameters()) / 1e6}
        gammas = sorted({float(x) for x in a.gammas.split(",")} | {g0}) if ri == 0 else [g0]
        res["sweep"] = {}
        phys, phys_spec = [], []          # pooled designs; per-spec (f_lo, median L filtered, median L unfiltered)
        for gm in gammas:
            rows = []
            for k in names:
                r, succ, allu = sample_metrics(m, ds, ens, specs[k], a.n, gm, t0, dev)
                rows.append(r)
                if ri == 0 and gm == g0:
                    f_lo = float(np.mean(defs[k][0][0]))          # centre of the lowest requested band, GHz
                    phys += [(f_lo, path_len_mm(ds, t)) for t in succ[:50]]
                    Lu = float(np.median([path_len_mm(ds, t) for t in allu[:100]]))
                    Lf = float(np.median([path_len_mm(ds, t) for t in succ[:50]])) if len(succ) else np.nan
                    # control: exactly uniform valid layouts through the SAME surrogate filter
                    uv = get_automaton(ds).sample_uniform(a.n, np.random.default_rng(31_000 + len(phys_spec)))
                    _, muv, _ = B.surrogate_score(ens, ds, uv, specs[k], dev)
                    uvs = uv[spec_satisfied(muv, specs[k][None])]
                    Lc = float(np.median([path_len_mm(ds, t) for t in uvs[:50]])) if len(uvs) else np.nan
                    phys_spec.append((f_lo, Lf, Lu, Lc))
            res["sweep"][f"{gm:g}"] = agg(rows)
            print(run, "gamma", gm, {kk: round(v, 3) for kk, v in res["sweep"][f"{gm:g}"].items()}, flush=True)
        if phys:
            P = np.array(phys); rho, p = spearmanr(P[:, 0], P[:, 1])
            eps_eff = (ds.er + 1) / 2 if hasattr(ds, "er") else 2.7
            f_qw = C0 / (4 * P[:, 1] * 1e-3 * np.sqrt(eps_eff)) / 1e9
            res["physics"] = {"n_designs": len(P), "spearman_flo_vs_L": float(rho), "p": float(p),
                              "eps_eff": float(eps_eff),
                              "median_ratio_fqw_over_flo": float(np.median(f_qw / P[:, 0])),
                              "L_mm_by_flo_tercile": [float(np.median(P[P[:, 0] <= np.quantile(P[:, 0], 1 / 3), 1])),
                                                      float(np.median(P[(P[:, 0] > np.quantile(P[:, 0], 1 / 3)) &
                                                                        (P[:, 0] <= np.quantile(P[:, 0], 2 / 3)), 1])),
                                                      float(np.median(P[P[:, 0] > np.quantile(P[:, 0], 2 / 3), 1]))]}
            S_ = np.array(phys_spec, float)
            def rho(col):
                ok = np.isfinite(S_[:, col])
                if ok.sum() < 5:
                    return None
                r_, p_ = spearmanr(S_[ok, 0], S_[ok, col]); return {"rho": float(r_), "p": float(p_), "n_specs": int(ok.sum())}
            res["physics"]["spec_level"] = {"filtered_ar": rho(1), "unfiltered_ar": rho(2), "uniform_valid_filtered": rho(3)}
            print("physics", res["physics"], flush=True)
        if ri == 0 and os.path.exists(os.path.join(os.path.dirname(run.rstrip("/")), "ar_tm0", "best.pt")):
            # validity of the model trained WITHOUT the mask, decoded with the corner-only mask and with no mask (M3)
            mt = load_ar(os.path.join(os.path.dirname(run.rstrip("/")), "ar_tm0"), ds, dev); mt.eval()
            vt = {}
            for mode in ("corner", "none", "exact"):
                mt.mask_mode = mode; ok = []
                for k in names:
                    torch.manual_seed(0)
                    raw, _ = mt.sample(torch.as_tensor(specs[k]), a.n, temperature=t0, guidance=g0)
                    ok += [is_valid(ds, t)["valid"] for t in raw.cpu().numpy().astype(np.uint8)]
                vt[mode] = float(np.mean(ok))
            mt.mask_mode = mt.default_mode
            res["tm0_validity"] = vt; print("ar_tm0 validity", vt, flush=True)
        out["runs"][os.path.basename(run.rstrip("/"))] = res
        json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
