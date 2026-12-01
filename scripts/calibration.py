"""Ranking-score calibration (ML-11): how well do surrogate-free scores predict *verified* success?

For each user-tier spec: sample N AR candidates (exact mask, tuned cfg/T), project, then verify a
uniformly random subset of M candidates with FDTD (verification settings). Uniform subsampling
makes the verified set an unbiased sample of the candidate pool, so AUROC / reliability are not
distorted by the selection rule. Scores compared on the same designs:
  * logp : unguided conditional log-likelihood log p(x|s) under the masked model
  * pmi  : log p(x|s) - log p(x|empty)
  * sur  : -violation predicted by the selection ensemble (reference)
  * sur_sd: -ensemble std (does uncertainty flag failures?)
Outputs per-spec and pooled AUROC (pooled AUROC also computed within-spec-ranked to remove
spec difficulty), plus reliability bins of the surrogate's predicted success probability.

    python scripts/calibration.py --data data/v1 --sur runs/sur_cnn --ar runs/ar \
        --tuned_ar results/tune/ar.json --n_specs 30 --m 16 --out results/calibration
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cpwgen.geometry import repair  # noqa: E402
from eval.evaluate import SimCache, verify_settings  # noqa: E402
from models.data import (load_dataset, user_spec_defs, band_spec, spec_satisfied)  # noqa: E402
from models.train_ar import load_ar  # noqa: E402
from models.train_surrogate import Ensemble, device, load_ensemble  # noqa: E402
from models import baselines as B  # noqa: E402


def auroc(score, y):
    y = np.asarray(y, bool); s = np.asarray(score, float)
    if y.all() or (~y).all():
        return float("nan")
    r = s.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(s):
        i = s == v
        if i.sum() > 1:
            r[i] = r[i].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sur", required=True)
    ap.add_argument("--ar", required=True)
    ap.add_argument("--tuned_ar", default=None)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--n_specs", type=int, default=30)
    ap.add_argument("--spec_seed", type=int, default=999, help="disjoint from benchmark (123), AL (777/456)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = device()
    D = load_dataset(a.data); ds = D["ds"]
    ens = load_ensemble(a.sur, D, dev)
    if len(ens.members) >= 2:                      # selection half, as in the benchmark
        ens = Ensemble(list(ens.members[len(ens.members) // 2:]), ens.arch)
    m = load_ar(a.ar, ds, dev)
    cfg, temp = a.cfg, a.temp
    if a.tuned_ar:
        b = json.load(open(a.tuned_ar))["best"]; cfg, temp = b["guidance"], b["temp"]
    vst = verify_settings(ds); sims = SimCache(ds, vst, a.workers)
    fc = np.linspace(ds.f_min, ds.f_max, ds.n_freq)
    ff = np.arange(ds.f_min, ds.f_max + vst.fine_df / 2, vst.fine_df)
    rng = np.random.default_rng(0)
    defs = user_spec_defs(a.n_specs, seed=a.spec_seed)
    rows, per_spec = [], {}
    for k, (name, (bands, sel)) in enumerate(defs.items()):
        sc = band_spec(fc, bands, sel, cover=True)
        torch.manual_seed(k)
        raw, _ = m.sample(torch.as_tensor(sc), a.n, temperature=temp, guidance=cfg)
        cand = np.unique(np.stack([repair(ds, t, rng) for t in raw.cpu().numpy().astype(np.uint8)]), axis=0)
        sub = cand[rng.choice(len(cand), size=min(a.m, len(cand)), replace=False)]
        t = torch.as_tensor(sub, dtype=torch.long, device=dev)
        sp = torch.as_tensor(sc, device=dev)[None].expand(len(sub), -1)
        lc = m.log_likelihood(t, sp).cpu().numpy(); lu = m.log_likelihood(t, torch.zeros_like(sp)).cpu().numpy()
        v, mu, sd = B.surrogate_score(ens, ds, sub, sc, dev)
        _, db_fine = sims(sub)
        succ = spec_satisfied(db_fine, band_spec(ff, bands, sel)[None])     # same rule as the benchmark
        for i in range(len(sub)):
            rows.append({"spec": name, "logp": float(lc[i]), "pmi": float(lc[i] - lu[i]), "sur": float(-v[i]),
                         "sur_sd": float(-sd[i].mean()), "pred_ok": bool(spec_satisfied(mu[i:i + 1], sc[None])[0]),
                         "succ": bool(succ[i])})
        per_spec[name] = {s: auroc([r[s] for r in rows if r["spec"] == name], [r["succ"] for r in rows if r["spec"] == name])
                          for s in ["logp", "pmi", "sur", "sur_sd"]}
        print(name, f"verified succ {np.mean(succ):.2f}", {s: round(x, 2) for s, x in per_spec[name].items()}, flush=True)
    y = np.array([r["succ"] for r in rows])
    pooled = {s: auroc([r[s] for r in rows], y) for s in ["logp", "pmi", "sur", "sur_sd"]}
    # within-spec ranks (removes between-spec difficulty)
    wr = {}
    for s in ["logp", "pmi", "sur", "sur_sd"]:
        q = np.zeros(len(rows))
        for name in per_spec:
            idx = [i for i, r in enumerate(rows) if r["spec"] == name]
            q[idx] = np.argsort(np.argsort([rows[i][s] for i in idx])) / max(len(idx) - 1, 1)
        wr[s] = auroc(q, y)
    pred = np.array([r["pred_ok"] for r in rows])
    conf = {"tp": int((pred & y).sum()), "fp": int((pred & ~y).sum()), "fn": int((~pred & y).sum()),
            "tn": int((~pred & ~y).sum())}
    mean_ps = {s: float(np.nanmean([v[s] for v in per_spec.values()])) for s in ["logp", "pmi", "sur", "sur_sd"]}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"cfg": cfg, "temp": temp, "n_specs": len(defs), "m": a.m, "base_rate": float(y.mean()),
               "auroc_pooled": pooled, "auroc_within_spec_rank": wr, "auroc_mean_per_spec": mean_ps,
               "surrogate_confusion": conf, "per_spec": per_spec, "rows": rows},
              open(os.path.join(a.out, "calibration.json"), "w"), indent=1)
    print("base rate", y.mean(), "pooled", pooled, "within-spec", wr, "confusion", conf)


if __name__ == "__main__":
    main()
