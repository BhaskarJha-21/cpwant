"""Hyper-parameter tuning on *validation* designs only (ML-9), frozen before any benchmark run.

Specs are derived from validation-split designs (their simulated S11, partially masked with the
same band-style augmentation used in training), so every spec is feasible and disjoint from the
benchmark (app / user / held-out test) specs. The *judge* is the selection half of the ensemble
(`ens`), which ranks candidates exactly as in the benchmark; no generator ever sees it (GA/BPSO/
tandem optimise ens_opt; AR/MaskGIT see no surrogate). FDTD and benchmark specs are never used.
The same protocol and grid budget (<= 15 configs) is applied to the proposed model *and* to the
tunable baselines (P-4): --method ar|maskgit|ga|bpso|tandem.

Metric per (guidance, temperature[, steps]): mean over specs of
  * top1 : surrogate-predicted success of the ens_opt-top-ranked candidate
  * frac : fraction of the N candidates predicted to succeed (hit rate)
  * div  : mean pairwise Hamming distance of the predicted successes (diversity guard)
Selection rule (fixed in advance): maximise top1, tie-break on frac, then div.

    python scripts/tune.py --data data/v1 --sur runs/sur_cnn --ar runs/ar --out results/tune/ar.json
    python scripts/tune.py --data data/v1 --sur runs/sur_cnn --ar runs/maskgit --out results/tune/maskgit.json
    python scripts/tune.py --data data/v1 --sur runs/sur_cnn --method ga --out results/tune/ga.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cpwgen.geometry import is_valid, repair  # noqa: E402
from models.data import load_dataset, spec_from_s11_db, random_dont_care, spec_satisfied  # noqa: E402
from models.train_ar import load_ar  # noqa: E402
from models.train_surrogate import Ensemble, device, load_ensemble  # noqa: E402
from models import baselines as B  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sur", required=True, help="same ensemble as the benchmark; its optimiser half is used")
    ap.add_argument("--sur_opt", default=None)
    ap.add_argument("--ar", default=None, help="AR or MaskGIT run dir (--method ar/maskgit)")
    ap.add_argument("--method", default=None, help="ar | maskgit | ga | bpso | tandem (default: from --ar config)")
    ap.add_argument("--tandem_epochs", type=int, default=60)
    ap.add_argument("--n_specs", type=int, default=40)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--guidance", default="1.0,1.5,2.0,3.0,4.0")
    ap.add_argument("--temp", default="0.8,1.0,1.2")
    ap.add_argument("--mg_steps", default="8,12,16", help="MaskGIT only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = device()
    D = load_dataset(a.data); ds = D["ds"]
    ens = load_ensemble(a.sur, D, dev)
    if a.sur_opt:
        ens_opt = load_ensemble(a.sur_opt, D, dev)
    elif len(ens.members) >= 2:                   # identical split to eval.evaluate
        h = len(ens.members) // 2
        ens_opt = Ensemble(list(ens.members[:h]), ens.arch)
        ens = Ensemble(list(ens.members[h:]), ens.arch)
    else:
        ens_opt = ens
    judge = ens
    method = a.method
    m = None
    if a.ar:
        m = load_ar(a.ar, ds, dev)
        cfg = json.load(open(os.path.join(a.ar, "config.json")))
        method = method or cfg.get("model", "ar")
        if cfg.get("split_hash") and cfg["split_hash"] != D["split_hash"]:
            raise SystemExit("split mismatch between model and data")
    assert method in {"ar", "maskgit", "ga", "bpso", "tandem"}, method
    is_mg = method == "maskgit"
    keys = {t.astype(np.uint8).tobytes() for t in D["tokens"]}
    inv = B.train_tandem(ds, D, ens_opt.members[0], dev, epochs=a.tandem_epochs) if method == "tandem" else None

    rng = np.random.default_rng(a.seed); g = torch.Generator().manual_seed(a.seed)
    va = D["idx"]["val"]
    pick = rng.choice(va, size=min(a.n_specs, len(va)), replace=False)
    full = torch.as_tensor(spec_from_s11_db(D["s11_db"][pick]))
    specs = random_dont_care(full, p_uncond=0.0, p_partial=1.0, generator=g).numpy()

    if method in ("ar", "maskgit"):
        grid = [dict(guidance=g_, temp=t_, steps=s_) for g_, t_, s_ in itertools.product(
            [float(x) for x in a.guidance.split(",")], [float(x) for x in a.temp.split(",")],
            [int(x) for x in a.mg_steps.split(",")] if is_mg else [None])]
    elif method == "ga":
        grid = [dict(p_mut=p_, elite=e_) for p_, e_ in itertools.product([0.01, 0.02, 0.05, 0.1], [4, 10, 20])]
    elif method == "bpso":
        grid = [dict(w=w_, vmax=v_) for w_, v_ in itertools.product([0.5, 0.7, 0.9], [2.0, 4.0, 6.0])]
    else:
        grid = [dict(noise=n_) for n_ in [0.25, 0.5, 1.0, 2.0, 4.0]]
    pop, gens = 64, max(1, a.n // 64)

    def generate(prm, sp, k):
        torch.manual_seed(a.seed * 1000 + k); sd = a.seed * 1000 + k
        if method in ("ar", "maskgit"):
            kw = {"steps": prm["steps"]} if is_mg else {}
            raw, _ = m.sample(torch.as_tensor(sp), a.n, temperature=prm["temp"], guidance=prm["guidance"], **kw)
            return raw.cpu().numpy().astype(np.uint8)
        if method == "tandem":
            return B.tandem_generate(ds, inv, sp, dev, n=a.n, noise=prm["noise"], seed=sd)
        init = B.random_rank(ds, pop, seed=20_000 + sd, exclude=keys)
        if method == "ga":
            return B.ga(ds, ens_opt, sp, dev, pop=pop, gens=gens, p_mut=prm["p_mut"], elite=prm["elite"], seed=sd,
                        init=init, n_return=a.n)
        return B.bpso(ds, ens_opt, sp, dev, pop=pop, iters=gens, w=prm["w"], vmax=prm["vmax"], seed=sd, init=init,
                      n_return=a.n)

    rows = []
    for prm in grid:
        t0 = time.time(); top1, frac, div, val0 = [], [], [], []
        for k, sp in enumerate(specs):
            raw = generate(prm, sp, k)
            val0.append(np.mean([is_valid(ds, t)["valid"] for t in raw]))
            rep = np.unique(np.stack([repair(ds, t, rng) for t in raw]), axis=0)
            v, mu, _ = B.surrogate_score(judge, ds, rep, sp, dev)
            ok = spec_satisfied(mu, sp[None])
            top1.append(bool(ok[np.argmin(v)])); frac.append(float(ok.mean()))
            s = rep[ok]
            if len(s) >= 2:
                s = s[:200].astype(np.int16)
                d = np.abs(s[:, None] - s[None]).sum(-1)
                div.append(float(d[np.triu_indices(len(s), 1)].mean() / ds.n_tokens))
        r = {**prm, "top1": float(np.mean(top1)), "frac": float(np.mean(frac)),
             "div": float(np.mean(div)) if div else 0.0, "valid_before_repair": float(np.mean(val0)),
             "secs": time.time() - t0}
        rows.append(r)
        print(f"{prm}: top1 {r['top1']:.3f} frac {r['frac']:.3f} "
              f"div {r['div']:.3f} valid0 {r['valid_before_repair']:.2f} ({r['secs']:.0f}s)", flush=True)
    best = max(rows, key=lambda r: (r["top1"], r["frac"], r["div"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"method": method, "model": a.ar, "judge": "selection half of --sur", "split_hash": D["split_hash"], "n_specs": len(specs), "grid": rows, "best": best,
               "rule": "max top1, then frac, then div (fixed before benchmark)"}, open(a.out, "w"), indent=1)
    print("BEST", best)


if __name__ == "__main__":
    main()
