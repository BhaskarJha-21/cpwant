"""Active learning vs random sampling at equal simulation budget (fair protocol).

Per seed, both arms start from the *same frozen* initial set (ID list saved to JSON), use the
same surrogate recipe and the same per-round budget, never acquire held-out test designs, and
are evaluated on the same i.i.d. test set. Acquisition targets a dedicated *acquisition* spec set
that is disjoint from the evaluation specs.

Acquisition (per round, batch B):
  * 50% exploration  - highest ensemble disagreement (mean std in dB)
  * 50% exploitation - lowest UCB-style score  min_spec(viol(mu) - kappa*std)
Candidates come from the structured prior plus mutations of the current best designs.

Metrics per round: surrogate MAE on the test set (all / resonant designs), band IoU, and a
*downstream* metric: for each evaluation spec, the surrogate picks its top-1 design from a fixed
candidate pool, which is verified full-wave -> verified success rate vs number of simulations.

    python -m eval.active_learning --init data/v1 --test data/test_random --out data/al --mode al --seed 0
    python -m eval.active_learning --init data/v1 --test data/test_random --out data/al --mode random --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from cpwgen.pool import RecyclingPool

import numpy as np
import torch

from cpwgen.dataset import run_batch, consolidate, design_id
from cpwgen.geometry import DesignSpace
from cpwgen.sampler import sample_unique, mutate
from cpwgen.simulate import SimSettings, simulate, s11_db
from models.data import load_dataset, user_specs, spec_violation, spec_satisfied, design_image
from models.train_surrogate import device, train_one, Ensemble, metrics

ACQ_SPEC_SEED, EVAL_SPEC_SEED = 777, 456      # disjoint from each other and from the benchmark user specs (123)


def fit_ensemble(data_dir, dev, members=3, epochs=40):
    D = load_dataset(data_dir, split=(0.9, 0.1, 0.0), mode="random")
    ms = [train_one("cnn", D, s, epochs, 128, 1e-3, dev, log=lambda *_: None) for s in range(members)]
    return Ensemble(ms, "cnn"), D


def predict(ens, ds, tokens, dev):
    mu, sd = ens.predict_db(torch.as_tensor(np.stack([design_image(ds, t) for t in tokens])).to(dev))
    return mu.cpu().numpy(), sd.cpu().numpy()


def _verify(args):
    ds_dict, t, st = args
    return s11_db(simulate(DesignSpace(**ds_dict), t, st)["s11"])


def evaluate_round(ens, T, ds, dev, pool, eval_specs, vst, workers):
    idx = T["idx"]["test"]
    mu, _ = ens.predict_db(torch.as_tensor(T["imgs"][idx]).to(dev))
    mu = mu.cpu().numpy(); y = T["s11_db"][idx]
    rel = (y < -10).any(1)
    res = {"all": metrics(mu, y), "resonant": metrics(mu[rel], y[rel]) if rel.sum() > 10 else {}}
    # downstream: surrogate top-1 from the fixed pool, verified full-wave
    pm, _ = predict(ens, ds, pool, dev)
    picks = [pool[int(np.argmin(spec_violation(pm, s[None])))] for s in eval_specs.values()]
    with RecyclingPool(workers) as ex:
        sims = list(ex.map(_verify, [(ds.to_dict(), t, vst) for t in picks]))
    sat = [bool(spec_satisfied(s, sp)) for s, sp in zip(sims, eval_specs.values())]
    res["downstream_success_top1"] = float(np.mean(sat))
    return res


def acquire(ens, D, ds, batch, dev, seed, specs, forbidden, kappa=1.0, pool=20000):
    rng = np.random.default_rng(seed)
    have = {t.astype(np.uint8).tobytes() for t in D["tokens"]} | forbidden
    cand = [t for t, _ in sample_unique(ds, pool, seed=seed, exclude=have)]
    v_data = np.stack([spec_violation(D["s11_db"], s[None]) for s in specs])      # (S, N)
    elite = np.unique(np.argsort(v_data, 1)[:, :20].ravel())
    for i in elite:
        for _ in range(10):
            cand.append(mutate(ds, D["tokens"][i].astype(np.uint8), rng))
    cand = list({t.tobytes(): t for t in cand if t.tobytes() not in have}.values())
    C = np.stack(cand)
    mu, sd = predict(ens, ds, C, dev)
    unc = sd.mean(1)
    viol = np.stack([spec_violation(mu, s[None]) for s in specs]).min(0)
    ucb = viol - kappa * unc
    pick = list(np.argsort(-unc)[: batch // 2]); chosen = set(pick)
    for i in np.argsort(ucb):
        if len(pick) >= batch:
            break
        if i not in chosen:
            pick.append(i); chosen.add(i)
    return [(C[i], "al") for i in pick]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="dataset dir to draw the initial set from")
    ap.add_argument("--n_init", type=int, default=1000)
    ap.add_argument("--test", required=True, help="held-out i.i.d. test dataset dir")
    ap.add_argument("--out", required=True, help="root; runs go to <out>/<mode>_s<seed>")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mode", default="al", choices=["al", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_eval_specs", type=int, default=20)
    a = ap.parse_args(argv)
    dev = device()
    run_dir = os.path.join(a.out, f"{a.mode}_s{a.seed}")
    os.makedirs(os.path.join(run_dir, "raw"), exist_ok=True)

    # frozen initial set, shared by both arms of the same seed
    init_file = os.path.join(a.out, f"init_ids_s{a.seed}.json")
    if not os.path.exists(init_file):
        ids = sorted(f[:-4] for f in os.listdir(os.path.join(a.init, "raw")) if f.endswith(".npz"))
        sel = np.random.default_rng(a.seed).choice(len(ids), a.n_init, replace=False)
        json.dump(sorted(ids[i] for i in sel), open(init_file, "w"))
    init_ids = json.load(open(init_file))
    for i in init_ids:
        dst = os.path.join(run_dir, "raw", i + ".npz")
        if not os.path.exists(dst):
            shutil.copy(os.path.join(a.init, "raw", i + ".npz"), dst)
    shutil.copy(os.path.join(a.init, "design_space.json"), os.path.join(run_dir, "design_space.json"))
    consolidate(run_dir)

    T = load_dataset(a.test, split=(0.0, 0.0, 1.0), mode="random")
    ds = T["ds"]
    forbidden = {t.astype(np.uint8).tobytes() for t in T["tokens"]}          # never acquire test designs
    acq_specs = list(user_specs(T["freqs"], 30, seed=ACQ_SPEC_SEED).values())
    eval_specs = user_specs(T["freqs"], a.n_eval_specs, seed=EVAL_SPEC_SEED)
    pool = np.stack([t for t, _ in sample_unique(ds, 5000, seed=31337 + a.seed, exclude=forbidden)])
    lam = 299_792_458.0 / ds.f_max * 1e3 / np.sqrt(ds.er)
    vst = SimSettings(res_board=lam / 40, gap_cells=4, sub_cells=8, threads=1, margin=50.0, z_refine=3)

    log = []
    for r in range(a.rounds + 1):
        ens, D = fit_ensemble(run_dir, dev)
        ev = evaluate_round(ens, T, ds, dev, pool, eval_specs, vst, a.workers)
        n = len(D["tokens"])
        log.append({"round": r, "n_sims": n, **ev})
        print(f"[{a.mode} s{a.seed}] round {r}: n={n} MAE {ev['all']['mae_db']:.3f} dB, resonant MAE "
              f"{ev['resonant'].get('mae_db', float('nan')):.3f} dB, downstream succ {ev['downstream_success_top1']:.2f}",
              flush=True)
        json.dump(log, open(os.path.join(run_dir, f"learning_curve_{a.mode}.json"), "w"), indent=1)
        if r == a.rounds:
            break
        if a.mode == "al":
            batch = acquire(ens, D, ds, a.batch, dev, seed=1000 * a.seed + r, specs=acq_specs, forbidden=forbidden)
        else:
            have = {t.astype(np.uint8).tobytes() for t in D["tokens"]} | forbidden
            batch = [(t, "rand") for t, _ in sample_unique(ds, a.batch, seed=5000 + 1000 * a.seed + r, exclude=have)]
        run_batch(batch, run_dir, ds, SimSettings(threads=1), a.workers)
        consolidate(run_dir)


if __name__ == "__main__":
    main()
