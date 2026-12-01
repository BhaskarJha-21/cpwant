"""Parallel, resumable dataset generation and consolidation.

Each simulated design is written atomically to ``<out>/raw/<id>.npz`` so a
crash or reboot loses at most the simulations in flight. ``consolidate``
packs everything into one ``dataset.npz`` used for training.

    python -m cpwgen.dataset generate --n 200 --workers 4 --threads 2 --out data/v1
    python -m cpwgen.dataset consolidate --out data/v1
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .geometry import DesignSpace, is_valid
from .sampler import sample_unique
from .simulate import SimSettings, simulate, s11_db


def design_id(tokens: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(tokens, np.uint8).tobytes()).hexdigest()[:16]


def _work(args):
    tokens, source, out_dir, st_dict, ds_dict = args
    ds = DesignSpace(**ds_dict)
    st = SimSettings(**st_dict)
    did = design_id(tokens)
    path = os.path.join(out_dir, "raw", f"{did}.npz")
    if os.path.exists(path):
        return did, "skip", 0.0
    try:
        r = simulate(ds, tokens, st)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, tokens=tokens, source=source, freqs=r["freqs"], s11=r["s11"],
                            zin=r["zin"], runtime_s=r["runtime_s"], n_cells=r["n_cells"],
                            port_asym_db=r["port_asym_db"], converged=r.get("converged", True),
                            n_timesteps=r.get("n_timesteps") or -1,
                            farfield=json.dumps(r.get("farfield", {})))
        os.replace(tmp, path)
        return did, "ok", r["runtime_s"]
    except Exception:
        with open(os.path.join(out_dir, "errors.log"), "a") as fh:
            fh.write(f"--- {did}\n{traceback.format_exc()}\n")
        return did, "error", 0.0


def existing_ids(out_dir: str) -> set:
    return {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(out_dir, "raw", "*.npz"))
            if not p.endswith(".tmp.npz")}


def run_batch(designs, out_dir: str, ds: DesignSpace, st: SimSettings, workers: int):
    """Simulate a list of (tokens, source) pairs in parallel."""
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    with open(os.path.join(out_dir, "design_space.json"), "w") as fh:
        json.dump({"design_space": ds.to_dict(), "sim": st.__dict__}, fh, indent=2, default=str)
    st_dict = {k: v for k, v in st.__dict__.items()}
    ds_dict = {k: v for k, v in ds.to_dict().items()}
    jobs = [(t, s, out_dir, st_dict, ds_dict) for t, s in designs]
    t0, done, times = time.time(), 0, []
    # Fresh pool per chunk: openEMS leaks ~1 GB per sim in long-lived workers (23 GB/worker seen 11-29).
    # (max_tasks_per_child deadlocks on Python 3.11, so recycle by hand.)
    chunk = workers * 20
    for c0 in range(0, len(jobs), chunk):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, j) for j in jobs[c0:c0 + chunk]]
            for fut in as_completed(futs):
                did, status, rt = fut.result()
                done += 1
                if status == "ok":
                    times.append(rt)
                if done % 10 == 0 or done == len(jobs):
                    el = time.time() - t0
                    rate = done / el
                    eta = (len(jobs) - done) / rate if rate > 0 else float("nan")
                    print(f"[{done}/{len(jobs)}] {status} {did} | mean sim {np.mean(times) if times else 0:.1f}s"
                          f" | throughput {rate * 3600:.0f}/h | ETA {eta / 3600:.2f} h", flush=True)


def consolidate(out_dir: str, ds: DesignSpace | None = None) -> str:
    files = sorted(glob.glob(os.path.join(out_dir, "raw", "*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    toks, s11, zin, src, rt, ff, asym, ncell, conv = [], [], [], [], [], [], [], [], []
    freqs = None
    for f in files:
        d = np.load(f, allow_pickle=False)
        toks.append(d["tokens"]); s11.append(d["s11"]); zin.append(d["zin"])
        src.append(str(d["source"])); rt.append(float(d["runtime_s"])); ff.append(str(d["farfield"]))
        asym.append(float(d["port_asym_db"]) if "port_asym_db" in d else np.nan)
        ncell.append(int(d["n_cells"]) if "n_cells" in d else -1)
        conv.append(bool(d["converged"]) if "converged" in d else True)
        freqs = d["freqs"]
    toks = np.stack(toks).astype(np.uint8); s11 = np.stack(s11); zin = np.stack(zin)
    out = os.path.join(out_dir, "dataset.npz")
    np.savez_compressed(out, tokens=toks, s11=s11, s11_db=s11_db(s11).astype(np.float32), zin=zin,
                        freqs=freqs, source=np.array(src), runtime_s=np.array(rt), farfield=np.array(ff),
                        port_asym_db=np.array(asym, np.float32), n_cells=np.array(ncell),
                        converged=np.array(conv))
    a = np.array(asym)
    print(f"consolidated {len(files)} designs -> {out}; port asymmetry max {np.nanmax(a) if len(a) else float('nan'):.2e} dB; "
          f"not converged: {int((~np.array(conv)).sum())}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--threads", type=int, default=2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--engine", default="gpu", help="gpu | none (CPU)")
    g.add_argument("--farfield", action="store_true")
    g.add_argument("--exclude_dirs", default="", help="comma-separated dataset dirs whose designs must not be re-drawn "
                                                      "(e.g. a held-out test set must exclude the training stream)")
    c = sub.add_parser("consolidate")
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    ds = DesignSpace(); ds.check()
    if a.cmd == "generate":
        st = SimSettings(threads=a.threads, engine=None if a.engine == "none" else a.engine, farfield=a.farfield)
        done = existing_ids(a.out)
        # sample with a seed-specific stream; skip designs already simulated
        designs = sample_unique(ds, a.n + len(done), seed=a.seed)
        excl = set()
        for xd in filter(None, a.exclude_dirs.split(",")):
            excl |= existing_ids(xd)
        if excl:
            designs = sample_unique(ds, a.n + len(done) + len(excl), seed=a.seed)
        designs = [(t, s) for t, s in designs if design_id(t) not in done and design_id(t) not in excl][: a.n]
        if excl:
            print(f"excluded {len(excl)} designs from {a.exclude_dirs}")
        assert all(is_valid(ds, t)["valid"] for t, _ in designs)
        print(f"{len(done)} existing, simulating {len(designs)} new designs", flush=True)
        run_batch(designs, a.out, ds, st, a.workers)
        consolidate(a.out, ds)
    else:
        consolidate(a.out)


if __name__ == "__main__":
    sys.exit(main())
