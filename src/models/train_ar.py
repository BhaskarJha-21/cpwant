"""Train the spec-conditioned autoregressive transformer.

    python -m models.train_ar --data data/v1 --out runs/ar
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .ar_transformer import ARTransformer
from .maskgit import MaskGITTransformer
from .data import load_dataset, spec_from_s11_db, random_dont_care
from .train_surrogate import device


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--p_partial", type=float, default=0.6)
    ap.add_argument("--split", default="group", help="random | group | ood:<family>")
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask_mode", default="exact", choices=["exact", "corner", "none"],
                    help="decoding constraint stored with the model (evaluate can override)")
    ap.add_argument("--train_mask", type=int, default=1, help="normalise training softmax over valid tokens")
    ap.add_argument("--model", default="ar", choices=["ar", "maskgit"], help="maskgit: masked generative baseline")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = device()
    D = load_dataset(a.data, mode=a.split)
    ds = D["ds"]
    tr, va = D["idx"]["train"], D["idx"]["val"]
    if a.max_train:
        tr = tr[: a.max_train]
    tokens = torch.as_tensor(D["tokens"])
    spec_full = torch.as_tensor(spec_from_s11_db(D["s11_db"]))
    m = build_model(vars(a), ds).to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * int(np.ceil(len(tr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "n_params": n_par, "split_hash": D["split_hash"]}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(f"{a.model} transformer {n_par / 1e6:.2f}M params, train {len(tr)}, val {len(va)}, {dev}")
    g = torch.Generator().manual_seed(a.seed)
    best, hist, t0 = 1e9, [], time.time()
    # fixed validation specs (full spec) for a stable metric
    va_tok, va_spec = tokens[va].to(dev), spec_full[va].to(dev)
    for ep in range(a.epochs):
        m.train(); perm = np.random.permutation(tr); tl = []
        for k in range(0, len(perm), a.bs):
            b = perm[k:k + a.bs]
            spec = random_dont_care(spec_full[b], a.p_uncond, a.p_partial, g).to(dev)
            loss = m.loss(tokens[b].to(dev), spec)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step(); tl.append(loss.item())
        m.eval()
        with torch.no_grad():
            kw = (lambda: {"generator": torch.Generator().manual_seed(1234)}) if a.model == "maskgit" else (lambda: {})
            vl = np.mean([m.loss(va_tok[k:k + 512], va_spec[k:k + 512], **kw()).item() for k in range(0, len(va), 512)])
            vu = np.mean([m.loss(va_tok[k:k + 512], torch.zeros_like(va_spec[k:k + 512]), **kw()).item()
                          for k in range(0, len(va), 512)])
        hist.append({"epoch": ep + 1, "train": float(np.mean(tl)), "val_cond": float(vl), "val_uncond": float(vu)})
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"ep {ep + 1}: train {np.mean(tl):.4f} | val cond {vl:.4f} uncond {vu:.4f} "
                  f"(info gain {vu - vl:.4f} nats/token) | {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best = vl; torch.save(m.state_dict(), os.path.join(a.out, "best.pt"))
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)


def build_model(cfg, ds):
    if cfg.get("model", "ar") == "maskgit":
        return MaskGITTransformer(ds, ds.n_freq, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"])
    return ARTransformer(ds, ds.n_freq, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"],
                         mask_mode=cfg.get("mask_mode", "exact"), train_mask=bool(cfg.get("train_mask", 0)))


def load_ar(run_dir, ds, dev):
    """Load an AR or MaskGIT run (the type is stored in config.json)."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    m = build_model(cfg, ds).to(dev)
    m.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev))
    return m.eval()


if __name__ == "__main__":
    main()
