"""Train a (deep-ensemble) forward surrogate.

    python -m models.train_surrogate --data data/v1 --arch cnn --ensemble 5 --out runs/sur_cnn
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .data import load_dataset, DB_FLOOR, MATCH_DB
from .surrogate import CNNSurrogate, TokenTransformerSurrogate, surrogate_loss, to_db


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else
                        "cuda" if torch.cuda.is_available() else "cpu")


def build(arch, D):
    nf = D["s11"].shape[1]
    if arch == "cnn":
        return CNNSurrogate(D["imgs"].shape[1:], nf)
    if arch == "transformer":
        return TokenTransformerSurrogate(D["ds"], nf)
    raise ValueError(arch)


def inputs(arch, D, idx, dev):
    x = D["imgs"][idx] if arch == "cnn" else D["tokens"][idx]
    return torch.as_tensor(x).to(dev)


def metrics(pred_db, true_db):
    pred_db = np.clip(pred_db, DB_FLOOR, 0); true_db = np.clip(true_db, DB_FLOOR, 0)
    mae = np.abs(pred_db - true_db).mean()
    mae30 = np.abs(np.clip(pred_db, -30, 0) - np.clip(true_db, -30, 0)).mean()
    pm, tm = pred_db < MATCH_DB, true_db < MATCH_DB
    inter, union = (pm & tm).sum(1), (pm | tm).sum(1)
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()       # both-empty counts as 1
    res = tm.any(1)                                                             # resonant designs only
    iou_res = float((inter[res] / np.maximum(union[res], 1)).mean()) if res.any() else float("nan")
    acc = (pm == tm).mean()
    ss_res = ((pred_db - true_db) ** 2).sum(); ss_tot = ((true_db - true_db.mean()) ** 2).sum()
    return {"mae_db": float(mae), "mae_db_clip30": float(mae30), "band_iou": float(iou),
            "band_iou_resonant": iou_res,
            "match_bin_acc": float(acc), "r2_db": float(1 - ss_res / ss_tot)}


def train_one(arch, D, seed, epochs, bs, lr, dev, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(arch, D).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    tr, va = D["idx"]["train"], D["idx"]["val"]
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    y_ri = torch.as_tensor(D["s11"]).to(dev); y_db = torch.as_tensor(D["s11_db"]).to(dev)
    best, best_state = 1e9, None
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(tr)
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            loss = surrogate_loss(m(inputs(arch, D, b, dev)), y_ri[b], y_db[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            m.eval()
            with torch.no_grad():
                pv = torch.cat([to_db(m(inputs(arch, D, va[k:k + 1024], dev))) for k in range(0, len(va), 1024)])
            mv = metrics(pv.cpu().numpy(), D["s11_db"][va])
            log(f"  seed {seed} ep {ep + 1}: val MAE {mv['mae_db']:.3f} dB IoU {mv['band_iou']:.3f}")
            if mv["mae_db"] < best:
                best = mv["mae_db"]; best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m


class Ensemble(torch.nn.Module):
    """Mean/std over members in dB (used for ranking and active learning)."""

    def __init__(self, members, arch):
        super().__init__()
        self.members = torch.nn.ModuleList(members); self.arch = arch

    @torch.no_grad()
    def predict_db(self, x, batch=2048):
        outs = []
        for m in self.members:
            m.eval()
            outs.append(torch.cat([to_db(m(x[k:k + batch])) for k in range(0, len(x), batch)]))
        P = torch.stack(outs)               # (M, N, F)
        return P.mean(0), P.std(0)


def load_ensemble(run_dir, D, dev):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    members = []
    for p in sorted(f for f in os.listdir(run_dir) if f.startswith("member_")):
        m = build(cfg["arch"], D).to(dev)
        m.load_state_dict(torch.load(os.path.join(run_dir, p), map_location=dev))
        members.append(m)
    return Ensemble(members, cfg["arch"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="cnn", choices=["cnn", "transformer"])
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", default="group", help="random | group | ood:<family>")
    ap.add_argument("--max_train", type=int, default=None, help="subsample train set (learning curves)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = device()
    D = load_dataset(a.data, mode=a.split)
    if a.max_train:
        D["idx"]["train"] = D["idx"]["train"][: a.max_train]
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "split_hash": D["split_hash"]}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(f"train {len(D['idx']['train'])} val {len(D['idx']['val'])} test {len(D['idx']['test'])} on {dev}")
    t0 = time.time(); members = []
    for s in range(a.ensemble):
        m = train_one(a.arch, D, s, a.epochs, a.bs, a.lr, dev)
        torch.save(m.state_dict(), os.path.join(a.out, f"member_{s}.pt")); members.append(m)
    ens = Ensemble(members, a.arch)
    te = D["idx"]["test"]
    mu, sd = ens.predict_db(inputs(a.arch, D, te, dev))
    res = {"ensemble": metrics(mu.cpu().numpy(), D["s11_db"][te]),
           "single": metrics(ens.predict_db(inputs(a.arch, D, te, dev))[0].cpu().numpy() if a.ensemble == 1 else
                             to_db(members[0].eval()(inputs(a.arch, D, te, dev))).detach().cpu().numpy(),
                             D["s11_db"][te]),
           "n_train": int(len(D["idx"]["train"])), "train_time_s": time.time() - t0}
    # calibration: correlation of ensemble std with absolute error
    err = (mu.cpu().numpy() - np.clip(D["s11_db"][te], DB_FLOOR, 0))
    res["unc_err_spearman"] = float(_spearman(sd.cpu().numpy().mean(1), np.abs(err).mean(1)))
    json.dump(res, open(os.path.join(a.out, "test_metrics.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


if __name__ == "__main__":
    main()
