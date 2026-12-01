"""Exact distortion study of automaton-masked AR decoding on an enumerable grid (critique A2/A3).

On a reduced design space (default 4x4 radiator half + 2x2 ground band, |V| = 62,146) every valid
layout can be enumerated, so all distributions below are computed EXACTLY over V (no sampling error):

  p_data      known target on V (``uniform`` or ``ising``: random fields + nearest-neighbour coupling)
  q_free      unmasked-trained model, unconstrained sampling       -> validity = sum_V q_free
  q_mi        unmasked-trained model, masked inference (locally renormalised; what GAD/Park et al. warn
              about)  q_mi(x) = prod_t p(x_t|x_<t) / Z_t(x_<t)
  q_cond      unmasked-trained model conditioned on validity, q_free(x | V)  (= rejection / SIR limit)
  q_mt        mask-trained model (softmax over automaton-allowed tokens in training), masked inference

Reported per (target, train size, seed): KL(p_data||q), KL(q||p_data), TV for q_mi, q_cond, q_mt;
validity of q_free; mean/max per-step mass removed by the mask (1 - Z_t) on held-out data; and the
asymptotic SIR effective sample size ESS/N = P_valid^2 / E_{q_mi}[w^2], w = prod_t Z_t.

    PYTHONPATH=src python scripts/distortion_small.py --out results/distortion_small.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cpwgen.geometry import DesignSpace
from models.automaton import LayoutAutomaton


def enumerate_valid(auto: LayoutAutomaton, T: int) -> np.ndarray:
    seqs = np.zeros((1, 0), np.uint8); st = np.zeros(1, np.int64)
    for i in range(T):
        t = auto.trans[i][st]                       # (n, 2)
        rows, vals = np.nonzero(t >= 0)
        seqs = np.concatenate([seqs[rows], vals[:, None].astype(np.uint8)], 1)
        st = t[rows, vals]
    return seqs


def ising_logp(V: np.ndarray, ds: DesignSpace, rng, h_scale=0.8, J=0.6) -> np.ndarray:
    T = V.shape[1]; h = rng.normal(0, h_scale, T); pairs = []
    for (off, R, C) in [(0, ds.R, ds.Ch), (ds.n_rad, ds.G, ds.Cg)]:
        for r in range(R):
            for c in range(C):
                i = off + r * C + c
                if c + 1 < C: pairs.append((i, i + 1))
                if r + 1 < R: pairs.append((i, i + C))
    x = V.astype(np.float64) * 2 - 1
    E = x @ h + J * sum(x[:, i] * x[:, j] for i, j in pairs)
    return E - np.logaddexp.reduce(E)


class TinyAR(nn.Module):
    def __init__(self, T, d=64, layers=2, heads=4):
        super().__init__()
        self.T = T
        self.tok = nn.Embedding(3, d); self.pos = nn.Embedding(T, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(d, 2)
        self.register_buffer("causal", torch.triu(torch.full((T, T), float("-inf")), 1))

    def forward(self, x):                            # x (B, T) valid tokens -> logits for each position
        inp = torch.cat([torch.full_like(x[:, :1], 2), x[:, :-1]], 1)
        h = self.tok(inp) + self.pos.weight[None]
        return self.out(self.enc(h, mask=self.causal))


def seq_stats(model, X, allowed):
    """Per-sequence log q_free, log q_masked, and log w = sum_t log Z_t (exact)."""
    out_f, out_m, out_w, out_rm = [], [], [], []
    with torch.no_grad():
        for b in range(0, len(X), 8192):
            x = X[b:b + 8192]; al = allowed[b:b + 8192]
            lg = model(x.long())
            lf = F.log_softmax(lg, -1)
            lz = torch.logsumexp(lf.masked_fill(~al, float("-inf")), -1)          # log Z_t
            tok = lf.gather(2, x.long()[..., None]).squeeze(-1)
            out_f.append(tok.sum(1)); out_m.append((tok - lz).sum(1)); out_w.append(lz.sum(1))
            out_rm.append(1 - lz.exp())
    return (torch.cat(out_f).double(), torch.cat(out_m).double(), torch.cat(out_w).double(),
            torch.cat(out_rm).double())


def train(model, X, allowed, masked, steps, Xva=None, Ava=None, lr=3e-3, bs=512, seed=0, eval_every=250):
    """Fixed step budget; keeps the checkpoint with the best held-out NLL (same objective as training)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)

    def nll(Xe, Ae):
        model.eval()
        with torch.no_grad():
            lg = model(Xe.long())
            if masked:
                lg = lg.masked_fill(~Ae, float("-inf"))
            v = F.cross_entropy(lg.reshape(-1, 2), Xe.long().reshape(-1)).item()
        model.train(); return v

    best, best_state, step = float("inf"), None, 0
    model.train()
    while step < steps:
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), bs):
            idx = perm[b:b + bs]; x = X[idx].long(); lg = model(x)
            if masked:
                lg = lg.masked_fill(~allowed[idx], float("-inf"))
            loss = F.cross_entropy(lg.reshape(-1, 2), x.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
            if Xva is not None and (step % eval_every == 0 or step == steps):
                v = nll(Xva, Ava)
                if v < best:
                    best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
            if step >= steps:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def dist_metrics(logp, logq):
    p, q = logp.exp(), logq.exp()
    return {"kl_p_q": float((p * (logp - logq)).sum()), "kl_q_p": float((q * (logq - logp)).sum()),
            "tv": float(0.5 * (p - q).abs().sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=4); ap.add_argument("--Ch", type=int, default=4)
    ap.add_argument("--G", type=int, default=2); ap.add_argument("--Cg", type=int, default=2)
    ap.add_argument("--targets", default="uniform,ising")
    ap.add_argument("--sizes", default="2000,20000")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--out", default="results/distortion_small.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = DesignSpace(R=a.R, Ch=a.Ch, G=a.G, Cg=a.Cg); T = ds.n_tokens
    auto = LayoutAutomaton(ds)
    Vnp = enumerate_valid(auto, T)
    assert len(Vnp) == auto.n_valid and len({r.tobytes() for r in Vnp}) == len(Vnp)
    V = torch.as_tensor(Vnp); allowedV = auto.allowed_teacher(V.long())
    print(f"grid {a.R}x{a.Ch}+{a.G}x{a.Cg}: T={T}, |V|={len(V)}", flush=True)
    res = {"grid": [a.R, a.Ch, a.G, a.Cg], "T": T, "n_valid": int(len(V)), "runs": []}
    for target in a.targets.split(","):
        rng = np.random.default_rng(2026)
        logp = (torch.full((len(V),), -math.log(len(V)), dtype=torch.float64) if target == "uniform"
                else torch.as_tensor(ising_logp(Vnp, ds, rng)))
        H = float(-(logp.exp() * logp).sum())
        for n in map(int, a.sizes.split(",")):
            for s in range(a.seeds):
                rs = np.random.default_rng(1000 * s + n)
                idx = rs.choice(len(V), size=n + max(n // 10, 500), replace=True, p=logp.exp().numpy())
                Xtr, Atr = V[idx[:n]], allowedV[idx[:n]]
                Xva, Ava = V[idx[n:]], allowedV[idx[n:]]        # held-out samples for early stopping
                row = {"target": target, "H_nats": H, "n_train": n, "seed": s}
                lq = {}
                for masked in (False, True):
                    t0 = time.time(); torch.manual_seed(s)
                    m = train(TinyAR(T, a.d), Xtr, Atr, masked, a.steps, Xva, Ava, seed=s)
                    lf, lm, lw, rm = seq_stats(m, V, allowedV)
                    if not masked:
                        p_valid = float(lf.exp().sum())
                        lq["mi"] = lm; lq["cond"] = lf - math.log(p_valid)
                        w2 = float((lm.exp() * (2 * lw).exp()).sum())
                        # mass removed per step, averaged over target-distributed layouts
                        pw = logp.exp()[:, None]
                        row.update({"validity_free": p_valid, "sir_ess_frac": p_valid ** 2 / w2,
                                    "mask_removed_mean": float((pw * rm).sum() / T),
                                    "mask_removed_max": float(rm.max()),
                                    "mask_removed_p99": float(np.quantile(rm.numpy().ravel(), 0.99)),
                                    "t_train_free_s": time.time() - t0})
                    else:
                        lq["mt"] = lm; row["t_train_mask_s"] = time.time() - t0
                for k, v in lq.items():
                    assert abs(float(v.exp().sum()) - 1) < 1e-6, (k, float(v.exp().sum()))
                    row[k] = dist_metrics(logp, v)
                    row[k]["nll_nats"] = float(-(logp.exp() * v).sum())
                res["runs"].append(row)
                print(f"{target:7s} n={n:6d} s={s} valid_free={row['validity_free']:.4f} "
                      f"ESS/N={row['sir_ess_frac']:.3f} rm_mean={row['mask_removed_mean']:.4f} | "
                      f"KL(p||q): mi={row['mi']['kl_p_q']:.4f} cond={row['cond']['kl_p_q']:.4f} "
                      f"mt={row['mt']['kl_p_q']:.4f} | TV: mi={row['mi']['tv']:.3f} cond={row['cond']['tv']:.3f} "
                      f"mt={row['mt']['tv']:.3f}", flush=True)
    # aggregate
    agg = {}
    for r in res["runs"]:
        key = f"{r['target']}/n{r['n_train']}"
        d = agg.setdefault(key, {})
        for k in ("mi", "cond", "mt"):
            for mname in ("kl_p_q", "kl_q_p", "tv"):
                d.setdefault(f"{k}_{mname}", []).append(r[k][mname])
        for mname in ("validity_free", "sir_ess_frac", "mask_removed_mean"):
            d.setdefault(mname, []).append(r[mname])
    res["summary"] = {k: {m: [float(np.mean(v)), float(np.std(v))] for m, v in d.items()} for k, d in agg.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
