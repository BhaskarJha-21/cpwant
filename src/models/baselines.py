"""Baseline inverse-design methods, all sharing the same design space,
validity repair and surrogate so the comparison is fair.

* ``retrieval``   - pick training designs whose *simulated* S11 best meets the spec
* ``random_rank`` - sample from the dataset prior, rank with the surrogate
* ``ga``          - binary genetic algorithm with surrogate fitness + repair
* ``tandem``      - deterministic inverse MLP trained through a frozen surrogate
* ``cvae``        - conditional VAE (independent Bernoulli pixels)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cpwgen.geometry import repair
from cpwgen.sampler import sample_unique
from .data import (DONT_CARE, MUST_MATCH, MUST_UNMATCH, MATCH_DB, design_image,
                   spec_violation, spec_from_s11_db, random_dont_care)
from .surrogate import to_db


# ---------------------------------------------------------------- helpers
def token_to_image_index(ds) -> np.ndarray:
    """(H, W) map: image pixel -> token index (design_image layout)."""
    T = ds.n_tokens
    ident = np.arange(T)
    rad = ident[: ds.n_rad].reshape(ds.R, ds.Ch); gnd = ident[ds.n_rad:].reshape(ds.G, ds.Cg)
    full_rad = np.concatenate([rad[:, ::-1], rad], 1)[::-1]
    g_full = np.concatenate([gnd[:, ::-1], gnd], 1)
    return np.concatenate([full_rad, g_full], 0)


def soft_violation(pred_db: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
    """Differentiable mean dB violation (B,)."""
    vm = F.relu(pred_db - MATCH_DB) * (spec == MUST_MATCH)
    vu = F.relu(MATCH_DB - pred_db) * (spec == MUST_UNMATCH)
    n = (spec != DONT_CARE).sum(-1).clamp_min(1)
    return (vm + vu).sum(-1) / n


def imgs_of(ds, tokens: np.ndarray) -> np.ndarray:
    return np.stack([design_image(ds, t) for t in tokens])


def surrogate_score(ens, ds, tokens: np.ndarray, spec: np.ndarray, dev, kappa: float = 0.0):
    """Predicted violation (lower is better); kappa>0 adds an uncertainty penalty."""
    x = torch.as_tensor(imgs_of(ds, tokens)).to(dev) if ens.arch == "cnn" else torch.as_tensor(tokens).long().to(dev)
    mu, sd = ens.predict_db(x)
    mu, sd = mu.cpu().numpy(), sd.cpu().numpy()
    v = spec_violation(mu, spec[None])
    if kappa:
        v = v + kappa * sd.mean(1)
    return v, mu, sd


# ---------------------------------------------------------------- retrieval / random
def retrieval(train_tokens, train_db, spec, n):
    v = spec_violation(train_db, spec[None])
    order = np.argsort(v, kind="stable")[:n]
    return train_tokens[order]


def random_rank(ds, n, seed=0, exclude=None):
    """Fresh samples from the structured prior. Pass ``exclude`` (set of token bytes of every
    dataset design) and a seed disjoint from the dataset-generation seeds, otherwise this
    replays already-simulated dataset designs."""
    return np.stack([t for t, _ in sample_unique(ds, n, seed=seed, exclude=exclude)])


# ---------------------------------------------------------------- GA
def ga(ds, ens, spec, dev, pop=200, gens=50, p_mut=0.02, elite=10, seed=0, init=None, n_return=None):
    """Surrogate-fitness GA. Returns *every* distinct design it evaluated (the archive), sorted
    by fitness, truncated to n_return (default pop*gens, i.e. the full matched budget), so the
    candidate pool has the same size as other methods' N."""
    rng = np.random.default_rng(seed)
    P = init if init is not None else random_rank(ds, pop, seed + 10_000)
    P = P[:pop]
    archive = {}
    for _ in range(gens):
        fit, _, _ = surrogate_score(ens, ds, P, spec, dev)
        for t, v in zip(P, fit):
            archive.setdefault(t.tobytes(), (float(v), t))
        order = np.argsort(fit)
        new = [P[i] for i in order[:elite]]
        while len(new) < pop:
            i, j = rng.integers(pop, size=2), rng.integers(pop, size=2)
            a = P[i[np.argmin(fit[i])]]; b = P[j[np.argmin(fit[j])]]
            child = np.where(rng.random(ds.n_tokens) < 0.5, a, b).astype(np.uint8)
            flip = rng.random(ds.n_tokens) < p_mut
            child[flip] ^= 1
            new.append(repair(ds, child, rng))
        P = np.stack(new)
    fit, _, _ = surrogate_score(ens, ds, P, spec, dev)
    for t, v in zip(P, fit):
        archive.setdefault(t.tobytes(), (float(v), t))
    items = sorted(archive.values(), key=lambda x: x[0])
    return np.stack([t for _, t in items])[: (n_return or pop * gens)]


def bpso(ds, ens, spec, dev, pop=64, iters=4, w=0.7, c1=1.5, c2=1.5, vmax=4.0, seed=0, init=None, n_return=None):
    """Binary PSO (Kennedy & Eberhart 1997, sigmoid transfer) with surrogate fitness, a common
    pixel-antenna optimiser. Positions are projected by Pi after each move; the personal/global
    bests use projected designs. Like ga(), returns the sorted archive of every evaluated design."""
    rng = np.random.default_rng(seed)
    X = (init if init is not None else random_rank(ds, pop, seed + 10_000))[:pop].astype(np.float32)
    V = rng.uniform(-1, 1, X.shape).astype(np.float32)
    archive = {}

    def evaluate(P):
        P = P.astype(np.uint8)
        f, _, _ = surrogate_score(ens, ds, P, spec, dev)
        for t, v in zip(P, f):
            archive.setdefault(t.tobytes(), (float(v), t))
        return f

    fit = evaluate(X); pbest, pfit = X.copy(), fit.copy()
    for _ in range(iters - 1):
        g = pbest[np.argmin(pfit)]
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (pbest - X) + c2 * r2 * (g[None] - X), -vmax, vmax)
        X = (rng.random(X.shape) < 1 / (1 + np.exp(-V))).astype(np.uint8)
        X = np.stack([repair(ds, x, rng) for x in X]).astype(np.float32)
        fit = evaluate(X)
        better = fit < pfit
        pbest[better], pfit[better] = X[better], fit[better]
    items = sorted(archive.values(), key=lambda x: x[0])
    return np.stack([t for _, t in items])[: (n_return or pop * iters)]


# ---------------------------------------------------------------- tandem
class TandemInverse(nn.Module):
    def __init__(self, n_freq, n_tokens, hidden=512):
        super().__init__()
        self.emb = nn.Embedding(3, 8)
        self.net = nn.Sequential(nn.Linear(8 * n_freq, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, n_tokens))

    def forward(self, spec):
        return self.net(self.emb(spec).flatten(1))   # logits per token


def train_tandem(ds, D, cnn_surrogate, dev, epochs=60, bs=128, lr=1e-3, seed=0, log=print):
    """Inverse net trained through a frozen *CNN* surrogate (image input is differentiable)."""
    torch.manual_seed(seed)
    idx_map = torch.as_tensor(token_to_image_index(ds)).to(dev)
    inv = TandemInverse(ds.n_freq, ds.n_tokens).to(dev)
    for p in cnn_surrogate.parameters():
        p.requires_grad_(False)
    cnn_surrogate.eval()
    opt = torch.optim.AdamW(inv.parameters(), lr=lr)
    spec_all = torch.as_tensor(spec_from_s11_db(D["s11_db"]))
    tr = D["idx"]["train"]; g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = np.random.permutation(tr); tl = []
        for k in range(0, len(perm), bs):
            spec = random_dont_care(spec_all[perm[k:k + bs]], 0.0, 0.6, g).to(dev)
            prob = torch.sigmoid(inv(spec))
            hard = (prob > 0.5).float()
            st = hard + prob - prob.detach()             # straight-through binarisation
            img = st[:, idx_map]
            loss = soft_violation(to_db(cnn_surrogate(img)), spec).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        if ep % 10 == 9:
            log(f"  tandem ep {ep + 1}: soft violation {np.mean(tl):.3f} dB")
    return inv.eval()


def tandem_generate(ds, inv, spec, dev, n=1, noise=0.0, seed=0):
    """Deterministic (n=1). With noise>0, perturbs logits to get n variants."""
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        lg = inv(torch.as_tensor(spec)[None].to(dev)).cpu().numpy()[0]
    outs = []
    for i in range(n):
        z = lg + (noise * rng.standard_normal(lg.shape) if i else 0)
        outs.append(repair(ds, (z > 0).astype(np.uint8), rng))
    return np.stack(outs)


# ---------------------------------------------------------------- cVAE
class CVAE(nn.Module):
    def __init__(self, n_freq, n_tokens, z=32, hidden=512):
        super().__init__()
        self.emb = nn.Embedding(3, 8)
        self.enc = nn.Sequential(nn.Linear(n_tokens + 8 * n_freq, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2 * z))
        self.dec = nn.Sequential(nn.Linear(z + 8 * n_freq, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_tokens))
        self.z = z

    def loss(self, tokens, spec, beta=1.0):
        c = self.emb(spec).flatten(1)
        mu, lv = self.enc(torch.cat([tokens.float(), c], 1)).chunk(2, 1)
        zz = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rec = F.binary_cross_entropy_with_logits(self.dec(torch.cat([zz, c], 1)), tokens.float(),
                                                 reduction="none").sum(1)
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)
        return (rec + beta * kl).mean()

    @torch.no_grad()
    def sample(self, spec, n):
        c = self.emb(spec[None].expand(n, -1)).flatten(1)
        return torch.bernoulli(torch.sigmoid(self.dec(torch.cat([torch.randn(n, self.z, device=c.device), c], 1))))


def train_cvae(ds, D, dev, epochs=150, bs=128, lr=1e-3, seed=0, log=print):
    torch.manual_seed(seed)
    m = CVAE(ds.n_freq, ds.n_tokens).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    spec_all = torch.as_tensor(spec_from_s11_db(D["s11_db"]))
    tok = torch.as_tensor(D["tokens"]); tr = D["idx"]["train"]; g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = np.random.permutation(tr); tl = []
        beta = min(1.0, (ep + 1) / 30)                   # KL warm-up
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            spec = random_dont_care(spec_all[b], 0.1, 0.6, g).to(dev)
            loss = m.loss(tok[b].to(dev), spec, beta)
            opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        if ep % 25 == 24:
            log(f"  cvae ep {ep + 1}: loss {np.mean(tl):.2f}")
    return m.eval()
