"""Layout samplers for dataset generation.

Uniform random pixels give mostly noise-like, poorly radiating layouts
(~40% non-resonant in prior pixel-antenna work). We mix several structured
priors so the dataset covers realistic CPW monopole families as well as
free-form shapes:

* ``random``   - i.i.d. pixels with a random fill density
* ``growth``   - connected random growth (Eden process) from the feed
* ``primitive``- unions of rectangles / slots typical of CPW monopoles
                 (rectangular, U, inverted-L, F, ring, stepped)
* ``mutate``   - small edits of previously simulated designs (used by the
                 active-learning loop)

Every sample is passed through ``repair`` so it satisfies the
fabrication rules (no corner contacts, no floating metal, feed contact).
"""
from __future__ import annotations

import numpy as np

from .geometry import DesignSpace, repair


def _random(ds: DesignSpace, rng):
    p = rng.uniform(0.25, 0.75)
    rad = (rng.random((ds.R, ds.Ch)) < p).astype(np.uint8)
    gnd = (rng.random((ds.G, ds.Cg)) < rng.uniform(0.5, 1.0)).astype(np.uint8)
    return rad, gnd


def _growth(ds: DesignSpace, rng):
    """Eden growth on the half grid seeded at the feed cell."""
    rad = np.zeros((ds.R, ds.Ch), np.uint8)
    rad[0, 0] = 1
    target = rng.integers(ds.R, int(0.8 * ds.R * ds.Ch))
    up_bias = rng.uniform(0.2, 0.6)  # favour upward growth -> monopole-like
    while rad.sum() < target:
        frontier = []
        for r, c in np.argwhere(rad):
            for dr, dc, w in ((1, 0, 1 + up_bias), (-1, 0, 1 - up_bias), (0, 1, 1.0), (0, -1, 1.0)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ds.R and 0 <= cc < ds.Ch and not rad[rr, cc]:
                    frontier.append((rr, cc, w))
        if not frontier:
            break
        w = np.array([f[2] for f in frontier]); w /= w.sum()
        rr, cc, _ = frontier[rng.choice(len(frontier), p=w)]
        rad[rr, cc] = 1
    gnd = np.ones((ds.G, ds.Cg), np.uint8)
    if rng.random() < 0.6:  # carve a random ground slot
        r = rng.integers(ds.G); c0 = rng.integers(ds.Cg); c1 = rng.integers(c0 + 1, ds.Cg + 1)
        gnd[r, c0:c1] = 0
    return rad, gnd


def _primitive(ds: DesignSpace, rng):
    R, C = ds.R, ds.Ch
    rad = np.zeros((R, C), np.uint8)
    kind = rng.choice(["rect", "U", "L", "F", "ring", "stepped", "Tslot"])
    h = rng.integers(R // 3, R + 1)
    w = rng.integers(2, C + 1)
    rad[:h, :w] = 1
    if kind == "U":
        t = rng.integers(1, max(2, w - 1))
        rad[rng.integers(1, h):h, : max(0, w - t)] = 0
        rad[:2, :w] = 1
    elif kind == "L":
        stem = rng.integers(1, max(2, w))
        rad[: h - 1, stem:w] = 0
    elif kind == "F":
        stem = rng.integers(1, max(2, w // 2 + 1))
        rad[:, stem:w] = 0
        for arm in rng.choice(np.arange(1, h), size=min(2, h - 1), replace=False):
            rad[arm, :w] = 1
    elif kind == "ring":
        t = 1
        if h > 2 * t and w > t:
            rad[t:h - t, : w - t] = 0
        rad[:t + 1, 0] = 1
    elif kind == "stepped":
        for r in range(h):
            rad[r, : max(1, w - (r * w) // max(h, 1))] = 1
            rad[r, max(1, w - (r * w) // max(h, 1)):] = 0
    elif kind == "Tslot":
        r0 = rng.integers(1, max(2, h - 1))
        rad[r0, 1:w] = 0
    rad[0, 0] = 1
    gnd = np.ones((ds.G, ds.Cg), np.uint8)
    style = rng.choice(["solid", "slot", "step", "random"])
    if style == "slot":
        gnd[rng.integers(ds.G), rng.integers(ds.Cg // 2):] = 0
    elif style == "step":
        k = rng.integers(1, ds.Cg)
        gnd[0, -k:] = 0
        if ds.G > 1 and rng.random() < 0.5:
            gnd[1, -max(1, k // 2):] = 0
    elif style == "random":
        gnd = (rng.random((ds.G, ds.Cg)) < 0.75).astype(np.uint8)
    return rad, gnd


def mutate(ds: DesignSpace, tokens: np.ndarray, rng, n_flips: int | None = None) -> np.ndarray:
    t = tokens.copy()
    n = n_flips or int(rng.integers(1, 6))
    idx = rng.choice(ds.n_tokens, size=n, replace=False)
    t[idx] ^= 1
    return repair(ds, t, rng)


SAMPLERS = {"random": _random, "growth": _growth, "primitive": _primitive}
DEFAULT_MIX = {"random": 0.2, "growth": 0.4, "primitive": 0.4}


def sample(ds: DesignSpace, rng: np.random.Generator, mix: dict | None = None) -> tuple[np.ndarray, str]:
    mix = mix or DEFAULT_MIX
    names = list(mix); p = np.array([mix[n] for n in names], float); p /= p.sum()
    name = names[rng.choice(len(names), p=p)]
    rad, gnd = SAMPLERS[name](ds, rng)
    return repair(ds, ds.join(rad, gnd), rng), name


def sample_unique(ds: DesignSpace, n: int, seed: int = 0, exclude: set | None = None,
                  mix: dict | None = None):
    """Draw n distinct valid layouts (as uint8 arrays) with their sampler names."""
    rng = np.random.default_rng(seed)
    seen = set(exclude or ())
    out = []
    tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        t, name = sample(ds, rng, mix)
        key = t.tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append((t, name))
    return out
