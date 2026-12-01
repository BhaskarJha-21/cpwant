"""Dataset loading, representations and spec utilities shared by all models."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from cpwgen.geometry import DesignSpace

DB_FLOOR = -40.0
MATCH_DB = -10.0
# spec states per frequency bin
DONT_CARE, MUST_UNMATCH, MUST_MATCH = 0, 1, 2


def load_design_space(data_dir: str) -> DesignSpace:
    p = os.path.join(data_dir, "design_space.json")
    if os.path.exists(p):
        with open(p) as fh:
            return DesignSpace(**json.load(fh)["design_space"])
    return DesignSpace()


def design_image(ds: DesignSpace, tokens: np.ndarray) -> np.ndarray:
    """Structured (R+G, 2Ch) image: radiator (top row = far from feed) over ground band.

    Ground band row layout = [left side mirrored | right side], slot at the
    centre, so the image is spatially consistent with the real board.
    Requires Ch == Cg (true for the default design space).
    """
    rad, gnd = ds.split(tokens)
    full_rad = ds.full_radiator(rad)[::-1]               # top of board first
    g_full = np.concatenate([gnd[:, ::-1], gnd], axis=1)  # (G, 2Cg)
    return np.concatenate([full_rad, g_full], axis=0).astype(np.float32)


def _hamming_components(toks: np.ndarray, max_d: int = 2, chunk: int = 2048) -> np.ndarray:
    """Connected components of the graph 'Hamming distance <= max_d' (union-find)."""
    n = len(toks)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    t = torch.as_tensor(toks, dtype=torch.float32)
    ones = t.sum(1)
    for a in range(0, n, chunk):
        q = t[a:a + chunk]
        d = ones[a:a + chunk, None] + ones[None, :] - 2 * q @ t.T          # Hamming distances
        ii, jj = torch.nonzero(d <= max_d + 0.5, as_tuple=True)
        for i, j in zip((ii + a).tolist(), jj.tolist()):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def make_split(toks, source, seed=0, split=(0.8, 0.1, 0.1), mode="group"):
    """Train/val/test indices.

    * ``random`` - plain permutation (near-duplicates may straddle splits)
    * ``group``  - whole Hamming<=2 clusters go to one split (default; no near-duplicate leakage)
    * ``ood:<family>`` - every design of a sampler family (e.g. ``ood:random``) is the test set;
      the rest is group-split into train/val
    """
    n = len(toks); rng = np.random.default_rng(seed)
    if mode == "random":
        perm = rng.permutation(n)
        n_tr, n_va = int(split[0] * n), int(split[1] * n)
        return {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    comp = _hamming_components(toks)
    test_fixed = None
    if mode.startswith("ood:"):
        fam = mode.split(":", 1)[1]
        is_t = np.asarray(source).astype(str) == fam
        bad = set(comp[is_t].tolist())                    # drop clusters touching the OOD family
        test_fixed = np.where(is_t)[0]
        keep = np.array([c not in bad for c in comp]) & ~is_t
        split = (split[0] / (split[0] + split[1]), split[1] / (split[0] + split[1]), 0.0)
    else:
        keep = np.ones(n, bool)
    groups = {}
    for i in np.where(keep)[0]:
        groups.setdefault(comp[i], []).append(i)
    keys = list(groups); rng.shuffle(keys)
    m = keep.sum(); targets = np.cumsum(split) * m
    out = {"train": [], "val": [], "test": []}; c = 0
    for k in keys:
        name = "train" if c < targets[0] else "val" if c < targets[1] else "test"
        out[name] += groups[k]; c += len(groups[k])
    out = {k: np.array(sorted(v), dtype=np.int64) for k, v in out.items()}
    if test_fixed is not None:
        out["test"] = test_fixed
    return out


def load_dataset(data_dir: str, seed: int = 0, split=(0.8, 0.1, 0.1), mode: str = "group"):
    d = np.load(os.path.join(data_dir, "dataset.npz"), allow_pickle=False)
    ds = load_design_space(data_dir)
    toks = d["tokens"].astype(np.int64)
    s11 = d["s11"]
    sdb = np.clip(d["s11_db"], DB_FLOOR, 0.0).astype(np.float32)
    n = len(toks)
    # frozen, cached split (keyed by dataset size / mode / seed / fractions) for reproducibility
    tag = f"{mode.replace(':', '-')}_s{seed}_n{n}_" + "-".join(f"{x:g}" for x in split)
    cache = os.path.join(data_dir, "splits", f"{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache); idx = {k: z[k] for k in ("train", "val", "test")}
    else:
        idx = make_split(toks, d["source"], seed, split, mode)
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache, **idx)
        except OSError:
            pass
    imgs = np.stack([design_image(ds, t) for t in toks])
    return {"split_hash": split_hash(toks, idx),
        "ds": ds, "freqs": d["freqs"], "tokens": toks, "imgs": imgs,
        "s11": np.stack([s11.real, s11.imag], -1).astype(np.float32), "s11_db": sdb,
        "source": d["source"], "idx": idx,
    }


def split_hash(toks: np.ndarray, idx: dict) -> str:
    """Content hash of the split (sorted test + val design bytes): identical splits <=> identical
    hash, independent of array order. Stored by every training run and checked by the evaluator."""
    import hashlib
    h = hashlib.sha1()
    for part in ("val", "test"):
        for b in sorted(toks[i].astype(np.uint8).tobytes() for i in idx[part]):
            h.update(b)
        h.update(b"|")
    return h.hexdigest()[:12]


def spec_from_s11_db(s11_db: np.ndarray) -> np.ndarray:
    """Fully specified spec from a simulated curve: matched where S11 < -10 dB."""
    return np.where(s11_db < MATCH_DB, MUST_MATCH, MUST_UNMATCH).astype(np.int64)


def random_dont_care(spec: torch.Tensor, p_uncond: float = 0.1, p_partial: float = 0.6,
                     generator: torch.Generator | None = None, p_band: float = 0.5) -> torch.Tensor:
    """Spec augmentation for training.

    * with prob p_uncond: everything don't-care (enables classifier-free guidance)
    * with prob p_partial: a partial spec, either
        - (fraction p_band) *band-style*: 1-3 match-only windows inside the design's matched
          regions (2-27 bins), optionally + "unmatched elsewhere" outside a guard - this mirrors
          how users write specs (WiFi2.4 = 3 bins), or
        - random windows mixing match/unmatch states (5-27 bins)
    * otherwise: full spec.
    """
    B, F = spec.shape
    out = spec.clone()
    u = torch.rand(B, generator=generator)
    for b in range(B):
        if u[b] < p_uncond:
            out[b] = DONT_CARE
        elif u[b] < p_uncond + p_partial:
            matched = torch.nonzero(spec[b] == MUST_MATCH).flatten()
            band_style = float(torch.rand(1, generator=generator)) < p_band and len(matched) > 0
            keep = torch.zeros(F, dtype=torch.bool)
            if band_style:
                # contiguous matched runs
                m = (spec[b] == MUST_MATCH).int()
                edges = torch.diff(torch.cat([torch.zeros(1, dtype=torch.int), m, torch.zeros(1, dtype=torch.int)]))
                starts = torch.nonzero(edges == 1).flatten(); ends = torch.nonzero(edges == -1).flatten()
                n_b = min(len(starts), int(torch.randint(1, 4, (1,), generator=generator)))
                pick = torch.randperm(len(starts), generator=generator)[:n_b]
                new = torch.full((F,), DONT_CARE, dtype=spec.dtype)
                for r in pick.tolist():
                    s0, e0 = int(starts[r]), int(ends[r])
                    w = int(torch.randint(2, max(3, min(e0 - s0, 27) + 1), (1,), generator=generator))
                    w = min(w, e0 - s0)
                    s1 = s0 + int(torch.randint(0, e0 - s0 - w + 1, (1,), generator=generator))
                    new[s1:s1 + w] = MUST_MATCH
                if float(torch.rand(1, generator=generator)) < 0.3:   # selective / notch style
                    guard = 4
                    near = torch.zeros(F, dtype=torch.bool)
                    for r in pick.tolist():
                        near[max(0, int(starts[r]) - guard):int(ends[r]) + guard] = True
                    far = ~near & (spec[b] == MUST_UNMATCH)
                    new[far] = MUST_UNMATCH
                out[b] = new
            else:
                for _ in range(int(torch.randint(1, 4, (1,), generator=generator))):
                    w = int(torch.randint(F // 20, F // 4, (1,), generator=generator))
                    s = int(torch.randint(0, F - w, (1,), generator=generator))
                    keep[s:s + w] = True
                out[b, ~keep] = DONT_CARE
    return out


def band_spec(freqs: np.ndarray, bands_ghz, unmatched_elsewhere: bool = False,
              guard_ghz: float = 0.2, cover: bool = False) -> np.ndarray:
    """User-level spec: S11 < -10 dB inside each (lo, hi) GHz band.

    If unmatched_elsewhere, frequencies further than guard_ghz from every band
    must be unmatched (S11 > -10 dB), i.e. a filtering / band-selective spec.

    cover=False: exact rasterisation (bins whose frequency lies in [lo, hi]); used for
    verification on the fine grid. cover=True: conservative rasterisation for a coarse
    *conditioning* grid - every bin whose cell [f - df/2, f + df/2] overlaps a band is
    must-match, so a band narrower than the grid step is never dropped.
    """
    f = freqs / 1e9
    half = 0.5 * float(np.median(np.diff(f))) if (cover and len(f) > 1) else 0.0
    spec = np.full(len(f), DONT_CARE, np.int64)
    if unmatched_elsewhere:
        far = np.ones(len(f), bool)
        for lo, hi in bands_ghz:
            far &= (f < lo - guard_ghz) | (f > hi + guard_ghz)
        spec[far] = MUST_UNMATCH
    for lo, hi in bands_ghz:
        spec[(f + half >= lo) & (f - half <= hi)] = MUST_MATCH
    return spec


def band_success(s11_db: np.ndarray, freqs: np.ndarray, bands_ghz) -> np.ndarray:
    """Per-band success (exact rasterisation): every bin inside the band is matched. (..., n_bands)."""
    f = freqs / 1e9; s11_db = np.asarray(s11_db)
    return np.stack([(s11_db[..., (f >= lo) & (f <= hi)] <= MATCH_DB).all(-1) for lo, hi in bands_ghz], -1)


def spec_violation(s11_db: np.ndarray, spec: np.ndarray) -> np.ndarray:
    """Mean dB violation of a spec, shape (...,). 0 means fully satisfied."""
    s11_db = np.asarray(s11_db); spec = np.asarray(spec)
    v = np.where(spec == MUST_MATCH, np.maximum(s11_db - MATCH_DB, 0), 0.0)
    v = v + np.where(spec == MUST_UNMATCH, np.maximum(MATCH_DB - s11_db, 0), 0.0)
    n = np.maximum((spec != DONT_CARE).sum(-1), 1)
    return v.sum(-1) / n


def spec_satisfied(s11_db: np.ndarray, spec: np.ndarray, tol_db: float = 0.0) -> np.ndarray:
    s11_db = np.asarray(s11_db); spec = np.asarray(spec)
    ok_m = np.where(spec == MUST_MATCH, s11_db <= MATCH_DB + tol_db, True)
    ok_u = np.where(spec == MUST_UNMATCH, s11_db >= MATCH_DB - tol_db, True)
    return (ok_m & ok_u).all(-1)


def spec_coverage(s11_db: np.ndarray, spec: np.ndarray) -> np.ndarray:
    """Class-balanced coverage: mean over the constraint classes present in the spec
    (must-match, must-unmatch) of the fraction of their bins that are satisfied. A
    non-radiating design therefore gets at most 0.5 on a band-selective spec (it satisfies
    only the unmatched bins), instead of ~0.8 with a plain bin average."""
    s11_db = np.asarray(s11_db); spec = np.asarray(spec)
    parts = []
    for cls, ok in ((MUST_MATCH, s11_db <= MATCH_DB), (MUST_UNMATCH, s11_db >= MATCH_DB)):
        m = spec == cls
        if m.any():
            parts.append((ok & m).sum(-1) / m.sum(-1))
    return np.mean(parts, 0) if parts else np.ones(s11_db.shape[:-1])


# Benchmark spec suite (sub-6 GHz wireless bands)
BENCHMARK_SPECS = {
    "WiFi2.4":        dict(bands=[(2.40, 2.50)]),
    "n78":            dict(bands=[(3.30, 3.80)]),
    "WiFi5":          dict(bands=[(5.15, 5.85)]),
    "dual_2.4_5.8":   dict(bands=[(2.40, 2.50), (5.15, 5.85)]),
    "dual_2.4_3.5":   dict(bands=[(2.40, 2.50), (3.30, 3.80)]),
    "tri_2.4_3.5_5.8": dict(bands=[(2.40, 2.50), (3.30, 3.80), (5.15, 5.85)]),
    "wide_3_6":       dict(bands=[(3.00, 6.00)]),
    "notch_2.4_5.8":  dict(bands=[(2.40, 2.50), (5.15, 5.85)], unmatched_elsewhere=True),
}


def benchmark_spec_defs() -> dict:
    """{name: (bands_ghz, unmatched_elsewhere)} - the grid-independent definition."""
    return {k: (v["bands"], v.get("unmatched_elsewhere", False)) for k, v in BENCHMARK_SPECS.items()}


def benchmark_specs(freqs: np.ndarray, cover: bool = False) -> dict:
    return {k: band_spec(freqs, b, u, cover=cover) for k, (b, u) in benchmark_spec_defs().items()}


def user_spec_defs(n: int = 50, seed: int = 123) -> dict:
    """'User-style' specs not derived from any design: 1-3 random non-overlapping bands
    (centre 1.8-6.6 GHz, width 0.1-0.8 GHz), 25% with 'unmatched elsewhere'.
    Returns {name: (bands_ghz, unmatched_elsewhere)}; the first n are a prefix of any larger n."""
    rng = np.random.default_rng(seed); out = {}
    while len(out) < n:
        k = int(rng.integers(1, 4)); bands = []
        for _ in range(50):
            if len(bands) == k:
                break
            c, w = rng.uniform(1.8, 6.6), rng.uniform(0.1, 0.8)
            lo, hi = c - w / 2, c + w / 2
            if lo < 1.6 or hi > 6.9 or any(lo < b[1] + 0.4 and hi > b[0] - 0.4 for b in bands):
                continue
            bands.append((round(lo, 2), round(hi, 2)))
        bands.sort()
        sel = bool(rng.random() < 0.25)
        out[f"user_{len(out):03d}"] = (bands, sel)
    return out


def user_specs(freqs: np.ndarray, n: int = 50, seed: int = 123, cover: bool = False) -> dict:
    return {k: band_spec(freqs, b, u, cover=cover) for k, (b, u) in user_spec_defs(n, seed).items()}


def spec_feasibility(s11_db: np.ndarray, specs: dict) -> dict:
    """Number of dataset designs that already satisfy each spec (feasibility evidence)."""
    return {k: int(spec_satisfied(s11_db, v[None]).sum()) for k, v in specs.items()}
