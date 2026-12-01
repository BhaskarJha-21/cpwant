"""Token positions and the local neighbourhood used for constrained decoding."""
from __future__ import annotations

import numpy as np

from cpwgen.geometry import DesignSpace


def token_positions(ds: DesignSpace) -> np.ndarray:
    """(T, 3) array of (region, row, col) for each token in decoding order."""
    pos = []
    for r in range(ds.R):
        for c in range(ds.Ch):
            pos.append((0, r, c))           # radiator: row from feed, col from centre
    for r in range(ds.G):
        for c in range(ds.Cg):
            pos.append((1, r, c))           # ground band: row from top, col from slot
    return np.array(pos, np.int64)


def diagonal_neighbours(ds: DesignSpace):
    """For each token i, the three earlier cells of the 2x2 block it completes.

    Returns (check, left, prev, prevleft, prev_const, prevleft_const):
      * check[i]          - whether token i completes a block that must be checked
      * left/prev/prevleft- token indices (or -1 for a virtual cell)
      * *_const           - value of a virtual cell (feed row below radiator row 0)

    Blocks that touch the mirror seam, the metal frame around the ground band,
    or the air above it can never form a corner-only contact (proved by case
    analysis in geometry.py), so only interior blocks are checked.
    """
    T = ds.n_tokens
    check = np.zeros(T, bool)
    left = -np.ones(T, np.int64); prev = -np.ones(T, np.int64); prevleft = -np.ones(T, np.int64)
    prev_const = np.zeros(T, np.int64); prevleft_const = np.zeros(T, np.int64)
    # feed contact cells in the virtual row below radiator row 0 (half columns)
    feed_cols = {c for c in range(ds.Ch) if (c + 0.5) * ds.pix < ds.w_feed / 2 + ds.pix / 2}
    for r in range(ds.R):
        for c in range(ds.Ch):
            i = r * ds.Ch + c
            if c == 0:
                continue
            check[i] = True
            left[i] = i - 1
            if r == 0:
                prev_const[i] = int(c in feed_cols)
                prevleft_const[i] = int((c - 1) in feed_cols)
            else:
                prev[i] = i - ds.Ch
                prevleft[i] = i - ds.Ch - 1
    off = ds.n_rad
    for r in range(1, ds.G):
        for c in range(1, ds.Cg):
            i = off + r * ds.Cg + c
            check[i] = True
            left[i] = i - 1; prev[i] = i - ds.Cg; prevleft[i] = i - ds.Cg - 1
    return check, left, prev, prevleft, prev_const, prevleft_const
