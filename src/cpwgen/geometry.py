"""Design space for pixelated, mirror-symmetric CPW-fed antennas.

Coordinate system (mm): x across the board (feed axis at x = 0), y along the
board (port at y = 0), z normal (metal on the top face z = h).

Layout (top view)::

        +---------------------------------------+  y = L_sub
        |      radiator pixel grid (R rows)     |
        |    [mirror-symmetric about x = 0]     |
        +-------------------+-------------------+  y = y_rad0
        |  gnd pixel band   | f |   gnd pixel   |
        |   (G rows)        | e |   band        |
        |-------------------| e |---------------|
        |  solid CPW ground | d | solid ground  |
        +-------------------+---+---------------+  y = 0 (port)

Only the left half (columns with x < 0) is a free variable; the right half is
its mirror image. A design is therefore a binary vector of length
``n_tokens = R*Ch + G*Cg`` (radiator half + one ground band), which is what the
generative models produce.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from functools import cached_property
import math

import numpy as np
from scipy import ndimage
from scipy.special import ellipk


# --------------------------------------------------------------------------
# CPW line impedance (conformal mapping, CPW on finite-thickness substrate,
# no backside ground).  Simons, "Coplanar Waveguide Circuits", eqs. 2.29-2.31.
# --------------------------------------------------------------------------
def _k_ratio(k: float) -> float:
    """K(k)/K(k') with k' = sqrt(1-k^2); scipy ellipk takes m = k^2."""
    kp = math.sqrt(1.0 - k * k)
    return ellipk(k * k) / ellipk(kp * kp)


def cpw_z0(w: float, g: float, h: float, er: float) -> tuple[float, float]:
    """Return (Z0 [ohm], eps_eff) of a CPW with strip w, gap g on substrate h."""
    a, b = w / 2.0, w / 2.0 + g
    k0 = a / b
    k1 = math.sinh(math.pi * a / (2 * h)) / math.sinh(math.pi * b / (2 * h))
    eps_eff = 1.0 + (er - 1.0) / 2.0 * _k_ratio(k1) / _k_ratio(k0)
    z0 = 30.0 * math.pi / math.sqrt(eps_eff) / _k_ratio(k0)
    return z0, eps_eff


def cpw_gap_for_z0(w: float, h: float, er: float, z_target: float = 50.0) -> float:
    """Bisection for the slot width g giving Z0 = z_target."""
    lo, hi = 0.02, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        z, _ = cpw_z0(w, mid, h, er)
        if z < z_target:
            lo = mid  # wider gap -> higher impedance
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DesignSpace:
    # substrate (FR4 default)
    er: float = 4.4
    tan_d: float = 0.02
    h: float = 1.6
    W_sub: float = 30.0
    L_sub: float = 40.0
    # CPW feed
    w_feed: float = 3.0
    g_feed: float | None = None          # None -> solved for 50 ohm
    L_gnd: float = 12.0                  # total ground length (solid + pixel band)
    feed_gap_y: float = 1.0              # ground-top to radiator-bottom clearance
    # pixel grids
    pix: float = 2.0                     # pixel pitch (mm)
    R: int = 12                          # radiator rows
    Ch: int = 6                          # radiator half-columns
    G: int = 3                           # ground-band rows
    Cg: int = 6                          # ground-band columns (one side)
    gnd_keepout: float = 0.5             # metal kept next to CPW slot (mm)
    # spectrum
    f_min: float = 1.5e9
    f_max: float = 7.0e9
    n_freq: int = 111

    # ---------------------------------------------------------------- derived
    @cached_property
    def gap(self) -> float:
        return self.g_feed if self.g_feed is not None else cpw_gap_for_z0(
            self.w_feed, self.h, self.er)

    @property
    def y_rad0(self) -> float:
        return self.L_gnd + self.feed_gap_y

    @property
    def n_rad(self) -> int:
        return self.R * self.Ch

    @property
    def n_gnd(self) -> int:
        return self.G * self.Cg

    @property
    def n_tokens(self) -> int:
        return self.n_rad + self.n_gnd

    @property
    def freqs(self) -> np.ndarray:
        return np.linspace(self.f_min, self.f_max, self.n_freq)

    def check(self) -> None:
        top = self.y_rad0 + self.R * self.pix
        assert top <= self.L_sub - 0.5, f"radiator grid ({top} mm) exceeds board"
        assert 2 * self.Ch * self.pix <= self.W_sub, "radiator grid wider than board"
        x_slot = self.w_feed / 2 + self.gap + self.gnd_keepout
        assert x_slot + self.Cg * self.pix <= self.W_sub / 2 + 1e-9, "gnd band too wide"
        assert self.G * self.pix < self.L_gnd, "gnd band taller than ground"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["g_feed"] = self.gap
        return d

    # ------------------------------------------------------------ token <-> grid
    def split(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """tokens (n_tokens,) -> radiator half (R, Ch), ground band (G, Cg).

        Token order: radiator rows bottom->top, each row from the centre
        outward; then ground rows top->bottom (nearest the radiator first),
        each from the slot outward. Nearby cells are therefore close in the
        sequence, which helps the autoregressive model.
        """
        t = np.asarray(tokens, dtype=np.uint8).reshape(-1)
        assert t.size == self.n_tokens
        rad = t[: self.n_rad].reshape(self.R, self.Ch)   # [row, col-from-centre]
        gnd = t[self.n_rad:].reshape(self.G, self.Cg)    # [row-from-top, col-from-slot]
        return rad, gnd

    def join(self, rad: np.ndarray, gnd: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(rad, np.uint8).reshape(-1),
                               np.asarray(gnd, np.uint8).reshape(-1)])

    def full_radiator(self, rad_half: np.ndarray) -> np.ndarray:
        """(R, Ch) centre-outward half -> (R, 2Ch) left-to-right full grid."""
        left = rad_half[:, ::-1]
        return np.concatenate([left, rad_half], axis=1)

    def canvas(self, tokens: np.ndarray, res: float | None = None) -> np.ndarray:
        """Rasterise a full design (both halves, feed, ground) to an image.

        Returns a float32 (H, W) array, row 0 = top of the board, used as the
        input of image-based surrogates and for plotting.
        """
        res = res or self.pix / 2
        H, W = int(round(self.L_sub / res)), int(round(self.W_sub / res))
        img = np.zeros((H, W), np.float32)
        for (x0, y0, x1, y1) in self.metal_rects(tokens):
            c0 = int(round((x0 + self.W_sub / 2) / res)); c1 = int(round((x1 + self.W_sub / 2) / res))
            r1 = H - int(round(y0 / res)); r0 = H - int(round(y1 / res))
            img[max(r0, 0):min(r1, H), max(c0, 0):min(c1, W)] = 1.0
        return img

    # ------------------------------------------------------------ geometry
    def metal_rects(self, tokens: np.ndarray) -> list[tuple[float, float, float, float]]:
        """All top-layer metal as axis-aligned rectangles (x0, y0, x1, y1)."""
        rad, gnd = self.split(tokens)
        rects: list[tuple[float, float, float, float]] = []
        p, wf, g = self.pix, self.w_feed, self.gap
        # feed line: port to radiator grid bottom
        rects.append((-wf / 2, 0.0, wf / 2, self.y_rad0))
        # radiator: merge horizontal runs per row to keep the CSX model small
        full = self.full_radiator(rad)
        x_left = -self.Ch * p
        for r in range(self.R):
            y0 = self.y_rad0 + r * p
            for c0, c1 in _runs(full[r]):
                rects.append((x_left + c0 * p, y0, x_left + c1 * p, y0 + p))
        # ground: solid part + keep-out strip + pixel band, both sides mirrored
        x_in = wf / 2 + g
        y_band0 = self.L_gnd - self.G * p
        for s in (-1, 1):
            def box(xa, ya, xb, yb):
                lo, hi = sorted((s * xa, s * xb))
                rects.append((lo, ya, hi, yb))
            box(x_in, 0.0, self.W_sub / 2, y_band0)                       # solid
            box(x_in, y_band0, x_in + self.gnd_keepout, self.L_gnd)       # keep-out
            xb0 = x_in + self.gnd_keepout
            for r in range(self.G):                                       # r=0 top row
                ya = self.L_gnd - (r + 1) * p
                for c0, c1 in _runs(gnd[r]):
                    box(xb0 + c0 * p, ya, xb0 + c1 * p, ya + p)
            # remainder of the band beyond the pixel columns stays solid metal
            x_end = xb0 + self.Cg * p
            if x_end < self.W_sub / 2 - 1e-9:
                box(x_end, y_band0, self.W_sub / 2, self.L_gnd)
        return rects


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Start/stop indices of consecutive 1-runs in a 1-D binary array."""
    r = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return list(zip(r[::2], r[1::2]))


# --------------------------------------------------------------------------
# Fabrication / validity rules
# --------------------------------------------------------------------------
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def diagonal_violations(grid: np.ndarray) -> np.ndarray:
    """Boolean (H-1, W-1) map of 2x2 blocks that touch only at a corner.

    Corner-only contacts are point connections: unmanufacturable and
    mesh-dependent in FDTD, so they are forbidden.
    """
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    p1 = (a == 1) & (d == 1) & (b == 0) & (c == 0)
    p2 = (b == 1) & (c == 1) & (a == 0) & (d == 0)
    return p1 | p2


def radiator_with_feed(ds: DesignSpace, rad_half: np.ndarray) -> np.ndarray:
    """Full radiator grid with a virtual row 0 marking the feed-contact cells."""
    full = ds.full_radiator(rad_half)
    feed_row = np.zeros((1, full.shape[1]), np.uint8)
    p = ds.pix
    x = -ds.Ch * p + (np.arange(full.shape[1]) + 0.5) * p
    feed_row[0, np.abs(x) < ds.w_feed / 2 + p / 2] = 1
    return np.concatenate([feed_row, full], axis=0)   # row 0 = feed side


def floating_islands(ds: DesignSpace, rad_half: np.ndarray) -> np.ndarray:
    """Mask (R, 2Ch) of radiator pixels not 4-connected to the feed."""
    g = radiator_with_feed(ds, rad_half)
    lab, _ = ndimage.label(g, structure=FOUR)
    keep = np.unique(lab[0][g[0] == 1])
    keep = keep[keep > 0]
    connected = np.isin(lab, keep)
    return (g == 1)[1:] & ~connected[1:]


def gnd_floating(ds: DesignSpace, gnd: np.ndarray) -> np.ndarray:
    """Ground-band pixels not connected to the solid ground / keep-out strip."""
    G, C = gnd.shape
    pad = gnd_padded(gnd)
    lab, _ = ndimage.label(pad, structure=FOUR)
    root = lab[G, 0]
    return (pad[:G, 1:C + 1] == 1) & (lab[:G, 1:C + 1] != root)


def gnd_padded(gnd: np.ndarray) -> np.ndarray:
    """Ground band framed by the metal around it.

    Row G = solid ground below, column 0 = keep-out strip at the CPW slot,
    column C+1 = solid ground remainder towards the board edge.
    """
    G, C = gnd.shape
    pad = np.ones((G + 1, C + 2), np.uint8)
    pad[:G, 1:C + 1] = gnd
    return pad


def is_valid(ds: DesignSpace, tokens: np.ndarray) -> dict:
    rad, gnd = ds.split(tokens)
    full = ds.full_radiator(rad)
    gfeed = radiator_with_feed(ds, rad)
    res = {
        "diag_rad": int(diagonal_violations(gfeed).sum()),
        "diag_gnd": int(diagonal_violations(gnd_padded(gnd)).sum()),
        "islands_rad": int(floating_islands(ds, rad).sum()),
        "islands_gnd": int(gnd_floating(ds, gnd).sum()),
        "feed_contact": bool(full[0][np.abs(-ds.Ch * ds.pix + (np.arange(full.shape[1]) + 0.5) * ds.pix) < ds.w_feed / 2 + ds.pix / 2].any()),
    }
    res["valid"] = (res["diag_rad"] == 0 and res["diag_gnd"] == 0 and res["islands_rad"] == 0
                    and res["islands_gnd"] == 0 and res["feed_contact"])
    return res


def repair(ds: DesignSpace, tokens: np.ndarray, rng: np.random.Generator | None = None,
           max_iter: int = 20) -> np.ndarray:
    """Project a layout onto the valid set.

    1. resolve corner-only contacts by filling one of the two empty cells
       (fill keeps more metal and preserves connectivity better than erasing);
    2. delete floating islands; 3. guarantee a feed contact.
    Works on the half grid so the result stays exactly symmetric.
    """
    rng = rng or np.random.default_rng()
    rad, gnd = (a.copy() for a in ds.split(tokens))
    for _ in range(max_iter):
        changed = False
        # --- radiator diagonals (check on full grid incl. feed row)
        g = radiator_with_feed(ds, rad)
        viol = np.argwhere(diagonal_violations(g))
        for (r, c) in viol:
            cells = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
            empty = [(rr, cc) for rr, cc in cells if g[rr, cc] == 0 and rr > 0]
            if not empty:
                continue
            rr, cc = empty[rng.integers(len(empty))]
            half_c = cc - ds.Ch if cc >= ds.Ch else ds.Ch - 1 - cc
            rad[rr - 1, half_c] = 1
            changed = True
            break
        # --- ground diagonals
        gp = gnd_padded(gnd)
        viol = np.argwhere(diagonal_violations(gp))
        if len(viol):
            r, c = viol[0]
            cells = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
            empty = [(rr, cc) for rr, cc in cells if gp[rr, cc] == 0]
            rr, cc = empty[rng.integers(len(empty))]   # empties are always band cells
            gnd[rr, cc - 1] = 1
            changed = True
        if not changed:
            break
    # islands
    isl = floating_islands(ds, rad)
    if isl.any():
        right = isl[:, ds.Ch:] | isl[:, :ds.Ch][:, ::-1]
        rad[right] = 0
    gnd[gnd_floating(ds, gnd)] = 0
    # feed contact: the bottom centre cell(s) must be metal
    n_feed = max(1, int(math.ceil((ds.w_feed / 2) / ds.pix)))
    if not rad[0, :n_feed].any():
        rad[0, :n_feed] = 1
    out = ds.join(rad, gnd)
    # repairing islands can, rarely, recreate a diagonal; iterate once more
    if not is_valid(ds, out)["valid"] and max_iter > 0:
        return repair(ds, out, rng, max_iter - 1)
    return out
