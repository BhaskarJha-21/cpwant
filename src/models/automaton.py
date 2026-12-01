"""Exact layout-rule automaton for constrained decoding.

The valid set V (rules R1 no corner-only contacts, R2 every metal pixel 4-connected to the feed
(radiator) or to the surrounding ground metal (ground band), R3 radiator touches the feed) is a
regular language over the decoding order of ``models.positions.token_positions``:

* radiator (R x Ch tokens, row-major from the feed, centre outward): a *frontier* automaton whose
  state is the connectivity partition of the last Ch cells (canonically relabelled), which of
  them is connected to the feed, the value of the diagonal cell needed for R1, and a flag that
  the feed component has been closed off (no further metal allowed);
* ground band (G x Cg tokens): small enough (2^18) to enumerate exactly; the states are the
  valid prefixes.

A backward pass keeps only *live* states (at least one accepting completion). Masking every
token whose successor is not live gives a decoder that is

  sound     - every completed sequence is in V,
  complete  - every layout in V has non-zero probability under any model with full-support logits,
  dead-end free - at every step at least one token is allowed,

and the same transition tables give the exact count |V| and uniform sampling from V.
Tables are small (radiator <= 361 live states per position; the ground band, stored as an
unminimised prefix tree, <= 38,098) and are applied on-device by indexing.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch

from cpwgen.geometry import DesignSpace


# ----------------------------------------------------------------------------- radiator DFA
def _canon(lab, feed, pl, closed):
    m = {}; out = []
    for x in lab:
        if x == 0:
            out.append(0)
        else:
            if x not in m:
                m[x] = len(m) + 1
            out.append(m[x])
    return (tuple(out), m.get(feed, 0) if feed else 0, pl, closed)


def _rad_step(state, r, c, v, C):
    """Transition for radiator cell (r, c) taking value v; None = rule violated / can't recover."""
    lab, feed, pl, closed = state
    lab = list(lab)
    if r == 0 and c == 0 and v == 0:
        return None                                   # R3: the centre cell of row 0 touches the feed
    if closed and v == 1:
        return None                                   # feed component already sealed off
    above = lab[c]; left = lab[c - 1] if c > 0 else 0
    a_val, l_val = int(bool(above)), int(bool(left))
    if c > 0:                                         # R1 on block (r-1,c-1),(r-1,c),(r,c-1),(r,c)
        if pl == 1 and a_val == 0 and l_val == 0 and v == 1:
            return None
        if pl == 0 and a_val == 1 and l_val == 1 and v == 0:
            return None                               # (mirror-seam blocks are symmetric: never violate)
    new_pl = a_val
    if v == 1:
        nl = max(lab) + 1
        for nb in (above, left):
            if nb:
                lab = [nl if x == nb else x for x in lab]
                if feed == nb:
                    feed = nl
        lab[c] = nl
    else:
        lab[c] = 0
        if above and above not in lab:                # a component just left the frontier for good
            if feed == above:
                if any(lab):
                    return None                       # remaining metal can never reach the feed
                closed = True; feed = 0
            else:
                return None                           # R2: floating island
    if c == C - 1:
        new_pl = 0
    return _canon(lab, feed, new_pl, closed)


def _rad_accept(state):
    lab, feed, pl, closed = state
    return closed or all(x == 0 or x == feed for x in lab)


def _feed_cols(ds):
    return [c for c in range(ds.Ch) if (c + 0.5) * ds.pix < ds.w_feed / 2 + ds.pix / 2]


def _build_radiator(ds):
    R, C = ds.R, ds.Ch
    fc = set(_feed_cols(ds))
    init = _canon([1 if c in fc else 0 for c in range(C)], 1, 0, False)
    assert fc == {0}, "R3 encoding assumes the feed touches only the centre half-column"
    layers = [[init]]; trans = []
    for r in range(R):
        for c in range(C):
            idx = {}; tr = []
            for s in layers[-1]:
                row = []
                for v in (0, 1):
                    s2 = _rad_step(s, r, c, v, C)
                    if s2 is not None and s2 not in idx:
                        idx[s2] = len(idx)
                    row.append(-1 if s2 is None else idx[s2])
                tr.append(row)
            trans.append(np.array(tr, np.int64).reshape(-1, 2))
            layers.append(list(idx))
    acc = np.array([_rad_accept(s) for s in layers[-1]])
    return layers, trans, acc


# ----------------------------------------------------------------------------- ground band
def _ground_valid_all(G, C):
    """Validity of all 2^(G*C) ground bands (token order: rows top->bottom, cols from the slot)."""
    n = G * C; N = 1 << n
    codes = np.arange(N, dtype=np.int64)
    bits = ((codes[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.uint8).reshape(N, G, C)
    pad = np.ones((N, G + 1, C + 2), np.uint8); pad[:, :G, 1:C + 1] = bits
    a, b, c, d = pad[:, :-1, :-1], pad[:, :-1, 1:], pad[:, 1:, :-1], pad[:, 1:, 1:]
    diag = (((a == 1) & (d == 1) & (b == 0) & (c == 0)) | ((b == 1) & (c == 1) & (a == 0) & (d == 0))).any((1, 2))
    reach = np.zeros_like(pad, bool); reach[:, G, :] = True; reach[:, :, 0] = True; reach[:, :, -1] = True
    metal = pad == 1
    for _ in range(G * C + 2):                         # flood fill from the frame
        nb = reach.copy()
        nb[:, 1:] |= reach[:, :-1]; nb[:, :-1] |= reach[:, 1:]
        nb[:, :, 1:] |= reach[:, :, :-1]; nb[:, :, :-1] |= reach[:, :, 1:]
        nb &= metal
        if (nb == reach).all():
            break
        reach = nb
    island = (metal & ~reach).any((1, 2))
    return ~diag & ~island


def _build_ground(ds):
    G, C = ds.G, ds.Cg; n = G * C
    valid = np.flatnonzero(_ground_valid_all(G, C)).astype(np.int64)
    prefixes = [np.unique(valid >> (n - L)) for L in range(n + 1)]   # live prefixes of each length
    trans = []
    for L in range(n):
        cur, nxt = prefixes[L], prefixes[L + 1]
        tr = np.full((len(cur), 2), -1, np.int64)
        for v in (0, 1):
            cand = cur * 2 + v
            j = np.searchsorted(nxt, cand)
            ok = (j < len(nxt)) & (nxt[np.minimum(j, len(nxt) - 1)] == cand)
            tr[ok, v] = j[ok]
        trans.append(tr)
    return trans, len(valid), valid


# ----------------------------------------------------------------------------- full automaton
class LayoutAutomaton:
    """Exact live-state transition tables over the full token sequence.

    ``trans[i]`` is (n_states_i, 2): successor state id at position i+1 for token 0/1, or -1 if the
    token is forbidden (rule violated, or no accepting completion exists). State 0 is the start.
    """

    def __init__(self, ds: DesignSpace):
        self.ds = ds
        layers, rtr, acc = _build_radiator(ds)
        # backward liveness + completion counts (Python ints: counts exceed int64)
        cnt = [None] * (len(rtr) + 1)
        cnt[-1] = [int(a) for a in acc]
        for i in range(len(rtr) - 1, -1, -1):
            cnt[i] = [sum(cnt[i + 1][j] for j in row if j >= 0) for row in rtr[i]]
        # prune to live states and renumber
        keep = [np.array([k for k, n in enumerate(c) if n > 0], np.int64) for c in cnt]
        newid = []
        for i, kp in enumerate(keep):
            m = -np.ones(len(cnt[i]), np.int64); m[kp] = np.arange(len(kp)); newid.append(m)
        trans = []
        for i, tr in enumerate(rtr):
            t = tr[keep[i]]
            t = np.where(t >= 0, newid[i + 1][np.maximum(t, 0)], -1)
            trans.append(t)
        n_rad_valid = cnt[0][0]
        # radiator end -> ground start: every live final radiator state maps to ground state 0
        gtr, n_gnd_valid, self.gnd_codes = _build_ground(ds)
        last = trans[-1]                                  # successors index final-layer live states
        n_final = len(keep[-1])
        assert (last[last >= 0] < n_final).all()
        trans[-1] = np.where(last >= 0, 0, -1)            # collapse: all accepting rad states -> gnd start
        self.trans = trans + gtr
        self.counts_rad = [[cnt[i][k] for k in keep[i]] for i in range(len(keep))]
        self.n_valid_rad, self.n_valid_gnd = n_rad_valid, n_gnd_valid
        self.n_valid = n_rad_valid * n_gnd_valid
        self.max_states = max(len(t) for t in self.trans)
        self._dev_cache = {}
        # per-position completion counts for uniform sampling (radiator part exact; ground part)
        self._gnd_counts = self._ground_counts(ds)

    def _ground_counts(self, ds):
        n = ds.G * ds.Cg; gtr = self.trans[ds.n_rad:]
        cnt = [None] * (n + 1)
        cnt[n] = np.ones(len(gtr[-1]) and int(gtr[-1].max()) + 1, dtype=object)
        for L in range(n - 1, -1, -1):
            t = gtr[L]
            cnt[L] = np.array([sum(cnt[L + 1][j] for j in row if j >= 0) for row in t], dtype=object)
        return cnt

    # ---------------------------------------------------------------- numpy API
    def accepts(self, tokens: np.ndarray) -> bool:
        s = 0
        for i, v in enumerate(np.asarray(tokens).reshape(-1)):
            s = self.trans[i][s, int(v)]
            if s < 0:
                return False
        return True

    def allowed_along(self, tokens: np.ndarray) -> np.ndarray:
        """(B, T, 2) bool: which tokens the automaton allows at each step of the given sequences
        (the prefix is the true sequence; after the first violation every entry is True)."""
        tokens = np.atleast_2d(tokens); B, T = tokens.shape
        out = np.ones((B, T, 2), bool); s = np.zeros(B, np.int64); alive = np.ones(B, bool)
        for i in range(T):
            t = self.trans[i][np.where(alive, s, 0)]
            out[alive, i] = t[alive] >= 0
            nxt = t[np.arange(B), tokens[:, i]]
            alive &= nxt >= 0; s = np.where(alive, nxt, 0)
        return out

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Exactly uniform samples from the valid set (uses completion counts)."""
        nr = self.ds.n_rad; out = np.zeros((n, self.ds.n_tokens), np.uint8)
        for b in range(n):
            s = 0
            for i in range(self.ds.n_tokens):
                row = self.trans[i][s]
                if i < nr:
                    nxt_cnt = self.counts_rad[i + 1] if i + 1 < nr else None
                    w = [0 if j < 0 else (nxt_cnt[j] if nxt_cnt is not None else 1) for j in row]
                else:
                    L = i - nr
                    w = [0 if j < 0 else self._gnd_counts[L + 1][j] for j in row]
                tot = int(sum(w)); v = int(int(rng.integers(0, tot)) >= int(w[0]))   # exact integer draw
                out[b, i] = v; s = row[v]
        return out

    # ---------------------------------------------------------------- any-order feasibility
    def feasible(self, x: torch.Tensor) -> torch.Tensor:
        """Any-order exact constraint check. x: (B, T) long in {0, 1, 2=undecided}.

        Returns (B, T, 2) bool: entry [b, j, v] is True iff setting x[b, j] = v (keeping every
        other decided token) still admits a completion in V. Radiator: forward-backward
        reachability over the frontier automaton (<= 361 states/position); ground band: match
        against the enumerated valid ground layouts. The two parts are independent (product set).
        Used for exactly constrained *non-autoregressive* (masked) decoding.
        """
        dev = x.device; B, T = x.shape; nr = self.ds.n_rad
        if not hasattr(self, "_rad_t"):
            self._rad_t = {}
        key = str(dev)
        if key not in self._rad_t:
            self._rad_t[key] = ([torch.as_tensor(t, device=dev) for t in self.trans[:nr]],
                                torch.as_tensor(self.gnd_codes, device=dev))
        tabs, codes = self._rad_t[key]
        allow = torch.stack([(x == 2) | (x == 0), (x == 2) | (x == 1)], -1)          # (B, T, 2)
        out = torch.zeros(B, T, 2, dtype=torch.bool, device=dev)
        # ---- radiator: forward reachable F[i] (B, S_i), backward co-reachable Bk[i] (B, S_i)
        F = [torch.zeros(B, tabs[0].shape[0], dtype=torch.bool, device=dev)]; F[0][:, 0] = True
        for i in range(nr):
            t = tabs[i]; n_next = 1 if i == nr - 1 else tabs[i + 1].shape[0]
            nxt = torch.zeros(B, n_next, dtype=torch.uint8, device=dev)
            for v in (0, 1):
                ok = t[:, v] >= 0
                src = (F[i][:, ok] & allow[:, i, v:v + 1]).to(torch.uint8)
                nxt.scatter_reduce_(1, t[ok, v][None].expand(B, -1), src, "amax")
            F.append(nxt.bool())
        Bk = [None] * (nr + 1); Bk[nr] = torch.ones(B, 1, dtype=torch.bool, device=dev)
        for i in range(nr - 1, -1, -1):
            t = tabs[i]; acc = torch.zeros(B, t.shape[0], dtype=torch.bool, device=dev)
            for v in (0, 1):
                ok = t[:, v] >= 0
                g = Bk[i + 1][:, t[:, v].clamp_min(0)] & ok[None]
                # feasibility of value v at position i (ignoring allow[i]; other positions respected)
                out[:, i, v] = (F[i] & g).any(1)
                acc |= g & allow[:, i, v:v + 1]
            Bk[i] = acc
        # ---- ground band: consistency with the enumerated valid layouts
        n = T - nr
        xg = x[:, nr:]
        w = (1 << (n - 1 - torch.arange(n, device=dev))).long()
        mask = ((xg != 2).long() * w).sum(1); val = ((xg == 1).long() * w).sum(1)
        cons = (codes[None] & mask[:, None]) == val[:, None]                           # (B, Nvalid)
        bits = ((codes[:, None] >> (n - 1 - torch.arange(n, device=dev))) & 1).float()  # (Nvalid, n)
        c1 = cons.float() @ bits; c0 = cons.float().sum(1, keepdim=True) - c1
        # for decided ground positions, flipping is checked relative to the others: recompute exactly
        dec = xg != 2
        if dec.any():
            for j in range(n):
                rows = dec[:, j]
                if rows.any():
                    m2 = mask[rows] & ~w[j]; v2 = val[rows] & ~w[j]
                    cj = (codes[None] & m2[:, None]) == v2[:, None]
                    b = ((codes >> (n - 1 - j)) & 1).bool()
                    c1[rows, j] = (cj & b[None]).any(1).float(); c0[rows, j] = (cj & ~b[None]).any(1).float()
        out[:, nr:, 0] = c0 > 0; out[:, nr:, 1] = c1 > 0
        rad_ok = F[nr].any(1)[:, None]; gnd_ok = cons.any(1)[:, None]
        out[:, :nr] &= gnd_ok[..., None]; out[:, nr:] &= rad_ok[..., None]   # product set
        return out

    # ---------------------------------------------------------------- torch API (decoding)
    def tables(self, device):
        key = str(device)
        if key not in self._dev_cache:
            self._dev_cache[key] = [torch.as_tensor(t, device=device) for t in self.trans]
        return self._dev_cache[key]

    def step(self, state: torch.Tensor, i: int, device) -> torch.Tensor:
        """(B,) state ids -> (B, 2) successor ids (-1 = forbidden) at position i."""
        return self.tables(device)[i][state]

    def allowed_teacher(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, T, 2) bool mask for teacher-forced training on *valid* sequences."""
        tabs = self.tables(tokens.device); B, T = tokens.shape
        s = torch.zeros(B, dtype=torch.long, device=tokens.device); out = []
        for i in range(T):
            t = tabs[i][s]
            out.append(t >= 0)
            s = t.gather(1, tokens[:, i:i + 1].long()).squeeze(1).clamp_min(0)
        return torch.stack(out, 1)


@lru_cache(maxsize=4)
def _cached(key):
    import json
    return LayoutAutomaton(DesignSpace(**json.loads(key)))


def get_automaton(ds: DesignSpace) -> LayoutAutomaton:
    import json
    return _cached(json.dumps(ds.to_dict(), sort_keys=True))
