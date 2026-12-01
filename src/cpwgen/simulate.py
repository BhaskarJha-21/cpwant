"""openEMS FDTD simulation of a pixelated CPW-fed antenna.

CPW excitation: two in-plane lumped ports (100 ohm each) bridge the two CPW
slots at the board edge, both oriented signal -> ground and driven in phase.
In parallel they form a 50 ohm source; the antenna input impedance is
Zin = V / (I1 + I2) and S11 is referred to 50 ohm.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from .geometry import DesignSpace

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12


@dataclass
class SimSettings:
    # Mesh defaults chosen by the convergence study (results/mesh_convergence.json):
    # lambda/30 + 3 slot cells + 6 substrate cells -> 0.36 dB MAE vs a lambda/60 reference.
    margin: float = 25.0          # air margin around the board (mm); 25 vs 40 mm agree
    res_board: float | None = None  # max cell in/near board (mm); None -> lambda_min/30 in substrate
    res_air: float | None = None    # max cell in air;  None -> lambda_min/15 in air
    gap_cells: int = 3            # cells across each CPW slot
    sub_cells: int = 6            # cells across substrate thickness
    port_len: float = 0.5         # port sheet length along y (mm)
    boundary: str = "PML_8"       # PML_8 (default: MUR leaves a -31 dB static energy floor)
    end_criteria: float = 1e-4    # -40 dB energy decay
    max_ts: int = 60000
    threads: int = 2
    engine: str | None = "gpu"    # Metal GPU engine on Apple Silicon (~3-7x faster); None -> CPU
    farfield: bool = False        # record NF2FF box for gain/efficiency
    ff_freqs: tuple = (2.45e9, 3.5e9, 5.8e9)
    copper_sigma: float | None = None  # if set, conducting sheet (S/m, 35 um) instead of PEC
    fine_df: float | None = None  # if set (Hz), also return S11 on a fine grid (post-processing only)
    loss_f0: float | None = None  # frequency (Hz) at which the kappa loss model matches tan_d (None: band centre)
    thirds: bool = True           # openEMS "thirds rule" at the CPW slot edges (zero-thickness metal edge
                                  # singularity): lines at d/3 inside the metal and 2d/3 inside the slot.
                                  # Default since 2026-11-29 (convergence v2, 12 designs, two lambda/80 refs):
                                  # dataset(l/30 g3) -> verification(l/40 g4) label error 0.14 dB / p90 42 MHz
                                  # with thirds vs 0.36 dB / p90 122 MHz (bias -73 MHz) with lines on edges;
                                  # thirds meshes lie between the two references. Pilot data/v1_edges_pilot
                                  # used thirds=False.
    z_refine: int = 2             # extra z-lines at h -/+ {1..n} * d_slot around the metal plane (field
                                  # singularity normal to the sheet; round-4 critique S-1). Default 2 since
                                  # 2026-11-29: CPW through-line Z0 44.9 -> 49.3 ohm at l/30 g3 s6 for ~1.2x cost
                                  # (z3 49.4, z6 reference 49.2). 0 reproduces convergence v2 / the pilot.


def _mesh_lines(ds: DesignSpace, rects, st: SimSettings):
    """Build fixed x/y/z mesh lines; smoothing is done by CSXCAD."""
    xs, ys = set(), set()
    for x0, y0, x1, y1 in rects:
        xs.update((round(x0, 4), round(x1, 4))); ys.update((round(y0, 4), round(y1, 4)))
    xs.update((-ds.W_sub / 2, ds.W_sub / 2)); ys.update((0.0, ds.L_sub, st.port_len))
    # resolve the CPW slots explicitly
    d = ds.gap / st.gap_cells
    for s in (-1, 1):
        a, b = sorted((s * ds.w_feed / 2, s * (ds.w_feed / 2 + ds.gap)))
        if not st.thirds:
            xs.update(np.round(np.linspace(a, b, st.gap_cells + 1), 4))
        else:
            xs = {x for x in xs if min(abs(x - a), abs(x - b)) > 0.9 * d}   # drop on-edge lines
            n_int = max(int(round(st.gap_cells - 4 / 3)), 1)
            inner = np.linspace(a + 2 * d / 3, b - 2 * d / 3, n_int + 1)
            xs.update(np.round(np.concatenate([[a - d / 3], inner, [b + d / 3]]), 4))
    z = list(np.linspace(0, ds.h, st.sub_cells + 1))
    if st.z_refine:
        dz = ds.gap / st.gap_cells
        extra = [ds.h + s * k * dz for k in range(1, st.z_refine + 1) for s in (-1, 1)]
        # drop uniform substrate lines inside the refined zone so no sliver cell sets the timestep
        lo = ds.h - (st.z_refine + 0.5) * dz
        z = [v for v in z if not (lo < v < ds.h)]
        z = sorted(set(np.round(z + [e for e in extra if 0 < e], 4)))
        z = _merge(z, tol=0.01)
    return _merge(xs), _merge(ys), z


def _merge(lines, tol: float = 0.02):
    """Drop mesh lines closer than tol (mm) to the previous one. Near-coincident lines from
    arbitrary (non-pixel) geometry would otherwise create tiny cells and a tiny FDTD timestep.
    Pixel-dataset meshes have spacing >= ~0.1 mm and are unaffected."""
    out = []
    for v in sorted(lines):
        if not out or v - out[-1] >= tol:
            out.append(v)
    return out


def simulate(ds: DesignSpace, tokens: np.ndarray | None, st: SimSettings | None = None,
             workdir: str | None = None, keep: bool = False, verbose: int = 0,
             rects: list | None = None, polys: list | None = None, load_y: float | None = None) -> dict:
    """Run one FDTD simulation. Returns dict with freqs, s11 (complex), zin, meta.

    For arbitrary (non-pixel) layouts, e.g. solver validation against published antennas,
    pass ``tokens=None`` with ``rects`` [(x0,y0,x1,y1), ...] (must include feed + ground) and
    optional ``polys`` [[(x,y), ...], ...] (closed polygons, mm). The CPW port definition
    (ds.w_feed, ds.gap at y=0) is unchanged.
    """
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    st = st or SimSettings()
    f_lo, f_hi = ds.f_min, ds.f_max
    f0, fc = 0.5 * (f_lo + f_hi), 0.5 * (f_hi - f_lo)
    lam_min = C0 / f_hi * 1e3  # mm
    res_board = st.res_board or lam_min / np.sqrt(ds.er) / 30
    res_air = st.res_air or lam_min / 15

    FDTD = openEMS(NrTS=st.max_ts, EndCriteria=st.end_criteria)
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond([st.boundary] * 6)
    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-3)

    # substrate (conductivity models tan(delta) at the band centre)
    kappa = 2 * np.pi * (st.loss_f0 or f0) * EPS0 * ds.er * ds.tan_d
    sub = CSX.AddMaterial("FR4", epsilon=ds.er, kappa=kappa)
    sub.AddBox([-ds.W_sub / 2, 0, 0], [ds.W_sub / 2, ds.L_sub, ds.h], priority=0)

    # top-layer metal as zero-thickness PEC sheets
    rects = list(rects) if rects is not None else ds.metal_rects(tokens)
    metal = (CSX.AddConductingSheet("top", conductivity=st.copper_sigma, thickness=35e-6)
             if st.copper_sigma else CSX.AddMetal("top"))
    for x0, y0, x1, y1 in rects:
        metal.AddBox([x0, y0, ds.h], [x1, y1, ds.h], priority=10)
    for poly in polys or []:
        pts = np.array(poly, float).T
        metal.AddPolygon(pts, "z", ds.h, priority=10)
        rects = rects + [(pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max())]  # bbox mesh lines

    # dual lumped CPW port at y = 0..port_len
    ports = []
    for s in (-1, 1):
        start = [s * ds.w_feed / 2, 0.0, ds.h]
        stop = [s * (ds.w_feed / 2 + ds.gap), st.port_len, ds.h]
        ports.append(FDTD.AddLumpedPort(len(ports) + 1, 100.0, start, stop, "x", 1.0, priority=5))
    if load_y is not None:      # matched 2x100 ohm CPW termination (through-line test)
        for s_ in (-1, 1):
            FDTD.AddLumpedPort(10 + s_, 100.0, [s_ * ds.w_feed / 2, load_y - st.port_len, ds.h],
                               [s_ * (ds.w_feed / 2 + ds.gap), load_y, ds.h], "x", 0.0, priority=5)

    # mesh
    xs, ys, zs = _mesh_lines(ds, rects, st)
    mesh.AddLine("x", xs); mesh.AddLine("y", ys); mesh.AddLine("z", zs)
    mesh.SmoothMeshLines("all", res_board, 1.4)
    m = st.margin
    mesh.AddLine("x", [-ds.W_sub / 2 - m, ds.W_sub / 2 + m])
    mesh.AddLine("y", [-m, ds.L_sub + m])
    mesh.AddLine("z", [-m, ds.h + m])
    mesh.SmoothMeshLines("all", res_air, 1.4)

    nf2ff = FDTD.CreateNF2FFBox() if st.farfield else None

    tmp_root = workdir or tempfile.mkdtemp(prefix="cpwsim_")
    sim_path = os.path.join(tmp_root, "sim")
    t0 = time.time()
    kw = dict(cleanup=True, verbose=verbose, numThreads=st.threads)
    if st.engine:
        kw["engine"] = st.engine
    cwd = os.getcwd()
    # capture the engine's stdout (C++ writes to fd 1) to record whether the energy end criterion
    # was reached or the run stopped at max_ts (a truncated, unreliable response)
    os.makedirs(tmp_root, exist_ok=True)
    log_path = os.path.join(tmp_root, "engine.log")
    import sys
    sys.stdout.flush()
    saved = os.dup(1); fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    try:
        FDTD.Run(sim_path, **kw)
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(saved, 1); os.close(saved); os.close(fd)
        os.chdir(cwd)  # FDTD.Run chdirs into sim_path
    runtime = time.time() - t0
    try:
        eng = open(log_path, errors="ignore").read()
    except OSError:
        eng = ""
    import re
    mm = re.search(r"end-criteria of .*? reached after (\d+) timesteps", eng)
    converged = bool(mm); n_ts = int(mm.group(1)) if mm else None
    if not converged:
        mt = re.findall(r"Timestep:\s+(\d+)", eng)
        n_ts = int(mt[-1]) if mt else None
    if verbose:
        print(eng[-2000:])

    f = ds.freqs
    for p in ports:
        p.CalcPort(sim_path, f)
    V = 0.5 * (ports[0].uf_tot + ports[1].uf_tot)
    I = ports[0].if_tot + ports[1].if_tot
    zin = V / I
    s11 = (zin - 50.0) / (zin + 50.0)

    # time-window diagnostic: a tiny cell shrinks the timestep and a capped run can end before the
    # response decays (a silent truncation); record the window so callers can reject such runs
    dmin = [float(np.diff(mesh.GetLines(dd)).min()) * 1e-3 for dd in "xyz"]
    dt = 1.0 / (C0 * np.sqrt(sum(1.0 / x ** 2 for x in dmin)))
    t_window_ns = st.max_ts * dt * 1e9

    out = {
        "t_window_ns": float(t_window_ns), "dt_ps": float(dt * 1e12),
        "converged": converged, "n_timesteps": n_ts,
        "freqs": f,
        "s11": s11.astype(np.complex64),
        "zin": zin.astype(np.complex64),
        "runtime_s": runtime,
        "n_cells": int(np.prod([len(mesh.GetLines(d)) for d in "xyz"])),
        "port_asym_db": float(np.max(np.abs(20 * np.log10(np.abs(ports[0].uf_tot) + 1e-30)
                                           - 20 * np.log10(np.abs(ports[1].uf_tot) + 1e-30)))),
    }
    if st.fine_df:
        ff_ = np.arange(ds.f_min, ds.f_max + st.fine_df / 2, st.fine_df)
        for p in ports:
            p.CalcPort(sim_path, ff_)
        Vf = 0.5 * (ports[0].uf_tot + ports[1].uf_tot); If = ports[0].if_tot + ports[1].if_tot
        zf = Vf / If
        out["freqs_fine"] = ff_
        out["s11_fine"] = ((zf - 50.0) / (zf + 50.0)).astype(np.complex64)
        out["zin_fine"] = zf.astype(np.complex64)
    if nf2ff is not None:
        ff = {}
        theta = np.arange(0, 181, 5.0); phi = np.arange(0, 360, 10.0)
        for fr in st.ff_freqs:
            r = nf2ff.CalcNF2FF(sim_path, fr, theta, phi, center=[0, ds.L_sub / 2 * 1e-3, 0])
            # accepted power at fr from the port data
            k = int(np.argmin(np.abs(f - fr)))
            p_acc = 0.5 * np.real(V[k] * np.conj(I[k]))
            ff[float(fr)] = {"Dmax_dBi": float(10 * np.log10(r.Dmax[0])),
                             "Prad_W": float(r.Prad[0]),
                             "rad_eff": float(r.Prad[0] / p_acc) if p_acc > 0 else float("nan")}
            # full directivity pattern D(theta, phi) in dBi (theta 0..180 by 5, phi 0..350 by 10) for
            # E-/H-plane cuts in the paper (P-18): D = Dmax * |E|^2 / max|E|^2
            En = getattr(r, "E_norm", None)
            if En is not None:
                e2 = np.abs(np.asarray(En[0])) ** 2
                D = r.Dmax[0] * e2 / max(float(e2.max()), 1e-30)
                ff[float(fr)].update({"theta_deg": theta.tolist(), "phi_deg": phi.tolist(),
                                      "D_dBi": np.round(10 * np.log10(np.maximum(D, 1e-6)), 2).tolist()})
        out["farfield"] = ff
    if not keep:
        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        out["sim_path"] = sim_path
    return out


def s11_db(s11: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.clip(np.abs(s11), 1e-6, None))
