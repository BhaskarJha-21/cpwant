# Datasheet for CPWAnt

This datasheet follows Gebru et al., "Datasheets for Datasets" (CACM 2021). Fields marked **TBD** are filled in when the final dataset is frozen.

## Motivation
- **Purpose.** CPWAnt is an open, full-wave-simulated dataset and benchmark for the inverse design of pixelated CPW-fed planar antennas. It addresses a gap in public antenna datasets. Most of them:
  - cover microstrip patches with a back ground plane;
  - are released without the simulator setup;
  - or depend on licensed commercial solvers.
- **Creators.** The authors of the accompanying paper (an undergraduate research project). Funding: none.

## Composition
- **Instances.** Each instance is a binary pixel layout plus its simulated reflection response.
- **Layout.**
  - 90 tokens: a 12×6 radiator half-grid (mirror-symmetric about the feed axis) and a 3×6 ground band (mirrored on both grounds).
  - 2 mm pixels on FR4: εr 4.4, tanδ 0.02, h 1.6 mm, board 30×40 mm.
  - 50 Ω CPW feed: 3.0 mm strip, 0.30 mm slots.
- **Count.** **TBD** designs: the generation run with seed 0 was stopped on 2026-11-30 at 03:00 IST. The final count is in `results/dataset_stats.json` and in the paper (`\R{N}`). There is no separate held-out random set and no active-learning data in this release.
- **Fields in `dataset.npz`.**

  | key | shape / type | meaning |
  |---|---|---|
  | `tokens` | (N, 90) uint8 | layout in the paper's token order |
  | `s11` | (N, 111) complex64 | reflection coefficient at the 50 Ω reference, 1.5–7 GHz, 50 MHz step |
  | `s11_db` | (N, 111) float32 | 20 log10 \|S11\| |
  | `zin` | (N, 111) complex64 | input impedance (Ω) |
  | `freqs` | (111,) float | frequency grid (Hz) |
  | `source` | (N,) str | sampler family: `random` / `growth` / `primitive` |
  | `converged` | (N,) bool | whether the −40 dB energy end criterion was reached |
  | `runtime_s` | (N,) float | wall-clock FDTD time |
  | `n_cells` | (N,) int | FDTD cell count |
  | `port_asym_db` | (N,) float32 | max level difference between the two CPW lumped ports (QC; even-mode purity) |
  | `farfield` | (N,) str (JSON) | far-field summary, where computed |

- **Design space.** `design_space.json` holds the full `DesignSpace` parameters. Any layout can be turned back into geometry with `cpwgen.geometry.DesignSpace.metal_rects`.
- **Validity.** Every instance satisfies three layout rules, and `cpwgen.geometry.is_valid` checks them:
  - R1: no corner-only contacts;
  - R2: no floating metal;
  - R3: the radiator touches the feed.
- **Splits.** These are frozen in `splits/*.npz`:
  - `group`: near-duplicate-aware. Connected components of Hamming distance ≤ 2 are assigned to a single split.
  - `ood:<family>`: a whole sampler family is held out.
  - `random`: the plain random split, kept for reference only.
- **Labels, noise and errors.**
  - Responses come from deterministic simulation; there is no measurement noise.
  - Discretisation error is quantified on 12 resonant designs against reference C (λ/60, 6 slot / 12 substrate cells, thirds rule, 6 extra z-lines either side of the metal plane, 50 mm air); see `results/convergence/` and Table II of the paper.
    - Dataset mesh: 0.35 dB MAE, mean resonance shift −2 MHz, 90th percentile 44 MHz.
    - Verification mesh: 0.26 dB, −7 MHz, 30 MHz.
    - Dataset labels vs verification mesh: 0.11 dB, resonance shift 10 MHz median, 22 MHz 90th percentile.
    - Reference C is itself a finite mesh, so these are convergence estimates, not error bounds.
  - CPW through-line: Z0 49.3 Ω on the dataset mesh, 50.0 Ω by conformal mapping.
  - Benchmark verification uses a finer mesh than the dataset: λ/40, 4 slot / 8 substrate cells, n_z = 3, 50 mm air, 10 MHz grid.
- **Sensitive data.** None. The dataset contains synthetic engineering data only.

## Collection process
- **Sampling.** Designs are drawn from a mixture:
  - 20% i.i.d. random fill;
  - 40% connected growth from the feed;
  - 40% CPW-monopole primitives (rectangle, U, inverted-L, F, ring, stepped).

  Each design is projected onto the valid set and de-duplicated by design hash.
- **Simulator.** openEMS (EC-FDTD), Metal GPU engine.
  - Excitation: two 100 Ω in-plane lumped ports across the CPW slots, in parallel, referred to 50 Ω.
  - Metal: PEC sheets (zero thickness).
  - FR4 loss: modelled as a conductivity matched to tanδ at 4.25 GHz.
  - Boundaries: 25 mm air margin, 8-cell PML.
  - Termination: −40 dB energy end criterion.
  - Mesh: λ/30 board mesh (λ = wavelength in FR4 at 7 GHz), 3 cells across each slot, 6 across the substrate.
    - Mesh lines lie on all metal edges except the CPW slot edges, which use the FDTD thirds rule (lines d/3 inside the metal and 2d/3 inside the slot).
    - 2 extra z-lines either side of the metal plane (`z_refine = 2`). They fix the feed impedance: 49.3 Ω instead of about 45 Ω without them.
    - `design_space.json` records every simulator setting.
  - The older meshes (`data/v1_edges_pilot`, `data/v1_thirds_noz_partial`) were biased 90–240 MHz low and are **not** part of the release.
- **Hardware and time.** Apple M3 Pro, Metal GPU engine, 3 concurrent simulations. About 9.5 s mean per design, roughly 1,100 designs/h. The total wall-clock is **TBD** (from `runtime_s`; also in the paper's compute table).
- **Software versions.** openEMS mainline v0.37.0-87-gccb4472 (GPU engine, Metal backend; added upstream in c3a956b, 2026-10-17), CSXCAD v0.7.0-11-g7a24c75, openEMS-Project f1d021d; Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.15.0.
- **Timeframe.** Generated 2026-11-29 to 2026-11-30.

## Preprocessing
- None beyond computing `s11_db`. Specifications (3-state masks) are derived on the fly by `models.data`.

## Uses
- **Intended uses.**
  - Surrogate modelling.
  - Conditional and generative inverse design.
  - Benchmarking constrained decoding.
  - Studying spec feasibility.
- **Benchmark protocol.** `src/eval/evaluate.py`:
  - three spec tiers (app / held-out with oracle / user-style);
  - three selection protocols;
  - full-wave verification;
  - bootstrap CIs over specs and paired exact sign tests with Holm correction;
  - strict, 0.5 dB-tolerance and ±30 MHz shift-robust success.
- **Out of scope.** Results do not transfer automatically to:
  - other substrates or thicknesses;
  - connectors, housings or nearby objects;
  - circular polarisation or asymmetric patterns (excluded by the mirror symmetry);
  - frequencies outside 1.5–7 GHz.
- **Caveat.** Responses are simulated, not measured. The solver setup is checked against a CPW through-line and against reproductions of published measured antennas (`results/validation_z/`).

## Distribution
- **Where.** Zenodo (DOI **TBD**) for data; GitHub for code.
- **Licence.** Data: CC BY 4.0. Code: MIT.
- **Restrictions.** None.

## Maintenance
- **Maintainer.** The corresponding author (contact **TBD**).
- **Versioning.** Semantic versions on Zenodo. Any change to the solver settings creates a new major version.
- **Contributions.** New designs must be simulated with the frozen `SimSettings` and pass `is_valid`. They are accepted via pull request with their raw `.npz` files.
