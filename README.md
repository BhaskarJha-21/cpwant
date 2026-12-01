# CPWAnt: exact rule-constrained autoregressive generation of CPW-fed pixel antennas

The code, dataset pipeline and benchmark for the paper
*Exact Rule-Constrained Autoregressive Generation of CPW-Fed Pixel Antennas from Partial Band
Specifications, with an Open FDTD Benchmark*.

## Layout
| Path | Contents |
|---|---|
| `src/cpwgen/` | Design space and layout rules (`geometry.py`), structured prior (`sampler.py`), openEMS FDTD (`simulate.py`), parallel, resumable dataset generation (`dataset.py`) |
| `src/models/` | Data and specs (`data.py`), exact layout-rule automaton (`automaton.py`), CNN/transformer surrogates, AR generator (`ar_transformer.py`), MaskGIT baseline (`maskgit.py`), baselines (`baselines.py`) |
| `src/eval/` | Full-wave-verified benchmark (`evaluate.py`; resumable) |
| `scripts/` | Pipeline drivers, tuning, post-analysis, calibration, figures/tables, `fill_results.py` (paper numbers) |
| `docs/` | Dataset datasheet |
| `results/` | Not in this repository: download from the Zenodo record (see below) |

## Setup
openEMS is built from source with its Metal GPU engine (mainline v0.37.0-87, commit `ccb4472`). Then:
```bash
source ~/opt/openEMS/venv/bin/activate
pip install -e .
export PYTHONPATH=src
```

## Reproducing everything
```bash
# all stages, detached and resumable: dataset -> train -> tune -> benchmark -> post-analysis
#   -> extras -> calibration -> figures -> paper numbers.  Re-run the same command after any crash.
bash scripts/launch_all_detached.sh
tail -f logs/pipeline.log          # ends with "ALL COMPUTE DONE"
```
The individual stages:
```bash
python -m cpwgen.dataset generate --n 20000 --workers 3 --threads 1 --seed 0 --out data/v1
python -m cpwgen.dataset consolidate --out data/v1
python -m models.train_surrogate --data data/v1 --arch cnn --ensemble 5 --out runs/sur_cnn
python -m models.train_ar --data data/v1 --seed 0 --epochs 60 --out runs/ar_s0
python scripts/tune.py --data data/v1 --sur runs/sur_cnn --ar runs/ar_s0 --out runs/tuned/ar.json
python -m eval.evaluate --data data/v1 --sur runs/sur_cnn --ar runs/ar --tuned_dir runs/tuned --out results/bench
python scripts/postanalysis.py --bench results/bench/benchmark.json --data data/v1
python scripts/make_figures.py && python scripts/fill_results.py
```
`scripts/run_all_local.sh` has the exact benchmark protocol (methods, seeds, spec tiers).

## Design space (defaults)
- **Board:** FR4 (εr 4.4, tanδ 0.02, 1.6 mm), 30×40 mm.
- **Feed:** 50 Ω CPW, 3 mm strip and 0.30 mm slots.
- **Layout:** a mirror-symmetric 12×6 half-radiator plus a 3×6 ground band per side, at 2 mm pixels: 90 binary tokens.
- **Rules:** no corner-only contacts, no floating metal, and the radiator touches the feed. They are enforced exactly by the automaton, which counts 10^22.17 valid layouts.
- **Band:** 1.5–7 GHz, 111 points.

## Licence
Code: MIT. Data: CC BY 4.0.

## Data and trained models
The CPWAnt dataset, splits, trained models and all result files are archived on Zenodo: DOI 10.5281/zenodo.XXXXXXX (to be filled in).
