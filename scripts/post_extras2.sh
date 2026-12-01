#!/usr/bin/env bash
# Stage 3 (after "POST EXTRAS DONE"): surrogate-free ranking calibration (AUROC of log p / PMI vs verified
# success on uniformly subsampled AR candidates; 20 specs x 16 FDTD verifications, ~1 h), then final figures.
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/opt/openEMS/venv/bin/activate; export PYTHONPATH=src
LOG=logs/pipeline.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] [post2] $*" | tee -a "$LOG"; }
[[ -z "${NOWAIT:-}" ]] && until grep -q "POST EXTRAS DONE" "$LOG" 2>/dev/null; do sleep 120; done
if [[ ! -f results/calibration/calibration.json ]]; then
  T=(); [[ -f runs/tuned/ar.json ]] && T=(--tuned_ar runs/tuned/ar.json)
  python scripts/calibration.py --data data/v1 --sur runs/sur_cnn --ar runs/ar "${T[@]}" --n_specs 20 --m 16 \
    --out results/calibration > logs/calibration.log 2>&1 && say "[ok  ] calibration" || say "[FAIL] calibration"
fi
python scripts/make_figures.py >> logs/figures.log 2>&1 && say "[ok  ] figures (final)" || say "[FAIL] figures (final)"
python scripts/fill_results.py > logs/fill_results.log 2>&1 && say "[ok  ] fill_results: $(grep '^filled' results/fill_report.txt)" || say "[FAIL] fill_results"
say "ALL COMPUTE DONE"
