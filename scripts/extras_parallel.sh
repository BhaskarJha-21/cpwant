#!/usr/bin/env bash
# GPU-only extras run in parallel with the CPU-bound FDTD benchmark (started 11-30 ~13:10).
# run_all_local.sh / post_extras.sh skip these later because their outputs exist.
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/opt/openEMS/venv/bin/activate; export PYTHONPATH=src
LOG=logs/pipeline.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] [par ] $*" | tee -a "$LOG"; }
r() { local out=$1; shift
  if [[ -f "$out/test_metrics.json" || -f "$out/history.json" ]]; then say "[skip] $out"; return; fi
  say "[run ] $out"; local t0=$(date +%s)
  "$@" --out "$out" > "logs/$(basename $out).log" 2>&1 && say "[ok  ] $out ($(( ($(date +%s)-t0)/60 )) min)" || say "[FAIL] $out"; }
r runs/sur_tf      python -m models.train_surrogate --data data/v1 --arch transformer --ensemble 5
for n in 1000 3000 10000; do r runs/sur_cnn_n$n python -m models.train_surrogate --data data/v1 --arch cnn --ensemble 1 --max_train $n; done
r runs/ar_small    python -m models.train_ar --data data/v1 --seed 0 --d 128 --layers 4 --heads 4 --epochs 60
r runs/ar_n3000    python -m models.train_ar --data data/v1 --seed 0 --max_train 3000 --epochs 60
r runs/sur_cnn_ood python -m models.train_surrogate --data data/v1 --arch cnn --ensemble 1 --split ood:primitive
say "[run ] analysis_extra"
python scripts/analysis_extra.py --data data/v1 --sur runs/sur_cnn --runs runs/ar_s0,runs/ar_small,runs/ar_n3000 \
  > logs/analysis_extra.log 2>&1 && { say "[ok  ] analysis_extra"; touch results/post/analysis_extra.done; } || say "[FAIL] analysis_extra"
say "PARALLEL EXTRAS DONE"
