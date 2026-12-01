#!/usr/bin/env bash
# Runs after run_all_local.sh prints "PIPELINE DONE" (or immediately with NOWAIT=1).
#   nohup caffeinate -ims bash scripts/post_extras.sh > logs/post_extras.out 2>&1 &
# (a) OOD surrogate: hold out the whole 'primitive' sampler family (train on random + growth designs)
# (b) scripts/analysis_extra.py: guidance sweep, model/data-size ablation, physical-consistency check (surrogate-only)
# (c) figures
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/opt/openEMS/venv/bin/activate; export PYTHONPATH=src
LOG=logs/pipeline.log; say() { echo "[$(date '+%m-%d %H:%M:%S')] [post] $*" | tee -a "$LOG"; }
if [[ -z "${NOWAIT:-}" ]]; then
  until grep -q "PIPELINE DONE" "$LOG" 2>/dev/null; do sleep 120; done
fi
say "post extras start"
if [[ ! -f runs/sur_cnn_ood/test_metrics.json ]]; then
  python -m models.train_surrogate --data data/v1 --arch cnn --ensemble 1 --split ood:primitive --out runs/sur_cnn_ood \
    > logs/sur_cnn_ood.log 2>&1 && say "[ok  ] sur_cnn_ood" || say "[FAIL] sur_cnn_ood"
fi
if [[ -f results/post/analysis_extra.done ]]; then say "[skip] analysis_extra (done in parallel)"; else
python scripts/analysis_extra.py --data data/v1 --sur runs/sur_cnn --runs runs/ar_s0,runs/ar_small,runs/ar_n3000 \
  > logs/analysis_extra.log 2>&1 && say "[ok  ] analysis_extra" || say "[FAIL] analysis_extra"
fi
python scripts/make_figures.py >> logs/figures.log 2>&1 && say "[ok  ] figures (post)" || say "[FAIL] figures (post)"
say "POST EXTRAS DONE"
