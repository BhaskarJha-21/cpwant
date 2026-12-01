#!/usr/bin/env bash
# Trimmed benchmark protocol (fits ~9-10 h of verification on the Mac at l/40 g4 s8 z3, 3 workers):
#   specs:   app specs + 30 held-out + 60 user specs
#   seeds:   AR 3 training seeds (ar_s0..2, one sampling seed each); every other method seed 0
#   select:  surrogate top-k for all; random / log-p / PMI selections for AR only
#   ablations (mask / corner / unconditional / trained-without-mask / MaskGIT variants) on app + 30 user specs
#   k = 3 verified designs per (spec, method, seed)
#   bash scripts/run_benchmark.sh [DATA=data/v1] [RUNS=runs] [OUT=results/bench]
set -euo pipefail
DATA=${DATA:-data/v1}; RUNS=${RUNS:-runs}; OUT=${OUT:-results/bench}
source ~/opt/openEMS/venv/bin/activate
export PYTHONPATH=src
mkdir -p "$OUT" logs
MAIN="ar,maskgit_exact,cvae,tandem,ga,bpso,random_rank,uniform_valid,random_big,retrieval"
ABL="ar_tm0,ar_corner,ar_nomask,ar_uncond,maskgit,maskgit_filter"
caffeinate -i python -m eval.evaluate --data "$DATA" --sur "$RUNS/sur_cnn" --ar "$RUNS/ar" --ar_seed_dirs "$RUNS/ar_s0,$RUNS/ar_s1,$RUNS/ar_s2" --ar_tm0 "$RUNS/ar_tm0" \
  --maskgit "$RUNS/maskgit" --tuned_dir "$RUNS/tuned" \
  --methods "$MAIN,$ABL" --seeds 0,1,2 --seed_methods ar --extra_sel_methods ar \
  --subset_methods "$ABL" --n_subset_specs 30 \
  --n 256 --k 3 --n_test_specs 30 --n_user_specs 60 --workers 3 --out "$OUT" 2>&1 | tee logs/benchmark.log
