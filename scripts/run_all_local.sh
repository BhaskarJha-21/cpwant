#!/usr/bin/env bash
# Unattended end-to-end pipeline on the Mac (no Kaggle): stop dataset -> consolidate/freeze split -> train ->
# tune -> benchmark -> post-analysis -> figures -> optional extras. Every step is resumable (skips finished runs)
# and a failing step is logged and skipped where the rest can still run.
#
#   nohup caffeinate -ims bash scripts/run_all_local.sh > logs/pipeline.out 2>&1 &
#
# Env (defaults = production):
#   STOP_AT     "YYYY-mm-dd HH:MM" local time to stop dataset generation (default 2026-11-30 03:00); "now" = immediately;
#               "skip" = do not touch the dataset (smoke tests on another DATA dir)
#   DATA RUNS OUT       data/v1  runs  results/bench
#   AR_EPOCHS           60
#   SUR_ARGS TUNE_ARGS  extra args (smoke: SUR_ARGS="--epochs 2", TUNE_ARGS="--n_specs 2 --n 16 ...")
#   BENCH_ARGS          override the whole benchmark protocol (default: trimmed protocol of run_benchmark.sh)
#   UNTIL               last phase to run: train | bench | post | all (default all)
set -uo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/v1}; RUNS=${RUNS:-runs}; OUT=${OUT:-results/bench}
STOP_AT=${STOP_AT:-"2026-11-30 03:00"}; AR_EPOCHS=${AR_EPOCHS:-60}
SUR_ARGS=${SUR_ARGS:-}; TUNE_ARGS=${TUNE_ARGS:-}; UNTIL=${UNTIL:-all}
source ~/opt/openEMS/venv/bin/activate
export PYTHONPATH=src
mkdir -p "$RUNS" "$OUT" logs
LOGDIR=${LOGDIR:-logs}; mkdir -p "$LOGDIR"; LOG=$LOGDIR/pipeline.log
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
done_run() { [[ -f "$1/test_metrics.json" || -f "$1/history.json" ]]; }
run() {  # run <out_dir> <cmd...>   (never aborts the pipeline)
  local out=$1; shift
  if done_run "$out"; then say "[skip] $out"; return 0; fi
  say "[run ] $out: $*"; local t0=$(date +%s)
  if "$@" --out "$out" > "$LOGDIR/$(basename "$out").log" 2>&1; then say "[ok  ] $out ($(( ($(date +%s)-t0)/60 )) min)"
  else say "[FAIL] $out (see $LOGDIR/$(basename "$out").log)"; return 1; fi
}

# ---------------------------------------------------------------- 1. dataset stop + freeze
if [[ "$STOP_AT" != "skip" ]]; then
  if [[ "$STOP_AT" != "now" ]]; then
    target=$(date -j -f "%Y-%m-%d %H:%M" "$STOP_AT" +%s)
    say "waiting for dataset until $STOP_AT ($(ls "$DATA/raw" | wc -l | tr -d ' ') designs now)"
    while (( $(date +%s) < target )) && pgrep -f "cpwgen.dataset generate" >/dev/null; do sleep 60; done
  fi
  if pgrep -f "cpwgen.dataset generate" >/dev/null; then
    say "stopping dataset generation"; pkill -f "cpwgen.dataset generate"
    for _ in $(seq 60); do pgrep -f "cpwgen.dataset generate" >/dev/null || break; sleep 2; done
    pkill -9 -f "cpwgen.dataset generate" 2>/dev/null; sleep 2
  fi
  say "consolidating $(ls "$DATA/raw" | wc -l | tr -d ' ') raw designs"
  python -m cpwgen.dataset consolidate --out "$DATA" >> "$LOG" 2>&1 || { say "[FAIL] consolidate"; exit 1; }
fi
python - >> "$LOG" 2>&1 <<EOF || { say "[FAIL] load_dataset / split freeze"; exit 1; }
from models.data import load_dataset
D = load_dataset("$DATA")
print("split frozen:", D.get("split_hash"), {k: len(D[k]) for k in ("train", "val", "test") if k in D})
EOF
say "dataset frozen ($DATA)"

# ---------------------------------------------------------------- 2. training (critical path first)
run "$RUNS/sur_cnn" python -m models.train_surrogate --data "$DATA" --arch cnn --ensemble 5 $SUR_ARGS
run "$RUNS/ar_s0" python -m models.train_ar --data "$DATA" --seed 0 --epochs "$AR_EPOCHS"
[[ -e "$RUNS/ar" ]] || ln -s "ar_s0" "$RUNS/ar"
run "$RUNS/maskgit" python -m models.train_ar --data "$DATA" --seed 0 --model maskgit --epochs "$AR_EPOCHS"
run "$RUNS/ar_tm0" python -m models.train_ar --data "$DATA" --seed 0 --train_mask 0 --epochs "$AR_EPOCHS"
run "$RUNS/ar_s1" python -m models.train_ar --data "$DATA" --seed 1 --epochs "$AR_EPOCHS"
run "$RUNS/ar_s2" python -m models.train_ar --data "$DATA" --seed 2 --epochs "$AR_EPOCHS"

mkdir -p "$RUNS/tuned"
for m in ar maskgit ga bpso tandem; do
  [[ -f "$RUNS/tuned/$m.json" ]] && { say "[skip] tune $m"; continue; }
  case $m in ar) extra=(--ar "$RUNS/ar") ;; maskgit) extra=(--ar "$RUNS/maskgit") ;; *) extra=(--method "$m") ;; esac
  say "[run ] tune $m"; t0=$(date +%s)
  if python scripts/tune.py $TUNE_ARGS --data "$DATA" --sur "$RUNS/sur_cnn" "${extra[@]}" --out "$RUNS/tuned/$m.json" > "$LOGDIR/tune_$m.log" 2>&1
  then say "[ok  ] tune $m ($(( ($(date +%s)-t0)/60 )) min)"; else say "[FAIL] tune $m (defaults will be used)"; fi
done
[[ "$UNTIL" == "train" ]] && { say "UNTIL=train: stopping"; exit 0; }

# ---------------------------------------------------------------- 3. benchmark
if [[ -f "$OUT/benchmark.json" ]] && python -c "import json,sys; sys.exit(0 if 'summary' in json.load(open('$OUT/benchmark.json')) else 1)"; then
  say "[skip] benchmark (summary exists)"
else
  seeds=""; for s in 0 1 2; do [[ -f "$RUNS/ar_s$s/best.pt" ]] && seeds+="${seeds:+,}$RUNS/ar_s$s"; done
  MAIN="ar,maskgit_exact,cvae,tandem,ga,bpso,random_rank,uniform_valid,random_big,retrieval"
  ABL="ar_tm0,ar_corner,ar_nomask,ar_uncond,maskgit,maskgit_filter"
  [[ -f "$RUNS/ar_tm0/best.pt" ]] || ABL=${ABL/ar_tm0,/}
  BENCH_ARGS=${BENCH_ARGS:-"--methods $MAIN,$ABL --seeds 0,1,2 --seed_methods ar --extra_sel_methods ar --subset_methods $ABL --n_subset_specs 30 --n 256 --k 3 --n_test_specs 30 --n_user_specs 60 --workers 3"}
  tm0=(); [[ -f "$RUNS/ar_tm0/best.pt" ]] && tm0=(--ar_tm0 "$RUNS/ar_tm0")
  say "[run ] benchmark: $BENCH_ARGS"; t0=$(date +%s)
  if python -m eval.evaluate --data "$DATA" --sur "$RUNS/sur_cnn" --ar "$RUNS/ar" --ar_seed_dirs "$seeds" "${tm0[@]}" \
       --maskgit "$RUNS/maskgit" --tuned_dir "$RUNS/tuned" $BENCH_ARGS --out "$OUT" > "$LOGDIR/benchmark.log" 2>&1
  then say "[ok  ] benchmark ($(( ($(date +%s)-t0)/60 )) min)"; else say "[FAIL] benchmark (see logs/benchmark.log)"; fi
fi
python scripts/make_figures.py >> "$LOGDIR/figures.log" 2>&1 && say "[ok  ] figures (after benchmark)" || say "[FAIL] figures"
[[ "$UNTIL" == "bench" ]] && { say "UNTIL=bench: stopping"; exit 0; }

# ---------------------------------------------------------------- 4. post-analysis
if [[ -f results/post/post.json || -f results/post/postanalysis.json ]]; then say "[skip] postanalysis"
else
  say "[run ] postanalysis"; t0=$(date +%s)
  python scripts/postanalysis.py --bench "$OUT/benchmark.json" --data "$DATA" > "$LOGDIR/postanalysis.log" 2>&1 \
    && say "[ok  ] postanalysis ($(( ($(date +%s)-t0)/60 )) min)" || say "[FAIL] postanalysis"
fi
[[ "$UNTIL" == "post" ]] && { say "UNTIL=post: stopping"; exit 0; }

# ---------------------------------------------------------------- 5. optional extras (surrogate table, learning curves, model size)
run "$RUNS/sur_tf" python -m models.train_surrogate --data "$DATA" --arch transformer --ensemble 5 $SUR_ARGS
for n in 1000 3000 10000; do
  run "$RUNS/sur_cnn_n$n" python -m models.train_surrogate --data "$DATA" --arch cnn --ensemble 1 --max_train "$n" $SUR_ARGS
done
run "$RUNS/ar_small" python -m models.train_ar --data "$DATA" --seed 0 --d 128 --layers 4 --heads 4 --epochs "$AR_EPOCHS"
run "$RUNS/ar_n3000" python -m models.train_ar --data "$DATA" --seed 0 --max_train 3000 --epochs "$AR_EPOCHS"
python scripts/make_figures.py >> "$LOGDIR/figures.log" 2>&1 && say "[ok  ] figures (final)" || say "[FAIL] figures (final)"
say "PIPELINE DONE"
