#!/usr/bin/env bash
# Train every model the benchmark needs, from a finished dataset (no openEMS required).
# Runs on Kaggle/Colab (CUDA) or the Mac (MPS); device is picked automatically.
#
#   bash scripts/train_all.sh [DATA=data/v1] [RUNS=runs] [STAGES="sur ar abl mg lc tune"]
#
# Kaggle: upload src/, scripts/, pyproject.toml and data/v1/{dataset.npz,design_space.json,splits/};
#   pip install -e . (or export PYTHONPATH=src), then run this script; download runs/ afterwards.
# Stages (each skips runs whose best checkpoint already exists, so the script is resumable):
#   sur   CNN + transformer surrogate ensembles (5 members each; the evaluator splits 2 opt / 3 select)
#   ar    AR generator, 3 seeds (main results report mean over seeds)
#   abl   ablation checkpoints: trained without the mask (A1, evaluate --ar_tm0), small/large model
#   mg    MaskGIT baseline (same backbone budget)
#   lc    surrogate learning curve (train-size subsets, 1 member each)
#   tune  validation-spec tuning of ar / maskgit / ga / bpso / tandem (frozen JSON in $RUNS/tuned)
set -euo pipefail
DATA=${DATA:-data/v1}
RUNS=${RUNS:-runs}
STAGES=${STAGES:-"sur ar abl mg lc tune"}
SUR_ARGS=${SUR_ARGS:-}      # e.g. "--epochs 1" for a smoke test
AR_ARGS=${AR_ARGS:-}
TUNE_ARGS=${TUNE_ARGS:-}
export PYTHONPATH=${PYTHONPATH:-src}
mkdir -p "$RUNS" logs

has() { [[ " $STAGES " == *" $1 "* ]]; }
done_run() { [[ -f "$1/test_metrics.json" || -f "$1/history.json" ]]; }  # written at the end of training
run() {  # run <out_dir> <cmd...>
  local out=$1; shift
  if done_run "$out"; then echo "[skip] $out"; return; fi
  echo "[run ] $out: $*"; "$@" --out "$out" 2>&1 | tee "logs/$(basename "$out").log"
}

if has sur; then
  run "$RUNS/sur_cnn" python -m models.train_surrogate --data "$DATA" --arch cnn --ensemble 5 $SUR_ARGS
  run "$RUNS/sur_tf"  python -m models.train_surrogate --data "$DATA" --arch transformer --ensemble 5 $SUR_ARGS
fi

if has ar; then
  for s in 0 1 2; do
    run "$RUNS/ar_s$s" python -m models.train_ar --data "$DATA" --seed "$s" $AR_ARGS
  done
  [[ -e "$RUNS/ar" ]] || ln -s "ar_s0" "$RUNS/ar"
fi

if has abl; then
  run "$RUNS/ar_tm0"   python -m models.train_ar --data "$DATA" --seed 0 --train_mask 0 $AR_ARGS
  run "$RUNS/ar_small" python -m models.train_ar --data "$DATA" --seed 0 --d 128 --layers 4 --heads 4 $AR_ARGS
  for n in 3000 10000; do
    run "$RUNS/ar_n$n" python -m models.train_ar --data "$DATA" --seed 0 --max_train "$n" $AR_ARGS
  done
fi

if has mg; then
  run "$RUNS/maskgit" python -m models.train_ar --data "$DATA" --seed 0 --model maskgit $AR_ARGS
fi

if has lc; then
  for n in 1000 3000 10000; do
    run "$RUNS/sur_cnn_n$n" python -m models.train_surrogate --data "$DATA" --arch cnn --ensemble 1 --max_train "$n" $SUR_ARGS
  done
fi

if has tune; then
  mkdir -p "$RUNS/tuned"
  for m in ar maskgit ga bpso tandem; do
    if [[ -f "$RUNS/tuned/$m.json" ]]; then echo "[skip] tune $m"; continue; fi
    case $m in
      ar)      extra=(--ar "$RUNS/ar") ;;
      maskgit) extra=(--ar "$RUNS/maskgit") ;;
      *)       extra=(--method "$m") ;;
    esac
    python scripts/tune.py $TUNE_ARGS --data "$DATA" --sur "$RUNS/sur_cnn" "${extra[@]}" --out "$RUNS/tuned/$m.json" \
      2>&1 | tee "logs/tune_$m.log"
  done
fi
echo "all requested stages done: $STAGES"
