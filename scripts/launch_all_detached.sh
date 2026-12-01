#!/usr/bin/env bash
# (Re)start everything detached from the IDE: dataset generation (resumes), pipeline, post-extras, keep-awake.
cd "$(dirname "$0")/.."
source ~/opt/openEMS/venv/bin/activate; export PYTHONPATH=src
D=scripts/detach.py
if ! pgrep -f "cpwgen.dataset generate" >/dev/null && ! grep -q "dataset frozen (data/v1)" logs/pipeline.log 2>/dev/null; then
  python3 $D logs/dataset_v1.log caffeinate -ims python -m cpwgen.dataset generate --n 20000 --workers 3 --threads 1 --seed 0 --out data/v1
  sleep 20
fi
# a crash during post-analysis leaves a partial postanalysis.json that run_all_local would treat as done:
# finish it first (postanalysis.py resumes per design), then start the pipeline, which skips everything finished
if ! pgrep -f run_all_local.sh >/dev/null; then
  if grep -q "\[run \] postanalysis" logs/pipeline.log 2>/dev/null && ! grep -q "\[ok  \] postanalysis" logs/pipeline.log; then
    python3 $D logs/pipeline.out caffeinate -ims bash -c 'source ~/opt/openEMS/venv/bin/activate; export PYTHONPATH=src;
      python scripts/postanalysis.py --bench results/bench/benchmark.json --data data/v1 >> logs/postanalysis.log 2>&1 &&
      echo "[$(date "+%m-%d %H:%M:%S")] [ok  ] postanalysis (resumed)" >> logs/pipeline.log; bash scripts/run_all_local.sh'
  else
    python3 $D logs/pipeline.out caffeinate -ims bash scripts/run_all_local.sh
  fi
fi
pgrep -f post_extras.sh  >/dev/null || python3 $D logs/post_extras.out caffeinate -ims bash scripts/post_extras.sh
pgrep -f post_extras2.sh >/dev/null || python3 $D logs/post_extras2.out caffeinate -ims bash scripts/post_extras2.sh
pgrep -f "caffeinate -dims -t" >/dev/null || python3 $D /dev/null caffeinate -dims -t 172800
sleep 3; pgrep -fl "cpwgen.dataset generate|run_all_local|post_extras|caffeinate" | cut -c1-110
