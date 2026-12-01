#!/usr/bin/env bash
# Stop the dataset run, consolidate, freeze the split, and pack everything train_all.sh needs into one zip.
#   bash scripts/make_kaggle_bundle.sh [DATA=data/v1]
# Kaggle (GPU notebook, Internet on): upload kaggle_bundle.zip as a Dataset, then in one cell:
#   !cp -r /kaggle/input/<dataset-name>/* /kaggle/working/ 2>/dev/null; cd /kaggle/working
#   !unzip -oq kaggle_bundle.zip 2>/dev/null; pip -q install -e . ; bash scripts/train_all.sh
#   !zip -qr runs.zip runs logs            # then download runs.zip from the Output tab
set -euo pipefail
DATA=${DATA:-data/v1}
source ~/opt/openEMS/venv/bin/activate
export PYTHONPATH=src
if pgrep -f "cpwgen.dataset generate" >/dev/null; then
  echo "stopping dataset generation"; pkill -f "cpwgen.dataset generate"; sleep 5
fi
python -m cpwgen.dataset consolidate --out "$DATA"
python - <<EOF
from models.data import load_dataset
import numpy as np
d = load_dataset("$DATA")
print("dataset frozen:", {k: len(v) for k, v in d.items() if hasattr(v, "__len__") and k in ("train", "val", "test")} if isinstance(d, dict) else "ok")
EOF
rm -f kaggle_bundle.zip
zip -qr kaggle_bundle.zip src scripts configs pyproject.toml README.md \
  "$DATA/dataset.npz" "$DATA/design_space.json" "$DATA/splits" -x "*/__pycache__/*"
ls -lh kaggle_bundle.zip
