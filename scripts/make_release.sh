#!/usr/bin/env bash
# Build the Zenodo data release (CC BY 4.0) after "ALL COMPUTE DONE". Nothing is uploaded; output in release/.
#   bash scripts/make_release.sh
set -euo pipefail
cd "$(dirname "$0")/.."
V=${VERSION:-1.0.0}; OUT=release/cpwant-v$V; mkdir -p "$OUT"
cp data/v1/dataset.npz data/v1/design_space.json "$OUT"/
mkdir -p "$OUT/splits" && cp data/v1/splits/*.npz "$OUT/splits/"
cp docs/datasheet.md LICENSE "$OUT"/
mkdir -p "$OUT/results" && cp -R results/convergence results/validation_z results/bench results/post results/calibration "$OUT/results/" 2>/dev/null || true
mkdir -p "$OUT/models"
for r in sur_cnn ar_s0 ar_s1 ar_s2 maskgit; do [[ -d runs/$r ]] && cp -R runs/$r "$OUT/models/"; done
mkdir -p "$OUT/tuned" && cp runs/tuned/*.json "$OUT/tuned/" 2>/dev/null || true
( cd "$OUT" && find . -type f ! -name SHA256SUMS -exec shasum -a 256 {} \; > SHA256SUMS )
tar -C release -czf "release/cpwant-v$V.tar.gz" "cpwant-v$V"
echo "built release/cpwant-v$V.tar.gz ($(du -h release/cpwant-v$V.tar.gz | cut -f1)); upload to Zenodo manually"
