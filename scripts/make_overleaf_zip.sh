#!/bin/bash
# Bundle the paper for Overleaf: paper/overleaf_upload.zip. Run after "ALL COMPUTE DONE".
set -e
cd "$(dirname "$0")/../paper"
miss=0
for f in results_macros.tex tables/bench_user.tex tables/abl_user.tex tables/bench_robust_user.tex \
         figs/dataset_stats.pdf figs/surrogate_lc.pdf figs/benchmark_examples.pdf figs/patterns.pdf \
         tables/bench_app.tex tables/bench_heldout.tex tables/abl_app.tex tables/bench_robust_app.tex figs/dataset_gallery.pdf; do
  [ -e "$f" ] || { echo "MISSING: paper/$f (pipeline not finished?)"; miss=1; }
done
rm -f overleaf_upload.zip
zip -r overleaf_upload.zip main.tex supplement.tex refs.bib results_macros.tex tables figs \
    -x '*.bak*' -x '*.DS_Store' >/dev/null 2>&1 || true
echo "wrote paper/overleaf_upload.zip ($(unzip -l overleaf_upload.zip | tail -1 | awk '{print $2}') files)"
[ $miss = 0 ] && echo "complete" || echo "INCOMPLETE: do not send yet"
