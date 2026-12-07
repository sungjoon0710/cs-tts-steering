#!/bin/sh
# Rebuild figures and compile docs/reports/alignment_prod.pdf. Needs xelatex + Helvetica Neue.
# alignment_prod_per_clip.csv = results.csv of the kedi run (numbers only), see alignment_prod.tex.
set -e
cd "$(dirname "$0")"
python3 figs.py
for i in 1 2; do
  xelatex -interaction=nonstopmode -output-directory=../reports alignment_prod.tex >/dev/null
done
rm -f ../reports/alignment_prod.aux ../reports/alignment_prod.log ../reports/alignment_prod.out
echo "Built docs/reports/alignment_prod.pdf"
