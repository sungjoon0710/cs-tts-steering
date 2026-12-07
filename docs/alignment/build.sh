#!/bin/sh
# Rebuild figures and compile the report and the printable listening sheet into docs/reports/.
# The five example PNGs come from scripts/praat_view.py on kedi ($LOCAL_SP/outputs/align/figures_AB/).
# labeling_table.tex is shared by alignment_methods.tex and labeling_sheet.tex. Needs xelatex + Helvetica Neue.
set -e
cd "$(dirname "$0")"
python3 figs.py
for i in 1 2; do
  xelatex -interaction=nonstopmode -output-directory=../reports alignment_methods.tex >/dev/null
done
xelatex -interaction=nonstopmode -output-directory=../reports labeling_sheet.tex >/dev/null
rm -f ../reports/alignment_methods.aux ../reports/alignment_methods.log ../reports/alignment_methods.out \
      ../reports/labeling_sheet.aux ../reports/labeling_sheet.log
echo "Built docs/reports/alignment_methods.pdf and docs/reports/labeling_sheet.pdf"
