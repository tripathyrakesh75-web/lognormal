#!/bin/sh
# Rebuilds every number, table, figure and the paper. About 20 minutes on one core.
set -e
export OMP_NUM_THREADS=1
cd rev
python3 study_rev.py A B J I K L M
python3 study_rev.py C D
python3 study_rev.py E F      # the 80-element mesh case needs about 3 GB of memory
python3 study_rev.py G H
python3 make_tables_post.py
cd ../ext
python3 study_ext.py
python3 fig_gamma.py
cd ../new
python3 study.py
cd ..
latexmk -pdf paper.tex
