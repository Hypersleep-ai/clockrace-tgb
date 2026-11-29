#!/bin/sh
# tgbl-coin-v2: the five seeds of the submitted entry (MRR). Run from anywhere; results are written to
# src/experiments/results/tgb/<tag>.json. py-tgb prepends its own package directory to the dataset root, so the root is
# passed relative to that directory; the default places every dataset under src/data/tgb/root (the directory name is
# fixed by the tkgl-wikidata driver, and all entries share it).
set -e
cd "$(dirname "$0")/../../src"
export PYTHONPATH="$PWD/.cache/pylib_tgb${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TGB_ROOT="${TGB_ROOT:-$(python -c "import os, tgb.utils.info as i; print(os.path.relpath('$PWD/data/tgb/root', i.PROJ_DIR))")}"
mkdir -p experiments/results/tgb

python -c "import sys; from tgb.linkproppred.dataset import LinkPropPredDataset as D; D(name=sys.argv[1], root=sys.argv[2])" tgbl-coin "$TGB_ROOT"   # download and preprocess the dataset through py-tgb (once)
python experiments/tgb/race_link_coin_v4.py --tag tgbl-coin-v2_s0 --seed 0 --score-test --epochs 2 --paths 3 --transitions --flow --amounts --novelty --root "$TGB_ROOT"
python experiments/tgb/race_link_coin_v4.py --tag tgbl-coin-v2_s1 --seed 1 --score-test --epochs 2 --paths 3 --transitions --flow --amounts --novelty --root "$TGB_ROOT"
python experiments/tgb/race_link_coin_v4.py --tag tgbl-coin-v2_s2 --seed 2 --score-test --epochs 2 --paths 3 --transitions --flow --amounts --novelty --root "$TGB_ROOT"
python experiments/tgb/race_link_coin_v4.py --tag tgbl-coin-v2_s3 --seed 3 --score-test --epochs 2 --paths 3 --transitions --flow --amounts --novelty --root "$TGB_ROOT"
python experiments/tgb/race_link_coin_v4.py --tag tgbl-coin-v2_s4 --seed 4 --score-test --epochs 2 --paths 3 --transitions --flow --amounts --novelty --root "$TGB_ROOT"
