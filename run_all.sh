#!/bin/bash
# Full run: data -> models -> stack -> submissions. Safe to re-run; finished folds are cached.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f data/competition/train.csv ]; then
  mkdir -p data/competition
  dir=~/Downloads/playground-series-s6e12   # Safari unzips downloads by itself
  [ -f "$dir/train.csv" ] && cp "$dir"/*.csv data/competition/
fi
if [ ! -f data/competition/train.csv ]; then
  zip=$(ls -t ~/Downloads/playground-series-s6e12*.zip 2>/dev/null | head -1 || true)
  [ -n "$zip" ] || { echo "Download the data first: https://www.kaggle.com/competitions/playground-series-s6e12/data"; exit 1; }
  unzip -oq "$zip" -d data/competition
fi
./download_banks.sh
[ -f oof/bank_oof.npy ] || .venv/bin/python src/banks.py
mkdir -p reports; : > reports/train.log
for m in glm lgb xgb nn; do  # one process each: the libraries slow each other down when loaded together
  caffeinate -i .venv/bin/python -u -W ignore src/train.py $m 2>&1 | tee -a reports/train.log
done
caffeinate -i .venv/bin/python -u src/stack.py 2>&1 | tee reports/stack.log
ls -la submissions
