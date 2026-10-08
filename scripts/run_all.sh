#!/usr/bin/env bash
# Full pipeline: prepare data -> baselines -> 3 deep models -> evaluation + figures.
# Expects data/raw/city_hour.csv (Kaggle: rohanrao/air-quality-data-in-india).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -c "from aircast.data import prepare; prepare()"
python -m aircast.baselines
for m in lstm gru patchtst; do python -m aircast.train --model "$m" --epochs 12; done
python -m aircast.evaluate
