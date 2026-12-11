#!/usr/bin/env bash
# Tests, then the behavioural results of Chapter 5 into results/.
#   bash scripts/run.sh
# Set up and activate the environment first (see the main README).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pytest -q
python src/analyze.py
python src/figures.py
