#!/bin/sh
set -eu
cd "$(dirname "$0")"
python verify_inputs.py
for script in scripts/0[1-57-8]*.py; do
  echo "Running $script"
  python "$script"
done
python verify_results.py
