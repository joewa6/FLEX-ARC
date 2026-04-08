#!/usr/bin/env bash
set -euo pipefail

cd /Users/joe/FLEX_ARC

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "flex-arc"; then
  conda env update -n flex-arc -f environment.yml --prune
else
  conda env create -f environment.yml
fi

conda activate flex-arc

pip install -e .

pytest -q

flex-arc data download --dataset arc_agi_1
flex-arc data prepare --dataset arc_agi_1 --debug-limit 20

flex-arc evaluate --config configs/model/hybrid_baseline.yaml data.debug_limit=20
flex-arc tune optuna --config configs/tune/optuna.yaml --n-trials 2
flex-arc benchmark repeated --config configs/base.yaml --seeds 0,1 --debug-limit 20

echo "FLEX-ARC setup and smoke tests completed."
