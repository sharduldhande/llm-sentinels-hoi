
#!/bin/bash

set -euo pipefail
umask 077

cd "$(dirname "$0")"
# Activate your Python environment (see requirements) before running.

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "========================================"
echo "Pipeline started: $(date)"
echo "========================================"

echo "STEP 1: Predictive baselines"

python -u predictive_baselines.py \
    --input-dir cleaned_labeled_sql \
    --logistic-dir evaluation_logistic_regression \
    --out evaluation_predictive_baselines \
    --epochs 20 \
    --threads 4 \
    --device cpu

echo "STEP 2: Combined model evaluation"

OUT="evaluation_combined_baselines"

if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
    OUT="${OUT}_$(date +%Y%m%d_%H%M%S)"
fi

python -u compare_predictive_baselines.py \
    --baselines-dir evaluation_predictive_baselines \
    --logistic-dir evaluation_logistic_regression \
    --llama-root . \
    --gemma-root . \
    --bootstrap 2000 \
    --out "$OUT"

echo "STEP 3: Verify results"

cat evaluation_predictive_baselines/baseline_metrics.csv
cat "$OUT/matched_metrics.csv"

echo "========================================"
echo "SUCCESS: Pipeline completed"
echo "Results directory: $OUT"
echo "Finished: $(date)"
echo "========================================"