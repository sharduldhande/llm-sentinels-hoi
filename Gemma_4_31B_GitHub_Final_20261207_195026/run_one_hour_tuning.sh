#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/cse8803epi/Gemma_4_31B"
source "$HOME/scratch/environments/epi_env/bin/activate"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec 9>.baseline_tuning.lock
flock -n 9 || { echo 'Another tuning run is active'; exit 1; }
echo "Started $(date -Is)"
rc=0
timeout --signal=TERM --kill-after=30s 3540s python -u tune_predictive_baselines.py --out evaluation_baselines_nested --inner-folds 3 --threads 4 --minutes 55 || rc=$?
case "$rc" in
  0) echo 'Run returned normally. Read completion.json for PASS or PARTIAL.';;
  124|137) echo 'One-hour limit reached. Completed checkpoints remain; rerun same script to resume.';;
  *) echo "Tuning failed (exit $rc). Review log.";;
esac
echo "Finished $(date -Is)"
exit "$rc"
