#!/bin/bash
# Nori 1.5 and TabPFN-3.5 for the tabular comparison, PACE ICE, one card. Submit with:
#   sbatch ice/tabular_gpu.sbatch
# Safe to resubmit: folds already in the bucket are skipped. Uses its own environment (venv_tab),
# not the vLLM one.
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-l40s|gpu-a40|gpu-a100"
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -J epitab
#SBATCH -o /path/to/epi/logs/tabular-%j.log
set -u
B=/path/to/epi
PY=$B/venv_tab/bin/python
cd "$B/code" || exit 1
echo "job $SLURM_JOB_ID tabular on $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/epi-memory/sa.json
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }
export HF_HOME=$B/hf HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TABPFN_MODEL_CACHE_DIR=$B/tabpfn_cache TABPFN_NO_BROWSER=1 TABPFN_MODEL_VERSION=v3.5
if [ -r "$HOME/.config/epi-memory/tabpfn_token" ]; then
  TABPFN_TOKEN=$(cat "$HOME/.config/epi-memory/tabpfn_token"); export TABPFN_TOKEN
fi
if [ -r "$HOME/.config/epi-memory/hf_token" ]; then
  HF_TOKEN=$(cat "$HOME/.config/epi-memory/hf_token"); export HF_TOKEN
fi
[ -f memstudy/tabular_gpu.py ] || { echo "CODE_IS_OLD"; exit 1; }
$PY -u -m memstudy.tabular_gpu --max-hours 2.2 ${TAB_ARGS:-}
rc=$?; echo "TABULAR_RC=$rc (0 = done, 3 = paused at the time limit)"
if [ $rc -eq 3 ] && [ "${RESUBMITS:-0}" -lt 4 ]; then
  sbatch --export=ALL,RESUBMITS=$(( ${RESUBMITS:-0} + 1 )) "$B/code/ice/tabular_gpu.sbatch" \
    && echo "RESUBMITTED tabular (attempt $(( ${RESUBMITS:-0} + 2 )))"
fi
exit $rc
