#!/bin/bash
# MedGemma 1.5 4B on the saved prompts, PACE ICE, one card. Submit with:
#   sbatch ice/score_medgemma4b.sbatch
# Safe to resubmit: rows already in the bucket are skipped.
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-l40s|gpu-a40|gpu-a100"
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -J epimg4b
#SBATCH -o /path/to/epi/logs/medgemma4b-%j.log
set -u
source /path/to/epi/code/ice/env_medgemma4b.sh || exit 1
cd "$EPI_ICE_DIR/code" || exit 1
echo "job $SLURM_JOB_ID medgemma-1.5-4b on $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
read -r NGPU MEM_MB <<< "$($PY -c "import torch; n = torch.cuda.device_count(); print(n, sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) // 2**20)")"
echo "allocated GPUs: ${NGPU:-0}, total memory ${MEM_MB:-0} MiB"
[ "${NGPU:-0}" -eq 1 ] && [ "${MEM_MB:-0}" -ge 38000 ] || { echo "WRONG_GPU_ALLOCATION: ${NGPU:-0} GPUs, ${MEM_MB:-0} MiB"; exit 1; }
export MS_TP=1
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }
grep -q -- "--single-bos" memstudy/runner.py && [ -f memstudy/sanity_check.py ] || { echo "CODE_IS_OLD"; exit 1; }

# Step A (gate): no memory, then the Yes/No readout must be usable.
MS_CONFIGS=$GATE_CONFIG MS_MAX_MODEL_LEN=$MG_MAX_MODEL_LEN MS_MAX_HOURS=0.4 $PY -u pod_launch.py
rc=$?; echo "GATE_SCORING_RC=$rc"; [ $rc -eq 0 ] || exit 1
$PY -m memstudy.sanity_check --run "$BUCKET/runs/$MS_RUN" --config "$GATE_CONFIG" --min-rows 200 --max-forced 0.50 --min-mass "${MG_MIN_MASS:-0.80}"
rc=$?; echo "GATE_RC=$rc"; [ $rc -eq 0 ] || exit 2

# Step B: the sixteen other conditions.
MS_CONFIGS=$MAIN_CONFIGS MS_MAX_MODEL_LEN=$MG_MAX_MODEL_LEN MS_MAX_HOURS=1.3 $PY -u pod_launch.py
rc=$?; echo "MAIN_RC=$rc (0 = completed, 3 = paused at the time limit)"
echo "job $SLURM_JOB_ID medgemma-1.5-4b ended at $(date -u +%FT%TZ)"
if [ $rc -eq 3 ] && [ "${RESUBMITS:-0}" -lt 4 ]; then
  sbatch --export=ALL,RESUBMITS=$(( ${RESUBMITS:-0} + 1 )) "$EPI_ICE_DIR/code/ice/score_medgemma4b.sbatch" \
    && echo "RESUBMITTED medgemma-1.5-4b (attempt $(( ${RESUBMITS:-0} + 2 )))"
fi
exit $rc
