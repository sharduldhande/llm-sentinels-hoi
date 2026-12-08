#!/bin/bash
# One-card variant of the 70B scoring job on PACE ICE. Submit with:
#   sbatch --export=ALL,SHARD=0/2 ice/score_70b_single.sbatch      (and 1/2)
# On a 48 GB card it scores the 1K and 4K prompts only; on an 80 GB card it continues with the
# long prompts. Shares the run folder with the two-card jobs: rows already saved are skipped.
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-l40s|gpu-a40|A100-80GB"
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -J epi70b1
#SBATCH -o /path/to/epi/logs/single-%j.log
set -u
: "${SHARD:?submit with --export=ALL,SHARD=i/k}"
T0=$(date +%s)
source /path/to/epi/code/ice/env.sh || exit 1
export MS_SHARD=$SHARD
cd "$EPI_ICE_DIR/code" || exit 1
echo "job $SLURM_JOB_ID one-card shard $SHARD on $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
read -r NGPU MEM_MB <<< "$($PY -c "import torch; n = torch.cuda.device_count(); print(n, sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) // 2**20)")"
echo "allocated GPUs: ${NGPU:-0}, total memory ${MEM_MB:-0} MiB"
[ "${NGPU:-0}" -eq 1 ] && [ "${MEM_MB:-0}" -ge 44000 ] || { echo "WRONG_GPU_ALLOCATION: ${NGPU:-0} GPUs, ${MEM_MB:-0} MiB"; exit 1; }
export MS_TP=1
# 48 GB card: the weights leave little room, so skip CUDA graphs (about 2 GiB) and keep the
# context just above the longest 4K prompt (3,994 tokens).
if [ "$MEM_MB" -ge 78000 ]; then BIG=1; SHORT_LEN=5000; export MS_GPU_UTIL=0.92
else BIG=0; SHORT_LEN=4200; export MS_GPU_UTIL=0.95 MS_ENFORCE_EAGER=1; fi
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }
grep -q "def done_rows" memstudy/runner.py && grep -q -- "--enforce-eager" memstudy/runner.py || { echo "CODE_IS_OLD"; exit 1; }

# Step A (gate): Mem0 at 4K for this shard, then it must reproduce the RunPod run on shared rows.
# If the model does not fit on this card, vLLM stops here within a few minutes.
MS_CONFIGS=$SINGLE_GATE_CONFIG MS_MAX_MODEL_LEN=$SHORT_LEN MS_MAX_HOURS=0.75 $PY -u pod_launch.py
rc=$?; echo "GATE_SCORING_RC=$rc"; [ $rc -eq 0 ] || exit 1
$PY -m memstudy.replicate_check --new "$BUCKET/runs/$MS_RUN" --ref "$BUCKET/runs/$REF_RUN" --config "$SINGLE_GATE_CONFIG" --min-rows 50
rc=$?; echo "GATE_RC=$rc"; [ $rc -eq 0 ] || exit 2

# Step B: the other 1K and 4K conditions.
MS_CONFIGS=$SHORT_CONFIGS MS_MAX_MODEL_LEN=$SHORT_LEN MS_MAX_HOURS=2.2 $PY -u pod_launch.py
rc=$?; echo "SHORT_RC=$rc (0 = completed, 3 = paused at the time limit)"

# Step C, 80 GB card only: the long prompts, in whatever time is left (15 minutes kept in reserve).
if [ $rc -eq 0 ] && [ "$BIG" -eq 1 ]; then
  LEFT=$(awk -v t0="$T0" -v now="$(date +%s)" 'BEGIN{h = (4*3600 - (now - t0) - 900) / 3600; printf "%.2f", (h > 0 ? h : 0)}')
  if awk -v h="$LEFT" 'BEGIN{exit !(h >= 0.4)}'; then
    MS_CONFIGS=$LONG_CONFIGS MS_MAX_MODEL_LEN=80000 MS_MAX_HOURS=$LEFT $PY -u pod_launch.py
    rc=$?; echo "LONG_RC=$rc (0 = completed, 3 = paused at the time limit)"
  fi
fi
echo "job $SLURM_JOB_ID one-card shard $SHARD ended at $(date -u +%FT%TZ)"
if [ $rc -eq 3 ] && [ "${RESUBMITS:-0}" -lt 4 ]; then
  sbatch --export=ALL,SHARD="$SHARD",RESUBMITS=$(( ${RESUBMITS:-0} + 1 )) "$EPI_ICE_DIR/code/ice/score_70b_single.sbatch" \
    && echo "RESUBMITTED one-card shard $SHARD (attempt $(( ${RESUBMITS:-0} + 2 )))"
fi
exit $rc
