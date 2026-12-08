#!/bin/bash
# One shard of the 70B scoring run on PACE ICE. Submit with:
#   sbatch --export=ALL,SHARD=0/3 ice/score_70b.sbatch      (and 1/3, 2/3)
# Safe to resubmit: rows already in the bucket are skipped.
#SBATCH -p coc-gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH -C "gpu-l40s|gpu-a40|A100-80GB"
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 5:00:00
#SBATCH -J epi70b
#SBATCH -o /path/to/epi/logs/score-%j.log
set -u
: "${SHARD:?submit with --export=ALL,SHARD=i/k}"
source /path/to/epi/code/ice/env.sh || exit 1
export MS_SHARD=$SHARD
cd "$EPI_ICE_DIR/code" || exit 1
echo "job $SLURM_JOB_ID shard $SHARD on $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Count the GPUs this job was given (what PyTorch sees), not every GPU in the machine.
read -r NGPU MEM_MB <<< "$($PY -c "import torch; n = torch.cuda.device_count(); print(n, sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) // 2**20)")"
echo "allocated GPUs: ${NGPU:-0}, total memory ${MEM_MB:-0} MiB"
# 40 GB cards are excluded: with an 80,000-token context two of them leave too little headroom.
[ "${NGPU:-0}" -eq 2 ] && [ "${MEM_MB:-0}" -ge 90000 ] || { echo "WRONG_GPU_ALLOCATION: ${NGPU:-0} GPUs, ${MEM_MB:-0} MiB"; exit 1; }
export MS_TP=$NGPU
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }
grep -q -- "--tensor-parallel-size" memstudy/runner.py || { echo "CODE_LACKS_TP_OPTION"; exit 1; }
$PY -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm', vllm.__version__, 'torch', torch.__version__, 'gpus', torch.cuda.device_count())" || exit 1

# Step A (gate): score no memory for this shard, then require that it reproduces the RunPod
# run on the rows both have. A wrong template, tokenizer or checkpoint stops the job here.
MS_CONFIGS=$GATE_CONFIG MS_MAX_MODEL_LEN=24000 MS_MAX_HOURS=0.6 $PY -u pod_launch.py
rc=$?; echo "GATE_SCORING_RC=$rc"; [ $rc -eq 0 ] || exit 1
$PY -m memstudy.replicate_check --new "$BUCKET/runs/$MS_RUN" --ref "$BUCKET/runs/$REF_RUN" --config "$GATE_CONFIG" --min-rows 50
rc=$?; echo "GATE_RC=$rc"; [ $rc -eq 0 ] || exit 2

# Step B: everything else. Stops by itself before the time limit; resubmit to continue.
MS_CONFIGS=$MAIN_CONFIGS MS_MAX_MODEL_LEN=80000 MS_MAX_HOURS=4.0 $PY -u pod_launch.py
rc=$?; echo "MAIN_RC=$rc (0 = completed, 3 = paused at the time limit, resubmit)"
echo "job $SLURM_JOB_ID shard $SHARD ended at $(date -u +%FT%TZ)"
# Paused at the time limit: queue the same shard again (at most 4 times) so the run finishes
# without anyone at a keyboard. Any other failure is left for a person to look at.
if [ $rc -eq 3 ] && [ "${RESUBMITS:-0}" -lt 4 ]; then
  sbatch --export=ALL,SHARD="$SHARD",RESUBMITS=$(( ${RESUBMITS:-0} + 1 )) "$EPI_ICE_DIR/code/ice/score_70b.sbatch" \
    && echo "RESUBMITTED shard $SHARD (attempt $(( ${RESUBMITS:-0} + 2 )))"
fi
exit $rc
