#!/bin/bash
# MedGemma 2 26B-A4B on the saved prompts, one Runpod H100 80 GB (Secure Cloud), then ALWAYS stop the pod.
#
# Same run as ice/score_medgemma2.sbatch with ice/env_medgemma2_26b.sh (PACE): same model, run folder
# (s0-medgemma2-26b-a4b-v2-ice), bf16 weights, settings and readout gate, but one card (TP=1) instead of
# two. The no-memory rows are already saved, so step A only re-checks the
# gate. Conditions run in the reverse of PACE's order so the two meet late if the queued PACE job
# also starts. Rows already in the bucket are skipped, so it is safe to rerun. Prints
# aggregates only.
#
# Run pod_setup.sh first (MS_CODE=mg2-26b), then:
#   nohup bash pod_medgemma2_26b.sh > /workspace/mg2.log 2>&1 &
set -u
cd "$(dirname "$0")"

stop_pod() {
  if [ -n "${MS_KEEP_POD:-}" ]; then echo "MS_KEEP_POD set: pod left running"; return; fi
  echo "stopping pod"
  runpodctl stop pod "${RUNPOD_POD_ID:-}" \
    || python3 -c "from memstudy.release import release_gpu; print(release_gpu())"
}
trap stop_pod EXIT   # set before anything can fail, so a bad start never leaves a paid GPU idle

export GOOGLE_APPLICATION_CREDENTIALS=/workspace/sa.json HF_HOME=/workspace/hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
BUCKET=gs://YOUR-BUCKET
# ice/env.sh
export MS_DATA=v2 MS_FROM_PROMPTS=s0-llama31-8b-v2 MS_RESTRICT_TO_MEMORY=mem0,letta,cognee
export MS_MEMORY_DIR=$BUCKET/runs/s0-llama31-8b-v2/memories MS_NO_RELEASE=1
# ice/env_medgemma2_26b.sh
export MS_RUN=s0-medgemma2-26b-a4b-v2-ice MS_MODEL=google/medgemma-2-26B-A4B-it
export MS_PRIMARY_ONLY=1 MS_GPU_UTIL=0.90 MS_ENFORCE_EAGER=1 MS_TP=1 MS_MAX_MODEL_LEN=82000
unset MS_SINGLE_BOS   # Gemma 4: the template's <bos> is the only one (checked Dec 3)

# 1. The card: exactly one GPU with at least 78 GB.
read -r NGPU MEM_MB <<< "$(python3 -c "import torch; n = torch.cuda.device_count(); print(n, sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) // 2**20)")"
echo "GPUs: ${NGPU:-0}, total memory ${MEM_MB:-0} MiB"
[ "${NGPU:-0}" -eq 1 ] && [ "${MEM_MB:-0}" -ge 78000 ] || { echo "WRONG_GPU"; exit 1; }
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }

# 2. Software: Gemma 4 must be known to this image's transformers; otherwise use PACE's version.
python3 -c "import transformers, vllm; from transformers import AutoConfig; AutoConfig.for_model('gemma4'); print('transformers', transformers.__version__, 'vllm', vllm.__version__)" \
  || { pip install -q "transformers==5.22.2" 2>&1 | tail -2
       python3 -c "import transformers, vllm; from transformers import AutoConfig; AutoConfig.for_model('gemma4'); print('transformers', transformers.__version__, 'vllm', vllm.__version__)" \
         || { echo "NO_GEMMA4_SUPPORT"; exit 1; }; }

# 3. Model, then offline.
python3 -c "from huggingface_hub import snapshot_download as s; print('model at', s('$MS_MODEL', max_workers=16))" \
  || { echo "DOWNLOAD_FAILED"; exit 1; }
export HF_HUB_OFFLINE=1
echo "setup done at $(date -u +%FT%TZ)"

# 4. Step A: no memory (already saved, skipped), then the readout gate with the approved PACE values.
GATE=no_memory:both:-1
MS_CONFIGS=$GATE MS_MAX_HOURS=0.4 python3 -u pod_launch.py
rc=$?; echo "GATE_SCORING_RC=$rc"; [ $rc -eq 0 ] || exit 1
python3 -m memstudy.sanity_check --run "$BUCKET/runs/$MS_RUN" --config "$GATE" --min-rows 200 \
  --max-forced 1.00 --min-mass 0.80 --min-distinct 0.30
rc=$?; echo "GATE_RC=$rc"; [ $rc -eq 0 ] || exit 2

# 5. Step B: the sixteen other conditions, reverse of PACE's order (4K, full history, 16K, 1K).
MAIN=mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,full_history:both:-1,mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000
MS_CONFIGS=$MAIN MS_MAX_HOURS=3.0 python3 -u pod_launch.py
rc=$?; echo "MAIN_RC=$rc (0 = completed, 3 = paused at the time limit)"
echo "POD_26B_DONE at $(date -u +%FT%TZ)"
exit $rc
