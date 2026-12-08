#!/bin/bash
# NVIDIA Nemotron 3.5 Super (120B total, 12B active; NVIDIA's official NVFP4 checkpoint) on the saved
# prompts, one Runpod H100 NVL 94 GB (Secure Cloud; RTX PRO 6000 was sold out), thinking OFF and thinking ON, then ALWAYS stop
# the pod. Prints aggregates only. Rows already in the bucket are skipped, so it is safe to rerun.
#
#   A. thinking off, today only, then the readout gate        -> runs/s0-nemotron35-super-v2
#   B. thinking on (model card default, full effort), today only, then its gate
#   C. thinking on: entire raw history, Mem0 at 4K            -> runs/s0-nemotron35-super-think-v2
#   D. thinking off: the other 16 setups (same grid as the other models)
# Thinking on is the main question, so it runs before the cheap thinking-off grid. A failed gate skips
# only its own arm. The whole script stops itself at DEADLINE_HOURS (budget).
#
# Run pod_setup.sh first (MS_CODE=nemotron35), then:
#   nohup bash pod_nemotron35.sh > /workspace/nemo.log 2>&1 &
set -u
cd "$(dirname "$0")"
T0=$(date +%s)
DEADLINE_HOURS=${DEADLINE_HOURS:-2.3}

stop_pod() {
  if [ -n "${MS_KEEP_POD:-}" ]; then echo "MS_KEEP_POD set: pod left running"; return; fi
  echo "stopping pod"
  runpodctl stop pod "${RUNPOD_POD_ID:-}" \
    || python3 -c "from memstudy.release import release_gpu; print(release_gpu())"
}
trap stop_pod EXIT   # set before anything can fail, so a bad start never leaves a paid GPU idle
trap 'exit 130' INT
trap 'exit 143' TERM

hours_left() { python3 -c "import time; print(round($DEADLINE_HOURS - (time.time() - $T0) / 3600, 3))"; }

export GOOGLE_APPLICATION_CREDENTIALS=/workspace/sa.json HF_HOME=/workspace/hf
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
BUCKET=gs://YOUR-BUCKET
# Same inputs as every other model (ice/env.sh)
export MS_DATA=v2 MS_FROM_PROMPTS=s0-llama31-8b-v2 MS_RESTRICT_TO_MEMORY=mem0,letta,cognee
export MS_MEMORY_DIR=$BUCKET/runs/s0-llama31-8b-v2/memories MS_NO_RELEASE=1 MS_PRIMARY_ONLY=1
export MS_MODEL=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
export MS_TP=1 MS_GPU_UTIL=0.92
# Longest saved prompt is ~79K Gemma tokens and may be more in this tokenizer; the attention cache is
# tiny here (8 attention layers, 2 KV heads), so allow the full 128K. The backend also trims reasoning
# that would not fit.
export MS_MAX_MODEL_LEN=131072
# Model card: trust_remote_code; text only, so no image/video inputs are profiled. Prefix caching off:
# the model mixes Mamba and attention layers, where prefix caching is not a settled feature.
# max_num_seqs: each sequence holds ~168 MB of float32 Mamba state and ~13-18 GB is left after the
# weights (~10 GB on a 94 GB card); max_num_batched_tokens bounds the profiling batch and prefill chunks.
export MS_VLLM_KWARGS='{"trust_remote_code": true, "limit_mm_per_prompt": {"image": 0, "video": 0}, "max_num_seqs": 48, "max_num_batched_tokens": 8192}'
export MS_NO_PREFIX_CACHE=1
unset MS_SINGLE_BOS MS_ENFORCE_EAGER   # template adds no <s>; CUDA graphs on (reasoning is decode-heavy)

OFF_RUN=s0-nemotron35-super-v2
THINK_RUN=s0-nemotron35-super-think-v2
OFF_KW='{"enable_thinking": false}'
THINK_KW='{"enable_thinking": true}'
THINK_MAX=4096                          # safety cap; the share of rows that reach it is recorded
GATE=no_memory:both:-1

# 1. The card: exactly one GPU with at least 90 GB.
read -r NGPU MEM_MB <<< "$(python3 -c "import torch; n = torch.cuda.device_count(); print(n, sum(torch.cuda.get_device_properties(i).total_memory for i in range(n)) // 2**20)")"
echo "GPUs: ${NGPU:-0}, total memory ${MEM_MB:-0} MiB"
[ "${NGPU:-0}" -eq 1 ] && [ "${MEM_MB:-0}" -ge 90000 ] || { echo "WRONG_GPU"; exit 1; }
[ -r "$GOOGLE_APPLICATION_CREDENTIALS" ] || { echo "NO_BUCKET_KEY"; exit 1; }
python3 -c "import transformers, vllm; print('transformers', transformers.__version__, 'vllm', vllm.__version__)"

[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 100 ] || { echo "LOW_DISK"; exit 1; }

# 2. Model (75 GB), then offline.
python3 -c "from huggingface_hub import snapshot_download as s; print('model at', s('$MS_MODEL', max_workers=16))" \
  || { echo "DOWNLOAD_FAILED"; exit 1; }
export HF_HUB_OFFLINE=1
echo "setup done at $(date -u +%FT%TZ), $(hours_left) h left"

score() {  # score RUN CHAT_KWARGS THINK_MAX CONFIGS
  local left; left=$(hours_left)
  python3 -c "import sys; sys.exit(0 if float('$left') >= 0.15 else 1)" || { echo "SKIP $1 ($4): only ${left} h left"; return 124; }
  # Reasoning rows vary a lot in length: bigger groups keep the GPU busy instead of waiting on the
  # longest row of each small group.
  local gs=""; [ -n "$3" ] && gs="128"
  MS_RUN=$1 MS_CHAT_KWARGS=$2 MS_THINK_MAX_TOKENS=$3 MS_CONFIGS=$4 MS_MAX_HOURS=$left MS_GROUP_SIZE=$gs \
    MS_GROUP_SECONDS=${gs:+900} python3 -u pod_launch.py
}
gate() {  # gate RUN MIN_DISTINCT
  python3 -m memstudy.sanity_check --run "$BUCKET/runs/$1" --config "$GATE" --min-rows 200 \
    --max-forced 1.00 --min-mass 0.80 --min-distinct "$2"
}

# A. Thinking off: today only, then the gate (same values as the 26B: ties expected from 4-bit weights).
score "$OFF_RUN" "$OFF_KW" "" "$GATE"; rc=$?; echo "OFF_GATE_SCORING_RC=$rc"
OFF_OK=0; [ $rc -eq 0 ] && gate "$OFF_RUN" 0.30 && OFF_OK=1; echo "OFF_GATE_OK=$OFF_OK"

# B. Thinking on: today only, then the gate. After reasoning the model is very sure of its answer, so
# far fewer distinct scores are expected; 0.10 still catches a constant readout (set before seeing data).
score "$THINK_RUN" "$THINK_KW" "$THINK_MAX" "$GATE"; rc=$?; echo "THINK_GATE_SCORING_RC=$rc"
THINK_OK=0; [ $rc -eq 0 ] && gate "$THINK_RUN" 0.10 && THINK_OK=1; echo "THINK_GATE_OK=$THINK_OK"

# C. Thinking on: Mem0 at 4K (the 70B's best setup), then the entire raw history.
if [ $THINK_OK -eq 1 ]; then
  score "$THINK_RUN" "$THINK_KW" "$THINK_MAX" "mem0:both:4000,full_history:both:-1"; echo "THINK_MAIN_RC=$?"
fi

# D. Thinking off: the other 16 setups, reverse budget order as for the 26B.
if [ $OFF_OK -eq 1 ]; then
  score "$OFF_RUN" "$OFF_KW" "" "mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,full_history:both:-1,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000"
  echo "OFF_MAIN_RC=$?"
fi
echo "POD_NEMO_DONE at $(date -u +%FT%TZ), $(hours_left) h left"
