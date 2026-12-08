#!/bin/bash
# Rescore the 8B run's saved prompts with another model, on the 200 memory admissions.
#   bash scripts/score_model.sh models/medgemma2-e4b.env
# Step A scores today-only prompts and checks that the model's Yes/No readout is usable
# (memstudy.sanity_check, thresholds in the model file); step B scores the remaining conditions.
# Rerunning skips rows already scored.
set -eu
cd "$(dirname "$0")/.."
source scripts/common.sh
source "${1:?usage: score_model.sh models/<model>.env}"
GATE=no_memory:both:-1
score() {
  # shellcheck disable=SC2086  # EXTRA_ARGS holds several options on purpose
  $PY -u run_scoring.py --data "$DATA" --out "$RUNS/$RUN" --stage s0 --backend "${BACKEND:-vllm}" --model "$MODEL" \
    --from-prompts "$RUNS/$PROMPT_RUN" --restrict-to-memory mem0,letta,cognee ${PRIMARY_ONLY:+--primary-only} \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL" \
    --tensor-parallel-size "${TP:-1}" $EXTRA_ARGS "$@"
}
score --configs "$GATE"
$PY -m memstudy.sanity_check --run "$RUNS/$RUN" --config "$GATE" --min-rows "${MIN_ROWS:-200}" \
  --min-mass "$MIN_MASS" --max-forced "$MAX_FORCED" --min-distinct "$MIN_DISTINCT" \
  || { echo "readout gate failed for $MODEL: not scoring the other conditions"; exit 2; }
score --configs "$MAIN_CONFIGS"
$PY -m memstudy.post --data "$DATA" --out "$RUNS/$RUN" --stage s0
