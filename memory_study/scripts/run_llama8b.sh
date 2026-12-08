#!/bin/bash
# Llama 3.1 8B Instruct: builds and saves every prompt, scores every condition, and writes the
# three memory products' memory. Other models then rescore the saved prompts (score_model.sh).
# One 80 GB GPU. Rerunning skips rows already scored.
# Smoke test without a GPU: BACKEND=fake SKIP_MEMORY=1 (random scores, no memory products).
set -eu
cd "$(dirname "$0")/.."
source scripts/common.sh
RUN=$PROMPT_RUN
MODEL=meta-llama/Llama-3.1-8B-Instruct
score() { $PY -u run_scoring.py --data "$DATA" --out "$RUNS/$RUN" --stage s0 --backend "${BACKEND:-vllm}" --model "$MODEL" "$@"; }

# 1. All 800 stage 0 admissions: no memory vs the entire raw history.
score --configs no_memory:both:-1,full_history:both:-1
# 2. Ordering check on the first 160 admissions: history newest-first instead of oldest-first.
score --configs full_history_newest_first:both:-1 --max-admissions 160
# 3. Raw-history memory under a budget.
score --configs recent_window:both:1000,recent_window:both:4000,recent_window:both:16000,retrieval:both:1000,retrieval:both:4000,retrieval:both:16000

if [ -z "${SKIP_MEMORY:-}" ]; then
  # 4. Memory products: write memory day by day for 100 cases + 100 non-cases (phase A).
  for system in mem0 letta cognee; do
    MODEL=$MODEL RUN=$RUN N_PER_CLASS=100 bash scripts/write_memory.sh "$system"
  done
  # 5. Score prompts filled from each product's saved memory (phase B), on the rows all three wrote.
  score --configs mem0:both:1000,mem0:both:4000,mem0:both:16000,letta:both:1000,letta:both:4000,letta:both:16000,cognee:both:1000,cognee:both:4000,cognee:both:16000 \
    --restrict-to-memory mem0,letta,cognee
fi

# 6. Baselines (LR, XGBoost) and evaluation; aggregate CSVs go to $RUNS/$RUN/results/.
$PY -m memstudy.post --data "$DATA" --out "$RUNS/$RUN" --stage s0
