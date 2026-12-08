#!/bin/bash
# Phase A for one memory product: serve the model on loopback, write each admission's memory day
# by day, save ranked memory items per scored row under $RUNS/$RUN/memories/<system>/.
#   bash scripts/write_memory.sh mem0|letta|cognee
# Optional: MODEL (default Llama 3.1 8B Instruct), RUN, SERVE_LEN (32768), N_PER_CLASS (200),
#           MAX_ADM (trial size, e.g. 20), WORKERS (16), WRITER_ARGS (extra writer flags),
#           MEM_VENV (writer environment, default .venv-mem).
# Every model and embedding call stays on this machine (127.0.0.1). Prints aggregates only.
set -u -o pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
SYSTEM=${1:?usage: write_memory.sh mem0|letta|cognee}
MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
RUN=${RUN:-$PROMPT_RUN}
MEM_VENV=${MEM_VENV:-.venv-mem}
PORT=8000
LOGS=$PWD/logs

SERVER_PID=""
trap '[ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null' EXIT

# 1. Model server, loopback only. Tool calling is on for Letta (Llama 3.1 parser).
EXTRA=""
[ "$SYSTEM" = "letta" ] && EXTRA="--enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER:-llama3_json}"
# Request logging must be off (requests are patient text). The flag name differs by vLLM version.
HELP=$($PY -m vllm.entrypoints.openai.api_server --help 2>/dev/null || true)
LOGFLAG=""
if echo "$HELP" | grep -q -- "--no-enable-log-requests"; then LOGFLAG="--no-enable-log-requests"
elif echo "$HELP" | grep -q -- "--disable-log-requests"; then LOGFLAG="--disable-log-requests"; fi
$PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --model "$MODEL" \
  --max-model-len "${SERVE_LEN:-32768}" --gpu-memory-utilization 0.90 --seed 0 \
  $LOGFLAG $EXTRA > "$LOGS/vllm_server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 180); do
  curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "model server exited (see logs/vllm_server.log)"; exit 1; }
  sleep 5
done
curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" || { echo "model server not healthy after 15 minutes"; exit 1; }
echo "model server healthy"

# 2. Writer environment: sees the main environment's packages, installs the product's own
#    dependencies separately so vLLM's stay as installed. Downloads happen before any data is read.
[ -x "$MEM_VENV/bin/python" ] || $PY -m venv --system-site-packages "$MEM_VENV"
case "$SYSTEM" in
  mem0)   "$MEM_VENV/bin/pip" install -q "mem0ai==2.2.1" sentence-transformers fastembed ;;
  cognee) "$MEM_VENV/bin/pip" install -q "cognee==1.6.11" ;;
  letta)  "$MEM_VENV/bin/pip" install -q "letta-client==1.11.0" sentence-transformers ;;
  *) echo "unknown system $SYSTEM"; exit 1 ;;
esac || { echo "install failed"; exit 1; }
if [ "$SYSTEM" != "cognee" ]; then   # embeddings on CPU: the GPU belongs to the model server
  "$MEM_VENV/bin/python" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')" \
    || { echo "embedder download failed"; exit 1; }
fi
if [ "$SYSTEM" = "mem0" ]; then
  # Mem0's search is hybrid (dense + BM25) only when fastembed and its BM25 files are present.
  export FASTEMBED_CACHE_PATH=$PWD/.cache/fastembed
  mkdir -p "$FASTEMBED_CACHE_PATH"
  "$MEM_VENV/bin/python" -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')" \
    || { echo "bm25 download failed"; exit 1; }
fi
if [ "$SYSTEM" = "cognee" ]; then
  # cognee embeds with fastembed and counts tokens with tiktoken: download both before going offline.
  export TIKTOKEN_CACHE_DIR=$PWD/.cache/tiktoken
  mkdir -p "$TIKTOKEN_CACHE_DIR"
  "$MEM_VENV/bin/python" -c "import os, tiktoken; from huggingface_hub import constants; from fastembed import TextEmbedding; d = os.getenv('FASTEMBED_CACHE_PATH') or str(constants.HF_HUB_CACHE); os.makedirs(d, exist_ok=True); TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir=d); tiktoken.get_encoding('cl100k_base')" \
    || { echo "cognee cache download failed"; exit 1; }
fi
if [ "$SYSTEM" = "letta" ]; then
  # Postgres + pgvector, the Letta 0.16.8 server and the local embeddings endpoint (all loopback).
  MEM_VENV=$MEM_VENV bash scripts/letta_setup.sh > "$LOGS/letta_setup.log" 2>&1 \
    || { tail -6 "$LOGS/letta_setup.log"; echo "letta setup failed"; exit 1; }
fi
export HF_HUB_OFFLINE=1 MEM0_TELEMETRY=False POSTHOG_DISABLED=true TELEMETRY_DISABLED=1 LITELLM_LOCAL_MODEL_COST_MAP=True
# One thread per library call: the writers already run many admissions in parallel.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

# 3. The writer.
ARGS="--data $DATA --out $RUNS/$RUN --base-url http://localhost:$PORT/v1 --model $MODEL --stage s0 --workers ${WORKERS:-16}"
if [ -n "${MAX_ADM:-}" ]; then ARGS="$ARGS --max-admissions $MAX_ADM"; else ARGS="$ARGS --n-per-class ${N_PER_CLASS:-200}"; fi
# shellcheck disable=SC2086
"$MEM_VENV/bin/python" -u -m "memstudy.${SYSTEM}_writer" $ARGS ${WRITER_ARGS:-}
