#!/bin/bash
# Phase A (memory writing) on a Runpod pod: serve the model on localhost, run one memory
# writer against it, then ALWAYS stop the pod. Nothing here scores; scoring is pod_stage0.sh.
#
# Required: MS_RUN (run folder that gets memories/<system>/), MS_DATA (e.g. v2),
#           MS_SYSTEM (mem0 | letta | cognee).
# Optional: MS_MODEL (default Llama 3.1 8B Instruct), MS_SERVE_LEN (context length, default 32768),
#           MS_MAX_ADM (trial size, e.g. 20), MS_N_PER_CLASS (default 200), MS_WORKERS (default 16),
#           MS_WRITER_ARGS (extra writer flags), MS_KEEP_POD=1 (debugging: do not stop).
#
# The writer runs in its own virtual environment (/opt/mem) that can see the image's packages
# but installs the memory product's own dependencies separately, so vLLM's packages stay as shipped.
set -u -o pipefail
cd "$(dirname "$0")"

SERVER_PID=""
finish() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
  if [ -n "${MS_KEEP_POD:-}" ]; then echo "MS_KEEP_POD set: pod left running"; return; fi
  echo "stopping pod"
  runpodctl stop pod "${RUNPOD_POD_ID:-}" \
    || python3 -c "from memstudy.release import release_gpu; print(release_gpu())"
}
trap finish EXIT   # before anything can fail, so a bad start never leaves a paid GPU idle

: "${MS_RUN:?set MS_RUN}" "${MS_DATA:?set MS_DATA}" "${MS_SYSTEM:?set MS_SYSTEM (mem0, letta or cognee)}"
MODEL=${MS_MODEL:-meta-llama/Llama-3.1-8B-Instruct}
BUCKET=gs://YOUR-BUCKET
PORT=8000

# 1. Model server, localhost only. Tool calling is switched on for Letta (Llama 3.1 parser).
EXTRA=""
if [ "$MS_SYSTEM" = "letta" ]; then
  EXTRA="--enable-auto-tool-choice --tool-call-parser ${MS_TOOL_PARSER:-llama3_json}"
fi
# Request logging must be off (requests are patient text). The flag name differs by vLLM version.
HELP=$(python3 -m vllm.entrypoints.openai.api_server --help 2>/dev/null || true)
LOGFLAG=""
if echo "$HELP" | grep -q -- "--no-enable-log-requests"; then LOGFLAG="--no-enable-log-requests"
elif echo "$HELP" | grep -q -- "--disable-log-requests"; then LOGFLAG="--disable-log-requests"; fi
echo "request logging flag: ${LOGFLAG:-none found}"
python3 -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --model "$MODEL" \
  --max-model-len "${MS_SERVE_LEN:-32768}" --gpu-memory-utilization 0.90 --seed 0 \
  $LOGFLAG $EXTRA > /workspace/vllm_server.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "model server exited (log stays on the pod: /workspace/vllm_server.log)"; exit 1; fi
  sleep 5
done
curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" || { echo "model server not healthy after 15 minutes"; exit 1; }
echo "model server healthy"

# 2. Writer environment (packages downloaded before any patient data is read).
if [ ! -x /opt/mem/bin/python ]; then
  python3 -m venv --system-site-packages /opt/mem
fi
case "$MS_SYSTEM" in
  mem0)   /opt/mem/bin/pip install -q "mem0ai==2.2.1" sentence-transformers fastembed 2>&1 | { grep -v WARNING || true; } | tail -2 || { echo "install failed"; exit 1; } ;;
  cognee) /opt/mem/bin/pip install -q "cognee==1.6.11" 2>&1 | { grep -v WARNING || true; } | tail -2 || { echo "install failed"; exit 1; } ;;
  letta)  /opt/mem/bin/pip install -q "letta-client==1.11.0" sentence-transformers 2>&1 | { grep -v WARNING || true; } | tail -2 || { echo "install failed"; exit 1; } ;;
esac
if [ "$MS_SYSTEM" != "cognee" ]; then   # on CPU: the GPU belongs to the model server
  /opt/mem/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); print('embedder cached')" 2>&1 | tail -1 \
    || { echo "embedder download failed"; exit 1; }
fi
if [ "$MS_SYSTEM" = "mem0" ]; then
  # Mem0's search is hybrid (dense + BM25) only when fastembed and its BM25 files are present.
  export FASTEMBED_CACHE_PATH=/workspace/fastembed_cache
  mkdir -p "$FASTEMBED_CACHE_PATH"
  /opt/mem/bin/python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25'); print('mem0 bm25 cached')" 2>&1 | tail -1 \
    || { echo "bm25 cache download failed"; exit 1; }
fi
if [ "$MS_SYSTEM" = "cognee" ]; then
  # cognee embeds with fastembed and counts tokens with tiktoken: download both before going offline.
  export TIKTOKEN_CACHE_DIR=/workspace/tiktoken_cache
  mkdir -p "$TIKTOKEN_CACHE_DIR"
  /opt/mem/bin/python -c "import os, tiktoken; from huggingface_hub import constants; from fastembed import TextEmbedding; d = os.getenv('FASTEMBED_CACHE_PATH') or str(constants.HF_HUB_CACHE); os.makedirs(d, exist_ok=True); TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir=d); tiktoken.get_encoding('cl100k_base'); print('cognee caches ok')" 2>&1 | tail -1 \
    || { echo "cognee cache download failed"; exit 1; }
fi
if [ "$MS_SYSTEM" = "letta" ]; then
  # Postgres, pgvector, the Letta 0.16.8 server and the local embeddings endpoint (all loopback).
  # to a file, not a pipe: the servers it starts must not hold this script's output open
  bash ./pod_letta_setup.sh > /workspace/letta_setup.log 2>&1 || { tail -6 /workspace/letta_setup.log; echo "letta setup failed"; exit 1; }
  tail -3 /workspace/letta_setup.log
  if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8283/v1/health/)" != "200" ]; then
    echo "letta server is not healthy (log stays on the pod: /workspace/letta_server.log)"; exit 1
  fi
fi
export HF_HUB_OFFLINE=1 MEM0_TELEMETRY=False POSTHOG_DISABLED=true TELEMETRY_DISABLED=1 LITELLM_LOCAL_MODEL_COST_MAP=True DO_NOT_TRACK=1
# The pod reports far more cores than its CPU allowance; one thread per library call avoids thrashing.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

# 3. The writer. Prints aggregates only.
ARGS="--data $BUCKET/data/$MS_DATA --out $BUCKET/runs/$MS_RUN --base-url http://localhost:$PORT/v1 --model $MODEL --stage s0 --workers ${MS_WORKERS:-16}"
if [ -n "${MS_MAX_ADM:-}" ]; then ARGS="$ARGS --max-admissions $MS_MAX_ADM"; else ARGS="$ARGS --n-per-class ${MS_N_PER_CLASS:-200}"; fi
set +e
/opt/mem/bin/python -u -m "memstudy.${MS_SYSTEM}_writer" $ARGS ${MS_WRITER_ARGS:-}
echo "WRITER_RC=$?"
echo "MEMORY_WRITING_DONE"
