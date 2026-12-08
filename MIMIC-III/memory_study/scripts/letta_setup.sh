#!/bin/bash
# Installs and starts everything Letta needs, on loopback only. Run by write_memory.sh BEFORE any
# patient data is read (it downloads packages and source from the internet). Needs root (apt and
# the postgres service), e.g. inside a Docker container or with sudo.
#
#   Postgres + pgvector   database Letta 0.16.8 requires (no SQLite path any more)
#   $LETTA_HOME/venv      its own environment; dependencies resolved as of Letta's release date,
#                         because installing today pulls library versions that break the server
#   Letta server          127.0.0.1:8283, model handle vllm/<served model> via VLLM_API_BASE
#   embeddings endpoint   127.0.0.1:8001, same MiniLM model the other products use
#
# Needs: the vLLM server already healthy on 127.0.0.1:8000 (Letta lists its models at start).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LETTA_HOME=${LETTA_HOME:-/opt/letta}
MEM_VENV=${MEM_VENV:-.venv-mem}; case "$MEM_VENV" in /*) ;; *) MEM_VENV=$ROOT/$MEM_VENV ;; esac
LOGS=$ROOT/logs
LETTA_VERSION=0.16.8
RESOLVE_DATE=2026-05-20T00:00:00Z
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq postgresql postgresql-contrib build-essential git curl > /tmp/apt_letta.log 2>&1
PGV=$(ls /usr/lib/postgresql | sort -n | tail -1)
apt-get install -y -qq "postgresql-server-dev-$PGV" >> /tmp/apt_letta.log 2>&1
if [ ! -d /tmp/pgvector ]; then git clone -q --depth 1 https://github.com/pgvector/pgvector.git /tmp/pgvector; fi
(cd /tmp/pgvector && make -s > /tmp/pgvector.log 2>&1 && make -s install >> /tmp/pgvector.log 2>&1)
service postgresql start
sleep 3
su postgres -c "psql -tAc \"SELECT 1 FROM pg_roles WHERE rolname = 'letta'\"" | grep -q 1 \
  || su postgres -c "psql -c \"CREATE USER letta WITH PASSWORD 'letta' SUPERUSER;\""
su postgres -c "psql -tAc \"SELECT 1 FROM pg_database WHERE datname = 'letta'\"" | grep -q 1 \
  || su postgres -c "psql -c \"CREATE DATABASE letta OWNER letta;\""
su postgres -c "psql -d letta -c 'CREATE EXTENSION IF NOT EXISTS vector;'" > /dev/null
echo "postgres $PGV with pgvector ready"

pip install -q uv > /dev/null 2>&1
if [ ! -x $LETTA_HOME/venv/bin/letta ]; then
  uv venv -q --python 3.12 "$LETTA_HOME/venv"
  uv pip install -q --python $LETTA_HOME/venv/bin/python --exclude-newer "$RESOLVE_DATE" \
    "letta[server,postgres]==$LETTA_VERSION" > /tmp/pip_letta.log 2>&1
fi
if [ ! -d "$LETTA_HOME/src" ]; then
  git clone -q --depth 1 --branch "$LETTA_VERSION" https://github.com/letta-ai/letta.git "$LETTA_HOME/src"
fi

# No provider keys, no tracing; only the local vLLM provider is configured.
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY SENTRY_DSN LETTA_OTEL_EXPORTER_OTLP_ENDPOINT || true
export LETTA_PG_URI=postgresql://letta:letta@localhost:5432/letta
export LETTA_DISABLE_TRACING=true
export VLLM_API_BASE=http://localhost:8000
export LETTA_LLM_REQUEST_TIMEOUT_SECONDS=600
# Set before the daemons start so they inherit them: no downloads, no telemetry.
export HF_HUB_OFFLINE=1 POSTHOG_DISABLED=true DO_NOT_TRACK=1 OTEL_SDK_DISABLED=true
(cd "$LETTA_HOME/src" && $LETTA_HOME/venv/bin/alembic upgrade head > /tmp/alembic_letta.log 2>&1)
# exec inside the subshell: no leftover shell keeps the caller's output pipe open
(cd /tmp && PATH=$LETTA_HOME/venv/bin:$PATH exec nohup $LETTA_HOME/venv/bin/letta server --host 127.0.0.1 --port 8283 > $LOGS/letta_server.log 2>&1 < /dev/null) &
for i in $(seq 1 90); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8283/v1/health/)" = "200" ]; then break; fi
  sleep 4
done
[ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8283/v1/health/)" = "200" ] || { echo "letta server not healthy"; exit 1; }
echo "letta server healthy on 127.0.0.1:8283"

# Embeddings endpoint (runs in the writer environment, which has sentence-transformers).
(cd "$ROOT" && exec nohup "$MEM_VENV/bin/python" -m memstudy.embed_server --port 8001 > $LOGS/embed_server.log 2>&1 < /dev/null) &
for i in $(seq 1 60); do
  if curl -sf -o /dev/null http://127.0.0.1:8001/health; then break; fi
  sleep 3
done
curl -sf -o /dev/null http://127.0.0.1:8001/health || { echo "embeddings endpoint not healthy"; exit 1; }
echo "embeddings endpoint healthy on 127.0.0.1:8001"
echo "LETTA_SETUP_OK"
