# Shared settings, sourced by the other scripts. Run every script from memory_study/.
# DATA holds the four exported tables (ms_sample_adm, ms_days, ms_events, ms_notes) as Parquet
# folders; RUNS gets one folder per model run. Both stay out of git (see .gitignore).
DATA=${DATA:-data/v2}
RUNS=${RUNS:-runs}
PROMPT_RUN=s0-llama31-8b-v2                 # the 8B run builds the prompts every other model rescores
export MS_MEMORY_DIR=${MS_MEMORY_DIR:-$RUNS/$PROMPT_RUN/memories}
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=${PY:-python}
mkdir -p "$RUNS" logs
