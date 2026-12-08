# Shared settings for the PACE ICE jobs. Sourced by score_70b.sbatch and dryrun.sbatch.
# Nothing from MIMIC is written to the cluster's disks: prompts are read from the private bucket
# into memory and scores are written straight back to it. Only the bucket key lives on ICE,
# in the home directory with owner-only permissions.
export EPI_ICE_DIR=${EPI_ICE_DIR:-/path/to/epi}
export PY=$EPI_ICE_DIR/venv/bin/python
export HF_HOME=$EPI_ICE_DIR/hf
export HF_HUB_OFFLINE=1                      # the model was downloaded by setup.sbatch
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/epi-memory/sa.json
export BUCKET=gs://YOUR-BUCKET
export MS_RUN=s0-llama31-70b-awq-v2-ice      # new folder: every score in it comes from ICE
export REF_RUN=s0-llama31-70b-awq-v2         # the RunPod run the gate compares against
export MS_DATA=v2
export MS_MODEL=hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4
export MS_FROM_PROMPTS=s0-llama31-8b-v2
export MS_RESTRICT_TO_MEMORY=mem0,letta,cognee
export MS_MEMORY_DIR=$BUCKET/runs/s0-llama31-8b-v2/memories
export MS_GPU_UTIL=0.92
export MS_NO_RELEASE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn   # the runner touches CUDA before vLLM starts its workers
export N_SHARDS=3
export GATE_CONFIG=no_memory:both:-1
# Two-card jobs: long prompts first (they cannot run on one 48 GB card), then the short ones,
# which the one-card jobs will usually have finished by then and are skipped.
export MAIN_CONFIGS=mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,full_history:both:-1,mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000
# One-card jobs (48 GB): only prompts of at most 4,000 tokens fit next to the 40 GB of weights.
export SINGLE_GATE_CONFIG=mem0:both:4000
export SHORT_CONFIGS=cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000
# On an 80 GB card a one-card job goes on to the long prompts as well.
export LONG_CONFIGS=no_memory:both:-1,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,full_history:both:-1
