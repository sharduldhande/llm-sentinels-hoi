# Settings for scoring the saved prompts with MedGemma 27B (text) on PACE ICE.
# Sourced after env.sh; only the differences from the 70B run are set here.
source /path/to/epi/code/ice/env.sh || return 1
export MS_RUN=s0-medgemma-27b-text-v2-ice
export MS_MODEL=google/medgemma-27b-text-it
export MS_PRIMARY_ONLY=1                 # the 445 primary rows of the 200 memory admissions
export MS_SINGLE_BOS=1                   # first run of this model: one start-of-text token
export N_SHARDS=1
export REF_RUN=                          # no earlier run of this model to compare with
export GATE_CONFIG=no_memory:both:-1
# 4K first (the budget the 8B and 70B were first compared at), then 16K, then 1K. Full history is
# left out: its longest prompts (up to 78,925 Gemma tokens) do not fit next to 54 GB of weights
# on two 48 GB cards.
export MAIN_CONFIGS=mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000
# Longest prompt in Gemma tokens, measured on the saved prompts: 20,859 (no memory), 17,900 (16K).
export MG_MAX_MODEL_LEN=22000
