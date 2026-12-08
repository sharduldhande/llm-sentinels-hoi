# Settings for scoring the saved prompts with MedGemma 1.5 4B on PACE ICE (one card).
source /path/to/epi/code/ice/env.sh || return 1
export MS_RUN=s0-medgemma15-4b-v2-ice
export MS_MODEL=google/medgemma-1.5-4b-it
export MS_PRIMARY_ONLY=1                 # the 445 primary rows of the 200 memory admissions
export MS_SINGLE_BOS=1                   # first run of this model: one start-of-text token
export MS_GPU_UTIL=0.90
export N_SHARDS=1
export REF_RUN=                          # no earlier run of this model to compare with
export GATE_CONFIG=no_memory:both:-1
# 4K first, then full history (this small model has room for the longest prompt), then 16K and 1K.
export MAIN_CONFIGS=mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,full_history:both:-1,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000
# Readout gate for this model. Measured on Dec 2, 2026 (445 no-memory rows on PACE, and 120 prompts on
# a Colab GPU): 73% of the first-token probability is on Yes or No, and Yes or No is the most likely
# first token on every prompt. The rest is preamble, not another answer: "Answer" 7%, the model's
# thinking marker "<unused94>" 7%, "The" / "answer" / "thought" / "**" about 4% together. So the
# Yes-against-No score is still read from the model's own preference between the two words, and the
# gate asks for at least half the probability on them instead of the 0.80 used for a first run.
export MG_MIN_MASS=0.50
export MG_MAX_MODEL_LEN=82000            # longest full-history prompt: 78,925 Gemma tokens
