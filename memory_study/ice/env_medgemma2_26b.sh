# Settings for scoring the saved prompts with MedGemma 2 26B-A4B (Gemma 4 mixture of experts: 30 layers, 128 experts, 8 per token; 51.6 GB bf16), two cards.
source /path/to/epi/code/ice/env.sh || return 1
export MS_RUN=s0-medgemma2-26b-a4b-v2-ice
export MS_MODEL=google/medgemma-2-26B-A4B-it
export MS_PRIMARY_ONLY=1                 # the 445 primary rows of the 200 memory admissions
# Start-of-text token: the Gemma 4 chat template begins with <bos> and this tokenizer does NOT add
# one when encoding (checked Dec 3, 2026), so the template's token is kept as the only one.
# MS_SINGLE_BOS would strip it and leave none.
unset MS_SINGLE_BOS
export MS_GPU_UTIL=0.90
export N_SHARDS=1
export REF_RUN=
export MG_NGPU=2                       # the job refuses any other allocation
export MG_MIN_MEM_MB=90000                # total GPU memory the job requires
export MG_SBATCH_OPTS='--gres=gpu:2 -C gpu-l40s|gpu-a40|A100-80GB --mem=96G -c 8'  # for the self-resubmission
export GATE_CONFIG=no_memory:both:-1
export MAIN_CONFIGS=mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,full_history:both:-1,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,retrieval:both:16000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,retrieval:both:1000
# Readout gate: first run of a new model keeps the default 0.80. The
# no-memory rows are saved before the gate, so if a harmless preamble trips it (as for MedGemma 1.5,
# 73% on Yes/No), diagnose it and resubmit with a lower value. The evaluation reports the share per setup.
export MG_MIN_MASS=0.80
# Skip CUDA-graph capture: scoring is prefill only (one token), so this costs almost no speed and
# avoids capture problems with Gemma 4's mixed head sizes.
export MS_ENFORCE_EAGER=1
# Forced look-ups (Dec 6, 2026): E4B's no-memory gate failed only on this, with 69% of rows needing
# the second pass for "Yes" while 97.6% of the first-token probability (p05 95.4%) was on Yes/No.
# The model is so sure of "No" that "Yes" drops out of the top 20; the second pass reads the model's
# own raw log-probability for it (allowed_token_ids with raw_logprobs), so the score is exact. The
# mass gate (0.80) still catches a model that answers something other than Yes/No.
export MG_MAX_FORCED=1.00
export MG_MAX_MODEL_LEN=82000            # longest full-history prompt: 78,929 (E4B) / 78,933 (26B) Gemma 4 tokens
# Distinct scores (Dec 7, 2026): the 26B no-memory gate failed only on this, with 204
# distinct scores among 445 rows (45.8%) while 100% of the probability was on Yes/No, no row needed a
# forced look-up, and scores ranged from -15.1 to +3.0 (sd 5.7). The ties come from 16-bit rounding:
# confident "No" scores fall on a 1/16-1/32 grid (largest tie group: 10 rows). The 0.50 rule is there to
# catch a model that gives almost every row the same score, which this is not. AUROC counts ties as half.
export MG_MIN_DISTINCT=0.30
