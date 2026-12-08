#!/usr/bin/env bash
# Run inside the existing, authorized ICE H200 allocation, from the project root.
# No patient data is sent to an external endpoint. Existing prediction checkpoints are preserved.
set -uo pipefail
umask 077

# 5h59m graceful cutoff + at most 45 seconds before forced termination.
# The GPU allocation itself is not extended by this script.
if [[ ${1:-} != --inside ]]; then
    timeout --signal=TERM --kill-after=45s 21540s bash "$0" --inside
    rc=$?
    printf '[%s] Pipeline exit code: %s (124/137 = time limit or forced stop).\n' "$(date -Is)" "$rc"
    if [[ ${RELEASE_ICE_JOB:-0} == 1 ]]; then
        jid=${SLURM_JOB_ID:-}
        if [[ $jid =~ ^[0-9]+$ ]] && [[ $(squeue -h -j "$jid" -o '%u' 2>/dev/null) == "$USER" ]]; then
            echo "Releasing this ICE allocation: $jid"
            scancel "$jid"
        else
            echo 'Could not verify this ICE job ID; release the allocation manually.' >&2
        fi
    fi
    exit "$rc"
fi
set -e
cd "$(dirname "$0")"
# Activate your Python environment (see requirements) before running.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 VLLM_LOG_STATS_INTERVAL=5
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MODEL=google/gemma-4-31B-it
TARGETS=patient_histories/prediction_targets.csv
SUBGROUPS=cleaned_labeled_sql/subgroups.csv
ROWS=7202
LOGDIR="overnight_logs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$LOGDIR"
exec 9> .gemma_overnight.lock
flock -n 9 || { echo 'Another overnight script is running.' >&2; exit 1; }
SERVER_PID=''
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
health() { curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null; }
stop_server() {
    if [[ -n $SERVER_PID ]]; then
        log "Stopping script-owned vLLM process group $SERVER_PID"
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for ((i=0;i<8;i++)); do
            kill -0 -- "-$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=''
    fi
}
trap 'stop_server' EXIT
trap 'log "Time limit or termination signal; preserving committed checkpoints."; exit 143' TERM
trap 'log "Interrupted; preserving committed checkpoints."; exit 130' INT

port_free() {
    python - <<'PY'
import socket
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try: s.bind(('127.0.0.1',8000))
    except OSError: raise SystemExit(1)
PY
}
start_server() {
    port_free || die 'Port 8000 is occupied. Stop the previous server and its confirmed leftover engine before starting this script.'
    # Use the exact previously successful server settings; never change the model/precision.
    local stamp; stamp=$(date +%Y%m%d_%H%M%S_%N)
    log "Launching Gemma (server log: $LOGDIR/vllm_$stamp.log)"
    setsid vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
        --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 8192 \
        --max-num-seqs 4 --gpu-memory-utilization 0.80 --generation-config vllm \
        --disable-log-requests --disable-log-outputs --enforce-eager \
        > "$LOGDIR/vllm_$stamp.log" 2>&1 9>&- &
    SERVER_PID=$!
    for ((i=0;i<150;i++)); do
        kill -0 "$SERVER_PID" 2>/dev/null || die "vLLM exited. See $LOGDIR/vllm_$stamp.log"
        if health 2>/dev/null && curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python -c 'import json,sys; sys.exit(not any(x.get("id")==sys.argv[1] for x in json.load(sys.stdin)["data"]))' "$MODEL"; then
            log 'Gemma server healthy.'; return 0
        fi
        sleep 5
    done
    die "vLLM startup timed out. See $LOGDIR/vllm_$stamp.log"
}
ensure_server() {
    if [[ -n $SERVER_PID ]] && health 2>/dev/null; then return; fi
    stop_server
    start_server
}

# A completed CSV is checked against the recorded planned count AND expected design.
# Does not print patient-level rows. Counts include explicitly recorded failed predictions.
complete_prediction() {
    python - "$@" <<'PY'
import csv,json,sys
from collections import Counter
from pathlib import Path
out,models,variants,rep,rows=sys.argv[1:]
p=Path(out); rep=int(rep); rows=int(rows)
expected={(m,v,rep):rows for m in models.split(',') for v in variants.split(',')}
try:
    c=json.loads((p/'prediction_config.json').read_text())
    if (c['llm_model']!='google/gemma-4-31B-it' or c['planned_predictions']!=sum(expected.values())
        or c.get('seed')!=42 or c.get('temperature')!=0.0 or c.get('num_ctx')!=8192
        or c.get('num_predict')!=128 or c.get('repeat_start',1)!=rep or c.get('repeats')!=1
        or (rep==2 and c.get('repeat_seed_mode')!='fixed')): raise ValueError()
    with (p/'predictions.csv').open(newline='') as f:
        counts=Counter((r['memory_model'],r['input_variant'],int(r['repeat_index'])) for r in csv.DictReader(f))
    sys.exit(0 if counts==expected else 1)
except (OSError,ValueError,KeyError,TypeError): sys.exit(1)
PY
}

run_prediction() {
    local input=$1 out=$2 models=$3 variants=$4 rep=$5
    local -a mm vv repeat_args resume_args
    IFS=, read -r -a mm <<< "$models"
    IFS=, read -r -a vv <<< "$variants"
    if complete_prediction "$out" "$models" "$variants" "$rep" "$ROWS"; then
        log "SKIP completed: $out"; return 0
    fi
    local m v
    for m in "${mm[@]}"; do for v in "${vv[@]}"; do
        [[ -s "$input/${m}__${v}.jsonl" ]] || die "Missing context: $input/${m}__${v}.jsonl"
    done; done
    repeat_args=(); [[ $rep == 1 ]] || repeat_args=(--repeat-start 2 --repeat-seed-mode fixed)
    local attempt workers rc stage_log
    for attempt in 1 2 3; do
        resume_args=()
        if [[ -f "$out/checkpoint.sqlite3" && -f "$out/prediction_config.json" ]]; then
            resume_args=(--resume)
        elif [[ -e "$out" && ( ! -d "$out" || -n $(ls -A "$out") ) ]]; then
            die "$out contains files but no complete checkpoint pair; refusing to overwrite."
        fi
        workers=4; [[ $attempt != 3 ]] || workers=2
        ensure_server
        stage_log="$LOGDIR/${out}_attempt${attempt}.log"
        log "RUN $out (attempt $attempt/3; workers=$workers; resume=${#resume_args[@]})"
        rc=0
        python -u run_predictions.py --input-dir "$input" --models "${mm[@]}" \
            --variants "${vv[@]}" --llm-model "$MODEL" --out "$out" \
            --workers "$workers" --timeout 60 --progress-every 100 \
            --confirm-local-services "${repeat_args[@]}" "${resume_args[@]}" \
            2>&1 | tee "$stage_log" || rc=$?
        if [[ $rc == 0 ]]; then
            complete_prediction "$out" "$models" "$variants" "$rep" "$ROWS" || die "Run ended without the expected complete CSV: $out"
            log "DONE $out"; return 0
        fi
        # Never retry a configuration mismatch, missing input, or other validation failure.
        if grep -Eq 'Local vLLM unavailable or invalid response|Local vLLM HTTP (500|502|503|504)' "$stage_log"; then
            log "Inference service failure in $out; preserving checkpoint."
            stop_server
        else
            die "Non-retryable prediction failure: $out. See $stage_log"
        fi
    done
    die "Retry limit reached for $out. Rerun this script to continue from its checkpoint."
}

# Validate original runs; repair missing or incomplete identical-input runs below.
original=(predictions_baseline_gemma31b predictions_mem0_gemma31b predictions_letta_gemma31b predictions_optmem_gemma31b)
identical=(predictions_baseline_identical_gemma31b predictions_mem0_identical_gemma31b predictions_letta_identical_gemma31b predictions_optmem_identical_gemma31b)
model_sets=(full_history,sliding_window mem0 letta optmem)
identical_inputs=(memory_contexts memory_mem0 memory_letta_v6 memory_optmem_v8)
for i in "${!model_sets[@]}"; do
    complete_prediction "${original[i]}" "${model_sets[i]}" original 1 "$ROWS" || die "Original run missing/incomplete: ${original[i]}"
done
for f in "$TARGETS" "$SUBGROUPS" cleaned_labeled_sql/patient_daily.csv cleaned_labeled_sql/infection_labels.csv; do
    [[ -s $f ]] || die "Required local input missing: $f"
done

# Starting point from the user's screenshot: Mem0 repeated (6613 saved).
run_prediction stability_memory_mem0_repeated predictions_mem0_repeated_gemma31b mem0 repeated 1
# Mem0 reformatted was already finished by the loop; validate/skip, otherwise resume.
run_prediction stability_memory_mem0_reformatted predictions_mem0_reformatted_gemma31b mem0 reformatted 1
# Repair any missing identical-input reruns using their original contexts and fixed seed.
for i in "${!model_sets[@]}"; do
    run_prediction "${identical_inputs[i]}" "${identical[i]}" "${model_sets[i]}" original 2
done
for m in letta optmem; do
    for v in reformatted repeated; do
        run_prediction "stability_memory_${m}_${v}" "predictions_${m}_${v}_gemma31b" "$m" "$v" 1
    done
done
# Baseline variants were started earlier; skip if complete, otherwise resume/generate predictions.
# Existing context folder chosen earlier in this conversation.
run_prediction memory_contexts_stability predictions_baseline_variants_gemma31b full_history,sliding_window reformatted,repeated 1

variants=(predictions_baseline_variants_gemma31b predictions_mem0_reformatted_gemma31b predictions_mem0_repeated_gemma31b predictions_letta_reformatted_gemma31b predictions_letta_repeated_gemma31b predictions_optmem_reformatted_gemma31b predictions_optmem_repeated_gemma31b)
all=("${original[@]}" "${variants[@]}" "${identical[@]}")
log 'All GPU prediction stages complete. Stopping vLLM; remaining stages are CPU-only.'
stop_server

# Analyses have no checkpoint support. Preserve partial directories and use fresh outputs.
# Completed outputs with their final config/manifest and required artifact are reused.
run_analysis() {
    local out=$1 marker=$2 artifact=$3; shift 3
    if [[ -s "$out/$marker" && -s "$out/$artifact" ]]; then
        log "SKIP completed: $out"; return
    fi
    if [[ -e $out && ( ! -d $out || -n $(ls -A "$out") ) ]]; then
        [[ -d $out ]] || die "Not a directory: $out"
        local backup="${out}.partial.$(date +%Y%m%d_%H%M%S_%N)"
        mv -- "$out" "$backup"
        log "Preserved incomplete analysis at $backup"
    fi
    log "RUN $out"
    "$@" --out "$out" || die "Analysis failed: $out"
    [[ -s "$out/$marker" && -s "$out/$artifact" ]] || die "Analysis output incomplete: $out"
    log "DONE $out"
}
run_analysis evaluation_all_memory_gemma31b evaluation_config.json model_comparison.csv \
    python -u evaluate_models.py --predictions-dir "${original[@]}" --targets "$TARGETS" --subgroups "$SUBGROUPS" --llm-model "$MODEL"
run_analysis evaluation_stability_gemma31b evaluation_config.json global_matched_model_comparison.csv \
    python -u evaluate_models.py --predictions-dir "${all[@]}" --targets "$TARGETS" --subgroups "$SUBGROUPS" --llm-model "$MODEL" --require-stability-design
run_analysis evaluation_logistic_regression logistic_config.json logistic_predictions.csv \
    python -u logistic_regression_baseline.py --input-dir cleaned_labeled_sql
run_analysis evaluation_clinical_score_gemma31b clinical_score_config.json clinical_score_predictions.csv \
    python -u clinical_score_baseline.py --input-dir cleaned_labeled_sql --llm-predictions-dir "${all[@]}" --include-stability --llm-model "$MODEL" --logistic-predictions evaluation_logistic_regression/logistic_predictions.csv
# Run temporal first, so it is saved even if the longer bootstrap reaches the deadline.
run_analysis evaluation_temporal_stability_gemma31b temporal_config.json temporal_stability_ci.csv \
    python -u temporal_alert_stability.py --input-dir cleaned_labeled_sql --targets "$TARGETS" --predictions-dir "${original[@]}" --llm-model "$MODEL" --n-bootstrap 2000
run_analysis evaluation_bootstrap_gemma31b bootstrap_config.json performance_ci.csv \
    python -u bootstrap_uncertainty.py --predictions-dir "${all[@]}" --targets "$TARGETS" --subgroups "$SUBGROUPS" --llm-model "$MODEL" --logistic-predictions evaluation_logistic_regression/logistic_predictions.csv --clinical-predictions evaluation_clinical_score_gemma31b/clinical_score_predictions.csv --n-bootstrap 2000
run_analysis figures_gemma31b figure_manifest.json figure_01_pipeline.png \
    python -u generate_figures.py --root . --llm-model "$MODEL"
log 'SUCCESS: all prediction, evaluation, baseline, bootstrap, temporal and figure stages completed.'
