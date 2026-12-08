#!/bin/bash
# Stage 0 scoring on a Runpod pod, then ALWAYS stop the pod.
#
# Scoring only. Baselines and evaluation run afterwards on a CPU machine
# (python -m memstudy.post), never on the paid GPU.
#
# Step 1 (gate):        MS_CONFIGS on every stage 0 row.
# Step 2 (ordering A/B): MS_AB_CONFIGS on the first MS_AB_MAX_ADM admissions, same run folder,
#                        so it pairs with step 1 on shared rows. Runs only if step 1 completed.
#
# Required: MS_RUN, MS_DATA.
# Optional: MS_CONFIGS (default: no memory vs full history), MS_AB_CONFIGS ("none" skips step 2),
#           MS_AB_MAX_ADM (160), MS_MODEL, MS_DTYPE, MS_MAX_MODEL_LEN, MS_FROM_PROMPTS, MS_MAX_ADM
#           (smoke check: limits step 1 and skips step 2), MS_KEEP_POD=1 (debugging: do not stop).
set -u
cd "$(dirname "$0")"

stop_pod() {
  if [ -n "${MS_KEEP_POD:-}" ]; then echo "MS_KEEP_POD set: pod left running"; return; fi
  echo "stopping pod"
  runpodctl stop pod "${RUNPOD_POD_ID:-}" \
    || python3 -c "from memstudy.release import release_gpu; print(release_gpu())"
}
trap stop_pod EXIT   # set before anything can fail, so a bad start never leaves a paid GPU idle

: "${MS_RUN:?set MS_RUN (run folder name)}" "${MS_DATA:?set MS_DATA (data version, e.g. v2)}"
OUT=gs://YOUR-BUCKET/runs/$MS_RUN
export MS_RUN MS_DATA MS_NO_RELEASE=1

keep_status() {  # status.json is rewritten by each step; keep a copy per step
  python3 -c "import sys; from memstudy.storage import Store; s = Store(sys.argv[1]); s.write_bytes(sys.argv[2], s.read_bytes('status.json'))" "$OUT" "$1" \
    || echo "could not copy status to $1"
}

MS_CONFIGS=${MS_CONFIGS:-no_memory:both:-1,full_history:both:-1} python3 -u pod_launch.py
rc=$?
keep_status status-gate.json
echo "GATE_RC=$rc"

AB=${MS_AB_CONFIGS:-full_history_newest_first:both:-1}
if [ "$rc" -eq 0 ] && [ "$AB" != "none" ] && [ -z "${MS_MAX_ADM:-}" ]; then
  MS_CONFIGS=$AB MS_MAX_ADM=${MS_AB_MAX_ADM:-160} python3 -u pod_launch.py
  rc2=$?
  keep_status status-ab.json
  echo "AB_RC=$rc2"
fi
echo "STAGE0_SCORING_DONE"
