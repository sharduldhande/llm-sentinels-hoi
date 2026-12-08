#!/bin/bash
# Every model in the study, one after another, on one machine.
set -eu
cd "$(dirname "$0")/.."
bash scripts/run_llama8b.sh
for m in llama31-70b-awq medgemma15-4b medgemma2-e4b medgemma2-26b-a4b nemotron35-super-off nemotron35-super-think; do
  bash scripts/score_model.sh "models/$m.env" || echo "$m stopped (exit $?); continuing with the next model"
done
