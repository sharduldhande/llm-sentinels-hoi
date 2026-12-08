#!/bin/bash
#SBATCH -p ice-cpu
#SBATCH -t 1:30:00
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -J epi-mg-dl
#SBATCH -o /path/to/epi/logs/setup-medgemma-%j.log
# Downloads a gated MedGemma model into the scratch model cache. Default is the 27B text model;
# for another one: sbatch --export=ALL,MG_MODEL=google/medgemma-1.5-4b-it ice/setup_medgemma.sbatch The model is gated, so this needs
# the Hugging Face token in ~/.config/epi-memory/hf_token (owner-only). The token is read into
# this process only and never printed.
set -eu
B=/path/to/epi
[ -r "$HOME/.config/epi-memory/hf_token" ] || { echo NO_HF_TOKEN; exit 1; }
export HF_HOME=$B/hf
export MG_MODEL=${MG_MODEL:-google/medgemma-27b-text-it}
echo "model: $MG_MODEL"
HF_TOKEN=$(cat "$HOME/.config/epi-memory/hf_token") $B/venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(os.environ["MG_MODEL"], max_workers=8)
n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p, followlinks=True) for f in fs)
print("model path", p, "GB", round(n / 1e9, 1))
PY
HF_HUB_OFFLINE=1 $B/venv/bin/python - <<'PY'
import os
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained(os.environ["MG_MODEL"])
assert all(len(t.encode(w, add_special_tokens=False)) == 1 for w in ("Yes", " Yes", "No", " No")) and t.chat_template
print("tokenizer ok from the offline cache")
PY
echo MEDGEMMA_SETUP_DONE
