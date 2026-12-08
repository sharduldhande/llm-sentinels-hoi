#!/bin/bash
#SBATCH -p ice-cpu
#SBATCH -t 0:40:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -J epi-dry
#SBATCH -o /path/to/epi/logs/dryrun-%j.log
set -eu
source /path/to/epi/code/ice/env.sh
cd "$EPI_ICE_DIR/code"
$PY - <<'PY'
from transformers import AutoTokenizer
import os
t = AutoTokenizer.from_pretrained(os.environ["MS_MODEL"])
assert all(len(t.encode(w, add_special_tokens=False)) == 1 for w in ("Yes", " Yes", "No", " No")) and t.chat_template
print("tokenizer ok (offline cache)")
import json, glob
cfg = json.load(open(glob.glob(os.path.join(os.environ["HF_HOME"], "hub", "models--hugging-quants--Meta-Llama-3.1-70B-Instruct-AWQ-INT4", "snapshots", "*", "config.json"))[0]))
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
print("vllm accepts the checkpoint's quantization settings:", AutoAWQConfig.from_config(cfg["quantization_config"]))
PY
$PY ice/dryrun.py
