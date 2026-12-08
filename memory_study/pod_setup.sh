#!/bin/bash
# Runs once inside a fresh Runpod pod (image vllm/vllm-openai, Secure Cloud).
# Writes the bucket key from the Runpod secret, installs what the image lacks, fetches the code.
# Prints no secrets and no data.
#
# Pod env (set at pod creation from Runpod secrets):
#   GCP_SA_B64  base64 of the service-account key (secret gcp_sa_b64; plain JSON gets truncated)
#   HF_TOKEN    Hugging Face token for gated weights (secret hf_token)
#   HF_HOME=/workspace/hf   GOOGLE_APPLICATION_CREDENTIALS=/workspace/sa.json
# MS_CODE picks the code folder in the bucket (default v2): gs://.../code/<MS_CODE>/code.tgz
set -eu
umask 077
: "${GCP_SA_B64:?GCP_SA_B64 is not set}"
CODE=${MS_CODE:-v2}
mkdir -p /workspace/code /workspace/hf
printf '%s' "$GCP_SA_B64" | base64 -d > /workspace/sa.json
export GOOGLE_APPLICATION_CREDENTIALS=/workspace/sa.json
python3 -c "import json; d = json.load(open('/workspace/sa.json')); print('key ok:', d['type'])"
# The vLLM image has no pandas, pyarrow or GCS client.
pip install -q google-cloud-storage pandas pyarrow 2>&1 | grep -v WARNING | tail -2
python3 - "$CODE" <<'PY'
import sys
from google.cloud import storage

blob = storage.Client().bucket("YOUR-BUCKET").blob(f"code/{sys.argv[1]}/code.tgz")
blob.download_to_filename("/workspace/code/code.tgz")
print("code downloaded:", sys.argv[1])
PY
cd /workspace/code
tar xzf code.tgz
chmod +x pod_stage0.sh
python3 -c "import pandas, pyarrow, vllm; print('deps ok: vllm', vllm.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "SETUP_OK"
