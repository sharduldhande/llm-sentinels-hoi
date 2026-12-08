"""MedGemma 2 E4B, the entire-raw-history setup only, one Colab L4 (24 GB). Dec 7, 2026.

The other 16 setups are saved (today only on PACE, the rest on Colab on Dec 7 with
score_medgemma2_e4b.py) and the readout gate passed, so this job scores full_history only, with the
same model, run folder and settings, and the full 82,000-token context (longest prompt 78,929 tokens).
To fit one such prompt next to ~16 GB of weights on an L4, it uses 95% of the card, at most 4 prompts
at once and 4,096-token prefill chunks (engine settings only; scores are unchanged). If it does not
fit, vLLM fails at startup and the job stops. Rows already in the bucket are skipped. Aggregates only.

Upload before running: /content/sa.json (bucket key), /content/hf_token, /content/code.tgz
(memory_study/pod_launch.py and memory_study/memstudy/*.py). Run with
    colab exec -s <session> -f score_medgemma2_e4b.py --timeout 0
"""
import os
import subprocess
import sys
import tempfile
import time

T0 = time.time()


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), **kw)


# 1. The card: one GPU with at least 22 GB (an L4 reports 23,034 MiB), or stop before installing anything.
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True).stdout.strip().splitlines()
print("GPUs:", q, flush=True)
if len(q) != 1 or int(q[0].split(",")[1]) < 22000:
    raise SystemExit("WRONG_GPU: need exactly one card with >= 22,000 MiB")

for f in ("/content/sa.json", "/content/hf_token", "/content/code.tgz"):
    if not os.path.exists(f):
        raise SystemExit(f"MISSING_UPLOAD: {f}")

# 2. Software: the same vLLM as on PACE, ready-built packages only (fail fast instead of compiling).
r = sh([sys.executable, "-m", "pip", "install", "-q", "--only-binary=vllm", "vllm==0.34.0", "google-cloud-storage", "pandas", "pyarrow"],
       capture_output=True, text=True)
print("pip rc", r.returncode, "\n".join((r.stderr or "").strip().splitlines()[-20:]) if r.returncode else "", flush=True)
if r.returncode:
    raise SystemExit("PIP_FAILED")
chk = subprocess.run([sys.executable, "-c", "import torch, vllm; assert torch.cuda.is_available(); "
                      "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)"],
                     capture_output=True, text=True)
print(chk.stdout.strip(), "\n".join((chk.stderr or "").strip().splitlines()[-20:]) if chk.returncode else "", flush=True)
if chk.returncode:
    raise SystemExit("TORCH_OR_VLLM_CANNOT_USE_THE_GPU")

# 3. Code and model.
code = tempfile.mkdtemp(prefix="code_")
sh(["tar", "xzf", "/content/code.tgz", "-C", code], check=True)
os.chdir(os.path.join(code, "memory_study"))
env = dict(os.environ)
env.update({
    "GOOGLE_APPLICATION_CREDENTIALS": "/content/sa.json",
    "HF_HOME": "/content/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
    "HF_TOKEN": open("/content/hf_token").read().strip(),
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    # ice/env.sh
    "MS_DATA": "v2", "MS_FROM_PROMPTS": "s0-llama31-8b-v2", "MS_RESTRICT_TO_MEMORY": "mem0,letta,cognee",
    "MS_MEMORY_DIR": "gs://YOUR-BUCKET/runs/s0-llama31-8b-v2/memories", "MS_NO_RELEASE": "1",
    # ice/env_medgemma2_e4b.sh
    "MS_RUN": "s0-medgemma2-e4b-v2-ice", "MS_MODEL": "google/medgemma-2-E4B-it",
    "MS_PRIMARY_ONLY": "1", "MS_ENFORCE_EAGER": "1", "MS_TP": "1",
    "MS_GPU_UTIL": "0.95", "MS_MAX_MODEL_LEN": "82000",  # longest raw-history prompt 78,929 tokens
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
})
env.pop("MS_SINGLE_BOS", None)  # Gemma 4: the template's <bos> is the only one (checked Dec 3)
dl = subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; "
                     "p = s('google/medgemma-2-E4B-it', max_workers=8); print('model at', p)"],
                    env=env, capture_output=True, text=True)
print(dl.stdout.strip()[-200:], "\n".join((dl.stderr or "").strip().splitlines()[-20:]) if dl.returncode else "", flush=True)
if dl.returncode:
    raise SystemExit("DOWNLOAD_FAILED")
env["HF_HUB_OFFLINE"] = "1"
print(f"setup done in {(time.time() - T0) / 60:.1f} min", flush=True)

# The readout gate already passed on this run folder (no_memory, Dec 6): score the one missing setup.
# Two engine settings, smallest working memory last; both leave scores unchanged.
for kw in ('{"max_num_seqs": 4, "max_num_batched_tokens": 4096, "limit_mm_per_prompt": {"image": 0, "audio": 0}}',
           '{"max_num_seqs": 1, "max_num_batched_tokens": 2048, "limit_mm_per_prompt": {"image": 0, "audio": 0}}'):
    print("ENGINE", kw, flush=True)
    rc = sh([sys.executable, "-u", "pod_launch.py"],
            env={**env, "MS_VLLM_KWARGS": kw, "MS_CONFIGS": "full_history:both:-1", "MS_MAX_HOURS": "2.0"}).returncode
    if rc in (0, 3):
        break
print(f"MAIN_RC= {rc} (0 = completed, 3 = paused at the time limit) after {(time.time() - T0) / 60:.1f} min", flush=True)
print("COLAB_E4B_DONE" if rc == 0 else "COLAB_E4B_STOPPED", flush=True)
if rc != 0:
    raise SystemExit(rc)
