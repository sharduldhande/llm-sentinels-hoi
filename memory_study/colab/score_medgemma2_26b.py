"""MedGemma 2 26B-A4B on the saved prompts, one Colab GPU with >= 78 GB (H100 80 GB or G4 96 GB).

Same run as ice/score_medgemma2.sbatch with ice/env_medgemma2_26b.sh (PACE), on one card instead of
two: same model, run folder, settings, readout gate and order of conditions. Rows already in the
bucket are skipped, so it is safe to rerun. Prints aggregates only.

Upload before running: /content/sa.json (bucket key), /content/hf_token, /content/code.tgz
(memory_study/pod_launch.py and memory_study/memstudy/*.py). Run with
    colab exec -s <session> -f score_medgemma2_26b.py --timeout 0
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


# 1. The card: one GPU with at least 78 GB, or stop before installing anything.
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True).stdout.strip().splitlines()
print("GPUs:", q, flush=True)
if len(q) != 1 or int(q[0].split(",")[1]) < 78000:
    raise SystemExit("WRONG_GPU: need exactly one card with >= 78,000 MiB")

# 2. Software: the same vLLM as on PACE.
r = sh([sys.executable, "-m", "pip", "install", "-q", "vllm==0.34.0", "google-cloud-storage", "pandas", "pyarrow"],
       capture_output=True, text=True)
print("pip rc", r.returncode, (r.stderr or "").strip().splitlines()[-1:] if r.returncode else "", flush=True)
if r.returncode:
    raise SystemExit("PIP_FAILED")
chk = subprocess.run([sys.executable, "-c", "import torch, vllm; assert torch.cuda.is_available(); "
                      "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)"],
                     capture_output=True, text=True)
print(chk.stdout.strip(), (chk.stderr or "").strip().splitlines()[-1:] if chk.returncode else "", flush=True)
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
    # ice/env_medgemma2_26b.sh
    "MS_RUN": "s0-medgemma2-26b-a4b-v2-ice", "MS_MODEL": "google/medgemma-2-26B-A4B-it",
    "MS_PRIMARY_ONLY": "1", "MS_GPU_UTIL": "0.90", "MS_ENFORCE_EAGER": "1", "MS_TP": "1",
    "MS_MAX_MODEL_LEN": "82000",
})
env.pop("MS_SINGLE_BOS", None)  # Gemma 4: the template's <bos> is the only one (checked Dec 3)
dl = subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; "
                     "p = s('google/medgemma-2-26B-A4B-it', max_workers=8); print('model at', p)"],
                    env=env, capture_output=True, text=True)
print(dl.stdout.strip()[-200:], (dl.stderr or "").strip().splitlines()[-1:] if dl.returncode else "", flush=True)
if dl.returncode:
    raise SystemExit("DOWNLOAD_FAILED")
env["HF_HUB_OFFLINE"] = "1"
print(f"setup done in {(time.time() - T0) / 60:.1f} min", flush=True)

GATE = "no_memory:both:-1"
MAIN = ("mem0:both:4000,cognee:both:4000,letta:both:4000,recent_window:both:4000,retrieval:both:4000,"
        "full_history:both:-1,mem0:both:16000,cognee:both:16000,letta:both:16000,recent_window:both:16000,"
        "retrieval:both:16000,mem0:both:1000,cognee:both:1000,letta:both:1000,recent_window:both:1000,"
        "retrieval:both:1000")

# 4. Step A: no memory, then the readout gate (same values as the approved PACE settings).
rc = sh([sys.executable, "-u", "pod_launch.py"], env={**env, "MS_CONFIGS": GATE, "MS_MAX_HOURS": "0.6"}).returncode
print("GATE_SCORING_RC=", rc, flush=True)
if rc != 0:
    raise SystemExit("GATE_SCORING_FAILED")
rc = sh([sys.executable, "-m", "memstudy.sanity_check", "--run",
         "gs://YOUR-BUCKET/runs/s0-medgemma2-26b-a4b-v2-ice", "--config", GATE,
         "--min-rows", "200", "--max-forced", "1.00", "--min-mass", "0.80"], env=env).returncode
print("GATE_RC=", rc, flush=True)
if rc != 0:
    raise SystemExit("GATE_FAILED")

# 5. Step B: the sixteen other conditions.
rc = sh([sys.executable, "-u", "pod_launch.py"], env={**env, "MS_CONFIGS": MAIN, "MS_MAX_HOURS": "3.0"}).returncode
print(f"MAIN_RC= {rc} (0 = completed, 3 = paused at the time limit) after {(time.time() - T0) / 60:.1f} min", flush=True)
print("COLAB_26B_DONE" if rc == 0 else "COLAB_26B_STOPPED", flush=True)
