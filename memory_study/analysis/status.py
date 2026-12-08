import os, re, subprocess
pid = open("/content/ft.pid").read().strip() if os.path.exists("/content/ft.pid") else None
alive = pid and os.path.exists(f"/proc/{pid}")
lines = [l for l in open("/content/ft.log", errors="ignore").read().splitlines()
         if re.search(r"GPUs|pip rc|rows |SMOKE|FOLD|fold \d|FINETUNE_DONE|Error|Traceback|Killed|OutOfMemory|WRONG|FAILED", l)] if os.path.exists("/content/ft.log") else []
print("ALIVE" if alive else "NOT_RUNNING", "|", *[l[:220] for l in lines[-6:]], sep="\n")
print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
