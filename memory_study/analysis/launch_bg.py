import subprocess, os
log = open("/content/ft.log", "a")
p = subprocess.Popen(["python3", "-u", "/content/finetune_llama8b_folds.py"], stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True, env={**os.environ, "FOLDS": "3,4"})
open("/content/ft.pid", "w").write(str(p.pid)); print("started pid", p.pid)
