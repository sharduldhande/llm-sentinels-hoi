"""Progress of the ICE 70B run, read from the bucket. Works from any machine with the bucket key;
no VPN needed. Prints aggregates only.

    GOOGLE_APPLICATION_CREDENTIALS=~/.config/epi-memory/sa.json python ice/progress.py
"""
import datetime as dt, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memstudy.storage import Store

RUN = os.environ.get("MS_RUN", "s0-llama31-70b-awq-v2-ice")
K = int(os.environ.get("N_SHARDS", "3"))
N_CONFIGS = 17
s = Store(f"gs://YOUR-BUCKET/runs/{RUN}")
now = dt.datetime.now(dt.timezone.utc)
print(f"{RUN} at {now:%H:%M} UTC")
tot_done = tot_all = 0
for i in range(K):
    try:
        d = json.loads(s.read_bytes(f"status-shard-{i}-of-{K}.json"))
    except Exception:
        print(f"shard {i}/{K}: not started (no status file yet)")
        continue
    p = d.get("progress") or {}
    done = sum(v["done"] for v in p.values()); total = sum(v["total"] for v in p.values())
    rows = d.get("rows_total") or 0
    upd = d.get("updated_at")
    age = (now - dt.datetime.fromisoformat(upd.replace("Z", "+00:00"))).total_seconds() / 60 if upd else float("nan")
    cur = next((k.replace("__both__", " ") for k, v in p.items() if 0 < v["done"] < v["total"]), "")
    err = (d.get("error") or {}).get("type")
    print(f"shard {i}/{K}: {d.get('state'):<18} step with {len(p):>2} configs: {done:>5}/{total:<5} rows | "
          f"{d.get('tokens_per_second') or 0:>6.0f} tok/s | eta {d.get('eta_hours')} h | gpu {d.get('gpu')} x{d.get('tensor_parallel_size')} | "
          f"updated {age:.0f} min ago" + (f" | now on {cur}" if cur else "") + (f" | ERROR {err}" if err else ""))
# whole-run count straight from the saved scores: independent of the status files
try:
    import pandas as pd
    sc = s.read_parquet("scores", columns=["hadm_id", "day_index", "condition", "variant", "budget"]).drop_duplicates()
    print(f"scores saved in the bucket: {len(sc):,} of {718 * N_CONFIGS:,} ({100 * len(sc) / (718 * N_CONFIGS):.1f}%), "
          f"configurations complete: {(sc.groupby(['condition', 'budget']).size() == 718).sum()} of {N_CONFIGS}")
except Exception as e:
    print("no scores yet" if "No such" in str(e) or "empty" in str(e).lower() else f"could not count scores: {type(e).__name__}")
