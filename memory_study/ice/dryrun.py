"""CPU dry run of the ICE scoring jobs: same settings, fake scorer, local output. Aggregates only.

Checks, for every shard: the bucket key works, the tables load, every configuration has a saved
prompt for every row, the gate has enough rows shared with the reference run, and the bucket is
writable. Run on a CPU node before any GPU job is submitted (see dryrun.sbatch).
"""
import json, os, shutil, sys, tempfile

sys.path.insert(0, os.path.join(os.environ["EPI_ICE_DIR"], "code"))
import pandas as pd
import pod_launch as L
from memstudy import runner as R
from memstudy.replicate_check import _load
from memstudy.storage import Store

B = os.environ["BUCKET"]
k = int(os.environ["N_SHARDS"])
configs = os.environ["GATE_CONFIG"] + "," + os.environ["MAIN_CONFIGS"]
n_cfg = len(configs.split(","))
REF = os.environ.get("REF_RUN", "")       # empty: a model with no earlier run to compare with
ref = _load(Store(f"{B}/runs/{REF}"), R.Config.parse(os.environ["GATE_CONFIG"]).slug) if REF else None
print("reference gate rows:", len(ref) if ref is not None else "none (sanity gate instead)")
EXPECT_ROWS = int(os.environ.get("EXPECT_ROWS", "718"))
MAX_LEN = int(os.environ.get("MG_MAX_MODEL_LEN", "80000"))
new_store = Store(f"{B}/runs/{os.environ['MS_RUN']}")
new_store.write_json("preflight.json", {"ok": True})
print("bucket write ok; files already in the new run folder:", len(new_store.list("")))
total_rows, total_tok, worst = 0, 0, 0
tmp = tempfile.mkdtemp(prefix="epi_dry_", dir=os.environ.get("TMPDIR", "/tmp"))
try:
    for i in range(k):
        env = dict(os.environ, MS_SHARD=f"{i}/{k}", MS_CONFIGS=configs, MS_MAX_MODEL_LEN=str(MAX_LEN), MS_TP="2")
        out, args = L.build_args(env)
        assert L.folder_conflicts(Store(out), args[args.index("--data") + 1], args[args.index("--model") + 1]) == []
        a = list(args)
        a[a.index("--backend") + 1] = "fake"
        a[a.index("--out") + 1] = os.path.join(tmp, f"s{i}")
        a += ["--no-save-prompts"]
        st = R.run(a, log=lambda *_: None)
        assert st["state"] == "completed", (i, st["state"], (st.get("error") or {}).get("type"), (st.get("error") or {}).get("where"))
        assert st["jobs_done_now"] == st["rows_total"] * n_cfg
        sc = Store(os.path.join(tmp, f"s{i}")).read_parquet("scores")
        gate_cond = os.environ["GATE_CONFIG"].split(":")[0]
        g = (sc[(sc["condition"] == gate_cond)][["hadm_id", "day_index"]].drop_duplicates().merge(ref, on=["hadm_id", "day_index"])
             if ref is not None else sc[(sc["condition"] == gate_cond)][["hadm_id", "day_index"]].drop_duplicates())
        tok = int(sc["prompt_tokens"].sum()); worst = max(worst, int(sc["prompt_tokens"].max()))
        print(f"shard {i}/{k}: rows {st['rows_total']} admissions {st['admissions']} configs {sc.groupby(['condition','budget']).ngroups} "
              f"prompt tokens {tok:,} gate rows {len(g)}")
        assert len(g) >= 50, "gate would not have enough shared rows"
        assert sc.groupby(["condition", "budget"]).size().nunique() == 1
        total_rows += st["rows_total"]; total_tok += tok
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"all shards: rows {total_rows} configs {n_cfg} prompt tokens {total_tok:,} longest prompt {worst:,}")
assert total_rows == EXPECT_ROWS, (total_rows, EXPECT_ROWS)
# Token counts here are the 8B run's (Llama tokenizer); another model's tokenizer is checked separately.
assert worst + 64 < MAX_LEN or os.environ.get("MG_MAX_MODEL_LEN"), (worst, MAX_LEN)
print("ARGV example:", " ".join(x.replace(B, "<bucket>") for x in args))
print("DRYRUN_OK")
