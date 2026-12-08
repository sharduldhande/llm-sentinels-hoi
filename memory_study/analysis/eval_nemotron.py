"""Evaluate Nemotron 3.5 Super, thinking off and thinking on, on the 445 primary rows. CPU only. Aggregates only.

Own grid per arm (AUROC with subject-cluster bootstrap), thinking on minus thinking off on the same rows and
setup, and each arm minus the other LLMs on the same rows and setup. Uses whatever setups are saved so far.
"""
import os, sys, subprocess, tempfile
code = tempfile.mkdtemp(prefix="code_")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", code], check=True)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/content/sa.json"
sys.path.insert(0, code)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from memstudy.storage import Store
from memstudy.evaluate import evaluate, write_outputs, select_stage_rows, ClusterBootstrap

B = "gs://YOUR-BUCKET"
KEY = ["hadm_id", "day_index", "condition", "variant", "budget"]
ROW = ["hadm_id", "day_index"]
CFG = ["condition", "variant", "budget"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
f3 = lambda x: f"{x:.3f}"

def load(run):
    st = Store(f"{B}/runs/{run}")
    if not [p for p in st.list("scores") if p.endswith(".parquet")]:
        return st, pd.DataFrame()
    return st, st.read_parquet("scores").drop_duplicates(KEY, keep="last")

days = Store(f"{B}/data/v2").read_parquet("ms_days")
arms = {"off": "s0-nemotron35-super-v2", "on": "s0-nemotron35-super-think-v2"}
data = {}
for arm, run in arms.items():
    st, df = load(run)
    data[arm] = (st, df)
    cnt = df.groupby(["condition", "budget"]).size() if len(df) else pd.Series(dtype=int)
    print(f"[{arm}] {run}: {len(df)} rows; setups {len(cnt)}; rows per setup {sorted(set(cnt))}; "
          f"forced {int((df['forced'] > 0).sum()) if len(df) else 0}; not finite {int((~np.isfinite(df['score'])).sum()) if len(df) else 0}")
keys = set(map(tuple, data["off"][1].loc[data["off"][1]["condition"] == "no_memory", ROW].to_numpy()))
print("rows in the no-memory set:", len(keys))
pick = lambda df: df[[(h, d) in keys for h, d in zip(df["hadm_id"], df["day_index"])]]
base = pick(Store(f"{B}/runs/v2-baselines").read_parquet("scores/baselines"))
drows = pick(days)

for arm in ("on", "off"):
    st, mg = data[arm]
    if mg.empty:
        continue
    REFS = [("no_memory", "both", -1)] + [("recent_window", "both", b) for b in (1000, 4000, 16000)
                                           if ((mg["condition"] == "recent_window") & (mg["budget"] == b)).any()]
    res = evaluate(drows, pd.concat([mg, base], ignore_index=True), stage="s0", n_boot=1000, seed=0, ref_conditions=REFS)
    with tempfile.TemporaryDirectory() as tmp:
        for p in write_outputs(res, tmp):
            with open(p, "rb") as f:
                st.write_bytes(f"results/eval/{os.path.basename(str(p))}", f.read())
    m, p = res["metrics"], res["paired"]
    mm = m[(m["group"] == "all") & (m["subset"] == "primary") & ~m["condition"].str.startswith("baseline_lr")]
    print(f"\n===== Nemotron thinking {arm.upper()}: AUROC, primary rows =====")
    print(mm[["condition", "budget", "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi"]].sort_values("auroc", ascending=False).to_string(index=False, float_format=f3))
    pp = p[(p["group"] == "all") & (p["subset"] == "primary") & ~p["condition"].str.startswith("baseline") & (p["ref_condition"] == "no_memory")]
    cols = ["condition", "budget", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi", "share_boot_gt0"]
    print(f"\n----- thinking {arm}: paired vs today only -----")
    print(pp[cols].sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
    g = mg.groupby(["condition", "budget"])
    diag = pd.DataFrame({
        "yes_no_mass": g.apply(lambda d: float((np.exp(d["lp_yes"]) + np.exp(d["lp_no"])).mean())),
        "share_distinct": g["score"].apply(lambda s: s.round(6).nunique() / len(s)),
        "share_yes": g["score"].apply(lambda s: float((s > 0).mean())),
        "share_forced": g["forced"].apply(lambda s: float((s > 0).mean())),
    })
    if "reasoning_tokens" in mg.columns:
        diag["reasoning_mean"] = g["reasoning_tokens"].mean()
        diag["reasoning_p95"] = g["reasoning_tokens"].quantile(0.95)
        diag["share_capped"] = g["reasoning_capped"].mean()
    print(f"\n----- thinking {arm}: readout diagnostics -----")
    print(diag.reset_index().sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))

# Paired comparisons on the same rows and setup (subject-cluster bootstrap, same draws for both sides).
sel = select_stage_rows(drows, "s0")
boot = ClusterBootstrap(sel["subject_id"].to_numpy(), 1000, 0)
pos = {k: i for i, k in enumerate(zip(sel["hadm_id"], sel["day_index"]))}
y, w = sel["y"].to_numpy(), sel["w"].to_numpy()

def paired(a, b, name_a, name_b):
    j = a[KEY + ["score"]].merge(b[KEY + ["score"]], on=KEY, suffixes=("_a", "_b"))
    out = []
    for cfg, g in j.groupby(CFG):
        rid = np.array([pos[(h, dd)] for h, dd in zip(g["hadm_id"], g["day_index"])])
        sa, sb = g["score_a"].to_numpy(float), g["score_b"].to_numpy(float)
        pa = roc_auc_score(y[rid], sa, sample_weight=w[rid]); pb = roc_auc_score(y[rid], sb, sample_weight=w[rid])
        d = boot.auroc(rid, y[rid], sa, w[rid]) - boot.auroc(rid, y[rid], sb, w[rid]); d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append({"a": name_a, "b": name_b, "condition": cfg[0], "budget": cfg[2], "n": len(g),
                    "auroc_a": pa, "auroc_b": pb, "diff": pa - pb, "diff_lo": lo, "diff_hi": hi,
                    "share_gt0": float((d > 0).mean()), "spearman": pd.Series(sa).rank().corr(pd.Series(sb).rank())})
    return pd.DataFrame(out)

tables = []
on, off = pick(data["on"][1]), pick(data["off"][1])
if len(on) and len(off):
    tables.append(paired(on, off, "Nemotron think ON", "Nemotron think OFF"))
others = {"MedGemma 2 26B": "s0-medgemma2-26b-a4b-v2-ice", "MedGemma 2 E4B": "s0-medgemma2-e4b-v2-ice",
          "MedGemma 1.5": "s0-medgemma15-4b-v2-ice", "Llama 8B": "s0-llama31-8b-v2", "Llama 70B": "s0-llama31-70b-awq-v2-ice"}
for name, run in others.items():
    o = pick(load(run)[1])
    for arm_name, arm_df in (("Nemotron think ON", on), ("Nemotron think OFF", off)):
        if len(arm_df):
            tables.append(paired(arm_df, o, arm_name, name))
cm = pd.concat(tables, ignore_index=True)
data["on"][0].write_bytes("results/eval/paired_vs_other_models.csv", cm.to_csv(index=False).encode())
for (a, b), g in cm.groupby(["a", "b"], sort=False):
    print(f"\n===== {a} minus {b}, same rows and setup =====")
    print(g.drop(columns=["a", "b"]).sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
print("\nEVAL_NEMO_DONE")
