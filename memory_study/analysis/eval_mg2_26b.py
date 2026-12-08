"""Evaluate MedGemma 2 26B-A4B on the 445 primary rows: own grid, then paired against MedGemma 1.5, the 8B and
the 70B on the same rows and setup. CPU only. Aggregates only."""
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
days = Store(f"{B}/data/v2").read_parquet("ms_days")
st = Store(f"{B}/runs/s0-medgemma2-26b-a4b-v2-ice")
mg = st.read_parquet("scores")
n_raw = len(mg)
mg = mg.drop_duplicates(KEY, keep="last")
cnt = mg.groupby(["condition", "budget"]).size()
print("26B scores:", n_raw, "rows,", n_raw - len(mg), "duplicates dropped; configurations", len(cnt), "rows per configuration", sorted(set(cnt)),
      "| forced", int((mg["forced"] > 0).sum()), "| not finite", int((~np.isfinite(mg["score"])).sum()))
keys = set(map(tuple, mg.loc[mg["condition"] == "no_memory", ROW].to_numpy()))
print("rows in the no-memory set:", len(keys))
pick = lambda df: df[[(h, d) in keys for h, d in zip(df["hadm_id"], df["day_index"])]]
base = pick(Store(f"{B}/runs/v2-baselines").read_parquet("scores/baselines"))
drows = pick(days)
REFS = [("no_memory", "both", -1)] + [("recent_window", "both", b) for b in (1000, 4000, 16000)]
if (mg["condition"] == "full_history").any():
    REFS.append(("full_history", "both", -1))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
f3 = lambda x: f"{x:.3f}"
res = evaluate(drows, pd.concat([mg, base], ignore_index=True), stage="s0", n_boot=1000, seed=0, ref_conditions=REFS)
with tempfile.TemporaryDirectory() as tmp:
    for p in write_outputs(res, tmp):
        with open(p, "rb") as f:
            st.write_bytes(f"results/medgemma2_26b/{os.path.basename(str(p))}", f.read())
m, p, d = res["metrics"], res["paired"], res["diagnostics"]
mm = m[(m["group"] == "all") & (m["subset"] == "primary") & ~m["condition"].str.startswith("baseline_lr")]
print("\n===== MedGemma 2 26B-A4B: AUROC, primary rows =====")
print(mm[["condition", "variant", "budget", "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi"]].sort_values(["auroc"], ascending=False).to_string(index=False, float_format=f3))
pp = p[(p["group"] == "all") & (p["subset"] == "primary") & ~p["condition"].str.startswith("baseline")]
cols = ["condition", "budget", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi", "share_boot_gt0"]
print("\n===== PAIRED vs no memory (today only) =====")
print(pp[pp["ref_condition"] == "no_memory"][cols].sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
q = pp[(pp["ref_condition"] == "recent_window") & (pp["ref_budget"] == pp["budget"]) & (pp["condition"] != "recent_window")]
print("\n===== PAIRED vs recent window at the same budget =====")
print(q[cols].sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
dc = [c for c in ("condition", "budget", "prob_mass_mean", "prob_mass_p05", "prompt_tokens_mean", "share_truncated") if c in d.columns]
print("\n===== DIAGNOSTICS (Yes/No probability mass per configuration) =====")
print(d[(d["subset"] == "primary") & ~d["condition"].str.startswith("baseline")][dc].sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
fr = mg.groupby(["condition", "budget"])["forced"].apply(lambda s: (s > 0).mean()).rename("share_forced").reset_index()
print("\n===== Share of rows needing the forced look-up =====")
print(fr.sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))

# Paired, same rows and setup: E4B minus each other model (subject-cluster bootstrap, same draws for both).
sel = select_stage_rows(drows, "s0")
boot = ClusterBootstrap(sel["subject_id"].to_numpy(), 1000, 0)
pos = {k: i for i, k in enumerate(zip(sel["hadm_id"], sel["day_index"]))}
y, w = sel["y"].to_numpy(), sel["w"].to_numpy()
others = {"MedGemma 2 E4B": "s0-medgemma2-e4b-v2-ice", "MedGemma 1.5": "s0-medgemma15-4b-v2-ice", "Llama 8B": "s0-llama31-8b-v2", "Llama 70B": "s0-llama31-70b-awq-v2-ice"}
out = []
for name, run in others.items():
    o = pick(Store(f"{B}/runs/{run}").read_parquet("scores").drop_duplicates(KEY, keep="last"))
    j = mg[KEY + ["score"]].merge(o[KEY + ["score"]], on=KEY, suffixes=("_26b", "_o"))
    for cfg, g in j.groupby(CFG):
        rid = np.array([pos[(h, dd)] for h, dd in zip(g["hadm_id"], g["day_index"])])
        a, b = g["score_26b"].to_numpy(float), g["score_o"].to_numpy(float)
        pa = roc_auc_score(y[rid], a, sample_weight=w[rid]); pb = roc_auc_score(y[rid], b, sample_weight=w[rid])
        da = boot.auroc(rid, y[rid], a, w[rid]) - boot.auroc(rid, y[rid], b, w[rid])
        da = da[np.isfinite(da)]
        lo, hi = np.percentile(da, [2.5, 97.5])
        out.append({"other": name, "condition": cfg[0], "budget": cfg[2], "n": len(g), "auroc_26b": pa, "auroc_other": pb,
                    "diff": pa - pb, "diff_lo": lo, "diff_hi": hi, "share_gt0": float((da > 0).mean()),
                    "spearman": pd.Series(a).rank().corr(pd.Series(b).rank())})
cm = pd.DataFrame(out)
st.write_bytes("results/medgemma2_26b/paired_vs_other_models.csv", cm.to_csv(index=False).encode())
for name in others:
    print(f"\n===== 26B minus {name}, same rows and setup =====")
    print(cm[cm["other"] == name].drop(columns="other").sort_values(["budget", "condition"]).to_string(index=False, float_format=f3))
print("\nEVAL_26B_DONE")
