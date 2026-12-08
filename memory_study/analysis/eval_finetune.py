"""Evaluate the 5-fold Llama 3.1 8B fine-tune on the 445 primary days. CPU only. Aggregates only.

Arms per prompt format: 4-bit base model before training (same code), fine-tuned, and the full-precision
zero-shot 8B (vLLM). Paired differences use the subject-cluster bootstrap; tabular references are
XGBoost and TabPFN trained on the same 200 admissions with the same folds.
"""
import os, sys, subprocess, tempfile
code = tempfile.mkdtemp(prefix="code_")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", code], check=True)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/content/sa.json"
sys.path.insert(0, os.path.join(code, "memory_study"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from memstudy.storage import Store
from memstudy.evaluate import select_stage_rows, ClusterBootstrap

B = "gs://YOUR-BUCKET"
ROW = ["hadm_id", "day_index"]
FORMATS = ["no_memory__both__nolimit", "mem0__both__1000", "cognee__both__1000", "mem0__both__4000",
           "cognee__both__4000", "mem0__both__16000", "cognee__both__16000", "full_history__both__nolimit"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
f3 = lambda x: f"{x:.3f}"

days = Store(f"{B}/data/v2").read_parquet("ms_days")
sel = select_stage_rows(days, "s0")
sel = sel[~sel["cx_72h"]].reset_index(drop=True)  # primary days
boot = ClusterBootstrap(sel["subject_id"].to_numpy(), 1000, 0)
pos = {k: i for i, k in enumerate(zip(sel["hadm_id"], sel["day_index"]))}
y, w = sel["y"].to_numpy(), sel["w"].to_numpy()

def arm(run, fmt):
    st = Store(f"{B}/runs/{run}")
    files = [p for p in st.list(f"scores/{fmt}") if p.endswith(".parquet")]
    if not files:
        return pd.DataFrame(columns=ROW + ["score"])
    return pd.concat([st.read_parquet(p) for p in files]).drop_duplicates(ROW, keep="last")[ROW + ["score"]]

zs = Store(f"{B}/runs/s0-llama31-8b-v2").read_parquet("scores")
zs["fmt"] = zs["condition"] + "__" + zs["variant"] + "__" + zs["budget"].map(lambda b: "nolimit" if b == -1 else str(b))
zs = zs.drop_duplicates(ROW + ["fmt"], keep="last")
tab = Store(f"{B}/runs/v2-tabular-compare")
TAB = {"XGBoost-200 today": "xgb_small_w__current", "XGBoost-200 history": "xgb_small_w__history",
       "TabPFN-200 history": "tabpfn35_small__history"}
tabs = {n: tab.read_parquet(f"scores/{f}.parquet")[ROW + ["score"]] for n, f in TAB.items()}

def auc_and_draws(df):
    df = df[[k in pos for k in zip(df["hadm_id"], df["day_index"])]]
    rid = np.array([pos[k] for k in zip(df["hadm_id"], df["day_index"])])
    s = df["score"].to_numpy(float)
    return rid, s

def paired(a, b):
    j = a.merge(b, on=ROW, suffixes=("_a", "_b"))
    j = j[[k in pos for k in zip(j["hadm_id"], j["day_index"])]]
    rid = np.array([pos[k] for k in zip(j["hadm_id"], j["day_index"])])
    sa, sb = j["score_a"].to_numpy(float), j["score_b"].to_numpy(float)
    pa = roc_auc_score(y[rid], sa, sample_weight=w[rid]); pb = roc_auc_score(y[rid], sb, sample_weight=w[rid])
    d = boot.auroc(rid, y[rid], sa, w[rid]) - boot.auroc(rid, y[rid], sb, w[rid]); d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return len(j), int(y[rid].sum()), pa, pb, pa - pb, lo, hi, float((d > 0).mean())

def single(df):
    df = df[[k in pos for k in zip(df["hadm_id"], df["day_index"])]]
    rid = np.array([pos[k] for k in zip(df["hadm_id"], df["day_index"])])
    s = df["score"].to_numpy(float)
    a = roc_auc_score(y[rid], s, sample_weight=w[rid]); d = boot.auroc(rid, y[rid], s, w[rid]); d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return len(df), int(y[rid].sum()), a, lo, hi

rows = []
for f in FORMATS:
    ft, base = arm("s0-llama31-8b-qlora-ft-v2", f), arm("s0-llama31-8b-bnb4-v2", f)
    z = zs.loc[zs["fmt"] == f, ROW + ["score"]]
    for name, df in (("fine-tuned", ft), ("4-bit before training", base), ("zero-shot 8B (full precision)", z)):
        if len(df):
            n, npos, a, lo, hi = single(df.merge(ft[ROW], on=ROW) if name != "fine-tuned" and len(ft) else df)
            rows.append({"format": f, "arm": name, "n": n, "infections": npos, "auroc": a, "lo": lo, "hi": hi})
print("===== AUROC per format (same days as the fine-tuned rows so far) =====")
print(pd.DataFrame(rows).to_string(index=False, float_format=f3))

out = []
for f in FORMATS:
    ft, base = arm("s0-llama31-8b-qlora-ft-v2", f), arm("s0-llama31-8b-bnb4-v2", f)
    if not len(ft):
        continue
    z = zs.loc[zs["fmt"] == f, ROW + ["score"]]
    for ref_name, ref in [("4-bit before training", base), ("zero-shot 8B", z)] + list(tabs.items()):
        n, npos, pa, pb, dd, lo, hi, gt0 = paired(ft, ref)
        out.append({"format": f, "fine-tuned minus": ref_name, "n": n, "inf": npos, "auroc_ft": pa, "auroc_ref": pb,
                    "diff": dd, "lo": lo, "hi": hi, "share_gt0": gt0})
print("\n===== Fine-tuned minus each reference, same days =====")
print(pd.DataFrame(out).to_string(index=False, float_format=f3))
st = Store(f"{B}/runs/s0-llama31-8b-qlora-ft-v2")
info = [st.read_json(p) for p in st.list("folds_done") if p.endswith(".json")]
print("\n===== Folds finished:", sorted(i["fold"] for i in info), "=====")
for i in sorted(info, key=lambda i: i["fold"]):
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in i.items() if k != "formats"})
pd.DataFrame(out).to_csv("/tmp/ft_paired.csv", index=False)
st.write_bytes("results/paired.csv", pd.DataFrame(out).to_csv(index=False).encode())
print("EVAL_FT_DONE")
