"""Sentinel view on the 445 primary days: each approach flags its highest-risk X% of days; how many
infections does it catch, and what share of its alerts are infections? Colab CPU, aggregates only.

Rates are weighted by the stage-0 sampling weights (as every AUROC on these days), so "10% of days"
means 10% of the patient-days the sample stands for. Days a clinical score does not cover rank lowest.
Ties are broken at random (seed 0). Intervals: 1,000 patient-cluster bootstrap draws.
"""
import os, sys, subprocess, shutil
shutil.rmtree("/content/code", ignore_errors=True); os.makedirs("/content/code")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/content/sa.json"
sys.path.insert(0, "/content/code")
import numpy as np, pandas as pd
from memstudy.storage import Store
from memstudy.evaluate import select_stage_rows

B = "gs://YOUR-BUCKET"
ROW = ["hadm_id", "day_index"]
KEY = ROW + ["condition", "variant", "budget"]
sel = select_stage_rows(Store(f"{B}/data/v2").read_parquet("ms_days"), "s0")
sel = sel[~sel["cx_72h"].astype(bool)]
k70 = Store(f"{B}/runs/s0-llama31-70b-awq-v2-ice").read_parquet("scores").drop_duplicates(KEY, keep="last")
keys = k70.loc[k70["condition"] == "no_memory", ROW].drop_duplicates()
d = sel.merge(keys, on=ROW).reset_index(drop=True)
print("days", len(d), "infections", int(d["y"].sum()), "weighted prevalence", round((d["w"] * d["y"]).sum() / d["w"].sum(), 4))


def llm(run, cond, budget):
    s = Store(f"{B}/runs/{run}").read_parquet("scores").drop_duplicates(KEY, keep="last")
    s = s[(s["condition"] == cond) & (s["budget"] == budget)]
    return s[ROW + ["score"]]


tab = Store(f"{B}/runs/v2-tabular-compare")
clin = Store(f"{B}/data/v2_full").read_parquet("ms_v2_clin_scores")
src = {
    "Llama 3.1 8B, today only": llm("s0-llama31-8b-v2", "no_memory", -1),
    "Llama 3.1 70B, today only": llm("s0-llama31-70b-awq-v2-ice", "no_memory", -1),
    "Llama 3.1 70B + Mem0 (1K)": llm("s0-llama31-70b-awq-v2-ice", "mem0", 1000),
    "Llama 3.1 70B + Mem0 (4K)": llm("s0-llama31-70b-awq-v2-ice", "mem0", 4000),
    "MedGemma 1.5 4B, today only": llm("s0-medgemma15-4b-v2-ice", "no_memory", -1),
    "XGBoost, whole cohort": tab.read_parquet("scores/xgb_whole__history.parquet")[ROW + ["score"]],
    "TabPFN-3.5, whole cohort": tab.read_parquet("scores/tabpfn35_whole__history.parquet")[ROW + ["score"]],
    "XGBoost, 200 admissions": tab.read_parquet("scores/xgb_small_w__history.parquet")[ROW + ["score"]],
    "TabPFN-3.5, 200 admissions": tab.read_parquet("scores/tabpfn35_small__history.parquet")[ROW + ["score"]],
}
for c in ("news", "sofa", "sirs"):
    src[c.upper() if c != "sofa" else "SOFA"] = clin[ROW + [c]].rename(columns={c: "score"})

y = d["y"].to_numpy(int); w = d["w"].to_numpy(float)
u, inv = np.unique(d["subject_id"].to_numpy(), return_inverse=True)
rng = np.random.default_rng(0)
boots = [rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv] for _ in range(1000)]
RATES = (0.10, 0.20, 0.30)


def alerts(score, rate, ww):
    tie = np.random.default_rng(0).random(len(score))
    order = np.lexsort((tie, -score))
    cum = np.cumsum(ww[order]) / ww.sum()
    a = np.zeros(len(score), bool); a[order[cum <= rate + 1e-12]] = True
    return a


rows = []
for name, s in src.items():
    sc = d[ROW].merge(s, on=ROW, how="left")["score"].astype(float).to_numpy()
    assert len(sc) == len(d)
    covered = np.isfinite(sc).mean()
    sc = np.where(np.isfinite(sc), sc, -1e9)
    for r in RATES:
        a = alerts(sc, r, w)
        sens = (w * a * y).sum() / (w * y).sum(); ppv = (w * a * y).sum() / (w * a).sum()
        bs = []
        for b in boots:
            wb = w * b
            if (wb * y).sum() > 0:
                ab = alerts(sc, r, wb)
                bs.append(((wb * ab * y).sum() / (wb * y).sum(), (wb * ab * y).sum() / max((wb * ab).sum(), 1e-9)))
        bs = np.array(bs)
        rows.append({"approach": name, "alert_rate": r, "infections_caught": sens,
                     "caught_lo": np.percentile(bs[:, 0], 2.5), "caught_hi": np.percentile(bs[:, 0], 97.5),
                     "alerts_that_are_infections": ppv, "days_covered": covered})
res = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
Store(f"{B}/runs/v2-tabular-compare").write_bytes("results/sentinel_alerts_445.csv", res.to_csv(index=False).encode())
print("SENTINEL_DONE")
