"""Device-based clinical rules (indwelling devices as infection routes) against the other scores. Colab CPU.
Aggregates only. Dec 7, 2026.

No training. Higher = riskier. Devices: central line, mechanical ventilation, urinary catheter
(the three NHSN device-associated infection routes: CLABSI, VAE, CAUTI).
  dev_today     number of devices in place today (0-3)
  dev_eligible  number of devices in place for 3+ consecutive days, i.e. on device day 3 or later
                (NHSN's eligibility rule for a device-associated infection), 0-3
  dev_days      total device-days so far this stay (sum over the three devices)
  sirs_dev      SIRS (0-4, missing = 0) + dev_eligible
  news_dev      NEWS (missing = 0) + 2 x dev_eligible
Comparison 1: whole cohort, primary days, unweighted, 500 patient-cluster bootstrap draws.
Comparison 2: the 445 LLM days, stage-0 sampling weights, 1,000 draws.
Alert view (comparison 1): "dev_eligible >= 1" against XGBoost (history) raising the same number of alerts.
"""
import os, sys, subprocess, shutil
shutil.rmtree("/content/code", ignore_errors=True); os.makedirs("/content/code")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/content/sa.json"
sys.path.insert(0, "/content/code")
import numpy as np, pandas as pd
from memstudy.storage import Store
from memstudy.evaluate import weighted_auroc, select_stage_rows

B = "gs://YOUR-BUCKET"
ROW = ["hadm_id", "day_index"]
DEV = ["central_line", "mech_vent", "urinary_catheter"]
tab = Store(f"{B}/runs/v2-tabular-compare")
f = tab.read_parquet("inputs/features_full.parquet")
need = [f"dev_{d}" for d in DEV] + [f"h_dev_{d}_consecutive" for d in DEV] + [f"h_dev_{d}_days" for d in DEV]
missing = [c for c in need if c not in f.columns]
print("device columns missing:", missing)
f = f[ROW + ["subject_id", "y_v2", "cx_72h"] + [c for c in need if c in f.columns]].copy()
clin = Store(f"{B}/data/v2_full").read_parquet("ms_v2_clin_scores")[ROW + ["sofa", "news", "sirs"]]
f = f.merge(clin, on=ROW, how="left")
for c, v in (("xgb_whole", "history"), ("tabpfn35_whole", "history"), ("nori15_whole", "history")):
    s = tab.read_parquet(f"scores/{c}__{v}.parquet")[ROW + ["score"]].rename(columns={"score": c})
    f = f.merge(s, on=ROW, how="left")

f["dev_today"] = sum(f[f"dev_{d}"].fillna(0).gt(0).astype(int) for d in DEV)
f["dev_eligible"] = sum(f[f"h_dev_{d}_consecutive"].fillna(0).ge(3).astype(int) for d in DEV)
f["dev_days"] = sum(f[f"h_dev_{d}_days"].fillna(0) for d in DEV)
f["sirs_dev"] = f["sirs"].fillna(0) + f["dev_eligible"]
f["news_dev"] = f["news"].fillna(0) + 2 * f["dev_eligible"]
for c in ("sofa", "news", "sirs"):
    f[c + "_f"] = f[c].fillna(-1)  # a day without the score ranks lowest, as before
SC = [("dev_today", "Devices in place today"), ("dev_eligible", "Devices on day 3+ (NHSN rule)"),
      ("dev_days", "Device-days so far"), ("sirs_dev", "SIRS + devices on day 3+"),
      ("news_dev", "NEWS + 2 x devices on day 3+"), ("sirs_f", "SIRS"), ("news_f", "NEWS"), ("sofa_f", "SOFA"),
      ("xgb_whole", "XGBoost, whole cohort, history"), ("tabpfn35_whole", "TabPFN-3.5, whole cohort, history"),
      ("nori15_whole", "Nori 1.5, whole cohort, history")]


def table(d, w, n_boot, seed):
    y = d["y"].to_numpy(int)
    u, inv = np.unique(d["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    boots = [rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv] for _ in range(n_boot)]
    rows = []
    for col, name in SC:
        s = d[col].to_numpy(float)
        ok = ~np.isnan(s)
        a = weighted_auroc(y[ok], s[ok], w[ok])
        bs = [weighted_auroc(y[ok], s[ok], (w * b)[ok]) for b in boots]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rows.append({"score": name, "n": int(ok.sum()), "auroc": round(a, 3), "lo": round(lo, 3), "hi": round(hi, 3)})
    return pd.DataFrame(rows)


pd.set_option("display.width", 250)
d1 = f[~f["cx_72h"].astype(bool)].rename(columns={"y_v2": "y"}).reset_index(drop=True)
print("comparison 1: days", len(d1), "infections", int(d1["y"].sum()))
print("share of primary days with >=1 device today", round(float((d1["dev_today"] > 0).mean()), 3),
      "with >=1 device on day 3+", round(float((d1["dev_eligible"] > 0).mean()), 3))
t1 = table(d1, np.ones(len(d1)), 500, 0)
print("===== COMPARISON 1 (whole cohort, primary days) =====")
print(t1.to_string(index=False))
t1.to_csv("/content/device_scores_comparison1.csv", index=False)

# alert view: dev_eligible >= 1 against XGBoost at the same alert count
y1 = d1["y"].to_numpy(int)
for k in (1, 2):
    al = d1["dev_eligible"].to_numpy() >= k
    n = int(al.sum())
    order = np.argsort(-d1["xgb_whole"].to_numpy(float), kind="mergesort")
    xal = np.zeros(len(d1), bool); xal[order[:n]] = True
    print(f"ALERT devices on day 3+ >= {k}: days alerted {n / len(d1):.3f}; infections caught rule {y1[al].sum() / y1.sum():.3f}"
          f" vs XGBoost same count {y1[xal].sum() / y1.sum():.3f}; PPV rule {y1[al].mean():.4f} xgb {y1[xal].mean():.4f}")

# comparison 2: the 445 LLM days with sampling weights
sel = select_stage_rows(Store(f"{B}/data/v2").read_parquet("ms_days"), "s0")
sel = sel[~sel["cx_72h"].astype(bool)]
KEY = ROW + ["condition", "variant", "budget"]
k70 = Store(f"{B}/runs/s0-llama31-70b-awq-v2-ice").read_parquet("scores").drop_duplicates(KEY, keep="last")
keys = k70.loc[k70["condition"] == "no_memory", ROW].drop_duplicates()
d2 = sel[ROW + ["subject_id", "y", "w"]].merge(keys, on=ROW).merge(
    f.drop(columns=["subject_id", "y_v2", "cx_72h"]), on=ROW, how="left").reset_index(drop=True)
print("comparison 2: days", len(d2), "infections", int(d2["y"].sum()))
t2 = table(d2, d2["w"].to_numpy(float), 1000, 0)
print("===== COMPARISON 2 (445 LLM days, weighted) =====")
print(t2.to_string(index=False))
t2.to_csv("/content/device_scores_comparison2.csv", index=False)
print("DONE")
