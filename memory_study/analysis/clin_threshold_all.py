"""SOFA (and NEWS) as an alert rule "score >= t" against XGBoost, whole cohort, primary days. Colab CPU.
Aggregates only.

Threshold chosen without looking at the test days: for each of the 5 patient-grouped folds, t is the
value that maximises Youden's J (sensitivity + specificity - 1) on the other four folds, then applied
to the held-out fold. XGBoost (whole-cohort out-of-fold scores, history features) is compared
(a) at its own Youden threshold chosen the same way, and (b) at the same alert rate as the score rule
in each held-out fold, which is the like-for-like comparison. Days without the score never alert.
Intervals: 500 patient-cluster bootstrap draws.
"""
import os, sys, subprocess, shutil
shutil.rmtree("/content/code", ignore_errors=True); os.makedirs("/content/code")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", "/content/code"], check=True)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/content/sa.json"
sys.path.insert(0, "/content/code")
import numpy as np, pandas as pd
from memstudy.storage import Store
from memstudy.evaluate import weighted_auroc

B = "gs://YOUR-BUCKET"
out = Store(f"{B}/runs/v2-tabular-compare")
ROW = ["hadm_id", "day_index"]
f = out.read_parquet("inputs/features_full.parquet")[ROW + ["subject_id", "y_v2", "fold", "cx_72h"]]
clin = Store(f"{B}/data/v2_full").read_parquet("ms_v2_clin_scores")[ROW + ["sofa", "news", "mews", "qsofa", "sirs", "sapsii"]]
d = f.merge(clin, on=ROW, how="left")
for c, v in (("xgb_whole", "history"), ("xgb_whole", "current"), ("tabpfn35_whole", "history")):
    s = out.read_parquet(f"scores/{c}__{v}.parquet")[ROW + ["score"]].rename(columns={"score": f"{c}_{v}"})
    d = d.merge(s, on=ROW, how="left")
d_all = d[~d["cx_72h"].astype(bool)].reset_index(drop=True)
d = d_all
f3 = lambda x: f"{x:.3f}"
pd.set_option("display.width", 250)


def metrics(alert, yy):
    tp = int((alert & (yy == 1)).sum()); fp = int((alert & (yy == 0)).sum())
    fn = int((~alert & (yy == 1)).sum()); tn = int((~alert & (yy == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    return {"alert_rate": (tp + fp) / len(yy), "sensitivity": sens, "specificity": spec, "ppv": ppv,
            "alerts_per_infection_found": (tp + fp) / max(tp, 1), "youden": sens + spec - 1}


def youden_thr(score, yy, candidates):
    best, bt = -9, None
    for t in candidates:
        a = score >= t
        sens = (a & (yy == 1)).sum() / max((yy == 1).sum(), 1)
        spec = (~a & (yy == 0)).sum() / max((yy == 0).sum(), 1)
        if sens + spec - 1 > best:
            best, bt = sens + spec - 1, t
    return bt


def cv_rule(score, candidates):
    """alert vector from per-fold thresholds chosen on the other folds; also the thresholds."""
    alert = np.zeros(len(score), bool); ts = []
    for k in range(5):
        tr, te = fold != k, fold == k
        t = youden_thr(score[tr], y[tr], candidates)
        ts.append(t); alert[te] = score[te] >= t
    return alert, ts


def matched(model_score, ref_alert):
    """alert the same share of days as ref_alert inside each held-out fold."""
    alert = np.zeros(len(model_score), bool)
    for k in range(5):
        te = np.flatnonzero(fold == k)
        n = int(ref_alert[te].sum())
        if n:
            order = te[np.argsort(-model_score[te], kind="stable")]
            alert[order[:n]] = True
    return alert


def boot_diff(a1, a2, n=500, seed=0):
    """patient-cluster bootstrap of (a1 - a2) in sensitivity and PPV."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(subj, return_inverse=True)
    out = {"sensitivity": [], "ppv": []}
    for _ in range(n):
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv].astype(float)
        pos = w * (y == 1)
        for key in out:
            if key == "sensitivity":
                v1 = (pos * a1).sum() / pos.sum(); v2 = (pos * a2).sum() / pos.sum()
            else:
                v1 = (pos * a1).sum() / max((w * a1).sum(), 1e-9); v2 = (pos * a2).sum() / max((w * a2).sum(), 1e-9)
            out[key].append(v1 - v2)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}



summary = []
for name in ("news", "sofa", "sapsii", "sirs", "mews", "qsofa"):
    for pop in ("all primary days", "days with the score"):
        dd = d_all if pop == "all primary days" else d_all[d_all[name].notna()].reset_index(drop=True)
        y = dd["y_v2"].to_numpy(int); fold = dd["fold"].to_numpy(); subj = dd["subject_id"].to_numpy()
        raw = dd[name].to_numpy(float); sc = np.where(np.isnan(raw), -1.0, raw)
        xgb = dd["xgb_whole_history"].to_numpy(float)
        hi = int(np.nanmax(raw))
        a_s, ts = cv_rule(sc, range(0, hi + 1))
        a_m = matched(xgb, a_s)
        ms, mx = metrics(a_s, y), metrics(a_m, y)
        ci = boot_diff(a_m, a_s)
        summary.append({"score": name, "population": pop, "days": len(dd), "infections": int(y.sum()),
                        "auroc_score": weighted_auroc(y, sc, np.ones(len(y))), "auroc_xgb": weighted_auroc(y, xgb, np.ones(len(y))),
                        "cutoffs": "/".join(str(t) for t in ts), "alert_rate": ms["alert_rate"],
                        "sens_score": ms["sensitivity"], "sens_xgb": mx["sensitivity"],
                        "sens_diff_lo": ci["sensitivity"][0], "sens_diff_hi": ci["sensitivity"][1],
                        "ppv_score": ms["ppv"], "ppv_xgb": mx["ppv"],
                        "alerts_per_inf_score": ms["alerts_per_infection_found"], "alerts_per_inf_xgb": mx["alerts_per_infection_found"]})
        print(name, pop, "done", flush=True)
res = pd.DataFrame(summary)
print("\n===== EVERY SCORE: cutoff chosen on the other folds, XGBoost at the same alert rate =====")
print(res.to_string(index=False, float_format=f3))
out.write_bytes("results/clinical_thresholds/all_scores_chosen_cutoffs.csv", res.to_csv(index=False).encode())
print("\nALL_SCORES_DONE")
