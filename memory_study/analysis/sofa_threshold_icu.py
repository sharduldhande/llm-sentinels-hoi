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
d = d[~d["cx_72h"].astype(bool) & d["sofa"].notna()].reset_index(drop=True)  # ICU days with a SOFA score only
y = d["y_v2"].to_numpy(int); fold = d["fold"].to_numpy(); subj = d["subject_id"].to_numpy()
print(f"primary days {len(d)}, infections {y.sum()}, prevalence {y.mean():.4f}")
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


xgb = d["xgb_whole_history"].to_numpy(float)
rows = []
for name in ("sofa",):
    raw = d[name].to_numpy(float)
    has = ~np.isnan(raw)
    sc = np.where(has, raw, -1.0)
    print(f"\n######## {name.upper()} ########  days with a score {has.sum()} of {len(d)} ({has.mean():.1%}), "
          f"infections on them {y[has].sum()} of {y.sum()}")
    print(f"AUROC on all primary days (missing = lowest): {name} {weighted_auroc(y, sc, np.ones(len(y))):.3f}, "
          f"XGBoost {weighted_auroc(y, xgb, np.ones(len(y))):.3f}")
    print(f"AUROC on days with {name}: {name} {weighted_auroc(y[has], raw[has], np.ones(has.sum())):.3f}, "
          f"XGBoost {weighted_auroc(y[has], xgb[has], np.ones(has.sum())):.3f}")
    # fixed thresholds: the whole curve, with XGBoost at the same alert rate
    curve = []
    for t in range(0, int(np.nanmax(raw)) + 1):
        a = sc >= t
        if a.sum() == 0:
            break
        m = metrics(a, y); mx = metrics(matched(xgb, a), y)
        curve.append({"rule": f"{name} >= {t}", **{k: m[k] for k in ("alert_rate", "sensitivity", "specificity", "ppv")},
                      "xgb_sensitivity_same_rate": mx["sensitivity"], "xgb_ppv_same_rate": mx["ppv"]})
    print(f"\n{name}: every fixed threshold, all primary days (XGBoost flags the same share of days)")
    print(pd.DataFrame(curve).to_string(index=False, float_format=f3))
    # chosen threshold
    a_s, ts = cv_rule(sc, range(0, int(np.nanmax(raw)) + 1))
    a_x, tx = cv_rule(xgb, np.quantile(xgb, np.linspace(0.5, 0.999, 300)))
    a_m = matched(xgb, a_s)
    for label, a in ((f"{name} >= threshold chosen on other folds", a_s),
                     ("XGBoost, its own threshold chosen on other folds", a_x),
                     (f"XGBoost, same alert rate as the {name} rule", a_m)):
        rows.append({"population": "all primary days", "rule": label, **metrics(a, y)})
        rows.append({"population": f"days with {name}", "rule": label, **metrics(a[has], y[has])})
    print(f"\n{name} thresholds chosen per fold: {ts}; XGBoost probability thresholds: {[round(t, 4) for t in tx]}")
    ci = boot_diff(a_m, a_s)
    print(f"XGBoost minus {name} rule at the same alert rate: sensitivity "
          f"{metrics(a_m, y)['sensitivity'] - metrics(a_s, y)['sensitivity']:+.3f} ({ci['sensitivity'][0]:+.3f} to {ci['sensitivity'][1]:+.3f}), "
          f"PPV {metrics(a_m, y)['ppv'] - metrics(a_s, y)['ppv']:+.3f} ({ci['ppv'][0]:+.3f} to {ci['ppv'][1]:+.3f})")
res = pd.DataFrame(rows)
print("\n===== CHOSEN THRESHOLDS =====")
print(res.to_string(index=False, float_format=f3))
out.write_bytes("results/clinical_thresholds/chosen_thresholds_icu_days.csv", res.to_csv(index=False).encode())
print("\nTHRESHOLD_DONE")
