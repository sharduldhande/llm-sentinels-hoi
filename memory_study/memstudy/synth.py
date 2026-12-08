"""Synthetic patients with the same tables and columns as the BigQuery extraction.

Used by the tests and for GPU smoke tests, so no real MIMIC data is needed to exercise the
code. Every note contains a marker ``SYNTH-<hadm_id>-D<hosp_day>`` so tests can check that no
block from after a cutoff is ever shown, and that stdout never contains note text or ids.

Schemas (see SCHEMA.md): ms_sample_adm, ms_days, ms_events, ms_notes.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .render import LABS, VITALS

NOTE_CATEGORIES = ["Nursing/other", "Radiology", "Physician", "Nursing", "ECG", "Respiratory"]
LAB_TYPICAL = {"wbc": 9.0, "neutrophils_pct": 70, "bands_pct": 1, "hemoglobin": 10.5, "platelets": 210,
               "creatinine": 1.0, "bun": 20, "sodium": 139, "potassium": 4.1, "bicarbonate": 25,
               "glucose": 120, "lactate": 1.6, "bilirubin": 0.8, "inr": 1.2, "albumin": 3.1, "crp": 12}
VITAL_TYPICAL = {"heart_rate": 85, "resp_rate": 19, "spo2": 97, "temp_c": 36.9, "sbp": 120, "map": 78}
FILLER = ("Patient resting comfortably. Plan discussed with team. Continue current management. "
          "Pain controlled. Tolerating diet. Ambulating with assistance. ")


def make_dataset(n_pos: int = 40, n_neg: int = 40, seed: int = 0, long_history: int = 2,
                 empty_day_rate: float = 0.15, note_words: tuple[int, int] = (30, 400)) -> dict[str, pd.DataFrame]:
    """Return the four tables. ``long_history`` admissions get 25-40 days with long notes."""
    rng = np.random.default_rng(seed)
    adm_rows, day_rows, ev_rows, note_rows = [], [], [], []
    note_id = 1
    base = dt.datetime(2150, 1, 1)
    n_total = n_pos + n_neg
    for i in range(n_total):
        pos = i < n_pos
        hadm = 100_000 + i
        subj = 10_000 + i // 2  # pairs of admissions share a subject
        admit = base + dt.timedelta(days=int(rng.integers(0, 3000)), hours=int(rng.integers(0, 24)))
        if i >= n_total - long_history:
            los = float(rng.uniform(25, 40))
        else:
            los = float(rng.uniform(3, 14))
        disch = admit + dt.timedelta(days=los)
        onset = None
        if pos:
            onset_day = float(rng.uniform(2.1, max(2.2, min(los, 10.0) - 0.1)))
            onset = admit + dt.timedelta(days=onset_day)
        at_risk_end = onset or disch
        adm_rows.append(dict(subject_id=subj, hadm_id=hadm, admittime=admit, dischtime=disch,
                             at_risk_end=at_risk_end, onset_time=onset, y_adm=int(pos),
                             icu=int(rng.random() < 0.9), diabetes=int(rng.random() < 0.3),
                             ckd=int(rng.random() < 0.15), copd=int(rng.random() < 0.1),
                             los_days=los, age=float(rng.integers(18, 95)),
                             gender=str(rng.choice(["F", "M"])),
                             admission_type=str(rng.choice(["EMERGENCY", "ELECTIVE", "URGENT"])),
                             n_class=n_pos if pos else n_neg * 10,
                             p_adm_s1=1.0 if pos else 0.1, p_adm_s0=0.5 if pos else 0.05,
                             in_stage0=bool(i % 2 == 0)))
        # midnight cutoffs while at risk
        d = admit.date() + dt.timedelta(days=1)
        day_index = 1
        while dt.datetime.combine(d, dt.time()) < at_risk_end:
            cutoff = dt.datetime.combine(d, dt.time())
            y = int(pos and onset <= cutoff + dt.timedelta(hours=24))
            day_rows.append(dict(hadm_id=hadm, subject_id=subj, cutoff_time=cutoff, day_index=day_index, y=y))
            d += dt.timedelta(days=1)
            day_index += 1
        n_days = day_index - 1
        sick_from = (n_days - 2) if pos else 10**9
        for hd in range(1, n_days + 1):
            block_date = admit.date() + dt.timedelta(days=hd - 1)
            if rng.random() < empty_day_rate and hd not in (1, n_days):
                continue
            sick = hd >= sick_from
            for name, _, _, _ in VITALS:
                mu = VITAL_TYPICAL[name] + (1.6 if (sick and name == "temp_c") else 0) + (15 if (sick and name == "heart_rate") else 0)
                vals = rng.normal(mu, max(abs(mu) * 0.03, 0.3), size=int(rng.integers(4, 24)))
                ev_rows.append(dict(hadm_id=hadm, block_date=block_date, hosp_day=hd, kind="vital", name=name,
                                    n=len(vals), v_min=float(vals.min()), v_max=float(vals.max()),
                                    v_first=float(vals[0]), v_last=float(vals[-1]), abn_any=0, txt=None))
            for name, _, _ in LABS:
                if rng.random() < (0.05 if name == "crp" else 0.8):
                    mu = LAB_TYPICAL[name] * (1.6 if (sick and name == "wbc") else 1.0)
                    vals = rng.normal(mu, abs(mu) * 0.1, size=int(rng.integers(1, 3)))
                    ev_rows.append(dict(hadm_id=hadm, block_date=block_date, hosp_day=hd, kind="lab", name=name,
                                        n=len(vals), v_min=float(vals.min()), v_max=float(vals.max()),
                                        v_first=float(vals[0]), v_last=float(vals[-1]),
                                        abn_any=int(abs(vals[-1] - LAB_TYPICAL[name]) > 0.15 * abs(LAB_TYPICAL[name])),
                                        txt=None))
            for name in ("central_line", "mech_vent", "urinary_catheter"):
                if rng.random() < (0.6 if pos else 0.35):
                    ev_rows.append(dict(hadm_id=hadm, block_date=block_date, hosp_day=hd, kind="device", name=name,
                                        n=int(rng.integers(1, 12)), v_min=None, v_max=None, v_first=None,
                                        v_last=None, abn_any=0, txt=None))
            if rng.random() < 0.1:
                ev_rows.append(dict(hadm_id=hadm, block_date=block_date, hosp_day=hd, kind="abx", name="cefazolin",
                                    n=1, v_min=None, v_max=None, v_first=None, v_last=None, abn_any=0, txt="IV"))
            if rng.random() < (0.3 if sick else 0.1):
                ev_rows.append(dict(hadm_id=hadm, block_date=block_date, hosp_day=hd, kind="culture",
                                    name="culture_drawn", n=1, v_min=None, v_max=None, v_first=None,
                                    v_last=None, abn_any=0, txt="BLOOD CULTURE; URINE"))
            long = i >= n_total - long_history
            for _ in range(int(rng.integers(0, 6 if long else 4))):
                words = int(rng.integers(*note_words)) * (6 if long else 1)
                body = (FILLER * (words // 12 + 1))[: words * 6]
                if sick:
                    body = "Febrile overnight, tachycardic. " + body
                t = dt.datetime.combine(block_date, dt.time(int(rng.integers(0, 24)), int(rng.integers(0, 60))))
                note_rows.append(dict(hadm_id=hadm, source="current", note_id=note_id,
                                      category=str(rng.choice(NOTE_CATEGORIES)), description="Report",
                                      chart_time=t, avail_time=t, block_date=block_date, hosp_day=hd,
                                      days_before_admit=None, text=f"SYNTH-{hadm}-D{hd}\n{body}"))
                note_id += 1
    adm = pd.DataFrame(adm_rows)
    days = pd.DataFrame(day_rows)
    days = days.merge(adm[["hadm_id", "in_stage0", "p_adm_s1", "p_adm_s0"]], on="hadm_id")
    n_pos_days = int(days["y"].sum())
    nonevent = (days["y"] == 0) & (days["day_index"] >= 2)
    p_day = min(1.0, 5 * n_pos_days / max(int(nonevent.sum()), 1))
    u = np.random.default_rng(seed + 1).random(len(days))
    days["scored"] = (days["y"] == 1) | (nonevent & (u < p_day))
    days["p_day"] = np.where(days["y"] == 1, 1.0, p_day)
    days["w_s1"] = np.where(days["scored"], 1.0 / (days["p_adm_s1"] * days["p_day"]), np.nan)
    days["w_s0"] = np.where(days["scored"] & days["in_stage0"],
                            1.0 / (days["p_adm_s0"] * days["p_day"]), np.nan)
    days = days[["hadm_id", "subject_id", "cutoff_time", "day_index", "y", "in_stage0", "scored",
                 "p_day", "w_s1", "w_s0"]]
    events = pd.DataFrame(ev_rows)
    notes = pd.DataFrame(note_rows)
    notes["days_before_admit"] = notes["days_before_admit"].astype("Int64")
    return {"ms_sample_adm": adm, "ms_days": days, "ms_events": events, "ms_notes": notes}


def write_dataset(tables: dict[str, pd.DataFrame], store) -> None:
    for name, df in tables.items():
        store.write_parquet(f"{name}/part-000.parquet", df)
