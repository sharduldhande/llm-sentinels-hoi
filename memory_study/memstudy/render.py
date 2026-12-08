"""Turn the extracted tables into per-day text blocks.

A *day block* holds what became visible during one hospital day (``hosp_day``). The cutoff of
a scored row with ``day_index = n`` may show blocks ``1..n`` and nothing later; block ``n`` is
"the most recent day". This rule is enforced here and in :mod:`memstudy.conditions`, and it
mirrors ``block_date`` / ``hosp_day`` in ``sql/02_notes.sql`` and ``sql/03_events.sql``.

A block's structured part shows only that day's observations. Anything that summarises earlier
days (for example days a line has been in place) is deliberately left to memory conditions, so
the no-memory condition really has no history.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd

VARIANTS = ("both", "structured", "notes")

VITALS = [  # name, label, unit, decimals
    ("heart_rate", "HR", "", 0),
    ("resp_rate", "RR", "", 0),
    ("spo2", "SpO2", "%", 0),
    ("temp_c", "Temp", " C", 1),
    ("sbp", "SBP", "", 0),
    ("map", "MAP", "", 0),
]
LABS = [  # name, label, decimals
    ("wbc", "WBC", 1), ("neutrophils_pct", "Neut%", 0), ("bands_pct", "Bands%", 0),
    ("hemoglobin", "Hgb", 1), ("platelets", "Plt", 0), ("creatinine", "Cr", 2),
    ("bun", "BUN", 0), ("sodium", "Na", 0), ("potassium", "K", 1), ("bicarbonate", "HCO3", 0),
    ("glucose", "Glucose", 0), ("lactate", "Lactate", 1), ("bilirubin", "Bili", 1),
    ("inr", "INR", 1), ("albumin", "Albumin", 1), ("crp", "CRP", 1),
]
DEVICES = [
    ("central_line", "central venous line"),
    ("mech_vent", "mechanical ventilation"),
    ("urinary_catheter", "urinary catheter"),
]


def _fmt(v, d: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "?"
    return f"{v:.{d}f}"


@dataclass
class Note:
    category: str
    time: str
    text: str

    def render(self) -> str:
        return f"[{self.category} note, {self.time}]\n{self.text}"


@dataclass
class DayBlock:
    hosp_day: int
    structured: str = ""
    notes: list[Note] = field(default_factory=list)

    def render(self, variant: str = "both", notes: list[Note] | None = None) -> str:
        """Text of this block. ``notes`` overrides the note list (used when trimming)."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        parts = [f"=== Hospital day {self.hosp_day} ==="]
        if variant in ("both", "structured"):
            parts.append(self.structured or "No structured data recorded.")
        if variant in ("both", "notes"):
            shown = self.notes if notes is None else notes
            if shown:
                parts.extend(n.render() for n in shown)
            else:
                parts.append("No notes written.")
        return "\n".join(parts)


@dataclass
class Admission:
    hadm_id: int
    subject_id: int
    header: str
    blocks: dict[int, DayBlock]

    def block(self, hosp_day: int) -> DayBlock:
        return self.blocks.get(hosp_day) or DayBlock(hosp_day=hosp_day)


_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")


def clean_note_text(text: str) -> str:
    text = (text or "").replace("\r", "")
    text = "\n".join(_WS.sub(" ", line).rstrip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def render_structured(day_events: pd.DataFrame) -> str:
    """Structured text for one admission-day from its rows of ``ms_events``."""
    if day_events is None or day_events.empty:
        return ""
    by = {(k, n): r for k, n, r in zip(day_events["kind"], day_events["name"],
                                       day_events.itertuples(index=False))}
    lines = []
    vit = []
    for name, label, unit, d in VITALS:
        r = by.get(("vital", name))
        if r is not None:
            vit.append(f"{label} {_fmt(r.v_min, d)}-{_fmt(r.v_max, d)}{unit} (last {_fmt(r.v_last, d)})")
    if vit:
        lines.append("Vitals (min-max): " + "; ".join(vit))
    labs = []
    for name, label, d in LABS:
        r = by.get(("lab", name))
        if r is not None:
            star = "*" if getattr(r, "abn_any", 0) else ""
            if r.n and r.n > 1 and r.v_first is not None and r.v_first != r.v_last:
                labs.append(f"{label} {_fmt(r.v_first, d)}->{_fmt(r.v_last, d)}{star}")
            else:
                labs.append(f"{label} {_fmt(r.v_last, d)}{star}")
    if labs:
        lines.append("Labs (* abnormal): " + "; ".join(labs))
    dev = [label for name, label in DEVICES if ("device", name) in by]
    if dev:
        lines.append("Devices in use: " + ", ".join(dev))
    abx = day_events[day_events["kind"] == "abx"]
    started_drugs: set[str] = set()
    if not abx.empty:
        items = []
        for drug, route in sorted(zip(abx["name"], abx["txt"].fillna(""))):
            started_drugs.add(drug)
            items.append(f"{drug} ({route.lower()})" if route else drug)
        lines.append("Antibiotics started: " + "; ".join(items))
    abx_act = day_events[day_events["kind"] == "abx_active"]
    if not abx_act.empty:
        cont = []
        for drug, route in sorted(zip(abx_act["name"], abx_act["txt"].fillna(""))):
            if drug not in started_drugs:
                cont.append(f"{drug} ({route.lower()})" if route else drug)
        if cont:
            lines.append("Continuing antibiotics: " + "; ".join(cont))
    cult = day_events[day_events["kind"] == "culture"]
    if not cult.empty:
        specs = sorted({s.strip() for t in cult["txt"].fillna("") for s in t.split(";") if s.strip()})
        lines.append("Cultures sent: " + ("; ".join(s.lower() for s in specs) if specs else "yes"))
    return "\n".join(lines)


def admission_header(adm_row) -> str:
    age = adm_row.age
    age_txt = "90+" if age is not None and age >= 90 else (f"{int(age)}" if age == age else "unknown age")
    sex = {"F": "female", "M": "male"}.get(str(adm_row.gender), "patient")
    atype = str(adm_row.admission_type or "unknown").lower()
    return f"Patient: {age_txt}-year-old {sex}. Admission type: {atype}."


def build_admissions(adm: pd.DataFrame, events: pd.DataFrame, notes: pd.DataFrame,
                     hadm_ids=None) -> dict[int, Admission]:
    """Build :class:`Admission` objects (current-admission data only)."""
    if hadm_ids is not None:
        keep = set(int(h) for h in hadm_ids)
        adm = adm[adm["hadm_id"].isin(keep)]
        events = events[events["hadm_id"].isin(keep)]
        notes = notes[notes["hadm_id"].isin(keep)]
    if "source" in notes.columns:
        notes = notes[notes["source"] == "current"]
    ev_groups = {k: g for k, g in events.groupby(["hadm_id", "hosp_day"])}
    notes = notes.sort_values(["hadm_id", "hosp_day", "avail_time", "note_id"])
    note_groups = {k: g for k, g in notes.groupby(["hadm_id", "hosp_day"])}
    days_by_adm: dict[int, set[int]] = {}
    for h, d in list(ev_groups) + list(note_groups):
        days_by_adm.setdefault(int(h), set()).add(int(d))
    out = {}
    for row in adm.itertuples(index=False):
        h = int(row.hadm_id)
        blocks = {}
        for d in sorted(days_by_adm.get(h, ())):
            ev = ev_groups.get((h, d))
            nt = note_groups.get((h, d))
            notes_list = []
            if nt is not None:
                for cat, ct, txt in zip(nt["category"], nt["chart_time"], nt["text"]):
                    t = pd.Timestamp(ct).strftime("%H:%M") if pd.notna(ct) else "time unknown"
                    notes_list.append(Note(category=str(cat), time=t, text=clean_note_text(txt)))
            blocks[d] = DayBlock(hosp_day=d, structured=render_structured(ev), notes=notes_list)
        out[h] = Admission(hadm_id=h, subject_id=int(row.subject_id), header=admission_header(row),
                           blocks=blocks)
    return out
