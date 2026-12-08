"""Generate publication-ready CSV and Markdown report tables from aggregate evaluation outputs.

Inputs are STRICTLY aggregate files (``metrics.csv``, ``paired.csv``, optional
``diagnostics.csv``, and memory writers' ``status.json`` files). Refuses any table
containing row-identifier columns (``hadm_id``, ``subject_id``, ``day_index``).

Produces four tables as both ``.csv`` and ``.md`` (plus a combined ``report_tables.md``):

1. ``table1_auroc``: pooled AUROC (+ 95% CI) and AUPRC by condition and budget on primary
   (``NOT cx_72h``) and all rows, with optional prompt-token / truncation diagnostics.
2. ``table2_paired_vs_no_memory``: pooled paired AUROC difference vs ``no_memory`` with
   95% cluster-bootstrap intervals and ``p(diff > 0)`` on primary and all rows.
3. ``table3_by_day_group``: AUROC (+ 95% CI) and paired difference vs ``no_memory`` across
   hospital day groups (``2-3``, ``4-7``, ``8-14``, ``15+``) on primary and all rows.
4. ``table4_memory_write_cost``: per-product Phase A write cost and quality (LLM calls/day,
   prompt & completion tokens/day, share of empty/no-edit days, memory tokens/scored day,
   grounding, failure rate, and Check B violations).

CLI::

    python -m memstudy.report_tables \\
        --eval-dir results/s0-llama31-8b-v2 \\
        --status mem0=memories/mem0/status.json \\
        --status letta=memories/letta/status.json \\
        --status cognee=memories/cognee/status.json \\
        --out results/s0-llama31-8b-v2/report_tables
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluate import ID_COLUMNS

__all__ = [
    "CONDITION_ORDER",
    "DAY_GROUPS",
    "build_report_tables",
    "dataframe_to_markdown",
    "main",
    "table_auroc",
    "table_by_day_group",
    "table_memory_write_cost",
    "table_paired_vs_ref",
]

CONDITION_ORDER: tuple[str, ...] = (
    "no_memory",
    "full_history",
    "recent_window",
    "retrieval",
    "mem0",
    "letta",
    "cognee",
    "xgb_current",
    "xgb_history",
    "lr_current",
    "lr_history",
)
DAY_GROUPS: tuple[str, ...] = ("2-3", "4-7", "8-14", "15+")
_KEY_COLS = ["condition", "variant", "budget"]


def _guard_no_ids(df: pd.DataFrame | None, label: str) -> None:
    if df is None:
        return
    leaked = ID_COLUMNS & set(df.columns)
    if leaked:
        raise ValueError(f"{label} contains forbidden id columns {sorted(leaked)}")


def _condition_rank(cond: str) -> tuple[int, str]:
    try:
        return (CONDITION_ORDER.index(cond), cond)
    except ValueError:
        return (len(CONDITION_ORDER), cond)


def _sort_keys(df: pd.DataFrame, leading: Sequence[str] = ()) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_cond_ord"] = [ _condition_rank(str(c))[0] for c in out["condition"] ]
    by = list(leading) + ["_cond_ord", "condition", "variant", "budget"]
    out = out.sort_values(by, kind="mergesort").drop(columns=["_cond_ord"]).reset_index(drop=True)
    return out


def _fmt_budget(budget: Any) -> str:
    try:
        b = int(budget)
    except (TypeError, ValueError):
        return str(budget)
    if b < 0:
        return "unbounded"
    if b >= 1000 and b % 1000 == 0:
        return f"{b // 1000}K"
    return str(b)


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt_float(val: Any, digits: int = 3, signed: bool = False) -> str:
    if not _is_finite(val):
        return "—"
    v = float(val)
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _fmt_int(val: Any) -> str:
    if not _is_finite(val):
        return "—"
    return f"{int(round(float(val))):,}"


def _fmt_pct(val: Any, digits: int = 1) -> str:
    if not _is_finite(val):
        return "—"
    return f"{100.0 * float(val):.{digits}f}%"


def _fmt_ci(est: Any, lo: Any, hi: Any, *, digits: int = 3, signed: bool = False) -> str:
    if not _is_finite(est):
        return "—"
    e = _fmt_float(est, digits=digits, signed=signed)
    if _is_finite(lo) and _is_finite(hi):
        l = _fmt_float(lo, digits=digits, signed=signed)
        h = _fmt_float(hi, digits=digits, signed=signed)
        return f"{e} ({l} to {h})"
    return e


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-Flavored Markdown pipe table (no external deps)."""
    if df.empty:
        headers = list(df.columns)
        if not headers:
            return "_No rows._\n"
        sep = ["---"] * len(headers)
        return "| " + " | ".join(headers) + " |\n| " + " | ".join(sep) + " |\n"

    cols = [str(c) for c in df.columns]
    rows_str: list[list[str]] = []
    for _, row in df.iterrows():
        cells: list[str] = []
        for c in df.columns:
            val = row[c]
            if isinstance(val, (float, np.floating)):
                s = "—" if not math.isfinite(float(val)) else f"{float(val):.4g}"
            elif val is None or (isinstance(val, (float, np.floating)) and math.isnan(val)):
                s = "—"
            elif pd.isna(val):
                s = "—"
            else:
                s = str(val).replace("|", "\\|").replace("\n", " ")
            cells.append(s)
        rows_str.append(cells)

    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows_str:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def _normalise_subset_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "subset" not in out.columns:
        out["subset"] = "all"
    out["subset"] = out["subset"].astype(str)
    out["condition"] = out["condition"].astype(str)
    out["variant"] = out["variant"].astype(str)
    out["budget"] = out["budget"].astype(int)
    return out


# ---------------------------------------------------------------------------
# Table 1: Pooled AUROC by condition & budget (primary and all rows)
# ---------------------------------------------------------------------------


def table_auroc(
    metrics: pd.DataFrame,
    diagnostics: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(csv_df, markdown_df)`` for Table 1: AUROC by condition and budget."""
    _guard_no_ids(metrics, "metrics")
    _guard_no_ids(diagnostics, "diagnostics")
    m = _normalise_subset_col(metrics)
    pooled = m.loc[m["group"] == "all"].copy()
    keys = _sort_keys(pooled[_KEY_COLS].drop_duplicates())

    def _sub_frame(subset: str, prefix: str) -> pd.DataFrame:
        sub = pooled.loc[pooled["subset"] == subset, _KEY_COLS + [
            "n_rows", "n_pos", "auroc", "auroc_lo", "auroc_hi", "auprc"
        ]].copy()
        sub = sub.rename(
            columns={
                "n_rows": f"{prefix}_n_rows",
                "n_pos": f"{prefix}_n_pos",
                "auroc": f"{prefix}_auroc",
                "auroc_lo": f"{prefix}_auroc_lo",
                "auroc_hi": f"{prefix}_auroc_hi",
                "auprc": f"{prefix}_auprc",
            }
        )
        return sub

    out = keys.merge(_sub_frame("primary", "primary"), on=_KEY_COLS, how="left")
    out = out.merge(_sub_frame("all", "all"), on=_KEY_COLS, how="left")

    if diagnostics is not None and len(diagnostics):
        d = _normalise_subset_col(diagnostics)
        d_sub = d.loc[d["subset"] == "primary"] if (d["subset"] == "primary").any() else d.loc[d["subset"] == "all"]
        diag_cols = [c for c in ("prompt_tokens_median", "share_truncated") if c in d_sub.columns]
        if diag_cols:
            out = out.merge(d_sub[_KEY_COLS + diag_cols].drop_duplicates(_KEY_COLS), on=_KEY_COLS, how="left")

    out = _sort_keys(out)

    md_rows: list[dict[str, str]] = []
    for _, r in out.iterrows():
        row_md: dict[str, str] = {
            "Condition": str(r["condition"]),
            "Variant": str(r["variant"]),
            "Budget": _fmt_budget(r["budget"]),
            "Primary N (pos)": (
                f"{_fmt_int(r['primary_n_rows'])} ({_fmt_int(r['primary_n_pos'])})"
                if _is_finite(r["primary_n_rows"]) else "—"
            ),
            "Primary AUROC (95% CI)": _fmt_ci(r["primary_auroc"], r["primary_auroc_lo"], r["primary_auroc_hi"]),
            "Primary AUPRC": _fmt_float(r["primary_auprc"]),
            "All N (pos)": (
                f"{_fmt_int(r['all_n_rows'])} ({_fmt_int(r['all_n_pos'])})"
                if _is_finite(r["all_n_rows"]) else "—"
            ),
            "All AUROC (95% CI)": _fmt_ci(r["all_auroc"], r["all_auroc_lo"], r["all_auroc_hi"]),
            "All AUPRC": _fmt_float(r["all_auprc"]),
        }
        if "prompt_tokens_median" in out.columns:
            row_md["Prompt tok (med)"] = _fmt_int(r["prompt_tokens_median"])
        if "share_truncated" in out.columns:
            row_md["Truncated"] = _fmt_pct(r["share_truncated"])
        md_rows.append(row_md)

    return out, pd.DataFrame(md_rows)


# ---------------------------------------------------------------------------
# Table 2: Pooled paired difference vs no_memory with 95% CI
# ---------------------------------------------------------------------------


def table_paired_vs_ref(
    paired: pd.DataFrame,
    *,
    ref_condition: str = "no_memory",
    ref_variant: str = "both",
    ref_budget: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(csv_df, markdown_df)`` for Table 2: paired Δ AUROC vs reference."""
    _guard_no_ids(paired, "paired")
    p = _normalise_subset_col(paired)
    pooled = p.loc[
        (p["group"] == "all")
        & (p["ref_condition"].astype(str) == str(ref_condition))
        & (p["ref_variant"].astype(str) == str(ref_variant))
        & (p["ref_budget"].astype(int) == int(ref_budget))
    ].copy()
    keys = _sort_keys(pooled[_KEY_COLS].drop_duplicates())

    def _sub_frame(subset: str, prefix: str) -> pd.DataFrame:
        sub = pooled.loc[pooled["subset"] == subset, _KEY_COLS + [
            "n_rows", "n_pos", "auroc", "auroc_ref", "diff", "diff_lo", "diff_hi", "share_boot_gt0"
        ]].copy()
        sub = sub.rename(
            columns={
                "n_rows": f"{prefix}_n_rows",
                "n_pos": f"{prefix}_n_pos",
                "auroc": f"{prefix}_auroc",
                "auroc_ref": f"{prefix}_auroc_ref",
                "diff": f"{prefix}_diff",
                "diff_lo": f"{prefix}_diff_lo",
                "diff_hi": f"{prefix}_diff_hi",
                "share_boot_gt0": f"{prefix}_share_boot_gt0",
            }
        )
        return sub

    out = keys.merge(_sub_frame("primary", "primary"), on=_KEY_COLS, how="left")
    out = out.merge(_sub_frame("all", "all"), on=_KEY_COLS, how="left")
    out = _sort_keys(out)

    md_rows: list[dict[str, str]] = []
    for _, r in out.iterrows():
        md_rows.append(
            {
                "Condition": str(r["condition"]),
                "Variant": str(r["variant"]),
                "Budget": _fmt_budget(r["budget"]),
                "Primary N": _fmt_int(r["primary_n_rows"]),
                "Primary Δ AUROC (95% CI)": _fmt_ci(
                    r["primary_diff"], r["primary_diff_lo"], r["primary_diff_hi"], signed=True
                ),
                "Primary P(Δ>0)": _fmt_float(r["primary_share_boot_gt0"], digits=3),
                "All N": _fmt_int(r["all_n_rows"]),
                "All Δ AUROC (95% CI)": _fmt_ci(
                    r["all_diff"], r["all_diff_lo"], r["all_diff_hi"], signed=True
                ),
                "All P(Δ>0)": _fmt_float(r["all_share_boot_gt0"], digits=3),
            }
        )
    return out, pd.DataFrame(md_rows)


# ---------------------------------------------------------------------------
# Table 3: AUROC (and paired Δ vs no_memory) by hospital day group
# ---------------------------------------------------------------------------


def table_by_day_group(
    metrics: pd.DataFrame,
    paired: pd.DataFrame | None = None,
    *,
    ref_condition: str = "no_memory",
    ref_variant: str = "both",
    ref_budget: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(csv_df, markdown_df)`` for Table 3: AUROC by hospital day group."""
    _guard_no_ids(metrics, "metrics")
    _guard_no_ids(paired, "paired")
    m = _normalise_subset_col(metrics)
    g_df = m.loc[m["group"].isin(DAY_GROUPS)].copy()

    p_ref: pd.DataFrame | None = None
    if paired is not None and len(paired):
        p = _normalise_subset_col(paired)
        p_ref = p.loc[
            p["group"].isin(DAY_GROUPS)
            & (p["ref_condition"].astype(str) == str(ref_condition))
            & (p["ref_variant"].astype(str) == str(ref_variant))
            & (p["ref_budget"].astype(int) == int(ref_budget))
        ].copy()

    subsets = [s for s in ("primary", "all") if (g_df["subset"] == s).any()]
    if not subsets:
        subsets = sorted(g_df["subset"].unique().tolist())

    csv_rows: list[dict[str, Any]] = []
    md_rows: list[dict[str, str]] = []

    for subset in subsets:
        sub_m = g_df.loc[g_df["subset"] == subset]
        keys = _sort_keys(sub_m[_KEY_COLS].drop_duplicates())
        for _, k in keys.iterrows():
            c, v, b = str(k["condition"]), str(k["variant"]), int(k["budget"])
            rec_csv: dict[str, Any] = {"subset": subset, "condition": c, "variant": v, "budget": b}
            rec_md: dict[str, str] = {
                "Subset": subset,
                "Condition": c,
                "Variant": v,
                "Budget": _fmt_budget(b),
            }
            km = sub_m[
                (sub_m["condition"] == c) & (sub_m["variant"] == v) & (sub_m["budget"] == b)
            ].set_index("group")
            kp = None
            if p_ref is not None:
                kp_sub = p_ref[
                    (p_ref["subset"] == subset)
                    & (p_ref["condition"] == c)
                    & (p_ref["variant"] == v)
                    & (p_ref["budget"] == b)
                ]
                if len(kp_sub):
                    kp = kp_sub.set_index("group")

            for g in DAY_GROUPS:
                col_slug = g.replace("-", "_").replace("+", "plus")
                if g in km.index:
                    row_g = km.loc[g]
                    rec_csv[f"d{col_slug}_n_rows"] = int(row_g["n_rows"])
                    rec_csv[f"d{col_slug}_n_pos"] = int(row_g["n_pos"])
                    rec_csv[f"d{col_slug}_auroc"] = float(row_g["auroc"])
                    rec_csv[f"d{col_slug}_auroc_lo"] = float(row_g["auroc_lo"])
                    rec_csv[f"d{col_slug}_auroc_hi"] = float(row_g["auroc_hi"])
                    cell = _fmt_ci(row_g["auroc"], row_g["auroc_lo"], row_g["auroc_hi"])
                else:
                    rec_csv[f"d{col_slug}_n_rows"] = np.nan
                    rec_csv[f"d{col_slug}_n_pos"] = np.nan
                    rec_csv[f"d{col_slug}_auroc"] = np.nan
                    rec_csv[f"d{col_slug}_auroc_lo"] = np.nan
                    rec_csv[f"d{col_slug}_auroc_hi"] = np.nan
                    cell = "—"

                if kp is not None and g in kp.index:
                    rp = kp.loc[g]
                    rec_csv[f"d{col_slug}_diff"] = float(rp["diff"])
                    rec_csv[f"d{col_slug}_diff_lo"] = float(rp["diff_lo"])
                    rec_csv[f"d{col_slug}_diff_hi"] = float(rp["diff_hi"])
                    if _is_finite(rp["diff"]):
                        cell = f"{cell} [Δ{_fmt_float(rp['diff'], digits=3, signed=True)}]"
                else:
                    rec_csv[f"d{col_slug}_diff"] = np.nan
                    rec_csv[f"d{col_slug}_diff_lo"] = np.nan
                    rec_csv[f"d{col_slug}_diff_hi"] = np.nan
                rec_md[f"Days {g}"] = cell

            csv_rows.append(rec_csv)
            md_rows.append(rec_md)

    return pd.DataFrame(csv_rows), pd.DataFrame(md_rows)


# ---------------------------------------------------------------------------
# Table 4: Memory write cost and quality per product (from status.json)
# ---------------------------------------------------------------------------


def _first_finite(*vals: Any) -> float:
    for v in vals:
        if _is_finite(v):
            return float(v)
    return float("nan")


def _extract_product_cost_row(product: str, status: Mapping[str, Any]) -> dict[str, Any]:
    q = status.get("quality") if isinstance(status.get("quality"), Mapping) else {}
    ea = (
        q.get("event_audit")
        if isinstance(q.get("event_audit"), Mapping)
        else (status.get("event_audit") if isinstance(status.get("event_audit"), Mapping) else {})
    )

    days_now = _first_finite(status.get("days_added_now"), status.get("days_sent_now"))
    days_total = _first_finite(ea.get("adds_logged"), q.get("adds_total"), days_now)

    ptok_now = status.get("prompt_tokens_now")
    ctok_now = status.get("completion_tokens_now")
    ptok_per_day_fallback = (
        float(ptok_now) / days_now if _is_finite(ptok_now) and _is_finite(days_now) and days_now > 0 else float("nan")
    )
    ctok_per_day_fallback = (
        float(ctok_now) / days_now if _is_finite(ctok_now) and _is_finite(days_now) and days_now > 0 else float("nan")
    )

    adm_done_sum = (
        (status.get("admissions_done_before") or 0) + (status.get("admissions_done_now") or 0)
        if ("admissions_done_before" in status or "admissions_done_now" in status) else None
    )

    return {
        "product": str(product),
        "admissions_processed": _first_finite(ea.get("admissions_processed"), adm_done_sum),
        "scored_rows": _first_finite(q.get("n_scored_rows"), status.get("scored_rows_now")),
        "days_added": days_total,
        "llm_calls_per_day": _first_finite(q.get("llm_calls_per_day_added"), status.get("calls_per_day")),
        "prompt_tokens_per_day": _first_finite(
            q.get("prompt_tokens_per_day"), status.get("prompt_tokens_per_day"), ptok_per_day_fallback
        ),
        "completion_tokens_per_day": _first_finite(
            q.get("completion_tokens_per_day"), status.get("completion_tokens_per_day"), ctok_per_day_fallback
        ),
        "share_empty_days": _first_finite(q.get("share_empty_adds"), status.get("share_empty_adds")),
        "share_empty_scored_rows": _first_finite(q.get("share_empty_memory")),
        "memory_tokens_median": _first_finite(q.get("tokens_per_row_median")),
        "memory_tokens_mean": _first_finite(q.get("tokens_per_row_mean")),
        "memory_tokens_p90": _first_finite(q.get("tokens_per_row_p90")),
        "grounding_mean": _first_finite(q.get("grounding_mean")),
        "grounding_p10": _first_finite(q.get("grounding_p10")),
        "failure_rate": _first_finite(q.get("failure_rate_per_call"), status.get("failure_rate")),
        "check_b_violations": _first_finite(ea.get("violations")),
    }


def table_memory_write_cost(
    memory_statuses: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(csv_df, markdown_df)`` for Table 4: Phase A memory write cost per product."""
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(memory_statuses, Mapping):
        for k, v in memory_statuses.items():
            items.append((str(k), v))
    else:
        for idx, v in enumerate(memory_statuses):
            items.append((str(v.get("system") or f"product_{idx + 1}"), v))

    items.sort(key=lambda kv: _condition_rank(kv[0]))
    rows = [_extract_product_cost_row(name, st) for name, st in items]
    out = pd.DataFrame(rows)

    md_rows: list[dict[str, str]] = []
    for _, r in out.iterrows():
        md_rows.append(
            {
                "Product": str(r["product"]),
                "Adm": _fmt_int(r["admissions_processed"]),
                "Days": _fmt_int(r["days_added"]),
                "Calls/day": _fmt_float(r["llm_calls_per_day"], digits=2),
                "Prompt tok/day": _fmt_int(r["prompt_tokens_per_day"]),
                "Comp tok/day": _fmt_int(r["completion_tokens_per_day"]),
                "Empty days": _fmt_pct(r["share_empty_days"]),
                "Empty rows": _fmt_pct(r["share_empty_scored_rows"]),
                "Mem tok/day (med / mean / p90)": (
                    f"{_fmt_int(r['memory_tokens_median'])} / "
                    f"{_fmt_int(r['memory_tokens_mean'])} / "
                    f"{_fmt_int(r['memory_tokens_p90'])}"
                ),
                "Grounding (mean / p10)": (
                    f"{_fmt_float(r['grounding_mean'], digits=3)} / "
                    f"{_fmt_float(r['grounding_p10'], digits=3)}"
                ),
                "Fail rate": _fmt_pct(r["failure_rate"], digits=2),
                "Check B viol": _fmt_int(r["check_b_violations"]),
            }
        )
    return out, pd.DataFrame(md_rows)


# ---------------------------------------------------------------------------
# Unified builder + CLI
# ---------------------------------------------------------------------------


def build_report_tables(
    metrics: pd.DataFrame,
    paired: pd.DataFrame,
    diagnostics: pd.DataFrame | None = None,
    memory_statuses: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None = None,
    *,
    out_dir: str | Path | None = None,
    ref_condition: str = "no_memory",
    ref_variant: str = "both",
    ref_budget: int = -1,
) -> dict[str, pd.DataFrame]:
    """Build all report tables from aggregate evaluation & memory status inputs.

    When ``out_dir`` is given, writes each table as ``<name>.csv`` and ``<name>.md``,
    plus a combined ``report_tables.md`` containing all tables.
    """
    t1_csv, t1_md = table_auroc(metrics, diagnostics)
    t2_csv, t2_md = table_paired_vs_ref(
        paired, ref_condition=ref_condition, ref_variant=ref_variant, ref_budget=ref_budget
    )
    t3_csv, t3_md = table_by_day_group(
        metrics, paired, ref_condition=ref_condition, ref_variant=ref_variant, ref_budget=ref_budget
    )

    tables_csv: dict[str, pd.DataFrame] = {
        "table1_auroc": t1_csv,
        "table2_paired_vs_no_memory": t2_csv,
        "table3_by_day_group": t3_csv,
    }
    tables_md: dict[str, tuple[str, pd.DataFrame]] = {
        "table1_auroc": ("Table 1. Pooled AUROC and AUPRC by Condition and Budget", t1_md),
        "table2_paired_vs_no_memory": (
            f"Table 2. Paired AUROC Difference vs {ref_condition} (95% Cluster-Bootstrap CI)",
            t2_md,
        ),
        "table3_by_day_group": ("Table 3. AUROC (and Δ vs Reference) by Hospital Day Group", t3_md),
    }

    if memory_statuses:
        t4_csv, t4_md = table_memory_write_cost(memory_statuses)
        tables_csv["table4_memory_write_cost"] = t4_csv
        tables_md["table4_memory_write_cost"] = (
            "Table 4. Memory Write Cost and Quality per Product",
            t4_md,
        )

    for name, df in tables_csv.items():
        _guard_no_ids(df, name)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        combined_sections: list[str] = []
        for name, df_csv in tables_csv.items():
            df_csv.to_csv(out / f"{name}.csv", index=False)
            title, df_md = tables_md[name]
            md_text = f"## {title}\n\n{dataframe_to_markdown(df_md)}"
            (out / f"{name}.md").write_text(md_text, encoding="utf-8")
            combined_sections.append(md_text)
        (out / "report_tables.md").write_text("\n".join(combined_sections), encoding="utf-8")

    return tables_csv


def _parse_status_specs(specs: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
            name = name.strip()
        else:
            name, path_s = "", spec
        data = json.loads(Path(path_s.strip()).read_text(encoding="utf-8"))
        if not name:
            name = str(data.get("system") or Path(path_s).parent.name)
        out[name] = data
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m memstudy.report_tables",
        description="Write CSV and Markdown report tables from aggregate evaluation outputs.",
    )
    ap.add_argument("--eval-dir", required=True, help="dir with metrics.csv, paired.csv, [diagnostics.csv]")
    ap.add_argument(
        "--status",
        action="append",
        default=[],
        help="memory product status.json as 'name=path' or 'path' (repeatable)",
    )
    ap.add_argument("--out", required=True, help="output directory for CSV and Markdown tables")
    ap.add_argument("--ref-condition", default="no_memory")
    ap.add_argument("--ref-variant", default="both")
    ap.add_argument("--ref-budget", type=int, default=-1)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_dir = Path(args.eval_dir)
    metrics = pd.read_csv(eval_dir / "metrics.csv")
    paired = pd.read_csv(eval_dir / "paired.csv")
    diag_path = eval_dir / "diagnostics.csv"
    diagnostics = pd.read_csv(diag_path) if diag_path.is_file() else None
    statuses = _parse_status_specs(args.status) if args.status else None

    tables = build_report_tables(
        metrics,
        paired,
        diagnostics,
        statuses,
        out_dir=args.out,
        ref_condition=args.ref_condition,
        ref_variant=args.ref_variant,
        ref_budget=args.ref_budget,
    )
    print(f"[report_tables] wrote {len(tables)} tables (CSV + Markdown) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
