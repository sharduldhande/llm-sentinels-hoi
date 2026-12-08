"""Shared mechanical leak, order-audit, and aggregate quality checks (Checks A, B, E).

Imported by all three Phase A memory writers (Mem0, Letta, cognee) and their pytest suites
so every product is verified by the exact same mechanical checks:

- **Check A** (:func:`check_synthetic_leaks`, :func:`check_concurrency_equivalence`):
  runs on synthetic patients with a copy-through stub LLM so ``SYNTH-<hadm_id>-D<day>``
  markers survive into saved memories, asserting zero same-day/future markers, zero
  cross-admission markers, complete scored-day coverage, day-2 purity, and serial vs
  concurrent equivalence.
- **Check B** (:class:`EventLog`, :func:`audit_event_log`, :func:`audit_store_event_logs`):
  per-admission event log ``(hadm_id, seq, action in {'add','snapshot'}, day_index)`` audited
  after real and synthetic runs; reports aggregate counts only and requires zero violations of
  "snapshot for day n happens after add of day n-1 and before add of day n".
- **Check E** (:func:`grounding_score`, :func:`summarize_memory_quality`):
  aggregate-only quality metrics without reading or printing patient text (empty-memory share,
  items/row & tokens/row mean/median/p90, LLM calls & failure rate, content-word grounding
  score mean & p10 against days 1..n-1).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .memory_io import (
    EVENT_COLUMNS,
    STATS_COLUMNS,
    load_event_logs,
    load_saved_memories,
    load_saved_stats,
)
from .render import Admission
from .tokens import TokenCounter

SYNTH_MARKER_RE = re.compile(r"SYNTH-(\d+)-D(\d+)")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "been",
    "have", "has", "had", "not", "but", "they", "their", "them", "its", "into", "onto",
    "over", "under", "about", "after", "before", "during", "between", "through", "such",
    "also", "than", "then", "when", "where", "which", "while", "who", "will", "would",
    "could", "should", "can", "may", "might", "must", "shall", "very", "more", "most",
    "some", "any", "all", "each", "other", "both", "few", "many", "there", "here", "these",
    "those", "only", "same", "just", "per", "via", "due", "using", "used", "being", "none",
    "patient", "hospital", "day", "note", "notes", "recorded", "shown",
})


# ---------------------------------------------------------------------------
# Check B: Per-admission event log & mechanical order audit
# ---------------------------------------------------------------------------


class EventLog:
    """Append-only per-admission event log for Check B order verification."""

    def __init__(self, hadm_id: int) -> None:
        self.hadm_id = int(hadm_id)
        self._rows: list[dict[str, Any]] = []

    def record(self, action: str, day_index: int) -> None:
        if action not in ("add", "snapshot"):
            raise ValueError(f"action must be 'add' or 'snapshot', got {action!r}")
        d = int(day_index)
        if d < 1:
            raise ValueError(f"day_index must be >= 1, got {d}")
        self._rows.append({
            "hadm_id": self.hadm_id,
            "seq": len(self._rows),
            "action": action,
            "day_index": d,
        })

    def to_dataframe(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame({
                "hadm_id": pd.Series(dtype="int64"),
                "seq": pd.Series(dtype="int64"),
                "action": pd.Series(dtype="object"),
                "day_index": pd.Series(dtype="int64"),
            })
        return pd.DataFrame(self._rows, columns=EVENT_COLUMNS)


def audit_event_log(events_df: pd.DataFrame) -> dict[str, int]:
    """Verify Check B ordering across all admissions in ``events_df`` (aggregates only).

    Rule checked per admission (ordered by ``seq``):
    - Every ``add`` is strictly sequential starting at day 1 (no duplicates or skipped days).
    - Every ``snapshot`` for day ``n`` happens AFTER ``add`` of day ``n - 1`` (for ``n >= 2``)
      and BEFORE ``add`` of day ``n`` (or any day ``>= n``).
    """
    if events_df is None or events_df.empty:
        return {
            "admissions_processed": 0,
            "adds_logged": 0,
            "snapshots_taken": 0,
            "violations": 0,
            "violation_missing_prior_add": 0,
            "violation_snapshot_after_same_or_future_add": 0,
            "violation_out_of_order_add": 0,
            "violation_duplicate_add": 0,
        }

    missing = set(EVENT_COLUMNS) - set(events_df.columns)
    if missing:
        raise ValueError(f"events_df missing columns: {sorted(missing)}")

    df = events_df[EVENT_COLUMNS].copy()
    df["hadm_id"] = df["hadm_id"].astype(int)
    df["seq"] = df["seq"].astype(int)
    df["day_index"] = df["day_index"].astype(int)
    df = df.sort_values(["hadm_id", "seq"], kind="mergesort")

    admissions = 0
    adds = 0
    snapshots = 0
    v_missing_prior = 0
    v_snap_after = 0
    v_ooo_add = 0
    v_dup_add = 0

    for _, grp in df.groupby("hadm_id", sort=False):
        admissions += 1
        added: set[int] = set()
        max_added = 0
        for row in grp.itertuples(index=False):
            act = str(row.action)
            d = int(row.day_index)
            if act == "add":
                adds += 1
                if d in added:
                    v_dup_add += 1
                elif d != max_added + 1:
                    v_ooo_add += 1
                added.add(d)
                if d > max_added:
                    max_added = d
            elif act == "snapshot":
                snapshots += 1
                if d >= 2 and (d - 1) not in added:
                    v_missing_prior += 1
                if max_added >= d:
                    v_snap_after += 1
            else:
                v_ooo_add += 1

    total_v = v_missing_prior + v_snap_after + v_ooo_add + v_dup_add
    return {
        "admissions_processed": int(admissions),
        "adds_logged": int(adds),
        "snapshots_taken": int(snapshots),
        "violations": int(total_v),
        "violation_missing_prior_add": int(v_missing_prior),
        "violation_snapshot_after_same_or_future_add": int(v_snap_after),
        "violation_out_of_order_add": int(v_ooo_add),
        "violation_duplicate_add": int(v_dup_add),
    }


def audit_store_event_logs(memory_dir: str, system: str) -> dict[str, int]:
    """Load persisted per-admission event logs from ``memory_dir/<system>/events/`` and audit."""
    return audit_event_log(load_event_logs(memory_dir, system))


# ---------------------------------------------------------------------------
# Check A: Synthetic leak & concurrency equivalence checks
# ---------------------------------------------------------------------------


def check_synthetic_leaks(
    memory_dir: str,
    system: str,
    scored_rows: pd.DataFrame,
    *,
    admissions: dict[int, Admission] | None = None,
    require_nonempty_on_day2plus: bool = True,
) -> dict[str, int]:
    """Run Check A mechanical leak assertions on synthetic patients.

    Asserts:
    1. No ``SYNTH-<h>-D<d>`` marker with ``d >= n`` appears in any saved memory for ``(hadm_id, n)``.
    2. No marker belonging to another admission (``h != hadm_id``) appears.
    3. Every scored row with ``n >= 2`` has a stats row (and non-empty memories when
       ``require_nonempty_on_day2plus=True``), and day-2 rows contain ONLY day-1 material
       (and must carry day-1's ``SYNTH-`` marker whenever day 1 had notes).
    4. Check B event-log audit has zero violations.
    """
    loaded = load_saved_memories(memory_dir, system)
    stats_df = load_saved_stats(memory_dir, system)
    audit = audit_store_event_logs(memory_dir, system)

    assert audit["violations"] == 0, f"Check B event-log violations: {audit}"

    expected_keys = {
        (int(h), int(d))
        for h, d in zip(scored_rows["hadm_id"], scored_rows["day_index"])
        if int(d) >= 2
    }
    stats_keys = (
        {(int(h), int(d)) for h, d in zip(stats_df["hadm_id"], stats_df["day_index"])}
        if len(stats_df) else set()
    )
    missing_stats = expected_keys - stats_keys
    assert not missing_stats, f"Check A: missing stats for {len(missing_stats)} scored day>=2 rows"

    rows_checked = 0
    items_checked = 0
    markers_checked = 0
    day2_rows_checked = 0
    day2_with_d1_marker = 0

    for (h, n) in sorted(expected_keys):
        rows_checked += 1
        texts = loaded.get((h, n), [])
        if require_nonempty_on_day2plus:
            assert len(texts) > 0, f"Check A: empty saved memory on scored day>=2 row ({h}, {n})"
        row_days: set[int] = set()
        for txt in texts:
            items_checked += 1
            for mh_s, md_s in SYNTH_MARKER_RE.findall(txt):
                markers_checked += 1
                mh, md = int(mh_s), int(md_s)
                assert mh == h, f"Check A cross-admission leak: marker hadm {mh} inside hadm {h} day {n}"
                assert md < n, f"Check A future/same-day leak: marker day {md} on scored day {n}"
                row_days.add(md)
        if n == 2:
            day2_rows_checked += 1
            assert row_days <= {1}, f"Check A day-2 purity failed: found days {sorted(row_days)}"
            if 1 in row_days:
                day2_with_d1_marker += 1
            elif require_nonempty_on_day2plus and admissions is not None and h in admissions:
                d1_text = admissions[h].block(1).render("both")
                if SYNTH_MARKER_RE.search(d1_text):
                    raise AssertionError(
                        f"Check A day-2 row ({h}, 2) missing day-1 marker despite day-1 note"
                    )

    # Also verify no stray saved items exist outside expected keys with leaks.
    for (h, n), texts in loaded.items():
        for txt in texts:
            for mh_s, md_s in SYNTH_MARKER_RE.findall(txt):
                assert int(mh_s) == h, f"Check A cross-admission leak on ({h}, {n})"
                assert int(md_s) < n, f"Check A future/same-day leak on ({h}, {n})"

    return {
        "rows_checked": rows_checked,
        "items_checked": items_checked,
        "markers_checked": markers_checked,
        "day2_rows_checked": day2_rows_checked,
        "day2_with_d1_marker": day2_with_d1_marker,
        "event_violations": audit["violations"],
    }


def check_concurrency_equivalence(
    dir_serial: str,
    dir_concurrent: str,
    system: str,
    *,
    strict_order: bool = False,
) -> None:
    """Assert concurrent execution produces the same saved memory rows as serial execution.

    Verifies exact key parity and identical saved memory sets per ``(hadm_id, day_index)``
    (and exact rank order when ``strict_order=True``).
    """
    serial = load_saved_memories(dir_serial, system)
    conc = load_saved_memories(dir_concurrent, system)
    assert set(serial.keys()) == set(conc.keys()), (
        f"Check A concurrency key mismatch: serial={len(serial)} concurrent={len(conc)}"
    )
    for k in serial:
        if strict_order:
            assert serial[k] == conc[k], f"Check A concurrency rank-order mismatch on {k}"
        else:
            assert sorted(serial[k]) == sorted(conc[k]), f"Check A concurrency item-set mismatch on {k}"


# ---------------------------------------------------------------------------
# Check E: Aggregate quality & grounding score (no text or IDs printed)
# ---------------------------------------------------------------------------


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


def grounding_score(memory_texts: list[str], source_texts: list[str]) -> float:
    """Share of content words in ``memory_texts`` that occur in ``source_texts``.

    Returns ``nan`` when ``memory_texts`` has no content words.
    """
    mem_words: list[str] = []
    for t in memory_texts:
        mem_words.extend(_content_words(t))
    if not mem_words:
        return float("nan")
    src_vocab: set[str] = set()
    for s in source_texts:
        src_vocab.update(_content_words(s))
    if not src_vocab:
        return 0.0
    hits = sum(1 for w in mem_words if w in src_vocab)
    return float(hits / len(mem_words))


def summarize_memory_quality(
    memory_dir: str,
    system: str,
    admissions: dict[int, Admission],
    scored_rows: pd.DataFrame,
    *,
    tokenizer=None,
) -> dict[str, Any]:
    """Compute Check E aggregate quality metrics + Check B event audit (zero patient text/IDs)."""
    tc = TokenCounter(tokenizer)
    loaded = load_saved_memories(memory_dir, system)
    stats_df = load_saved_stats(memory_dir, system)
    audit = audit_store_event_logs(memory_dir, system)

    keys = [
        (int(h), int(d))
        for h, d in zip(scored_rows["hadm_id"], scored_rows["day_index"])
    ]
    n_rows = len(keys)
    item_counts: list[int] = []
    token_counts: list[int] = []
    groundings: list[float] = []

    # Cache rendered day blocks per (hadm_id, day) to keep grounding fast.
    day_cache: dict[tuple[int, int], str] = {}
    for h, n in keys:
        texts = loaded.get((h, n), [])
        item_counts.append(len(texts))
        joined = "\n".join(texts)
        token_counts.append(tc.count(joined) if joined else 0)
        if texts and h in admissions:
            adm = admissions[h]
            src_texts = [adm.header]
            for d in range(1, n):
                ck = (h, d)
                if ck not in day_cache:
                    day_cache[ck] = adm.block(d).render("both")
                src_texts.append(day_cache[ck])
            g = grounding_score(texts, src_texts)
            if np.isfinite(g):
                groundings.append(g)

    ic = np.asarray(item_counts, dtype=float)
    tk = np.asarray(token_counts, dtype=float)
    gr = np.asarray(groundings, dtype=float)

    llm_calls = int(stats_df["n_llm_calls"].sum()) if len(stats_df) else 0
    failures = int(stats_df["n_failures"].sum()) if len(stats_df) else 0
    prompt_tokens_total = (
        int(stats_df["prompt_tokens"].sum()) if len(stats_df) and "prompt_tokens" in stats_df.columns else 0
    )
    completion_tokens_total = (
        int(stats_df["completion_tokens"].sum())
        if len(stats_df) and "completion_tokens" in stats_df.columns else 0
    )
    days_added = int(audit["adds_logged"])
    adds_total = int(stats_df["n_adds"].sum()) if len(stats_df) and "n_adds" in stats_df.columns else days_added
    empty_adds_total = (
        int(stats_df["n_empty_adds"].sum()) if len(stats_df) and "n_empty_adds" in stats_df.columns else 0
    )
    memories_created_total = (
        int(stats_df["n_memories_created"].sum())
        if len(stats_df) and "n_memories_created" in stats_df.columns else 0
    )

    return {
        "system": system,
        "n_scored_rows": int(n_rows),
        "share_empty_memory": round(float((ic == 0).mean()), 4) if n_rows else float("nan"),
        "items_per_row_mean": round(float(np.mean(ic)), 3) if n_rows else float("nan"),
        "items_per_row_median": round(float(np.median(ic)), 3) if n_rows else float("nan"),
        "items_per_row_p90": round(float(np.percentile(ic, 90)), 3) if n_rows else float("nan"),
        "tokens_per_row_mean": round(float(np.mean(tk)), 2) if n_rows else float("nan"),
        "tokens_per_row_median": round(float(np.median(tk)), 2) if n_rows else float("nan"),
        "tokens_per_row_p90": round(float(np.percentile(tk, 90)), 2) if n_rows else float("nan"),
        "llm_calls_total": llm_calls,
        "llm_calls_per_day_added": round(llm_calls / max(days_added, 1), 3) if days_added else float("nan"),
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "prompt_tokens_per_day": round(prompt_tokens_total / max(days_added, 1), 1) if days_added else float("nan"),
        "completion_tokens_per_day": round(completion_tokens_total / max(days_added, 1), 1) if days_added else float("nan"),
        "adds_total": adds_total,
        "empty_adds_total": empty_adds_total,
        "share_empty_adds": round(empty_adds_total / max(adds_total, 1), 4) if adds_total else float("nan"),
        "memories_created_total": memories_created_total,
        "failures_total": failures,
        "failure_rate_per_call": round(failures / max(llm_calls + n_rows, 1), 4) if n_rows else float("nan"),
        "grounding_mean": round(float(np.mean(gr)), 4) if len(gr) else float("nan"),
        "grounding_p10": round(float(np.percentile(gr, 10)), 4) if len(gr) else float("nan"),
        "grounding_n_rows": int(len(gr)),
        "event_audit": audit,
    }
