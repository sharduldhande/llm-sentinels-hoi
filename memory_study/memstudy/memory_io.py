"""Shared admission selection and saved-memory Parquet I/O for Phase A writers and Phase B scoring.

Both Mem0 (``memstudy.mem0_writer``) and Letta writers import :func:`select_memory_admissions`
so they run on the exact same matched subset of Stage 0 admissions, and write per-admission
Parquet checkpoints under ``<run>/memories/<system>/``:

- ``<system>/items/adm_<hadm_id>.parquet``: columns ``hadm_id, day_index, rank, text``
- ``<system>/stats/adm_<hadm_id>.parquet``: columns ``hadm_id, day_index, n_llm_calls,
  n_failures, seconds, n_items, prompt_tokens, completion_tokens``

Items are always written before stats so a present stats file guarantees the admission's
items checkpoint is complete on disk or in GCS.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd

from .storage import Store

MEMORY_ADMISSION_SALT = "epi-memory-v2-mem"
MEMORY_DIR_ENV = "MS_MEMORY_DIR"

MEMORY_COLUMNS = ["hadm_id", "day_index", "rank", "text"]
STATS_CORE_COLUMNS = [
    "hadm_id",
    "day_index",
    "n_llm_calls",
    "n_failures",
    "seconds",
    "n_items",
]
STATS_COLUMNS = STATS_CORE_COLUMNS + [
    "prompt_tokens",
    "completion_tokens",
    "n_adds",
    "n_empty_adds",
    "n_memories_created",
]
EVENT_COLUMNS = ["hadm_id", "seq", "action", "day_index"]

_ADM_FILE_RE = re.compile(r"(?:^|/)adm_(\d+)\.parquet$")


def _hadm_hash(hadm_id: int, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{int(hadm_id)}".encode("utf-8")).hexdigest()


def select_memory_admissions(
    adm: pd.DataFrame,
    days: pd.DataFrame,
    n_per_class: int = 200,
    salt: str = MEMORY_ADMISSION_SALT,
    max_admissions: int | None = None,
) -> list[int]:
    """Deterministic matched subset of eligible Stage 0 admissions (cases and non-cases).

    Restricts ``adm`` to ``in_stage0 == True`` AND having at least one scored Stage 0 row
    with ``day_index >= 2`` in ``days`` (so admissions with zero scored rows are excluded).
    Ranks eligible admissions within each ``y_adm`` class by SHA-256 of ``f"{salt}:{hadm_id}"``
    (lowest hash first, tie-broken by ``hadm_id``), and takes up to ``n_per_class`` cases
    (``y_adm == 1``) and ``n_per_class`` non-cases (``y_adm == 0``).

    When ``max_admissions`` is given (e.g. ``20`` for a 20-admission trial), keeps a balanced
    half-case / half-non-case prefix (``max_admissions // 2`` cases and the remainder non-cases,
    topping up from the other class only if one class has fewer rows). Returns sorted ``hadm_id``
    integers.
    """
    needed_adm = {"hadm_id", "y_adm", "in_stage0"}
    missing_adm = needed_adm - set(adm.columns)
    if missing_adm:
        raise ValueError(f"adm is missing required columns: {sorted(missing_adm)}")

    needed_days = {"hadm_id", "day_index", "scored", "in_stage0"}
    missing_days = needed_days - set(days.columns)
    if missing_days:
        raise ValueError(f"days is missing required columns: {sorted(missing_days)}")

    elig_mask = (
        days["scored"].fillna(False).astype(bool)
        & days["in_stage0"].fillna(False).astype(bool)
        & (days["day_index"] >= 2)
    )
    eligible_hadms = set(days.loc[elig_mask, "hadm_id"].astype(int).unique())

    s0 = adm.loc[
        adm["in_stage0"].fillna(False).astype(bool) & adm["hadm_id"].astype(int).isin(eligible_hadms),
        ["hadm_id", "y_adm"],
    ].copy()
    s0 = s0.drop_duplicates(subset=["hadm_id"]).reset_index(drop=True)
    if s0.empty:
        return []

    s0["hadm_id"] = s0["hadm_id"].astype(int)
    s0["y_adm"] = s0["y_adm"].astype(int)
    s0["_hash"] = [_hadm_hash(h, salt) for h in s0["hadm_id"]]

    cases = (
        s0.loc[s0["y_adm"] == 1]
        .sort_values(["_hash", "hadm_id"], kind="mergesort")["hadm_id"]
        .tolist()[:n_per_class]
    )
    non_cases = (
        s0.loc[s0["y_adm"] == 0]
        .sort_values(["_hash", "hadm_id"], kind="mergesort")["hadm_id"]
        .tolist()[:n_per_class]
    )

    if max_admissions is not None:
        if max_admissions <= 0:
            return []
        target_pos = min(max_admissions // 2, len(cases))
        target_neg = min(max_admissions - target_pos, len(non_cases))
        # Top up if one class was shorter than its half-quota.
        rem = max_admissions - (target_pos + target_neg)
        if rem > 0 and target_pos < len(cases):
            add = min(rem, len(cases) - target_pos)
            target_pos += add
            rem -= add
        if rem > 0 and target_neg < len(non_cases):
            target_neg += min(rem, len(non_cases) - target_neg)
        chosen = cases[:target_pos] + non_cases[:target_neg]
    else:
        chosen = cases + non_cases

    return sorted(int(h) for h in chosen)


def completed_admissions(store: Store, system: str) -> set[int]:
    """Return ``hadm_id`` values whose per-admission stats checkpoint already exists."""
    done: set[int] = set()
    for rel in store.list(f"{system}/stats"):
        m = _ADM_FILE_RE.search(rel)
        if m:
            done.add(int(m.group(1)))
    return done


def admissions_with_failures(store: Store, system: str) -> set[int]:
    """Return ``hadm_id`` values whose saved per-admission stats have ``n_failures > 0``."""
    failed: set[int] = set()
    for rel in store.list(f"{system}/stats"):
        m = _ADM_FILE_RE.search(rel)
        if not m:
            continue
        df = store.read_parquet(rel, columns=["n_failures"])
        if len(df) and int(df["n_failures"].fillna(0).sum()) > 0:
            failed.add(int(m.group(1)))
    return failed


def write_admission_memories(
    store: Store,
    system: str,
    hadm_id: int,
    items_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    events_df: pd.DataFrame | None = None,
) -> None:
    """Atomically persist one admission's items, event log (optional), and stats (last)."""
    items = (
        items_df[MEMORY_COLUMNS].copy()
        if len(items_df)
        else pd.DataFrame({c: pd.Series(dtype=t) for c, t in (
            ("hadm_id", "int64"), ("day_index", "int64"), ("rank", "int64"), ("text", "object")
        )})
    )
    stats_dtypes = (
        ("hadm_id", "int64"), ("day_index", "int64"), ("n_llm_calls", "int64"),
        ("n_failures", "int64"), ("seconds", "float64"), ("n_items", "int64"),
        ("prompt_tokens", "int64"), ("completion_tokens", "int64"),
        ("n_adds", "int64"), ("n_empty_adds", "int64"), ("n_memories_created", "int64"),
    )
    if len(stats_df):
        stats = stats_df.copy()
        for col, _ in stats_dtypes:
            if col not in stats.columns:
                stats[col] = 0
        extra_cols = [c for c in stats.columns if c not in STATS_COLUMNS]
        stats = stats[STATS_COLUMNS + extra_cols].copy()
    else:
        empty_cols: dict[str, pd.Series] = {c: pd.Series(dtype=t) for c, t in stats_dtypes}
        for col in stats_df.columns:
            if col not in empty_cols:
                empty_cols[col] = pd.Series(dtype="int64")
        stats = pd.DataFrame(empty_cols)
    h = int(hadm_id)
    store.write_parquet(f"{system}/items/adm_{h}.parquet", items)
    if events_df is not None:
        events = (
            events_df[EVENT_COLUMNS].copy()
            if len(events_df)
            else pd.DataFrame({c: pd.Series(dtype=t) for c, t in (
                ("hadm_id", "int64"), ("seq", "int64"), ("action", "object"), ("day_index", "int64")
            )})
        )
        store.write_parquet(f"{system}/events/adm_{h}.parquet", events)
    store.write_parquet(f"{system}/stats/adm_{h}.parquet", stats)


def load_saved_stats(memory_dir: str, system: str) -> pd.DataFrame:
    """Load all persisted per-admission stats rows for ``system``."""
    store = Store(memory_dir)
    files = [p for p in store.list(f"{system}/stats") if p.endswith(".parquet")]
    if not files:
        files = [
            p for p in store.list(system)
            if p.endswith(".parquet") and p.rsplit("/", 1)[-1].startswith("stats")
        ]
    if not files and memory_dir.rstrip("/").endswith(f"/{system}"):
        files = [p for p in store.list("stats") if p.endswith(".parquet")]
        if not files:
            files = [
                p for p in store.list("")
                if p.endswith(".parquet") and p.rsplit("/", 1)[-1].startswith("stats")
            ]
    if not files:
        return pd.DataFrame(columns=STATS_COLUMNS)
    parts = [store.read_parquet(p) for p in files]
    parts = [df for df in parts if len(df)]
    if not parts:
        return pd.DataFrame(columns=STATS_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    for col in STATS_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


def load_saved_memory_bundle(
    memory_dir: str, system: str
) -> tuple[dict[tuple[int, int], list[str]], set[tuple[int, int]]]:
    """Load both ranked memory items AND the set of processed ``(hadm_id, day_index)`` keys.

    A row present in ``processed_keys`` with zero items in ``items_map`` is a legitimate
    empty memory; a row absent from ``processed_keys`` was never written in Phase A and must
    not be silently treated as empty memory.
    """
    items_map = load_saved_memories(memory_dir, system)
    stats_df = load_saved_stats(memory_dir, system)
    processed: set[tuple[int, int]] = set()
    if len(stats_df):
        for h, d in zip(stats_df["hadm_id"], stats_df["day_index"]):
            processed.add((int(h), int(d)))
    return items_map, processed


def load_event_logs(memory_dir: str, system: str) -> pd.DataFrame:
    """Load all persisted per-admission Check B event logs for ``system``."""
    store = Store(memory_dir)
    files = [p for p in store.list(f"{system}/events") if p.endswith(".parquet")]
    if not files:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    parts = [store.read_parquet(p, columns=EVENT_COLUMNS) for p in files]
    parts = [df for df in parts if len(df)]
    if not parts:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def load_saved_memories(memory_dir: str, system: str) -> dict[tuple[int, int], list[str]]:
    """Load saved ranked memory items for ``system`` from ``memory_dir``.

    Accepts ``memory_dir`` pointing to either the ``memories/`` root (reads
    ``<memory_dir>/<system>/items/*.parquet`` or flat ``<memory_dir>/<system>/*.parquet``
    excluding ``stats/``) or directly to ``<memory_dir>`` already ending with ``/<system>``.
    Returns a dict mapping ``(hadm_id, day_index) -> list[str]`` ordered by ascending ``rank``.
    """
    store = Store(memory_dir)
    candidates: list[str] = []
    # Preferred layout: <memory_dir>/<system>/items/*.parquet
    items_files = [p for p in store.list(f"{system}/items") if p.endswith(".parquet")]
    if items_files:
        candidates = items_files
    else:
        # Fallback 1: flat parquet files directly under <memory_dir>/<system>/ (excluding stats)
        sys_files = [
            p for p in store.list(system)
            if p.endswith(".parquet") and "/stats/" not in f"/{p}" and not p.rsplit("/", 1)[-1].startswith("stats")
        ]
        if sys_files:
            candidates = sys_files
        elif memory_dir.rstrip("/").endswith(f"/{system}"):
            # Fallback 2: memory_dir itself is already .../<system>
            root_items = [p for p in store.list("items") if p.endswith(".parquet")]
            candidates = root_items or [
                p for p in store.list("")
                if p.endswith(".parquet") and "/stats/" not in f"/{p}" and not p.rsplit("/", 1)[-1].startswith("stats")
            ]

    if not candidates:
        return {}

    parts = [store.read_parquet(p, columns=MEMORY_COLUMNS) for p in candidates]
    parts = [df for df in parts if len(df)]
    if not parts:
        return {}

    df = pd.concat(parts, ignore_index=True)
    df["hadm_id"] = df["hadm_id"].astype(int)
    df["day_index"] = df["day_index"].astype(int)
    df["rank"] = df["rank"].astype(int)
    df = df.sort_values(["hadm_id", "day_index", "rank"], kind="mergesort")

    out: dict[tuple[int, int], list[str]] = {}
    for (h, d), grp in df.groupby(["hadm_id", "day_index"], sort=False):
        texts = [str(t).strip() for t in grp["text"] if pd.notna(t) and str(t).strip()]
        if texts:
            out[(int(h), int(d))] = texts
    return out
