"""Phase A memory writer for Mem0 (mem0ai==2.2.1).

Runs on a pod alongside a local vLLM OpenAI-compatible server (``http://localhost:8000/v1``).
For each selected admission (200 cases + 200 non-cases from Stage 0 via
:func:`memstudy.memory_io.select_memory_admissions`), feeds rendered hospital days ``1..d-1``
into Mem0's own LLM fact extraction and update pipeline (``infer=True``), and BEFORE adding
day ``d`` queries Mem0 with day ``d``'s rendered block to save a ranked list of memory items.

Privacy & network rules:
- ``MEM0_TELEMETRY=False`` is enforced BEFORE importing ``mem0`` (verified in ``mem0ai==2.2.1``
  to disable both PostHog telemetry and remote GitHub notice fetches).
- spaCy runtime auto-downloads are blocked if ``en_core_web_sm`` is not already installed.
- LLM calls are restricted to a loopback OpenAI-compatible ``--base-url`` (localhost).
- Embeddings use a local ``sentence-transformers`` model loaded once and shared across workers.
- Vector storage uses isolated per-admission in-memory Qdrant (``QdrantClient(":memory:")``)
  and in-memory SQLite (``":memory:"``) with one ``user_id`` per admission.
- Stdout and ``status.json`` record aggregates only; no patient IDs, note text, or memory text.

Example::

    python -m memstudy.mem0_writer \\
        --data gs://YOUR-BUCKET/data/v2 \\
        --out gs://YOUR-BUCKET/runs/s1-mem0-v2 \\
        --base-url http://localhost:8000/v1 \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --max-admissions 20
"""

from __future__ import annotations

import os

# MUST be set before any `mem0` / `torch` / `tokenizers` import:
# - mem0.memory.telemetry reads MEM0_TELEMETRY at import time.
# - Single-threaded CPU BLAS/OpenMP/tokenizers prevents 128-thread oversubscription
#   on container hosts where nproc >> vCPU quota.
os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("POSTHOG_DISABLED", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import concurrent.futures
import importlib.metadata
import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd

from .memory_checks import EventLog, summarize_memory_quality
from .memory_io import (
    EVENT_COLUMNS,
    MEMORY_ADMISSION_SALT,
    MEMORY_COLUMNS,
    STATS_COLUMNS,
    admissions_with_failures,
    completed_admissions,
    select_memory_admissions,
    write_admission_memories,
)
from .render import Admission, build_admissions
from .storage import Store

MEM0_SYSTEM = "mem0"
PINNED_MEM0_VERSION = "2.2.1"

CLINICAL_CUSTOM_INSTRUCTIONS = (
    "Extract concise, self-contained clinical facts from each hospital day relevant to "
    "hospital-onset infection risk: indwelling devices (central venous lines, mechanical "
    "ventilation, urinary catheters) and placement or removal days, systemic antibiotic starts "
    "and continuing courses, fever or hemodynamic vital sign trends, abnormal WBC/lactate/"
    "inflammatory lab trends, cultures drawn (culture results are withheld), invasive or "
    "surgical procedures, wounds, and clinical deterioration or improvement. Include the "
    "hospital day number in each extracted fact. Only state facts supported by the record."
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MEM0_INIT_LOCK = threading.Lock()


def validate_loopback_url(base_url: str) -> str:
    """Ensure ``base_url`` targets localhost/loopback so patient text never leaves the pod."""
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"base_url must use http or https, got {base_url!r}")
    if (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"base_url must point to a loopback host (localhost/127.0.0.1/::1), got {base_url!r}"
        )
    return base_url.rstrip("/")


def _import_mem0():
    """Import ``mem0`` with telemetry verified off and spaCy auto-downloads disabled."""
    os.environ["MEM0_TELEMETRY"] = "False"
    import mem0.memory.main as mem0_main
    import mem0.memory.telemetry as mem0_telemetry
    import mem0.utils.spacy_models as spacy_models

    if mem0_telemetry.MEM0_TELEMETRY or mem0_main.MEM0_TELEMETRY:
        raise RuntimeError(
            "MEM0_TELEMETRY is enabled; MEM0_TELEMETRY=False must be set before importing mem0."
        )

    # Prevent mem0 2.2.1 from running `spacy.cli.download('en_core_web_sm')` at runtime
    # if spacy happens to be installed without the model package.
    try:
        import spacy  # type: ignore

        has_model = bool(spacy.util.is_package("en_core_web_sm"))
    except Exception:
        has_model = False
    if not has_model:
        spacy_models._load_failed_full = True
        spacy_models._load_failed_lemma = True

    from mem0 import Memory
    from mem0.utils.factory import EmbedderFactory
    from qdrant_client import QdrantClient

    return Memory, EmbedderFactory, QdrantClient


def installed_mem0_version() -> str:
    try:
        return importlib.metadata.version("mem0ai")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


class SharedEmbedder:
    """Thread-safe wrapper around a single local embedding model shared across admissions."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.config = inner.config
        self._lock = threading.Lock()

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        with self._lock:
            return self._inner.embed(text, memory_action)

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            if hasattr(self._inner, "embed_batch"):
                return self._inner.embed_batch(texts, memory_action)
            return [self._inner.embed(t, memory_action) for t in texts]


class _SharedBM25Encoder:
    """Thread-safe wrapper around one ``fastembed.SparseTextEmbedding('Qdrant/bm25')`` instance."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[Any]:
        with self._lock:
            return list(self._inner.embed(texts))


def make_bm25_encoder() -> _SharedBM25Encoder | None:
    """Load one shared ``Qdrant/bm25`` sparse encoder if ``fastembed`` is installed."""
    try:
        from fastembed import SparseTextEmbedding
    except ImportError:
        return None
    try:
        return _SharedBM25Encoder(SparseTextEmbedding(model_name="Qdrant/bm25"))
    except Exception:
        return None


def make_hf_embedder(model_name: str, device: str = "cpu", num_threads: int = 1) -> SharedEmbedder:
    """Load one local ``sentence-transformers`` embedder via Mem0's ``HuggingFaceEmbedding``."""
    _import_mem0()
    if device == "cpu" and num_threads > 0:
        try:
            import torch

            torch.set_num_threads(int(num_threads))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except Exception:
            pass
    from mem0.configs.embeddings.base import BaseEmbedderConfig
    from mem0.embeddings.huggingface import HuggingFaceEmbedding

    cfg = BaseEmbedderConfig(model=model_name, model_kwargs={"device": device})
    inner = HuggingFaceEmbedding(cfg)
    return SharedEmbedder(inner)


_MEMORY_ARRAY_RE = re.compile(r'"memory"\s*:\s*\[')


def salvage_truncated_memory_json(raw: str) -> str | None:
    """Recover complete fact objects from a truncated Mem0 V3 ``{"memory": [...]}`` response.

    Returns valid JSON containing only the fully emitted objects before truncation, or ``None``
    if ``raw`` is already valid JSON or no complete fact objects can be salvaged. Never invents
    or completes partial strings.
    """
    if not raw or not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        json.loads(stripped, strict=False)
        return None  # already valid JSON
    except json.JSONDecodeError:
        pass

    match = _MEMORY_ARRAY_RE.search(stripped)
    if not match:
        return None

    decoder = json.JSONDecoder(strict=False)
    pos = match.end()
    n = len(stripped)
    recovered: list[dict[str, Any]] = []
    while pos < n:
        while pos < n and stripped[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or stripped[pos] == "]":
            break
        if stripped[pos] != "{":
            break
        try:
            obj, end = decoder.raw_decode(stripped, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and isinstance(obj.get("text"), str) and obj["text"].strip():
            recovered.append(obj)
        pos = end

    if not recovered:
        return None
    return json.dumps({"memory": recovered}, ensure_ascii=False)


@dataclass
class _CallCounters:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated_completions: int = 0
    truncated_salvaged: int = 0

    def snapshot_and_reset(self) -> tuple[int, int, int, int, int]:
        out = (
            self.calls,
            self.prompt_tokens,
            self.completion_tokens,
            self.truncated_completions,
            self.truncated_salvaged,
        )
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.truncated_completions = 0
        self.truncated_salvaged = 0
        return out


def _instrument_llm(
    llm: Any,
    counters: _CallCounters,
    timeout: float,
    retries: int,
    *,
    salvage_truncated_json: bool = True,
) -> None:
    """Wrap the OpenAI client's ``chat.completions.create`` to count calls/tokens/truncation."""
    completions = llm.client.chat.completions
    orig_create = completions.create

    def wrapped_create(*args, **kwargs):
        kwargs.setdefault("timeout", timeout)
        last_err: BaseException | None = None
        for attempt in range(retries + 1):
            counters.calls += 1
            try:
                resp = orig_create(*args, **kwargs)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    counters.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                    counters.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                choices = getattr(resp, "choices", None) or []
                if choices and getattr(choices[0], "finish_reason", None) == "length":
                    counters.truncated_completions += 1
                    if salvage_truncated_json:
                        msg = getattr(choices[0], "message", None)
                        raw_content = getattr(msg, "content", None)
                        salvaged = salvage_truncated_memory_json(raw_content) if isinstance(raw_content, str) else None
                        if salvaged is not None:
                            msg.content = salvaged
                            counters.truncated_salvaged += 1
                return resp
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(min(1.0 * (attempt + 1), 3.0))
        assert last_err is not None
        raise last_err

    completions.create = wrapped_create


def build_admission_memory(
    hadm_id: int,
    base_url: str,
    model: str,
    embedder: SharedEmbedder,
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    custom_instructions: str | None = CLINICAL_CUSTOM_INSTRUCTIONS,
    timeout: float = 120.0,
    retries: int = 1,
    salvage_truncated_json: bool = True,
    bm25_encoder: _SharedBM25Encoder | None = None,
) -> tuple[Any, _CallCounters]:
    """Create one isolated Mem0 ``Memory`` instance for a single admission.

    Uses in-memory Qdrant and in-memory SQLite so concurrent worker threads share no mutable
    vector-store state and require no external database server, while reusing the single
    preloaded local ``embedder``.
    """
    Memory, EmbedderFactory, QdrantClient = _import_mem0()
    dims = int(getattr(embedder.config, "embedding_dims", 0) or 384)
    qdrant_client = QdrantClient(":memory:")
    config: dict[str, Any] = {
        "llm": {
            "provider": "vllm",
            "config": {
                "model": model,
                "vllm_base_url": base_url,
                "api_key": "vllm-local",
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": getattr(embedder.config, "model", "local"),
                "embedding_dims": dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": f"mem0_adm_{int(hadm_id)}",
                "embedding_model_dims": dims,
                "client": qdrant_client,
                "path": ":memory:",
                "on_disk": False,
            },
        },
        "history_db_path": ":memory:",
        "version": "v1.1",
    }
    if custom_instructions:
        config["custom_instructions"] = custom_instructions

    # Reuse the preloaded embedder safely across threads during Memory.__init__.
    with _MEM0_INIT_LOCK:
        orig_create = EmbedderFactory.create
        EmbedderFactory.create = classmethod(lambda cls, provider, cfg, vs_cfg=None: embedder)
        try:
            memory = Memory.from_config(config)
        finally:
            EmbedderFactory.create = orig_create

    if bm25_encoder is not None and hasattr(memory, "vector_store"):
        memory.vector_store._bm25_encoder = bm25_encoder

    counters = _CallCounters()
    _instrument_llm(
        memory.llm,
        counters,
        timeout=timeout,
        retries=retries,
        salvage_truncated_json=salvage_truncated_json,
    )
    return memory, counters


def _clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head - 32
    if tail <= 0:
        return text[:max_chars]
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


def _close_memory(memory: Any) -> None:
    try:
        if getattr(memory, "db", None) is not None:
            memory.db.close()
    except Exception:
        pass
    try:
        vs = getattr(memory, "vector_store", None)
        if vs is not None and getattr(vs, "client", None) is not None:
            vs.client.close()
    except Exception:
        pass


def process_admission(
    adm: Admission,
    scored_days: list[int],
    memory_factory: Callable[[int], tuple[Any, _CallCounters]],
    *,
    top_k: int = 50,
    threshold: float = 0.0,
    max_day_chars: int = 24_000,
    max_query_chars: int = 4_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Run Phase A Mem0 extraction + retrieval sequentially over one admission's days.

    For each scored day ``n`` (``n >= 2``), queries Mem0 AFTER days ``1..n-1`` have been added
    and BEFORE day ``n`` is added, guaranteeing zero future-day leakage. Records a Check B
    event log ``(hadm_id, seq, action, day_index)``.
    Returns ``(items_df, stats_df, events_df, n_days_added)``.
    """
    scored_sorted = sorted(set(int(d) for d in scored_days))
    events = EventLog(adm.hadm_id)
    if not scored_sorted:
        return (
            pd.DataFrame(columns=MEMORY_COLUMNS),
            pd.DataFrame(columns=STATS_COLUMNS),
            events.to_dataframe(),
            0,
            0,
            0,
        )

    scored_set = set(scored_sorted)
    max_scored = scored_sorted[-1]
    user_id = f"hadm_{int(adm.hadm_id)}"

    memory, counters = memory_factory(int(adm.hadm_id))
    item_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    n_days_added = 0
    total_truncated_completions = 0
    total_truncated_salvaged = 0

    interval_failures = 0
    interval_seconds = 0.0
    interval_adds = 0
    interval_empty_adds = 0
    interval_memories_created = 0

    try:
        for d in range(1, max_scored + 1):
            day_text = adm.block(d).render("both")

            # 1. BEFORE adding day d: retrieve ranked memories for scored day d (seen 1..d-1 only).
            if d in scored_set:
                events.record("snapshot", d)
                t_q = time.perf_counter()
                items: list[str] = []
                if d >= 2 and n_days_added > 0:
                    query_text = _clip_text(f"{adm.header}\n{day_text}", max_query_chars)
                    try:
                        res = memory.search(
                            query=query_text,
                            top_k=top_k,
                            filters={"user_id": user_id},
                            threshold=threshold,
                        )
                        raw_results = res.get("results", []) if isinstance(res, dict) else []
                        seen: set[str] = set()
                        for entry in raw_results:
                            if not isinstance(entry, dict):
                                continue
                            txt = str(entry.get("memory", "")).strip()
                            if txt and txt not in seen:
                                seen.add(txt)
                                items.append(txt)
                    except Exception:
                        interval_failures += 1
                interval_seconds += time.perf_counter() - t_q

                calls, p_tok, c_tok, trunc_c, salv_c = counters.snapshot_and_reset()
                total_truncated_completions += trunc_c
                total_truncated_salvaged += salv_c
                for rank, txt in enumerate(items):
                    item_rows.append({
                        "hadm_id": int(adm.hadm_id),
                        "day_index": int(d),
                        "rank": int(rank),
                        "text": txt,
                    })
                stat_rows.append({
                    "hadm_id": int(adm.hadm_id),
                    "day_index": int(d),
                    "n_llm_calls": int(calls),
                    "n_failures": int(interval_failures),
                    "seconds": float(interval_seconds),
                    "n_items": int(len(items)),
                    "prompt_tokens": int(p_tok),
                    "completion_tokens": int(c_tok),
                    "n_adds": int(interval_adds),
                    "n_empty_adds": int(interval_empty_adds),
                    "n_memories_created": int(interval_memories_created),
                })
                interval_failures = 0
                interval_seconds = 0.0
                interval_adds = 0
                interval_empty_adds = 0
                interval_memories_created = 0

            # 2. AFTER querying day d: add day d if any later scored day needs it.
            if d < max_scored:
                events.record("add", d)
                t_a = time.perf_counter()
                prefix = f"{adm.header}\n\n" if d == 1 else ""
                content = _clip_text(f"{prefix}{day_text}", max_day_chars)
                created = 0
                try:
                    add_res = memory.add(
                        messages=[{"role": "user", "content": content}],
                        user_id=user_id,
                        infer=True,
                    )
                    if isinstance(add_res, dict):
                        created = len(add_res.get("results") or [])
                except Exception:
                    interval_failures += 1
                interval_adds += 1
                interval_memories_created += created
                if created == 0:
                    interval_empty_adds += 1
                n_days_added += 1
                interval_seconds += time.perf_counter() - t_a
    finally:
        _close_memory(memory)

    items_df = pd.DataFrame(item_rows, columns=MEMORY_COLUMNS)
    stats_df = pd.DataFrame(stat_rows, columns=STATS_COLUMNS)
    return (
        items_df,
        stats_df,
        events.to_dataframe(),
        n_days_added,
        total_truncated_completions,
        total_truncated_salvaged,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase A Mem0 writer (aggregates-only output).")
    p.add_argument("--data", required=True, help="dir or gs:// prefix with the four ms_* tables")
    p.add_argument("--out", required=True, help="dir or gs:// run root (writes under memories/mem0/)")
    p.add_argument("--base-url", default="http://localhost:8000/v1",
                   help="OpenAI-compatible localhost URL for vLLM")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                   help="served model name on the localhost vLLM server")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2",
                   help="local sentence-transformers embedding model")
    p.add_argument("--embed-device", default="cpu", help="device for sentence-transformers (cpu/cuda)")
    p.add_argument("--embed-threads", type=int, default=1,
                   help="PyTorch CPU threads for the local embedder (1 prevents container oversubscription)")
    p.add_argument("--stage", default="s0", choices=["s0", "s1"])
    p.add_argument("--n-per-class", type=int, default=200,
                   help="matched cases and non-cases to select from Stage 0")
    p.add_argument("--salt", default=MEMORY_ADMISSION_SALT)
    p.add_argument("--max-admissions", type=int, default=None,
                   help="cap total selected admissions (balanced by y_adm; e.g. 20 for trial)")
    p.add_argument("--workers", type=int, default=16,
                   help="concurrent admissions processed in parallel")
    p.add_argument("--top-k", type=int, default=50, help="max ranked memory items saved per scored row")
    p.add_argument("--threshold", type=float, default=0.0, help="Mem0 search similarity threshold")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096, help="max completion tokens per extraction")
    p.add_argument("--max-day-chars", type=int, default=24_000, help="character clip per day block")
    p.add_argument("--max-query-chars", type=int, default=4_000, help="character clip per search query")
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout per LLM call (seconds)")
    p.add_argument("--retries", type=int, default=1, help="retries per failed LLM call")
    p.add_argument("--no-custom-instructions", dest="use_custom_instructions", action="store_false",
                   default=True, help="use Mem0's generic prompt instead of clinical custom_instructions")
    p.add_argument("--no-salvage-truncated-json", dest="salvage_truncated_json", action="store_false",
                   default=True, help="disable recovering complete fact objects when finish_reason=='length'")
    p.add_argument("--redo-admissions-with-failures", action="store_true", default=False,
                   help="reprocess only selected admissions whose saved stats have n_failures > 0, "
                        "replacing their files atomically (prints counts only)")
    return p


def run(
    argv: list[str] | None = None,
    *,
    embedder: SharedEmbedder | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    base_url = validate_loopback_url(args.base_url)
    t_start = time.time()

    data_store = Store(args.data)
    mem_store = Store(Store(args.out).url("memories"))

    adm_df = data_store.read_parquet("ms_sample_adm")
    days_df = data_store.read_parquet("ms_days")
    events_df = data_store.read_parquet("ms_events")
    notes_df = data_store.read_parquet("ms_notes")

    selected_hadms = select_memory_admissions(
        adm_df,
        days_df,
        n_per_class=args.n_per_class,
        salt=args.salt,
        max_admissions=args.max_admissions,
    )
    selected_set = set(selected_hadms)

    scored_mask = days_df["scored"].fillna(False).astype(bool)
    if args.stage == "s0":
        scored_mask &= days_df["in_stage0"].fillna(False).astype(bool)
    scored_df = days_df.loc[scored_mask & days_df["hadm_id"].isin(selected_set), ["hadm_id", "day_index"]]
    scored_by_adm: dict[int, list[int]] = {}
    for h, g in scored_df.groupby("hadm_id"):
        scored_by_adm[int(h)] = sorted(int(d) for d in g["day_index"].unique())

    done_before_all = completed_admissions(mem_store, MEM0_SYSTEM) & selected_set
    failed_before = (
        admissions_with_failures(mem_store, MEM0_SYSTEM) & selected_set
        if args.redo_admissions_with_failures else set()
    )
    if args.redo_admissions_with_failures:
        done_before = done_before_all - failed_before
        todo_hadms = [h for h in selected_hadms if h in failed_before]
    else:
        done_before = done_before_all
        todo_hadms = [h for h in selected_hadms if h not in done_before]

    admissions = (
        build_admissions(adm_df, events_df, notes_df, hadm_ids=selected_hadms)
        if selected_hadms else {}
    )
    del adm_df, days_df, events_df, notes_df

    if embedder is None and todo_hadms:
        embedder = make_hf_embedder(
            args.embed_model,
            device=args.embed_device,
            num_threads=args.embed_threads,
        )
    bm25_encoder = make_bm25_encoder() if todo_hadms else None

    custom_instructions = CLINICAL_CUSTOM_INSTRUCTIONS if args.use_custom_instructions else None

    def factory(hadm_id: int) -> tuple[Any, _CallCounters]:
        assert embedder is not None
        return build_admission_memory(
            hadm_id=hadm_id,
            base_url=base_url,
            model=args.model,
            embedder=embedder,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            custom_instructions=custom_instructions,
            timeout=args.timeout,
            retries=args.retries,
            salvage_truncated_json=args.salvage_truncated_json,
            bm25_encoder=bm25_encoder,
        )

    agg = {
        "system": MEM0_SYSTEM,
        "mem0ai_version": installed_mem0_version(),
        "model": args.model,
        "embed_model": args.embed_model,
        "embed_threads": int(args.embed_threads),
        "bm25_enabled": bm25_encoder is not None,
        "base_url": base_url,
        "stage": args.stage,
        "n_per_class": args.n_per_class,
        "salt": args.salt,
        "max_admissions": args.max_admissions,
        "top_k": args.top_k,
        "threshold": args.threshold,
        "max_tokens": int(args.max_tokens),
        "salvage_truncated_json": bool(args.salvage_truncated_json),
        "redo_admissions_with_failures": bool(args.redo_admissions_with_failures),
        "admissions_with_failures_before": len(failed_before),
        "workers": args.workers,
        "custom_instructions": custom_instructions,
        "admissions_selected": len(selected_hadms),
        "admissions_done_before": len(done_before),
        "admissions_done_now": 0,
        "admissions_failed": 0,
        "admissions_unfinished": len(selected_hadms) - len(done_before),
        "scored_rows_now": 0,
        "days_added_now": 0,
        "empty_adds_now": 0,
        "memories_created_now": 0,
        "items_written_now": 0,
        "llm_calls_now": 0,
        "failures_now": 0,
        "truncated_completions_now": 0,
        "truncated_salvaged_now": 0,
        "prompt_tokens_now": 0,
        "completion_tokens_now": 0,
        "wall_seconds": 0.0,
    }

    redo_note = (
        f" redo_with_failures={len(failed_before)}"
        if args.redo_admissions_with_failures else ""
    )
    log(
        f"[mem0_writer] version={agg['mem0ai_version']} selected={len(selected_hadms)} "
        f"already_done={len(done_before)} todo={len(todo_hadms)}{redo_note} workers={args.workers} "
        f"max_tokens={args.max_tokens} bm25={agg['bm25_enabled']}"
    )

    def _run_one(hadm_id: int) -> tuple[int, int, int, int, int, int, int, int, int, int, int]:
        items_df, stats_df, events_df, n_added, n_trunc, n_salv = process_admission(
            admissions[hadm_id],
            scored_by_adm.get(hadm_id, []),
            factory,
            top_k=args.top_k,
            threshold=args.threshold,
            max_day_chars=args.max_day_chars,
            max_query_chars=args.max_query_chars,
        )
        write_admission_memories(mem_store, MEM0_SYSTEM, hadm_id, items_df, stats_df, events_df)
        return (
            len(stats_df),
            n_added,
            int(stats_df["n_empty_adds"].sum()) if len(stats_df) else 0,
            int(stats_df["n_memories_created"].sum()) if len(stats_df) else 0,
            int(len(items_df)),
            int(stats_df["n_llm_calls"].sum()) if len(stats_df) else 0,
            int(stats_df["n_failures"].sum()) if len(stats_df) else 0,
            int(n_trunc),
            int(n_salv),
            int(stats_df["prompt_tokens"].sum()) if len(stats_df) else 0,
            int(stats_df["completion_tokens"].sum()) if len(stats_df) else 0,
        )

    def _finalize_rates() -> None:
        elapsed = time.time() - t_start
        agg["wall_seconds"] = round(elapsed, 2)
        agg["admissions_unfinished"] = int(
            agg["admissions_selected"] - (agg["admissions_done_before"] + agg["admissions_done_now"])
        )
        agg["calls_per_day"] = round(
            agg["llm_calls_now"] / max(agg["days_added_now"], 1), 3
        )
        agg["prompt_tokens_per_day"] = round(
            agg["prompt_tokens_now"] / max(agg["days_added_now"], 1), 1
        )
        agg["completion_tokens_per_day"] = round(
            agg["completion_tokens_now"] / max(agg["days_added_now"], 1), 1
        )
        agg["share_empty_adds"] = round(
            agg["empty_adds_now"] / max(agg["days_added_now"], 1), 4
        )
        agg["failure_rate"] = round(
            agg["failures_now"] / max(agg["llm_calls_now"] + agg["scored_rows_now"], 1), 4
        )
        agg["mean_items_per_row"] = round(
            agg["items_written_now"] / max(agg["scored_rows_now"], 1), 2
        )
        total_tok = agg["prompt_tokens_now"] + agg["completion_tokens_now"]
        agg["tokens_per_second"] = round(total_tok / max(elapsed, 1e-9), 1)
        agg["completion_tokens_per_second"] = round(
            agg["completion_tokens_now"] / max(elapsed, 1e-9), 1
        )

    if todo_hadms:
        n_workers = max(1, min(int(args.workers), len(todo_hadms)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_one, h) for h in todo_hadms]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    (
                        n_rows, n_added, n_empty_adds, n_created, n_items,
                        n_calls, n_fail, n_trunc, n_salv, p_tok, c_tok,
                    ) = fut.result()
                    agg["admissions_done_now"] += 1
                    agg["scored_rows_now"] += n_rows
                    agg["days_added_now"] += n_added
                    agg["empty_adds_now"] += n_empty_adds
                    agg["memories_created_now"] += n_created
                    agg["items_written_now"] += n_items
                    agg["llm_calls_now"] += n_calls
                    agg["failures_now"] += n_fail
                    agg["truncated_completions_now"] += n_trunc
                    agg["truncated_salvaged_now"] += n_salv
                    agg["prompt_tokens_now"] += p_tok
                    agg["completion_tokens_now"] += c_tok
                except Exception:
                    agg["admissions_failed"] += 1
                    agg["failures_now"] += 1

                done_total = agg["admissions_done_now"] + agg["admissions_failed"]
                if done_total % max(1, min(10, len(todo_hadms))) == 0 or done_total == len(todo_hadms):
                    _finalize_rates()
                    mem_store.write_json(f"{MEM0_SYSTEM}/status.json", agg)
                    log(
                        f"[mem0_writer] {agg['admissions_done_before'] + agg['admissions_done_now']}/"
                        f"{agg['admissions_selected']} adm (unfinished={agg['admissions_unfinished']}) | "
                        f"rows={agg['scored_rows_now']} items/row={agg['mean_items_per_row']:.1f} "
                        f"empty_adds={agg['empty_adds_now']}/{agg['days_added_now']} "
                        f"({100.0 * agg['share_empty_adds']:.1f}%) trunc={agg['truncated_completions_now']} "
                        f"(salvaged={agg['truncated_salvaged_now']}) "
                        f"calls={agg['llm_calls_now']} ({agg['calls_per_day']:.2f}/day) "
                        f"fail={agg['failures_now']} ({100.0 * agg['failure_rate']:.2f}%) "
                        f"tok/s={agg['tokens_per_second']:.1f} (out {agg['completion_tokens_per_second']:.1f}) "
                        f"t={agg['wall_seconds']:.1f}s"
                    )

    _finalize_rates()
    done_after = completed_admissions(mem_store, MEM0_SYSTEM) & selected_set
    agg["admissions_with_failures_after"] = len(
        admissions_with_failures(mem_store, MEM0_SYSTEM) & selected_set
    )
    quality_scored = (
        scored_df[scored_df["hadm_id"].isin(done_after)]
        if args.redo_admissions_with_failures else scored_df
    )
    quality = summarize_memory_quality(mem_store.root, MEM0_SYSTEM, admissions, quality_scored)
    agg["quality"] = quality
    agg["event_audit"] = quality["event_audit"]
    mem_store.write_json(f"{MEM0_SYSTEM}/status.json", agg)
    log(
        f"[mem0_writer] done: unfinished={agg['admissions_unfinished']} "
        f"with_failures_after={agg['admissions_with_failures_after']} | "
        f"check_B: adm={quality['event_audit']['admissions_processed']} "
        f"snapshots={quality['event_audit']['snapshots_taken']} "
        f"violations={quality['event_audit']['violations']} | "
        f"check_E: empty_rows={100.0 * quality['share_empty_memory']:.1f}% "
        f"empty_adds={100.0 * quality['share_empty_adds']:.1f}% "
        f"items_med={quality['items_per_row_median']:.1f} "
        f"tok_med={quality['tokens_per_row_median']:.0f} "
        f"tok/s={agg['tokens_per_second']:.1f} "
        f"grounding_mean={quality['grounding_mean']:.3f} p10={quality['grounding_p10']:.3f}"
    )
    if quality["event_audit"]["violations"] != 0:
        raise RuntimeError(f"Check B order audit failed: {quality['event_audit']}")
    return agg


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
