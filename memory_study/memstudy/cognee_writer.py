"""Phase A memory writer for Cognee (``cognee==1.6.11``).

Runs on the GPU machine alongside a local vLLM OpenAI-compatible server (``http://localhost:8000/v1``).
For each selected admission (200 cases + 200 non-cases from Stage 0 via
:func:`memstudy.memory_io.select_memory_admissions`), ingests rendered hospital days ``1..d-1``
incrementally via ``cognee.add`` + ``cognee.cognify`` (``summary_method="from_extraction"``,
``early_chunk_indexing=False``), and BEFORE ingesting scored day ``d`` retrieves cognee's memory
with ZERO query-time LLM calls:

1. Tier 1 (``[Summary]``): ``SearchType.SUMMARIES`` (vector search over ``TextSummary_text``).
2. Tier 2 (``[Graph]``): ``SearchType.HYBRID_COMPLETION`` with ``only_context=True, verbose=True``
   (graph entity 1-hop relationship edges and additional ``EdgeType`` facts).
3. Tier 3 (``[Passage]``): ``DocumentChunk`` passages from the same ``HYBRID_COMPLETION`` call
   as backfill after summaries and graph facts.

Privacy, isolation, and network rules:
- ``TELEMETRY_DISABLED=1``, ``COGNEE_TRACING_ENABLED=false``, ``LITELLM_LOCAL_MODEL_COST_MAP=True``,
  and ``DO_NOT_TRACK=1`` are set BEFORE importing ``cognee`` (verified in ``cognee/shared/utils.py``
  to prevent ``TelemetrySender`` from starting or contacting ``test.prometh.ai``).
- LLM calls are restricted to a loopback OpenAI-compatible ``--base-url`` (localhost) via
  ``LLM_PROVIDER=custom`` and ``LLM_MODEL=hosted_vllm/<model>``; all hosted provider API keys
  are unset in worker processes.
- Embeddings run locally on CPU via ``fastembed`` with ``sentence-transformers/all-MiniLM-L6-v2``
  (384 dims, identical model to Mem0 and Letta).
- Concurrency uses isolated worker processes (``ProcessPoolExecutor``), each owning its own
  temporary filesystem root (SQLite + per-dataset Ladybug graph + per-dataset LanceDB vector
  store with ``ENABLE_BACKEND_ACCESS_CONTROL=true``), processing one admission at a time and
  calling ``cognee.forget(dataset=...)`` plus directory cleanup in ``finally:``.
- Stdout and ``status.json`` record aggregates only: no patient IDs, note text, or memory text.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import importlib.metadata
import json
import logging
import multiprocessing
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .conditions import Context, SavedMemory, _fixed_tokens, fit_today
from .mem0_writer import CLINICAL_CUSTOM_INSTRUCTIONS, _clip_text, validate_loopback_url
from .memory_checks import EventLog, summarize_memory_quality
from .memory_io import (
    MEMORY_ADMISSION_SALT,
    MEMORY_COLUMNS,
    STATS_COLUMNS,
    completed_admissions,
    load_saved_memory_bundle,
    select_memory_admissions,
    write_admission_memories,
)
from .render import Admission, build_admissions
from .storage import Store
from .tokens import TokenCounter

COGNEE_SYSTEM = "cognee"
PINNED_COGNEE_VERSION = "1.6.11"

TIER_SUMMARY = "[Summary]"
TIER_GRAPH = "[Graph]"
TIER_PASSAGE = "[Passage]"

COGNEE_EXTRA_STATS = [
    "tokens_summaries",
    "tokens_graph",
    "tokens_chunks",
    "retry_cap_hits",
    "uncognified_days_at_snapshot",
]

_SAFE_TYPE_NAME_RE = re.compile(r"[^A-Za-z0-9_.]")


def _safe_error_type(exc_or_name: BaseException | str | None) -> str:
    """Return a sanitized exception class name only (never an error message)."""
    if exc_or_name is None:
        return "UnknownError"
    raw = exc_or_name if isinstance(exc_or_name, str) else type(exc_or_name).__name__
    cleaned = _SAFE_TYPE_NAME_RE.sub("", raw)[:80]
    return cleaned or "UnknownError"


def _merge_counts(dst: dict[str, int], src: dict[str, int] | None) -> None:
    if not src:
        return
    for k, v in src.items():
        name = _safe_error_type(k)
        dst[name] = dst.get(name, 0) + int(v)

_JINJA_TEMPORAL_BLOCK_RE = re.compile(
    r"\{%\s*if\s+temporal_hints\s*%\}.*?\{%\s*endif\s*%\}",
    re.DOTALL,
)

_HOSTED_KEY_ENVS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "COHERE_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "SENTRY_DSN",
)


def installed_cognee_version() -> str:
    try:
        return importlib.metadata.version("cognee")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def build_clinical_graph_prompt(base_prompt: str) -> str:
    """Prepend clinical HOI extraction guidance to cognee's bundled graph extraction prompt.

    ``cognee`` sends ``custom_prompt`` verbatim without Jinja rendering
    (``extract_content_graph.py``), so any ``{% if temporal_hints %}...{% endif %}``
    Jinja block in the default template is stripped cleanly.
    """
    cleaned = _JINJA_TEMPORAL_BLOCK_RE.sub("", base_prompt or "").strip()
    header = (
        "Clinical extraction focus (prioritize these facts while following all "
        "knowledge-graph structure rules below):\n"
        f"{CLINICAL_CUSTOM_INSTRUCTIONS}"
    )
    if not cleaned:
        return header
    return f"{header}\n\n{cleaned}"


def load_clinical_graph_prompt() -> str:
    """Load cognee's bundled ``generate_graph_prompt.txt`` and prepend clinical guidance."""
    import cognee

    prompt_path = (
        Path(cognee.__file__).resolve().parent
        / "infrastructure"
        / "llm"
        / "prompts"
        / "generate_graph_prompt.txt"
    )
    base = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else ""
    return build_clinical_graph_prompt(base)


def qualify_vllm_model(model: str) -> str:
    """Ensure ``model`` uses LiteLLM's ``hosted_vllm/`` prefix for a local vLLM server."""
    m = model.strip()
    if m.startswith("hosted_vllm/"):
        return m
    return f"hosted_vllm/{m}"


def configure_cognee_env(
    *,
    root_dir: str,
    base_url: str,
    model: str,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    embed_dim: int = 384,
    temperature: float = 0.0,
    seed: int = 0,
    max_tokens: int = 4096,
    timeout: float = 600.0,
    llm_max_concurrent_requests: int = 6,
) -> dict[str, str]:
    """Configure environment variables for an isolated, loopback-only cognee worker.

    MUST be called BEFORE importing ``cognee``.
    """
    safe_url = validate_loopback_url(base_url)
    for key in _HOSTED_KEY_ENVS:
        os.environ.pop(key, None)

    root = Path(root_dir).resolve()
    data_dir = str(root / "data")
    system_dir = str(root / "system")
    cache_dir = str(root / "cache")
    logs_dir = str(root / "logs")
    for p in (data_dir, system_dir, cache_dir, logs_dir):
        os.makedirs(p, exist_ok=True)

    env_updates = {
        # Privacy / zero outbound telemetry / no patient text in cognee or litellm logs
        "TELEMETRY_DISABLED": "1",
        "COGNEE_TRACING_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
        "DO_NOT_TRACK": "1",
        "POSTHOG_DISABLED": "true",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOG": "ERROR",
        "LOG_LEVEL": "CRITICAL",
        # Single-threaded CPU BLAS/OpenMP/tokenizers prevents container thread oversubscription
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        # Storage isolation
        "DATA_ROOT_DIRECTORY": data_dir,
        "SYSTEM_ROOT_DIRECTORY": system_dir,
        "CACHE_ROOT_DIRECTORY": cache_dir,
        "COGNEE_LOGS_DIR": logs_dir,
        "ENABLE_BACKEND_ACCESS_CONTROL": "true",
        "DATABASE_MAX_LRU_CACHE_SIZE": "4",
        "DATASET_QUEUE_MAX_CONCURRENT": "2",
        "GRAPH_DATABASE_SUBPROCESS_ENABLED": "false",
        "VECTOR_DB_SUBPROCESS_ENABLED": "false",
        # Session / cache / startup checks off
        "CACHING": "false",
        "AUTO_FEEDBACK": "false",
        "COGNEE_SKIP_CONNECTION_TEST": "true",
        "ALLOW_CYPHER_QUERY": "false",
        # Local vLLM LLM config
        "LLM_PROVIDER": "custom",
        "LLM_MODEL": qualify_vllm_model(model),
        "LLM_ENDPOINT": safe_url,
        "LLM_API_KEY": ".",
        "STRUCTURED_OUTPUT_FRAMEWORK": "litellm_native",
        "LLM_TEMPERATURE": str(float(temperature)),
        "LLM_SEED": str(int(seed)),
        "LLM_ARGS": json.dumps({"max_tokens": int(max_tokens), "timeout": float(timeout)}),
        "LLM_MAX_CONCURRENT_REQUESTS": str(max(0, int(llm_max_concurrent_requests))),
        "AUTO_RATE_LIMIT": "false",
        "LLM_RATE_LIMIT_ENABLED": "false",
        "FALLBACK_MODEL": "",
        "FALLBACK_ENDPOINT": "",
        "FALLBACK_API_KEY": "",
        # Local fastembed embeddings (same model as Mem0 and Letta)
        "EMBEDDING_PROVIDER": "fastembed",
        "EMBEDDING_MODEL": embed_model,
        "EMBEDDING_DIMENSIONS": str(int(embed_dim)),
    }
    for k, v in env_updates.items():
        os.environ[k] = v
    return env_updates


@dataclass
class _WorkerCounters:
    llm_calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated_completions: int = 0
    retry_cap_hits: int = 0
    nodes_created: int = 0
    edges_created: int = 0
    failure_types: dict[str, int] = field(default_factory=dict)

    def record_failure_type(self, exc_or_name: BaseException | str | None) -> None:
        name = _safe_error_type(exc_or_name)
        self.failure_types[name] = self.failure_types.get(name, 0) + 1

    def reset(self) -> None:
        self.llm_calls = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.truncated_completions = 0
        self.retry_cap_hits = 0
        self.nodes_created = 0
        self.edges_created = 0
        self.failure_types = {}

    def snapshot_and_reset(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "llm_calls": self.llm_calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "truncated_completions": self.truncated_completions,
            "retry_cap_hits": self.retry_cap_hits,
            "nodes_created": self.nodes_created,
            "edges_created": self.edges_created,
            "failure_types": dict(self.failure_types),
        }
        self.reset()
        return out


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split()).strip()


def _extract_summary_texts(search_results: Any) -> list[str]:
    """Extract ranked summary texts from ``cognee.search(..., query_type=SearchType.SUMMARIES)``."""
    out: list[str] = []
    if not search_results:
        return out

    def _consume(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, dict):
            if "search_result" in item:
                _consume(item["search_result"])
                return
            if "text_result" in item and item["text_result"] is not None:
                _consume(item["text_result"])
                return
            txt = item.get("text")
            if isinstance(txt, str) and txt.strip():
                out.append(txt.strip())
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                _consume(sub)
            return
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
            return
        payload = getattr(item, "payload", None)
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            txt = payload["text"].strip()
            if txt:
                out.append(txt)

    _consume(search_results)
    return out


def _extract_hybrid_tiers(search_results: Any) -> tuple[list[str], list[str]]:
    """Extract ``(graph_texts, chunk_texts)`` from ``HYBRID_COMPLETION(only_context=True, verbose=True)``.

    Handles both the normal ``HybridRetriever`` dict shape (``entities``, ``facts``, ``chunks``)
    and a deferred ``GraphCompletionRetriever`` list of ``Edge`` objects.
    """
    graph_texts: list[str] = []
    chunk_texts: list[str] = []
    if not search_results:
        return graph_texts, chunk_texts

    entries = search_results if isinstance(search_results, list) else [search_results]
    for entry in entries:
        obj = entry.get("objects_result") if isinstance(entry, dict) else getattr(entry, "result_object", None)
        if obj is None and isinstance(entry, dict):
            # Fallback if caller passed objects_result directly
            if any(k in entry for k in ("entities", "facts", "chunks")):
                obj = entry
        if isinstance(obj, dict):
            for ent in obj.get("entities") or []:
                if not isinstance(ent, dict):
                    continue
                edges = ent.get("edges") or []
                emitted_edge = False
                for edge in edges:
                    if not isinstance(edge, dict):
                        continue
                    etxt = edge.get("text")
                    if isinstance(etxt, str) and etxt.strip():
                        graph_texts.append(etxt.strip())
                        emitted_edge = True
                if not emitted_edge:
                    name = str(ent.get("name") or "").strip()
                    etype = str(ent.get("type") or "").strip()
                    if name:
                        graph_texts.append(f"{name} ({etype})" if etype else name)

            for fact in obj.get("facts") or []:
                if isinstance(fact, dict):
                    ftxt = fact.get("text")
                else:
                    ftxt = getattr(fact, "text", None)
                if isinstance(ftxt, str) and ftxt.strip():
                    graph_texts.append(ftxt.strip())

            for chunk in obj.get("chunks") or []:
                if isinstance(chunk, dict):
                    payload = chunk.get("payload") if isinstance(chunk.get("payload"), dict) else chunk
                    ctxt = payload.get("text")
                else:
                    payload = getattr(chunk, "payload", None)
                    ctxt = payload.get("text") if isinstance(payload, dict) else getattr(chunk, "text", None)
                if isinstance(ctxt, str) and ctxt.strip():
                    chunk_texts.append(ctxt.strip())
        elif isinstance(obj, list):
            # Deferred GRAPH_COMPLETION fallback: list[Edge]
            for edge in obj:
                attrs = getattr(edge, "attributes", None) or {}
                etxt = attrs.get("edge_text")
                if not etxt:
                    n1 = getattr(getattr(edge, "node1", None), "attributes", {}) or {}
                    n2 = getattr(getattr(edge, "node2", None), "attributes", {}) or {}
                    rel = attrs.get("relationship_type") or attrs.get("relationship_name") or "related_to"
                    s1 = str(n1.get("name") or n1.get("text") or "").strip()[:80]
                    s2 = str(n2.get("name") or n2.get("text") or "").strip()[:80]
                    if s1 and s2:
                        etxt = f"{s1} --[{rel}]--> {s2}"
                if isinstance(etxt, str) and etxt.strip():
                    graph_texts.append(etxt.strip())
    return graph_texts, chunk_texts


def assemble_tiered_items(
    summaries: list[str],
    graph_texts: list[str],
    chunk_texts: list[str],
    *,
    top_k: int = 50,
    max_item_chars: int = 1200,
) -> list[tuple[str, str]]:
    """Combine Tier 1 (summaries), Tier 2 (graph), and Tier 3 (chunks) into ranked ``(tier, text)`` pairs.

    Deduplicates by normalized body text across tiers so higher tiers always win.
    """
    seen: set[str] = set()
    items: list[tuple[str, str]] = []

    def _add(tier: str, raw: str) -> None:
        if len(items) >= top_k:
            return
        body = _clip_text(str(raw).strip(), max_item_chars).strip()
        if not body:
            return
        norm = _normalize_text(body).lower()
        if not norm or norm in seen:
            return
        seen.add(norm)
        items.append((tier, f"{tier} {body}"))

    for s in summaries:
        _add(TIER_SUMMARY, s)
    for g in graph_texts:
        _add(TIER_GRAPH, g)
    for c in chunk_texts:
        _add(TIER_PASSAGE, c)
    return items


def classify_item_tier(text: str) -> str:
    """Return ``'summaries'``, ``'graph'``, or ``'chunks'`` from a saved item's tier prefix."""
    s = str(text).lstrip()
    if s.startswith("- "):
        s = s[2:].lstrip()
    if s.startswith(TIER_SUMMARY):
        return "summaries"
    if s.startswith(TIER_GRAPH):
        return "graph"
    if s.startswith(TIER_PASSAGE):
        return "chunks"
    return "chunks"


def summarize_cognee_tier_shares(
    memory_dir: str,
    admissions: dict[int, Admission],
    scored_rows: pd.DataFrame,
    *,
    system: str = COGNEE_SYSTEM,
    budgets: tuple[int, ...] = (1000, 4000, 16000),
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Compute mean token share per tier (summaries / graph / chunks) at budgets 1K, 4K, 16K.

    Uses the exact same budget-packing logic as :class:`memstudy.conditions.SavedMemory`
    (reserving today's rendered ``both`` block first, then greedily packing ranked items).
    """
    tc = TokenCounter(tokenizer)
    _, processed_keys = load_saved_memory_bundle(memory_dir, system)
    eligible = scored_rows[scored_rows["day_index"] >= 2]
    cond = SavedMemory(system, memory_dir=memory_dir)

    by_budget: dict[str, dict[str, float]] = {}
    for budget in budgets:
        ctx = Context(tc)
        s_shares: list[float] = []
        g_shares: list[float] = []
        c_shares: list[float] = []
        packed_toks: list[int] = []
        nonempty_rows = 0

        for h, d in zip(eligible["hadm_id"], eligible["day_index"]):
            key = (int(h), int(d))
            if key not in processed_keys or int(h) not in admissions:
                continue
            adm = admissions[int(h)]
            limit = ctx.limit(budget)
            fixed = _fixed_tokens(ctx, adm, int(d))
            today_text, _ = fit_today(ctx, adm, int(d), "both", limit - fixed)
            room = max(limit - fixed - ctx.count(today_text), 0)
            parts, _, _, _ = cond.memory(ctx, adm, int(d), "both", room)
            tier_toks = {"summaries": 0, "graph": 0, "chunks": 0}
            for txt in parts:
                tier_toks[classify_item_tier(txt)] += tc.count(txt)
            total_tier = tier_toks["summaries"] + tier_toks["graph"] + tier_toks["chunks"]
            packed_toks.append(total_tier)
            if total_tier > 0:
                nonempty_rows += 1
                s_shares.append(tier_toks["summaries"] / total_tier)
                g_shares.append(tier_toks["graph"] / total_tier)
                c_shares.append(tier_toks["chunks"] / total_tier)

        by_budget[str(budget)] = {
            "n_rows_with_memory": int(nonempty_rows),
            "mean_packed_tokens": round(float(np.mean(packed_toks)), 1) if packed_toks else 0.0,
            "summaries_share": round(float(np.mean(s_shares)), 4) if s_shares else 0.0,
            "graph_share": round(float(np.mean(g_shares)), 4) if g_shares else 0.0,
            "chunks_share": round(float(np.mean(c_shares)), 4) if c_shares else 0.0,
        }
    return by_budget


# ── Worker-process runtime (one isolated cognee environment per process) ──────────

_WORKER_STATE: dict[str, Any] = {}


def _silence_litellm_logging() -> None:
    """Suppress verbose LiteLLM stdout/stderr debug notices (never emit prompts/errors)."""
    import litellm

    litellm.suppress_debug_info = True
    litellm.set_verbose = False
    for name in ("LiteLLM", "litellm", "LiteLLM Proxy", "LiteLLM Router", "httpx", "httpcore"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.CRITICAL)
        lg.propagate = False


def _install_worker_hooks(counters: _WorkerCounters, *, patch_retry: bool) -> None:
    """Instrument LiteLLM usage/truncation, KnowledgeGraph counts, and optional retry guard."""
    import litellm
    from pydantic import ValidationError

    from cognee.infrastructure.llm import retry_config
    from cognee.infrastructure.llm.LLMGateway import LLMGateway

    _silence_litellm_logging()
    orig_acompletion = litellm.acompletion

    async def _wrapped_acompletion(*args, **kwargs):
        counters.llm_calls += 1
        try:
            resp = await orig_acompletion(*args, **kwargs)
        except Exception as exc:
            counters.failures += 1
            counters.record_failure_type(exc)
            raise
        usage = getattr(resp, "usage", None)
        if usage is not None:
            counters.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            counters.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        choices = getattr(resp, "choices", None) or []
        for ch in choices:
            if getattr(ch, "finish_reason", None) == "length":
                counters.truncated_completions += 1
        return resp

    litellm.acompletion = _wrapped_acompletion

    orig_structured = LLMGateway.acreate_structured_output

    async def _wrapped_structured(text_input, system_prompt, response_model, **kwargs):
        result = await orig_structured(text_input, system_prompt, response_model, **kwargs)
        nodes = getattr(result, "nodes", None)
        edges = getattr(result, "edges", None)
        if isinstance(nodes, list) and isinstance(edges, list):
            counters.nodes_created += len(nodes)
            counters.edges_created += len(edges)
        return result

    LLMGateway.acreate_structured_output = staticmethod(_wrapped_structured)

    if patch_retry:
        orig_should_retry = retry_config.should_retry_llm_exception

        def _bounded_should_retry(error: BaseException) -> bool:
            # _acreate_json_fallback already runs _MAX_VALIDATION_RETRIES=3 self-correcting
            # attempts; do not feed exhausted validation/JSON errors into the 240s outer sleep.
            if isinstance(error, (ValidationError, json.JSONDecodeError)):
                counters.retry_cap_hits += 1
                return False
            return orig_should_retry(error)

        retry_config.should_retry_llm_exception = _bounded_should_retry
        if hasattr(retry_config.llm_retry_condition, "predicate"):
            retry_config.llm_retry_condition.predicate = _bounded_should_retry


def _init_worker(cfg: dict[str, Any]) -> None:
    """ProcessPoolExecutor initializer: isolated temp dirs + env + cognee import."""
    root_dir = tempfile.mkdtemp(prefix="cognee_worker_")
    configure_cognee_env(
        root_dir=root_dir,
        base_url=cfg["base_url"],
        model=cfg["model"],
        embed_model=cfg["embed_model"],
        embed_dim=cfg["embed_dim"],
        temperature=cfg["temperature"],
        seed=cfg["seed"],
        max_tokens=cfg["max_tokens"],
        timeout=cfg["timeout"],
        llm_max_concurrent_requests=cfg["llm_max_concurrent_requests"],
    )
    counters = _WorkerCounters()
    # Import cognee AFTER env is configured.
    import cognee
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError
    from cognee.modules.search.types import SearchType

    # Verify telemetry is disabled (Check F).
    if not os.getenv("TELEMETRY_DISABLED"):
        raise RuntimeError("TELEMETRY_DISABLED must be set before importing cognee.")

    _install_worker_hooks(counters, patch_retry=bool(cfg["patch_retry"]))
    custom_prompt = load_clinical_graph_prompt() if cfg["use_custom_prompt"] else None

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "root_dir": root_dir,
            "loop": loop,
            "cognee": cognee,
            "SearchType": SearchType,
            "NoDataError": NoDataError,
            "counters": counters,
            "custom_prompt": custom_prompt,
            "cfg": cfg,
        }
    )


class CogneeAdmissionSession:
    """One isolated cognee dataset for one admission inside a worker process."""

    def __init__(
        self,
        hadm_id: int,
        *,
        top_k: int = 50,
        top_k_summaries: int = 10,
        top_k_entities: int = 15,
        top_k_facts: int = 20,
        top_k_chunks: int = 15,
        max_edges_per_entity: int = 8,
        chunk_size: int | None = None,
    ) -> None:
        self.hadm_id = int(hadm_id)
        # Random dataset name: never pass patient identifiers (hadm_id) into cognee DB or logs.
        self.dataset_name = f"adm-{uuid.uuid4().hex[:12]}"
        self.top_k = top_k
        self.top_k_summaries = top_k_summaries
        self.top_k_entities = top_k_entities
        self.top_k_facts = top_k_facts
        self.top_k_chunks = top_k_chunks
        self.max_edges_per_entity = max_edges_per_entity
        self.chunk_size = chunk_size
        self._cognee = _WORKER_STATE["cognee"]
        self._SearchType = _WORKER_STATE["SearchType"]
        self._NoDataError = _WORKER_STATE["NoDataError"]
        self._counters: _WorkerCounters = _WORKER_STATE["counters"]
        self._custom_prompt: str | None = _WORKER_STATE["custom_prompt"]
        self._pending_add_contents: list[str] = []
        self._uncognified_days: int = 0
        self._completed_count: int = 0

    async def _dataset_cognify_counts_async(self) -> tuple[int, int] | None:
        """Return ``(n_completed, n_uncognified)`` for ``cognify_pipeline`` in this dataset."""
        try:
            from cognee.modules.data.methods import (
                get_authorized_existing_datasets,
                get_dataset_data,
            )
            from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed
            from cognee.modules.users.methods import get_default_user

            user = await get_default_user()
            datasets = await get_authorized_existing_datasets([self.dataset_name], user)
            if not datasets:
                return None
            ds = datasets[0]
            ds_id = str(ds.id)
            data_items = await get_dataset_data(ds.id)
            n_comp = 0
            n_uncog = 0
            for dp in data_items:
                pstat = (getattr(dp, "pipeline_status", None) or {}).get("cognify_pipeline") or {}
                if is_data_item_completed(pstat.get(ds_id)):
                    n_comp += 1
                else:
                    n_uncog += 1
            return n_comp, n_uncog
        except Exception:
            return None

    async def snapshot_async(self, query: str) -> list[tuple[str, str]]:
        # 1. Tier 1: SUMMARIES (0 LLM calls)
        try:
            sum_res = await self._cognee.search(
                query_text=query,
                query_type=self._SearchType.SUMMARIES,
                datasets=[self.dataset_name],
                top_k=self.top_k_summaries,
            )
            summaries = _extract_summary_texts(sum_res)
        except self._NoDataError:
            summaries = []

        # 2. Tiers 2 & 3: HYBRID_COMPLETION(only_context=True, verbose=True) (0 LLM calls)
        try:
            hyb_res = await self._cognee.search(
                query_text=query,
                query_type=self._SearchType.HYBRID_COMPLETION,
                datasets=[self.dataset_name],
                only_context=True,
                verbose=True,
                top_k=max(self.top_k_entities, self.top_k_facts, self.top_k_chunks),
                retriever_specific_config={
                    "chunks_top_k": self.top_k_chunks,
                    "entities_top_k": self.top_k_entities,
                    "facts_top_k": self.top_k_facts,
                    "max_edges_per_entity": self.max_edges_per_entity,
                },
            )
            graph_texts, chunk_texts = _extract_hybrid_tiers(hyb_res)
        except self._NoDataError:
            graph_texts, chunk_texts = [], []

        return assemble_tiered_items(
            summaries,
            graph_texts,
            chunk_texts,
            top_k=self.top_k,
        )

    async def add_day_async(self, content: str) -> dict[str, Any]:
        self._counters.reset()
        failed = 0
        prev_uncognified = self._uncognified_days
        days_recovered = 0
        to_add = list(self._pending_add_contents) + [content]
        self._pending_add_contents = []
        add_ok = True
        for idx, item in enumerate(to_add):
            try:
                await self._cognee.add(
                    item,
                    dataset_name=self.dataset_name,
                    incremental_loading=True,
                    skip_connection_test=True,
                )
            except Exception as exc:
                self._pending_add_contents.extend(to_add[idx:])
                failed = 1
                add_ok = False
                if self._counters.failures == 0:
                    self._counters.record_failure_type(exc)
                break

        if add_ok:
            try:
                await self._cognee.cognify(
                    datasets=[self.dataset_name],
                    chunk_size=self.chunk_size,
                    incremental_loading=True,
                    custom_prompt=self._custom_prompt,
                    summary_method="from_extraction",
                    early_chunk_indexing=False,
                    raise_on_error=True,
                )
            except Exception as exc:
                failed = 1
                if self._counters.failures == 0:
                    err_cls = getattr(exc, "error_class", None) or type(exc).__name__
                    self._counters.record_failure_type(err_cls)
                counts = await self._dataset_cognify_counts_async()
                if counts is not None:
                    n_comp, n_uncog = counts
                    days_recovered = max(0, min(prev_uncognified, n_comp - self._completed_count))
                    self._completed_count = max(self._completed_count, n_comp)
                    self._uncognified_days = len(self._pending_add_contents) + n_uncog
                else:
                    self._uncognified_days = prev_uncognified + 1
            else:
                days_recovered = prev_uncognified
                self._completed_count += prev_uncognified + 1
                self._uncognified_days = 0
        else:
            self._uncognified_days = prev_uncognified + 1

        st = self._counters.snapshot_and_reset()
        st["failed"] = failed
        st["uncognified_days"] = int(self._uncognified_days)
        st["days_recovered"] = int(days_recovered)
        return st

    async def close_async(self) -> bool:
        try:
            await self._cognee.forget(dataset=self.dataset_name)
            return True
        except Exception:
            return False


class _SyncCogneeSessionAdapter:
    """Bridges an async ``CogneeAdmissionSession`` to ``process_admission`` on the worker's loop."""

    def __init__(self, inner: CogneeAdmissionSession, loop: asyncio.AbstractEventLoop) -> None:
        self._inner = inner
        self._loop = loop

    def snapshot(self, query: str) -> list[tuple[str, str]]:
        return self._loop.run_until_complete(self._inner.snapshot_async(query))

    def add_day(self, content: str) -> dict[str, Any]:
        return self._loop.run_until_complete(self._inner.add_day_async(content))

    def close(self) -> bool:
        return bool(self._loop.run_until_complete(self._inner.close_async()))


def process_admission(
    adm: Admission,
    scored_days: list[int],
    session_factory: Callable[[int], Any],
    *,
    max_day_chars: int = 24_000,
    max_query_chars: int = 4_000,
    tokenizer: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Process one admission sequentially: snapshot before add on every scored day.

    Returns ``(items_df, stats_df, events_df, meta)`` where ``meta`` holds aggregate-only
    per-admission counters (days added, truncated completions, forget failure flag,
    failure class counts, uncognified-day / recovery counts).
    """
    scored_sorted = sorted(set(int(d) for d in scored_days))
    events = EventLog(adm.hadm_id)
    cols_stats = STATS_COLUMNS + COGNEE_EXTRA_STATS
    if not scored_sorted:
        return (
            pd.DataFrame(columns=MEMORY_COLUMNS),
            pd.DataFrame(columns=cols_stats),
            events.to_dataframe(),
            {
                "n_days_added": 0,
                "total_truncated": 0,
                "forget_failed": 0,
                "failure_types": {},
                "days_recovered": 0,
                "uncognified_days_at_end": 0,
                "snapshots_with_uncognified": 0,
                "uncognified_day_snapshots_total": 0,
            },
        )

    tc = TokenCounter(tokenizer)
    scored_set = set(scored_sorted)
    max_scored = scored_sorted[-1]
    session = session_factory(int(adm.hadm_id))

    item_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    acc = {
        "llm_calls": 0,
        "failures": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "adds": 0,
        "empty_adds": 0,
        "created": 0,
        "retry_cap_hits": 0,
    }
    interval_seconds = 0.0
    n_days_added = 0
    total_truncated = 0
    forget_failed = 0
    failure_types: dict[str, int] = {}
    uncognified_days = 0
    days_recovered = 0
    snapshots_with_uncognified = 0
    uncognified_day_snapshots_total = 0

    try:
        for d in range(1, max_scored + 1):
            day_text = adm.block(d).render("both")

            # 1. BEFORE ingesting day d: snapshot memory built strictly from days 1..d-1.
            if d in scored_set:
                t_q = time.perf_counter()
                events.record("snapshot", d)
                tiered_items: list[tuple[str, str]] = []
                if d >= 2 and n_days_added > 0:
                    query = _clip_text(f"{adm.header}\n{day_text}", max_query_chars)
                    try:
                        tiered_items = list(session.snapshot(query))
                    except Exception as exc:
                        acc["failures"] += 1
                        _merge_counts(failure_types, {_safe_error_type(exc): 1})
                        tiered_items = []
                interval_seconds += time.perf_counter() - t_q

                if uncognified_days > 0:
                    snapshots_with_uncognified += 1
                    uncognified_day_snapshots_total += int(uncognified_days)

                tok_sum = tok_graph = tok_chunk = 0
                for rank, (tier, txt) in enumerate(tiered_items):
                    item_rows.append(
                        {
                            "hadm_id": int(adm.hadm_id),
                            "day_index": int(d),
                            "rank": int(rank),
                            "text": txt,
                        }
                    )
                    nt = tc.count(txt)
                    if tier == TIER_SUMMARY or classify_item_tier(txt) == "summaries":
                        tok_sum += nt
                    elif tier == TIER_GRAPH or classify_item_tier(txt) == "graph":
                        tok_graph += nt
                    else:
                        tok_chunk += nt

                stat_rows.append(
                    {
                        "hadm_id": int(adm.hadm_id),
                        "day_index": int(d),
                        "n_llm_calls": int(acc["llm_calls"]),
                        "n_failures": int(acc["failures"]),
                        "seconds": float(interval_seconds),
                        "n_items": int(len(tiered_items)),
                        "prompt_tokens": int(acc["prompt_tokens"]),
                        "completion_tokens": int(acc["completion_tokens"]),
                        "n_adds": int(acc["adds"]),
                        "n_empty_adds": int(acc["empty_adds"]),
                        "n_memories_created": int(acc["created"]),
                        "tokens_summaries": int(tok_sum),
                        "tokens_graph": int(tok_graph),
                        "tokens_chunks": int(tok_chunk),
                        "retry_cap_hits": int(acc["retry_cap_hits"]),
                        "uncognified_days_at_snapshot": int(uncognified_days),
                    }
                )
                acc = {k: 0 for k in acc}
                interval_seconds = 0.0

            # 2. AFTER snapshot: ingest day d if any later day will be scored.
            if d < max_scored:
                t_a = time.perf_counter()
                events.record("add", d)
                prefix = f"{adm.header}\n\n" if d == 1 else ""
                payload = _clip_text(f"{prefix}{day_text}", max_day_chars)
                acc["adds"] += 1
                try:
                    st = session.add_day(payload)
                    acc["llm_calls"] += int(st.get("llm_calls", 0))
                    st_fail = int(st.get("failures", 0))
                    if st.get("failed") and st_fail == 0:
                        st_fail = 1
                    acc["failures"] += st_fail
                    _merge_counts(failure_types, st.get("failure_types"))
                    if st.get("failed") and not st.get("failure_types"):
                        _merge_counts(failure_types, {"AddDayFailed": 1})
                    acc["prompt_tokens"] += int(st.get("prompt_tokens", 0))
                    acc["completion_tokens"] += int(st.get("completion_tokens", 0))
                    acc["retry_cap_hits"] += int(st.get("retry_cap_hits", 0))
                    total_truncated += int(st.get("truncated_completions", 0))
                    created = int(st.get("nodes_created", 0)) + int(st.get("edges_created", 0))
                    acc["created"] += created
                    if st.get("failed") or created == 0:
                        acc["empty_adds"] += 1
                    if "uncognified_days" in st:
                        uncognified_days = int(st["uncognified_days"])
                        days_recovered += int(st.get("days_recovered", 0))
                    elif st.get("failed"):
                        uncognified_days += 1
                    else:
                        days_recovered += uncognified_days
                        uncognified_days = 0
                except Exception as exc:
                    acc["failures"] += 1
                    acc["empty_adds"] += 1
                    uncognified_days += 1
                    _merge_counts(failure_types, {_safe_error_type(exc): 1})
                n_days_added += 1
                interval_seconds += time.perf_counter() - t_a
    finally:
        try:
            closed_ok = session.close()
            if closed_ok is False:
                forget_failed = 1
        except Exception:
            forget_failed = 1

    items_df = pd.DataFrame(item_rows, columns=MEMORY_COLUMNS)
    stats_df = pd.DataFrame(stat_rows, columns=cols_stats)
    meta = {
        "n_days_added": int(n_days_added),
        "total_truncated": int(total_truncated),
        "forget_failed": int(forget_failed),
        "failure_types": failure_types,
        "days_recovered": int(days_recovered),
        "uncognified_days_at_end": int(uncognified_days),
        "snapshots_with_uncognified": int(snapshots_with_uncognified),
        "uncognified_day_snapshots_total": int(uncognified_day_snapshots_total),
    }
    return items_df, stats_df, events.to_dataframe(), meta


def _summarize_admission_result(
    items_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, Any]:
    def _s(col: str) -> int:
        return int(stats_df[col].sum()) if len(stats_df) and col in stats_df.columns else 0

    return {
        "rows": len(stats_df),
        "added": int(meta["n_days_added"]),
        "empty_adds": _s("n_empty_adds"),
        "created": _s("n_memories_created"),
        "items": len(items_df),
        "calls": _s("n_llm_calls"),
        "failures": _s("n_failures"),
        "failure_types": dict(meta.get("failure_types") or {}),
        "truncated": int(meta["total_truncated"]),
        "forget_failed": int(meta["forget_failed"]),
        "retry_cap_hits": _s("retry_cap_hits"),
        "days_recovered": int(meta["days_recovered"]),
        "uncognified_days_at_end": int(meta["uncognified_days_at_end"]),
        "snapshots_with_uncognified": int(meta["snapshots_with_uncognified"]),
        "uncognified_day_snapshots_total": int(meta["uncognified_day_snapshots_total"]),
        "ptok": _s("prompt_tokens"),
        "ctok": _s("completion_tokens"),
        "tok_summaries": _s("tokens_summaries"),
        "tok_graph": _s("tokens_graph"),
        "tok_chunks": _s("tokens_chunks"),
    }


def _worker_process_one(task: tuple[Admission, list[int], str]) -> dict[str, Any]:
    """Top-level picklable worker entry point for ``ProcessPoolExecutor``."""
    adm, scored_days, mem_root = task
    cfg = _WORKER_STATE["cfg"]

    def factory(hadm_id: int) -> _SyncCogneeSessionAdapter:
        inner = CogneeAdmissionSession(
            hadm_id,
            top_k=cfg["top_k"],
            top_k_summaries=cfg["top_k_summaries"],
            top_k_entities=cfg["top_k_entities"],
            top_k_facts=cfg["top_k_facts"],
            top_k_chunks=cfg["top_k_chunks"],
            max_edges_per_entity=cfg["max_edges_per_entity"],
            chunk_size=cfg["chunk_size"],
        )
        return _SyncCogneeSessionAdapter(inner, _WORKER_STATE["loop"])

    items_df, stats_df, events_df, meta = process_admission(
        adm,
        scored_days,
        factory,
        max_day_chars=cfg["max_day_chars"],
        max_query_chars=cfg["max_query_chars"],
    )
    write_admission_memories(Store(mem_root), COGNEE_SYSTEM, adm.hadm_id, items_df, stats_df, events_df)
    return _summarize_admission_result(items_df, stats_df, meta)


def _cleanup_worker_dir() -> None:
    loop = _WORKER_STATE.pop("loop", None)
    if loop is not None:
        try:
            loop.close()
        except Exception:
            pass
    root_dir = _WORKER_STATE.pop("root_dir", None)
    if root_dir and os.path.isdir(root_dir):
        shutil.rmtree(root_dir, ignore_errors=True)


def parse_shard(text: str | None) -> tuple[int, int]:
    """'i/k' -> (i, k) with 0 <= i < k; None -> (0, 1). Same rule as the Letta writer."""
    if not text:
        return 0, 1
    try:
        i, k = (int(x) for x in str(text).split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like i/k, got {text!r}") from None
    if k < 1 or not 0 <= i < k:
        raise ValueError(f"--shard needs 0 <= i < k, got {text!r}")
    return i, k


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase A Cognee writer (aggregates-only output).")
    p.add_argument("--data", required=True, help="dir or gs:// prefix with the four ms_* tables")
    p.add_argument("--out", required=True, help="dir or gs:// run root (writes under memories/cognee/)")
    p.add_argument("--base-url", default="http://localhost:8000/v1",
                   help="OpenAI-compatible localhost URL for vLLM")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                   help="served model name on the localhost vLLM server")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2",
                   help="local fastembed model")
    p.add_argument("--embed-dim", type=int, default=384)
    p.add_argument("--stage", default="s0", choices=["s0", "s1"])
    p.add_argument("--n-per-class", type=int, default=200,
                   help="matched cases and non-cases to select from Stage 0")
    p.add_argument("--salt", default=MEMORY_ADMISSION_SALT)
    p.add_argument("--max-admissions", type=int, default=None,
                   help="cap total selected admissions (balanced by y_adm; e.g. 20 for trial)")
    p.add_argument("--workers", type=int, default=8,
                   help="concurrent isolated worker processes")
    p.add_argument("--max-in-flight", type=int, default=48,
                   help="max concurrent in-flight LLM requests across all workers (0 = unbounded)")
    p.add_argument("--top-k", type=int, default=50, help="max ranked items saved per scored row")
    p.add_argument("--top-k-summaries", type=int, default=10)
    p.add_argument("--top-k-entities", type=int, default=15)
    p.add_argument("--top-k-facts", type=int, default=20)
    p.add_argument("--top-k-chunks", type=int, default=15)
    p.add_argument("--max-edges-per-entity", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=None,
                   help="optional chunk token size (default: cognee auto from embedder limit)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-day-chars", type=int, default=24_000)
    p.add_argument("--shard", default=None,
                   help="i/k: write only the selected admissions at list positions with index %% k == i, "
                        "so k GPUs can share one run; status goes to status-shard-i-of-k.json and the "
                        "whole-run checks are left to a final unsharded pass")
    p.add_argument("--max-query-chars", type=int, default=4_000)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--no-custom-prompt", dest="use_custom_prompt", action="store_false",
                   default=True, help="use cognee's default graph prompt without clinical focus")
    p.add_argument("--no-patch-retry", dest="patch_retry", action="store_false",
                   default=True, help="keep cognee's unpatched 240s outer tenacity retry on validation errors")
    return p


def run(
    argv: list[str] | None = None,
    *,
    session_factory: Callable[[int], Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run Phase A Cognee memory writing and return aggregate status."""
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
    scored_by_adm: dict[int, list[int]] = {
        int(h): sorted(int(d) for d in g["day_index"].unique())
        for h, g in scored_df.groupby("hadm_id")
    }

    # A shard owns the admissions at positions i, i + k, ... of the selected list. The list is the
    # same on every GPU (hash-ranked, no randomness), so shards never overlap and together cover
    # every selected admission.
    shard_i, shard_k = parse_shard(args.shard)
    mine = [h for pos, h in enumerate(selected_hadms) if pos % shard_k == shard_i]
    status_file = (f"{COGNEE_SYSTEM}/status.json" if shard_k == 1
                   else f"{COGNEE_SYSTEM}/status-shard-{shard_i}-of-{shard_k}.json")
    done_before = completed_admissions(mem_store, COGNEE_SYSTEM) & set(mine)
    todo_hadms = [h for h in mine if h not in done_before]
    admissions = (
        build_admissions(adm_df, events_df, notes_df, hadm_ids=selected_hadms)
        if selected_hadms else {}
    )
    del adm_df, days_df, events_df, notes_df

    req_workers = max(1, int(args.workers))
    max_in_flight = max(0, int(args.max_in_flight))
    if max_in_flight > 0:
        effective_workers = min(req_workers, max_in_flight)
        per_worker_in_flight = max(1, max_in_flight // effective_workers)
    else:
        effective_workers = req_workers
        per_worker_in_flight = 0

    agg: dict[str, Any] = {
        "system": COGNEE_SYSTEM,
        "cognee_version": installed_cognee_version(),
        "model": args.model,
        "embed_model": args.embed_model,
        "embed_dim": args.embed_dim,
        "base_url": base_url,
        "stage": args.stage,
        "n_per_class": args.n_per_class,
        "salt": args.salt,
        "max_admissions": args.max_admissions,
        "top_k": args.top_k,
        "top_k_summaries": args.top_k_summaries,
        "top_k_entities": args.top_k_entities,
        "top_k_facts": args.top_k_facts,
        "top_k_chunks": args.top_k_chunks,
        "summary_method": "from_extraction",
        "use_custom_prompt": bool(args.use_custom_prompt),
        "clinical_instructions": CLINICAL_CUSTOM_INSTRUCTIONS if args.use_custom_prompt else None,
        "retry_policy_patched": bool(args.patch_retry),
        "retry_policy_note": (
            "Outer tenacity retry disabled for pydantic ValidationError/JSONDecodeError after "
            "litellm_native's 3 self-correcting validation retries."
            if args.patch_retry else "Unpatched cognee default retry policy."
        ),
        "workers": effective_workers,
        "max_in_flight": max_in_flight,
        "llm_max_concurrent_requests_per_worker": per_worker_in_flight,
        "max_tokens": int(args.max_tokens),
        "timeout": float(args.timeout),
        "shard": f"{shard_i}/{shard_k}",
        "admissions_selected_all_shards": len(selected_hadms),
        "admissions_selected": len(mine),
        "admissions_done_before": len(done_before),
        "admissions_done_now": 0,
        "admissions_failed": 0,
        "admissions_unfinished": len(todo_hadms),
        "scored_rows_now": 0,
        "days_added_now": 0,
        "empty_adds_now": 0,
        "memories_created_now": 0,
        "items_written_now": 0,
        "llm_calls_now": 0,
        "failures_now": 0,
        "failure_types": {},
        "forget_failures_now": 0,
        "truncated_completions_now": 0,
        "retry_cap_hits_now": 0,
        "days_recovered_by_retry_now": 0,
        "snapshots_with_uncognified_days_now": 0,
        "uncognified_day_snapshots_total_now": 0,
        "uncognified_days_at_end_now": 0,
        "prompt_tokens_now": 0,
        "completion_tokens_now": 0,
        "saved_tokens_summaries_now": 0,
        "saved_tokens_graph_now": 0,
        "saved_tokens_chunks_now": 0,
        "wall_seconds": 0.0,
    }

    log(
        f"[cognee_writer] version={agg['cognee_version']} selected={len(selected_hadms)} "
        f"already_done={len(done_before)} todo={len(todo_hadms)} workers={effective_workers} "
        f"max_in_flight={max_in_flight} (per_worker={per_worker_in_flight}) "
        f"timeout={args.timeout:.0f}s retry_patched={agg['retry_policy_patched']}"
    )

    def _finalize_rates() -> None:
        elapsed = max(time.time() - t_start, 1e-9)
        agg["wall_seconds"] = round(elapsed, 2)
        agg["admissions_unfinished"] = int(
            agg["admissions_selected"] - (agg["admissions_done_before"] + agg["admissions_done_now"])
        )
        added = max(agg["days_added_now"], 1)
        agg["calls_per_day"] = round(agg["llm_calls_now"] / added, 3)
        agg["prompt_tokens_per_day"] = round(agg["prompt_tokens_now"] / added, 1)
        agg["completion_tokens_per_day"] = round(agg["completion_tokens_now"] / added, 1)
        agg["share_empty_adds"] = round(agg["empty_adds_now"] / added, 4)
        agg["failure_rate"] = round(
            agg["failures_now"] / max(agg["llm_calls_now"] + agg["scored_rows_now"], 1), 4
        )
        agg["failure_types"] = dict(
            sorted(agg["failure_types"].items(), key=lambda kv: (-kv[1], kv[0]))
        )
        agg["mean_items_per_row"] = round(
            agg["items_written_now"] / max(agg["scored_rows_now"], 1), 2
        )
        total_tok = agg["prompt_tokens_now"] + agg["completion_tokens_now"]
        agg["tokens_per_second"] = round(total_tok / elapsed, 1)
        agg["completion_tokens_per_second"] = round(agg["completion_tokens_now"] / elapsed, 1)
        saved_tier_total = (
            agg["saved_tokens_summaries_now"]
            + agg["saved_tokens_graph_now"]
            + agg["saved_tokens_chunks_now"]
        )
        if saved_tier_total > 0:
            agg["saved_tier_share"] = {
                "summaries": round(agg["saved_tokens_summaries_now"] / saved_tier_total, 4),
                "graph": round(agg["saved_tokens_graph_now"] / saved_tier_total, 4),
                "chunks": round(agg["saved_tokens_chunks_now"] / saved_tier_total, 4),
            }
        else:
            agg["saved_tier_share"] = {"summaries": 0.0, "graph": 0.0, "chunks": 0.0}

    def _accumulate(res: dict[str, Any]) -> None:
        agg["admissions_done_now"] += 1
        agg["scored_rows_now"] += res["rows"]
        agg["days_added_now"] += res["added"]
        agg["empty_adds_now"] += res["empty_adds"]
        agg["memories_created_now"] += res["created"]
        agg["items_written_now"] += res["items"]
        agg["llm_calls_now"] += res["calls"]
        agg["failures_now"] += res["failures"]
        _merge_counts(agg["failure_types"], res.get("failure_types"))
        agg["forget_failures_now"] += res.get("forget_failed", 0)
        agg["truncated_completions_now"] += res["truncated"]
        agg["retry_cap_hits_now"] += res["retry_cap_hits"]
        agg["days_recovered_by_retry_now"] += res.get("days_recovered", 0)
        agg["snapshots_with_uncognified_days_now"] += res.get("snapshots_with_uncognified", 0)
        agg["uncognified_day_snapshots_total_now"] += res.get("uncognified_day_snapshots_total", 0)
        agg["uncognified_days_at_end_now"] += res.get("uncognified_days_at_end", 0)
        agg["prompt_tokens_now"] += res["ptok"]
        agg["completion_tokens_now"] += res["ctok"]
        agg["saved_tokens_summaries_now"] += res["tok_summaries"]
        agg["saved_tokens_graph_now"] += res["tok_graph"]
        agg["saved_tokens_chunks_now"] += res["tok_chunks"]

    def _maybe_log(done_count: int) -> None:
        step = max(1, min(10, len(todo_hadms)))
        if done_count % step == 0 or done_count == len(todo_hadms):
            _finalize_rates()
            mem_store.write_json(status_file, agg)
            log(
                f"[cognee_writer] {agg['admissions_done_before'] + agg['admissions_done_now']}/"
                f"{agg['admissions_selected']} adm (failed={agg['admissions_failed']}, "
                f"unfinished={agg['admissions_unfinished']}) | rows={agg['scored_rows_now']} "
                f"items/row={agg['mean_items_per_row']:.1f} calls/day={agg['calls_per_day']:.2f} "
                f"empty_adds={100 * agg['share_empty_adds']:.1f}% trunc={agg['truncated_completions_now']} "
                f"retry_cap={agg['retry_cap_hits_now']} fail={agg['failures_now']} "
                f"uncog_snap={agg['snapshots_with_uncognified_days_now']} "
                f"recov={agg['days_recovered_by_retry_now']} "
                f"tok/s={agg['tokens_per_second']:.0f} t={agg['wall_seconds']:.0f}s"
            )

    if todo_hadms:
        n_workers = max(1, min(effective_workers, len(todo_hadms)))
        worker_in_flight = (
            max(1, max_in_flight // n_workers) if max_in_flight > 0 else 0
        )
        agg["workers"] = n_workers
        agg["llm_max_concurrent_requests_per_worker"] = worker_in_flight
        if session_factory is not None:
            # In-process ThreadPool path for unit-test stub sessions.
            def _run_stub(h: int) -> dict[str, Any]:
                items_df, stats_df, ev_df, meta = process_admission(
                    admissions[h],
                    scored_by_adm.get(h, []),
                    session_factory,
                    max_day_chars=args.max_day_chars,
                    max_query_chars=args.max_query_chars,
                )
                write_admission_memories(mem_store, COGNEE_SYSTEM, h, items_df, stats_df, ev_df)
                return _summarize_admission_result(items_df, stats_df, meta)

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_stub, h) for h in todo_hadms]
                for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                    try:
                        _accumulate(fut.result())
                    except Exception as exc:
                        agg["admissions_failed"] += 1
                        agg["last_failure_type"] = _safe_error_type(exc)
                        _merge_counts(agg["failure_types"], {_safe_error_type(exc): 1})
                    _maybe_log(k)
        else:
            # Isolated ProcessPoolExecutor path for real cognee==1.6.11 runs.
            worker_cfg = {
                "base_url": base_url,
                "model": args.model,
                "embed_model": args.embed_model,
                "embed_dim": args.embed_dim,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "timeout": args.timeout,
                "llm_max_concurrent_requests": worker_in_flight,
                "top_k": args.top_k,
                "top_k_summaries": args.top_k_summaries,
                "top_k_entities": args.top_k_entities,
                "top_k_facts": args.top_k_facts,
                "top_k_chunks": args.top_k_chunks,
                "max_edges_per_entity": args.max_edges_per_entity,
                "chunk_size": args.chunk_size,
                "max_day_chars": args.max_day_chars,
                "max_query_chars": args.max_query_chars,
                "use_custom_prompt": args.use_custom_prompt,
                "patch_retry": args.patch_retry,
            }
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(worker_cfg,),
            ) as pool:
                try:
                    tasks = [
                        (admissions[h], scored_by_adm.get(h, []), mem_store.root)
                        for h in todo_hadms
                    ]
                    futs = [pool.submit(_worker_process_one, t) for t in tasks]
                    for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                        try:
                            _accumulate(fut.result())
                        except Exception as exc:
                            agg["admissions_failed"] += 1
                            agg["last_failure_type"] = _safe_error_type(exc)
                            _merge_counts(agg["failure_types"], {_safe_error_type(exc): 1})
                        _maybe_log(k)
                finally:
                    # Best-effort temp dir cleanup in each live worker.
                    try:
                        clean_futs = [pool.submit(_cleanup_worker_dir) for _ in range(n_workers)]
                        for cf in clean_futs:
                            cf.result(timeout=10)
                    except Exception:
                        pass

    _finalize_rates()
    if shard_k > 1:
        # Other shards may still be writing, and the whole-run checks read every admission. They
        # are run once, by a final unsharded pass on a CPU machine, not on each paid GPU.
        agg["quality"] = None
        agg["admissions_done_all_shards"] = len(completed_admissions(mem_store, COGNEE_SYSTEM) & selected_set)
        mem_store.write_json(status_file, agg)
        log(
            f"[cognee_writer] shard {shard_i}/{shard_k} done: unfinished={agg['admissions_unfinished']} "
            f"failed={agg['admissions_failed']} fail={agg['failures_now']} "
            f"done_all_shards={agg['admissions_done_all_shards']}/{len(selected_hadms)} "
            f"(whole-run checks: run the final unsharded pass)"
        )
        return agg
    quality = summarize_memory_quality(mem_store.root, COGNEE_SYSTEM, admissions, scored_df)
    tier_by_budget = summarize_cognee_tier_shares(mem_store.root, admissions, scored_df)
    agg["quality"] = quality
    agg["event_audit"] = quality["event_audit"]
    agg["tier_share_by_budget"] = tier_by_budget
    mem_store.write_json(status_file, agg)

    ea = quality["event_audit"]
    t1 = tier_by_budget["1000"]
    t4 = tier_by_budget["4000"]
    t16 = tier_by_budget["16000"]
    log(
        f"[cognee_writer] done: unfinished={agg['admissions_unfinished']} "
        f"failed={agg['admissions_failed']} forget_fail={agg['forget_failures_now']} | "
        f"check_B: adm={ea['admissions_processed']} "
        f"adds={ea['adds_logged']} snapshots={ea['snapshots_taken']} violations={ea['violations']} | "
        f"check_E: empty_rows={100 * quality['share_empty_memory']:.1f}% "
        f"empty_adds={100 * quality['share_empty_adds']:.1f}% "
        f"items_med={quality['items_per_row_median']:.1f} tok_med={quality['tokens_per_row_median']:.0f} "
        f"grounding_mean={quality['grounding_mean']:.3f} p10={quality['grounding_p10']:.3f} "
        f"calls/day={agg['calls_per_day']:.2f} ptok/day={agg['prompt_tokens_per_day']:.0f} "
        f"ctok/day={agg['completion_tokens_per_day']:.0f} "
        f"retry_cap={agg['retry_cap_hits_now']} uncog_snap={agg['snapshots_with_uncognified_days_now']} "
        f"recov={agg['days_recovered_by_retry_now']} "
        f"failure_types={agg['failure_types']} tok/s={agg['tokens_per_second']:.0f}"
    )
    log(
        f"[cognee_writer] tier_share (sum/graph/chunk): "
        f"1K={t1['summaries_share']:.2f}/{t1['graph_share']:.2f}/{t1['chunks_share']:.2f} "
        f"4K={t4['summaries_share']:.2f}/{t4['graph_share']:.2f}/{t4['chunks_share']:.2f} "
        f"16K={t16['summaries_share']:.2f}/{t16['graph_share']:.2f}/{t16['chunks_share']:.2f}"
    )
    if ea["violations"] != 0:
        raise RuntimeError(f"Check B order audit failed: {ea}")
    return agg


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
