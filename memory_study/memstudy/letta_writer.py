"""Phase A memory writer for Letta (server ``letta==0.16.8``, client ``letta-client`` 1.11).

Letta 0.16.8 is the last release of the design with self-editing core memory blocks and
archival memory (the product the proposal means); the ``letta`` package on PyPI has since
become a different tool. It must be installed with dependencies as of its release date
(``uv pip install --exclude-newer 2026-05-20T00:00:00Z "letta[server,postgres]==0.16.8"``) and
needs Postgres with pgvector. ``pod_letta_setup.sh`` does that on the pod.

For each selected admission one fresh Letta agent is created. Days are sent to it in order,
one user message per day, and it manages its own memory with its standard tools. For every
scored day ``n`` the memory is read BEFORE day ``n`` is sent, with read-only calls only
(block retrieve and passage search; never an agent turn, which would put the query into the
agent's context). Saved items: the lines of the ``patient_state`` block first, then archival
search hits for a query built from day ``n``'s block.

Same contract, files, selection, event log and checks as ``mem0_writer`` (``memory_io`` /
``memory_checks``).

Privacy and network rules:
- the Letta server, the LLM endpoint and the embedding endpoint must all be loopback URLs;
- the agent's model handle is ``vllm/<served model>`` and its embedding config points at the
  local endpoint; the ``letta/letta-free`` handles (which call Letta's servers) are refused;
- stdout and ``status.json`` hold aggregates only: no ids, no note text, no memory text.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
import uuid
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd

from .memory_checks import EventLog, summarize_memory_quality
from .memory_io import (
    MEMORY_ADMISSION_SALT,
    MEMORY_COLUMNS,
    STATS_COLUMNS,
    completed_admissions,
    select_memory_admissions,
    write_admission_memories,
)
from .render import Admission, build_admissions
from .storage import Store

LETTA_SYSTEM = "letta"
PINNED_LETTA_SERVER = "0.16.8"
STATE_BLOCK = "patient_state"
EMPTY_STATE = "(nothing recorded yet)"

# Kept word-for-word parallel in clinical content with mem0_writer.CLINICAL_CUSTOM_INSTRUCTIONS.
PERSONA = (
    "You maintain the running clinical memory for one hospitalized patient. Each message is the "
    "record of one hospital day. After reading it, update your memory with concise, "
    "self-contained clinical facts relevant to hospital-onset infection risk: indwelling devices "
    "(central venous lines, mechanical ventilation, urinary catheters) and placement or removal "
    "days, systemic antibiotic starts and continuing courses, fever or hemodynamic vital sign "
    "trends, abnormal WBC/lactate/inflammatory lab trends, cultures drawn (culture results are "
    "withheld), invasive or surgical procedures, wounds, and clinical deterioration or "
    "improvement. Include the hospital day number in each fact. Only state facts supported by "
    "the record. Keep the patient_state block as a short current summary, one fact per line, "
    "and store further detail in archival memory."
)
DAY_PREFIX = "Record for the next hospital day. Update your memory.\n\n"
MEMORY_TOOLS = frozenset({
    "core_memory_append", "core_memory_replace", "memory_insert", "memory_replace",
    "memory_rethink", "memory", "memory_apply_patch", "archival_memory_insert",
})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_loopback_url(url: str, what: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"{what} must be a loopback http(s) URL, got {url!r}")
    return url.rstrip("/")


def _clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head - 32
    if tail <= 0:
        return text[:max_chars]
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


def state_lines(value: str | None) -> list[str]:
    """The patient_state block as ranked items, one per non-empty line (small budgets keep the top)."""
    out: list[str] = []
    for line in (value or "").splitlines():
        s = line.strip().lstrip("-*• ").strip()
        if s and s != EMPTY_STATE and s not in out:
            out.append(s)
    return out


def _passage_texts(resp: Any) -> list[str]:
    """Texts from a passages.search response, in the order returned (most relevant first)."""
    results = getattr(resp, "results", None)
    if results is None:
        results = resp if isinstance(resp, (list, tuple)) else []
    out: list[str] = []
    for r in results:
        obj = getattr(r, "passage", None) or r
        txt = None
        for name in ("content", "text"):
            txt = getattr(obj, name, None) if not isinstance(obj, dict) else obj.get(name)
            if txt:
                break
        if txt and str(txt).strip() and str(txt).strip() not in out:
            out.append(str(txt).strip())
    return out


def _turn_stats(resp: Any) -> dict[str, int]:
    """Counts from one messages.create response (no text is kept)."""
    usage = getattr(resp, "usage", None)
    msgs = getattr(resp, "messages", None) or []
    tool_calls = tool_errors = memory_edits = 0
    for m in msgs:
        kind = getattr(m, "message_type", "") or ""
        if kind == "tool_call_message":
            tool_calls += 1
            call = getattr(m, "tool_call", None)
            name = getattr(call, "name", None) if call is not None else None
            if name in MEMORY_TOOLS:
                memory_edits += 1
        elif kind == "tool_return_message" and (getattr(m, "status", "") or "") == "error":
            tool_errors += 1
    return {
        "steps": int(getattr(usage, "step_count", 0) or 0),
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "tool_calls": tool_calls, "tool_errors": tool_errors, "memory_edits": memory_edits,
    }


class LettaSession:
    """One Letta agent for one admission. Thin wrapper so tests can substitute a fake."""

    def __init__(self, client: Any, *, model_handle: str, embedding_config: dict[str, Any],
                 context_window: int, max_steps: int, timeout: float) -> None:
        self.client = client
        self.max_steps = max_steps
        self.timeout = timeout
        agent = client.agents.create(
            name=f"adm-{uuid.uuid4().hex[:12]}",   # random: no patient identifier in the server
            model=model_handle,
            embedding_config=embedding_config,
            context_window_limit=context_window,
            memory_blocks=[{"label": "persona", "value": PERSONA},
                           {"label": STATE_BLOCK, "value": EMPTY_STATE}],
            tools=["archival_memory_insert", "archival_memory_search"],
            include_base_tools=True,
        )
        self.agent_id = agent.id

    def read_state(self) -> str:
        return self.client.agents.blocks.retrieve(STATE_BLOCK, agent_id=self.agent_id).value or ""

    def search_archival(self, query: str, top_k: int) -> list[str]:
        return _passage_texts(self.client.agents.passages.search(self.agent_id, query=query, top_k=top_k))

    def send_day(self, content: str) -> dict[str, int]:
        resp = self.client.agents.messages.create(self.agent_id, input=content,
                                                  max_steps=self.max_steps, timeout=self.timeout)
        return _turn_stats(resp)

    def close(self) -> None:
        try:
            self.client.agents.delete(self.agent_id)
        except Exception:
            pass


LETTA_EXTRA_STATS = ["n_steps", "n_tool_calls", "n_tool_errors", "n_memory_edits"]


def process_admission(
    adm: Admission,
    scored_days: list[int],
    session_factory: Callable[[], Any],
    *,
    top_k: int = 30,
    max_day_chars: int = 24_000,
    max_query_chars: int = 4_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Send one admission's days to its agent in order; snapshot memory before each scored day.

    Returns ``(items_df, stats_df, events_df, n_days_sent)``.
    """
    scored_sorted = sorted(set(int(d) for d in scored_days))
    events = EventLog(adm.hadm_id)
    if not scored_sorted:
        return (pd.DataFrame(columns=MEMORY_COLUMNS),
                pd.DataFrame(columns=STATS_COLUMNS + LETTA_EXTRA_STATS), events.to_dataframe(), 0)
    scored_set, max_scored = set(scored_sorted), scored_sorted[-1]
    session = session_factory()
    item_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    acc = {k: 0 for k in ("calls", "failures", "prompt_tokens", "completion_tokens", "adds",
                          "empty_adds", "edits", "steps", "tool_calls", "tool_errors")}
    seconds = 0.0
    n_sent = 0
    try:
        for d in range(1, max_scored + 1):
            day_text = adm.block(d).render("both")

            # 1. BEFORE day d is sent: read memory built from days 1..d-1 (read-only calls).
            if d in scored_set:
                t0 = time.perf_counter()
                events.record("snapshot", d)
                items: list[str] = []
                if d >= 2 and n_sent > 0:
                    try:
                        items = state_lines(session.read_state())
                        query = _clip_text(f"{adm.header}\n{day_text}", max_query_chars)
                        for txt in session.search_archival(query, top_k):
                            if txt not in items:
                                items.append(txt)
                    except Exception:
                        acc["failures"] += 1
                seconds += time.perf_counter() - t0
                for rank, txt in enumerate(items):
                    item_rows.append({"hadm_id": int(adm.hadm_id), "day_index": int(d),
                                      "rank": int(rank), "text": txt})
                stat_rows.append({
                    "hadm_id": int(adm.hadm_id), "day_index": int(d),
                    "n_llm_calls": acc["calls"], "n_failures": acc["failures"], "seconds": float(seconds),
                    "n_items": len(items), "prompt_tokens": acc["prompt_tokens"],
                    "completion_tokens": acc["completion_tokens"], "n_adds": acc["adds"],
                    "n_empty_adds": acc["empty_adds"], "n_memories_created": acc["edits"],
                    "n_steps": acc["steps"], "n_tool_calls": acc["tool_calls"],
                    "n_tool_errors": acc["tool_errors"], "n_memory_edits": acc["edits"],
                })
                acc = {k: 0 for k in acc}
                seconds = 0.0

            # 2. AFTER the snapshot: send day d if a later scored day needs it.
            if d < max_scored:
                t0 = time.perf_counter()
                events.record("add", d)
                prefix = f"{adm.header}\n\n" if d == 1 else ""
                content = DAY_PREFIX + _clip_text(f"{prefix}{day_text}", max_day_chars)
                acc["adds"] += 1
                try:
                    st = session.send_day(content)
                    acc["calls"] += st["steps"]
                    acc["steps"] += st["steps"]
                    acc["prompt_tokens"] += st["prompt_tokens"]
                    acc["completion_tokens"] += st["completion_tokens"]
                    acc["tool_calls"] += st["tool_calls"]
                    acc["tool_errors"] += st["tool_errors"]
                    acc["edits"] += st["memory_edits"]
                    if st["memory_edits"] == 0:
                        acc["empty_adds"] += 1   # the agent read the day and changed nothing
                except Exception:
                    acc["failures"] += 1
                    acc["empty_adds"] += 1
                n_sent += 1
                seconds += time.perf_counter() - t0
    finally:
        session.close()

    items_df = pd.DataFrame(item_rows, columns=MEMORY_COLUMNS)
    stats_df = pd.DataFrame(stat_rows, columns=STATS_COLUMNS + LETTA_EXTRA_STATS)
    return items_df, stats_df, events.to_dataframe(), n_sent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase A Letta writer (aggregates-only output).")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, help="run root (writes under memories/letta/)")
    p.add_argument("--letta-url", default="http://localhost:8283", help="local Letta server")
    p.add_argument("--base-url", default="http://localhost:8000/v1",
                   help="local vLLM endpoint (the Letta server reads it from VLLM_API_BASE; checked here)")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct", help="served model id")
    p.add_argument("--embed-url", default="http://localhost:8001/v1", help="local OpenAI-compatible embeddings")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embed-dim", type=int, default=384)
    p.add_argument("--context-window", type=int, default=28_000,
                   help="agent context limit; must hold a clipped day, the tool schemas, the blocks "
                        "and a prior turn, and stay under the served model length")
    p.add_argument("--max-steps", type=int, default=4, help="agent steps (LLM calls) per day message")
    p.add_argument("--stage", default="s0", choices=["s0", "s1"])
    p.add_argument("--n-per-class", type=int, default=200)
    p.add_argument("--salt", default=MEMORY_ADMISSION_SALT)
    p.add_argument("--max-admissions", type=int, default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard", default=None,
                   help="i/k: write only the selected admissions at positions with index %% k == i, "
                        "so k pods can share one run (status goes to status-shard-i-of-k.json)")
    p.add_argument("--top-k", type=int, default=30, help="archival hits saved per scored row")
    p.add_argument("--max-day-chars", type=int, default=24_000)
    p.add_argument("--max-query-chars", type=int, default=4_000)
    p.add_argument("--timeout", type=float, default=600.0, help="seconds per day message")
    return p


def parse_shard(text: str | None) -> tuple[int, int]:
    """'i/k' -> (i, k) with 0 <= i < k; None -> (0, 1)."""
    if not text:
        return 0, 1
    try:
        i, k = (int(x) for x in str(text).split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like i/k, got {text!r}") from None
    if k < 1 or not 0 <= i < k:
        raise ValueError(f"--shard needs 0 <= i < k, got {text!r}")
    return i, k


def make_client(letta_url: str):
    from letta_client import Letta   # imported here so the package works without it installed

    return Letta(base_url=letta_url)


def run(argv: list[str] | None = None, *, client: Any = None,
        session_factory: Callable[[], Any] | None = None,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    letta_url = validate_loopback_url(args.letta_url, "--letta-url")
    validate_loopback_url(args.base_url, "--base-url")
    embed_url = validate_loopback_url(args.embed_url, "--embed-url")
    if any(str(v).strip().lower().startswith("letta/") for v in (args.model, args.embed_model)):
        raise ValueError("letta/* handles call Letta's own servers and are not allowed")
    t_start = time.time()

    data_store = Store(args.data)
    mem_store = Store(Store(args.out).url("memories"))
    adm_df = data_store.read_parquet("ms_sample_adm")
    days_df = data_store.read_parquet("ms_days")
    events_df = data_store.read_parquet("ms_events")
    notes_df = data_store.read_parquet("ms_notes")

    selected = select_memory_admissions(adm_df, days_df, n_per_class=args.n_per_class, salt=args.salt,
                                        max_admissions=args.max_admissions)
    selected_set = set(selected)
    mask = days_df["scored"].fillna(False).astype(bool)
    if args.stage == "s0":
        mask &= days_df["in_stage0"].fillna(False).astype(bool)
    scored_df = days_df.loc[mask & days_df["hadm_id"].isin(selected_set), ["hadm_id", "day_index"]]
    scored_by_adm = {int(h): sorted(int(d) for d in g["day_index"].unique())
                     for h, g in scored_df.groupby("hadm_id")}

    # A shard owns the admissions at positions i, i + k, ... of the selected list. The list is
    # the same on every pod (hash-ranked, no randomness), so shards never overlap and together
    # cover every selected admission.
    shard_i, shard_k = parse_shard(args.shard)
    mine = [h for pos, h in enumerate(selected) if pos % shard_k == shard_i]
    status_file = (f"{LETTA_SYSTEM}/status.json" if shard_k == 1
                   else f"{LETTA_SYSTEM}/status-shard-{shard_i}-of-{shard_k}.json")
    done_before = completed_admissions(mem_store, LETTA_SYSTEM) & set(mine)
    todo = [h for h in mine if h not in done_before]
    # Checks at the end read every selected admission's source text, so build them all.
    admissions = build_admissions(adm_df, events_df, notes_df, hadm_ids=selected) if selected else {}
    del adm_df, days_df, events_df, notes_df

    if session_factory is None:
        embedding_config = {
            "embedding_endpoint_type": "openai", "embedding_endpoint": embed_url,
            "embedding_model": args.embed_model, "embedding_dim": args.embed_dim,
            "embedding_chunk_size": 300,
        }

        def session_factory() -> Any:
            # One HTTP client per agent: day messages are long requests, and a shared pool
            # across worker threads would queue them.
            return LettaSession(client or make_client(letta_url), model_handle=f"vllm/{args.model}",
                                embedding_config=embedding_config, context_window=args.context_window,
                                max_steps=args.max_steps, timeout=args.timeout)

    agg: dict[str, Any] = {
        "system": LETTA_SYSTEM, "letta_server": PINNED_LETTA_SERVER, "model": args.model,
        "embed_model": args.embed_model, "context_window": args.context_window,
        "max_steps": args.max_steps, "top_k": args.top_k, "workers": args.workers, "stage": args.stage,
        "n_per_class": args.n_per_class, "max_admissions": args.max_admissions, "persona": PERSONA,
        "shard": f"{shard_i}/{shard_k}", "admissions_selected_all_shards": len(selected),
        "admissions_selected": len(mine), "admissions_done_before": len(done_before),
        "admissions_done_now": 0, "admissions_failed": 0, "scored_rows_now": 0, "days_sent_now": 0,
        "items_written_now": 0, "llm_calls_now": 0, "failures_now": 0, "empty_adds_now": 0,
        "tool_calls_now": 0, "tool_errors_now": 0, "memory_edits_now": 0,
        "prompt_tokens_now": 0, "completion_tokens_now": 0,
    }
    log(f"[letta_writer] selected={len(mine)} (shard {shard_i}/{shard_k} of {len(selected)}) "
        f"already_done={len(done_before)} todo={len(todo)} workers={args.workers}")

    def one(hadm_id: int) -> dict[str, int]:
        items_df, stats_df, ev_df, n_sent = process_admission(
            admissions[hadm_id], scored_by_adm.get(hadm_id, []), session_factory,
            top_k=args.top_k, max_day_chars=args.max_day_chars, max_query_chars=args.max_query_chars)
        write_admission_memories(mem_store, LETTA_SYSTEM, hadm_id, items_df, stats_df, ev_df)
        s = lambda c: int(stats_df[c].sum()) if len(stats_df) else 0
        return {"rows": len(stats_df), "sent": n_sent, "items": len(items_df), "calls": s("n_llm_calls"),
                "failures": s("n_failures"), "empty": s("n_empty_adds"), "tool_calls": s("n_tool_calls"),
                "tool_errors": s("n_tool_errors"), "edits": s("n_memory_edits"),
                "ptok": s("prompt_tokens"), "ctok": s("completion_tokens")}

    def rates() -> None:
        el = max(time.time() - t_start, 1e-9)
        agg["wall_seconds"] = round(el, 1)
        agg["admissions_unfinished"] = (agg["admissions_selected"] - agg["admissions_done_before"]
                                        - agg["admissions_done_now"])
        sent = max(agg["days_sent_now"], 1)
        agg["calls_per_day"] = round(agg["llm_calls_now"] / sent, 3)
        agg["share_empty_adds"] = round(agg["empty_adds_now"] / sent, 4)
        agg["tool_error_rate"] = round(agg["tool_errors_now"] / max(agg["tool_calls_now"], 1), 4)
        agg["mean_items_per_row"] = round(agg["items_written_now"] / max(agg["scored_rows_now"], 1), 2)
        agg["tokens_per_second"] = round((agg["prompt_tokens_now"] + agg["completion_tokens_now"]) / el, 1)
        agg["completion_tokens_per_second"] = round(agg["completion_tokens_now"] / el, 1)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(todo)))) as pool:
            futs = [pool.submit(one, h) for h in todo]
            for k, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                try:
                    r = fut.result()
                    agg["admissions_done_now"] += 1
                    for src, dst in (("rows", "scored_rows_now"), ("sent", "days_sent_now"),
                                     ("items", "items_written_now"), ("calls", "llm_calls_now"),
                                     ("failures", "failures_now"), ("empty", "empty_adds_now"),
                                     ("tool_calls", "tool_calls_now"), ("tool_errors", "tool_errors_now"),
                                     ("edits", "memory_edits_now"), ("ptok", "prompt_tokens_now"),
                                     ("ctok", "completion_tokens_now")):
                        agg[dst] += r[src]
                except Exception as e:
                    agg["admissions_failed"] += 1
                    agg["last_failure_type"] = type(e).__name__
                if k % max(1, min(10, len(todo))) == 0 or k == len(todo):
                    rates()
                    mem_store.write_json(status_file, agg)
                    log(f"[letta_writer] {agg['admissions_done_before'] + agg['admissions_done_now']}/"
                        f"{agg['admissions_selected']} adm (failed={agg['admissions_failed']}) | "
                        f"rows={agg['scored_rows_now']} items/row={agg['mean_items_per_row']:.1f} "
                        f"days={agg['days_sent_now']} no_edit={100 * agg['share_empty_adds']:.1f}% "
                        f"calls/day={agg['calls_per_day']:.2f} tool_err={100 * agg['tool_error_rate']:.1f}% "
                        f"fail={agg['failures_now']} tok/s={agg['tokens_per_second']:.0f} "
                        f"t={agg['wall_seconds']:.0f}s")

    rates()
    # The checks read whatever is saved for the whole run. While other shards are still writing,
    # only admissions that are complete in the store are expected to have records.
    done_all = completed_admissions(mem_store, LETTA_SYSTEM) & selected_set
    agg["admissions_done_all_shards"] = len(done_all)
    quality_scored = scored_df if shard_k == 1 else scored_df[scored_df["hadm_id"].isin(done_all)]
    quality = summarize_memory_quality(mem_store.root, LETTA_SYSTEM, admissions, quality_scored)
    agg["quality"] = quality
    agg["event_audit"] = quality["event_audit"]
    mem_store.write_json(status_file, agg)
    log(f"[letta_writer] done: unfinished={agg['admissions_unfinished']} failed={agg['admissions_failed']} | "
        f"check_B: adm={quality['event_audit']['admissions_processed']} "
        f"snapshots={quality['event_audit']['snapshots_taken']} "
        f"violations={quality['event_audit']['violations']} | "
        f"check_E: empty_rows={100 * quality['share_empty_memory']:.1f}% "
        f"items_med={quality['items_per_row_median']:.1f} tok_med={quality['tokens_per_row_median']:.0f} "
        f"grounding_mean={quality['grounding_mean']:.3f} p10={quality['grounding_p10']:.3f}")
    if quality["event_audit"]["violations"] != 0:
        raise RuntimeError(f"Check B order audit failed: {quality['event_audit']}")
    return agg


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
