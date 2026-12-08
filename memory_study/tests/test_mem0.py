"""Tests for shared memory I/O, SavedMemory (mem0/letta), and Phase A mem0_writer (synthetic data)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from memstudy import prompt as P
from memstudy import runner as R
from memstudy.conditions import NO_LIMIT, Context, SavedMemory, get_condition
from memstudy.memory_checks import (
    EventLog,
    audit_event_log,
    check_concurrency_equivalence,
    check_synthetic_leaks,
    grounding_score,
    summarize_memory_quality,
)
from memstudy.memory_io import (
    EVENT_COLUMNS,
    MEMORY_ADMISSION_SALT,
    MEMORY_COLUMNS,
    MEMORY_DIR_ENV,
    STATS_COLUMNS,
    completed_admissions,
    load_saved_memories,
    select_memory_admissions,
    write_admission_memories,
)
from memstudy.mem0_writer import SharedEmbedder, run as run_mem0_writer, validate_loopback_url
from memstudy.render import build_admissions
from memstudy.storage import Store
from memstudy.synth import make_dataset, write_dataset
from memstudy.tokens import TokenCounter


# ---------------------------------------------------------------------------
# Admission selection & Parquet I/O
# ---------------------------------------------------------------------------


def test_select_memory_admissions_deterministic_balanced_and_requires_scored_day2():
    n = 600
    hadms = np.arange(10_000, 10_000 + n)
    adm = pd.DataFrame({
        "hadm_id": hadms,
        "y_adm": ([1] * 300) + ([0] * 300),
        "in_stage0": ([True] * 250 + [False] * 50) * 2,
    })
    # Give 220 of 250 Stage 0 non-cases a scored day>=2; leave 30 with no scored day (or only day 1).
    day_rows = []
    ineligible_neg = set(hadms[300:330])
    for h, in_s0 in zip(adm["hadm_id"], adm["in_stage0"]):
        if not in_s0:
            day_rows.append({"hadm_id": int(h), "day_index": 2, "scored": True, "in_stage0": False})
        elif int(h) in ineligible_neg:
            # Either unscored day 2 or scored day 1 (never eligible).
            day_rows.append({"hadm_id": int(h), "day_index": 1, "scored": True, "in_stage0": True})
            day_rows.append({"hadm_id": int(h), "day_index": 2, "scored": False, "in_stage0": True})
        else:
            day_rows.append({"hadm_id": int(h), "day_index": 2, "scored": True, "in_stage0": True})
    days = pd.DataFrame(day_rows)

    sel_a = select_memory_admissions(adm, days, n_per_class=200, salt=MEMORY_ADMISSION_SALT)
    sel_b = select_memory_admissions(
        adm.sample(frac=1.0, random_state=7), days.sample(frac=1.0, random_state=3), n_per_class=200
    )
    assert sel_a == sel_b
    assert len(sel_a) == 400
    assert not (set(sel_a) & ineligible_neg)
    sub = adm[adm["hadm_id"].isin(sel_a)]
    assert sub["in_stage0"].all()
    assert int((sub["y_adm"] == 1).sum()) == 200
    assert int((sub["y_adm"] == 0).sum()) == 200

    # Balanced 20-admission trial subset is a strict prefix of the 400-admission set.
    trial = select_memory_admissions(adm, days, n_per_class=200, max_admissions=20)
    assert len(trial) == 20
    assert set(trial) < set(sel_a)
    assert not (set(trial) & ineligible_neg)
    trial_sub = adm[adm["hadm_id"].isin(trial)]
    assert int((trial_sub["y_adm"] == 1).sum()) == 10
    assert int((trial_sub["y_adm"] == 0).sum()) == 10


def test_memory_checkpoint_roundtrip_and_flat_fallback(tmp_path):
    store = Store(str(tmp_path / "memories"))
    items = pd.DataFrame([
        {"hadm_id": 101, "day_index": 3, "rank": 1, "text": "Second ranked fact"},
        {"hadm_id": 101, "day_index": 3, "rank": 0, "text": "First ranked fact"},
    ])
    stats = pd.DataFrame([{
        "hadm_id": 101, "day_index": 3, "n_llm_calls": 2, "n_failures": 0,
        "seconds": 0.4, "n_items": 2, "prompt_tokens": 120, "completion_tokens": 30,
    }])
    write_admission_memories(store, "mem0", 101, items, stats)
    assert completed_admissions(store, "mem0") == {101}

    loaded = load_saved_memories(str(tmp_path / "memories"), "mem0")
    assert loaded == {(101, 3): ["First ranked fact", "Second ranked fact"]}

    # Also test flat layout (e.g., if another writer puts part-*.parquet directly under <system>/).
    flat = Store(str(tmp_path / "flat_mem"))
    flat.write_parquet("letta/part-0.parquet", items)
    flat.write_parquet("letta/stats-0.parquet", stats)
    loaded_flat = load_saved_memories(str(tmp_path / "flat_mem"), "letta")
    assert loaded_flat == {(101, 3): ["First ranked fact", "Second ranked fact"]}


# ---------------------------------------------------------------------------
# Phase B SavedMemory condition (mem0 & letta)
# ---------------------------------------------------------------------------


def test_saved_memory_config_budget_rank_order_and_empty_fallback(tmp_path, monkeypatch):
    assert R.Config.parse("mem0:both:4000").slug == "mem0__both__4000"
    assert R.Config.parse("letta:both:4000").slug == "letta__both__4000"
    assert R.Config.parse("cognee:both:4000").slug == "cognee__both__4000"

    data = make_dataset(n_pos=4, n_neg=4, seed=5)
    adms = build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])
    ctx = Context(TokenCounter(None), cap=130_000)

    adm_with_mem = next(a for a in adms.values() if max(a.blocks) >= 5)
    others = [a for a in adms.values() if a.hadm_id != adm_with_mem.hadm_id and max(a.blocks) >= 3]
    adm_empty_processed = others[0]
    adm_unprocessed = others[1]

    mem_root = tmp_path / "memories"
    store = Store(str(mem_root))
    # 6 items of ~120 tokens each so a tight budget must keep a strict rank prefix.
    rows = []
    for r in range(6):
        body = f"RANK-{r}-FACT " + ("clinical observation text " * 16)
        rows.append({"hadm_id": adm_with_mem.hadm_id, "day_index": 5, "rank": r, "text": body})
    # Deliberately shuffle rows before writing to verify rank sorting.
    items_df = pd.DataFrame(rows[::-1], columns=MEMORY_COLUMNS)
    stats_df = pd.DataFrame([{
        "hadm_id": adm_with_mem.hadm_id, "day_index": 5, "n_llm_calls": 4, "n_failures": 0,
        "seconds": 1.0, "n_items": 6, "prompt_tokens": 500, "completion_tokens": 100,
        "n_adds": 4, "n_empty_adds": 0, "n_memories_created": 6,
    }], columns=STATS_COLUMNS)
    empty_stats_df = pd.DataFrame([{
        "hadm_id": adm_empty_processed.hadm_id, "day_index": 3, "n_llm_calls": 2, "n_failures": 0,
        "seconds": 0.4, "n_items": 0, "prompt_tokens": 200, "completion_tokens": 20,
        "n_adds": 2, "n_empty_adds": 2, "n_memories_created": 0,
    }], columns=STATS_COLUMNS)
    empty_items_df = pd.DataFrame(columns=MEMORY_COLUMNS)
    for sys_name in ("mem0", "letta"):
        write_admission_memories(store, sys_name, adm_with_mem.hadm_id, items_df, stats_df)
        write_admission_memories(store, sys_name, adm_empty_processed.hadm_id, empty_items_df, empty_stats_df)

    monkeypatch.setenv(MEMORY_DIR_ENV, str(mem_root))

    for sys_name in ("mem0", "letta"):
        cond = get_condition(sys_name)
        assert isinstance(cond, SavedMemory)

        # Full budget includes all 6 items in strict rank order 0..5.
        bp_full = cond.build(ctx, adm_with_mem, 5, 8000, "both")
        assert bp_full.n_tokens <= 8000
        assert not bp_full.truncated
        assert P.SAVED_MEMORY_LABEL in bp_full.user_text
        assert f"=== Hospital day 5 ===" in bp_full.user_text
        positions = [bp_full.user_text.index(f"RANK-{r}-FACT") for r in range(6)]
        assert positions == sorted(positions)

        # Tight budget keeps a strict prefix of ranks (0, 1, ...) and respects budget.
        today_only = get_condition("no_memory").build(ctx, adm_with_mem, 5, NO_LIMIT, "both").n_tokens
        tight_budget = today_only + 280
        bp_tight = cond.build(ctx, adm_with_mem, 5, tight_budget, "both")
        assert bp_tight.n_tokens <= tight_budget
        assert bp_tight.truncated
        present = [r for r in range(6) if f"RANK-{r}-FACT" in bp_tight.user_text]
        assert len(present) >= 1 and len(present) < 6
        assert present == list(range(len(present)))  # strict prefix in rank order

        # Processed row with legitimately zero saved items falls back cleanly to NO_EARLIER.
        bp_empty = cond.build(ctx, adm_empty_processed, 3, 4000, "both")
        assert P.NO_EARLIER in bp_empty.user_text
        assert P.SAVED_MEMORY_LABEL not in bp_empty.user_text
        assert not bp_empty.truncated and bp_empty.n_days_shown == 0

        # Unprocessed admission/row (absent from stats/) MUST raise KeyError, never silently
        # masquerade as an empty memory.
        with pytest.raises(KeyError, match="no saved Phase A stats record"):
            cond.build(ctx, adm_unprocessed, 3, 4000, "both")


def test_saved_memory_works_with_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    data = make_dataset(n_pos=4, n_neg=4, seed=9)
    d_path = str(tmp_path / "data")
    o_path = str(tmp_path / "out")
    write_dataset(data, Store(d_path))

    mem_root = tmp_path / "out" / "memories"
    m_store = Store(str(mem_root))
    s0_rows = data["ms_days"][data["ms_days"]["scored"] & data["ms_days"]["in_stage0"]]
    for h, g in s0_rows.groupby("hadm_id"):
        items = pd.DataFrame([
            {"hadm_id": int(h), "day_index": int(d), "rank": 0, "text": f"Prior clinical fact before day {int(d)}"}
            for d in g["day_index"]
        ], columns=MEMORY_COLUMNS)
        stats = pd.DataFrame([
            {"hadm_id": int(h), "day_index": int(d), "n_llm_calls": 1, "n_failures": 0,
             "seconds": 0.1, "n_items": 1, "prompt_tokens": 100, "completion_tokens": 20}
            for d in g["day_index"]
        ], columns=STATS_COLUMNS)
        write_admission_memories(m_store, "mem0", int(h), items, stats)
        write_admission_memories(m_store, "letta", int(h), items, stats)

    monkeypatch.setenv(MEMORY_DIR_ENV, str(mem_root))
    st = R.run([
        "--data", d_path, "--out", o_path, "--stage", "s0", "--backend", "fake",
        "--configs", "mem0:both:2048,letta:both:2048",
    ])
    assert st["state"] == "completed"
    scores = Store(o_path).read_parquet("scores")
    assert set(scores["condition"]) == {"mem0", "letta"}
    assert len(scores) == 2 * len(s0_rows)


# ---------------------------------------------------------------------------
# Phase A mem0_writer security, telemetry & end-to-end with fake OpenAI server
# ---------------------------------------------------------------------------


def test_validate_loopback_url():
    assert validate_loopback_url("http://localhost:8000/v1/") == "http://localhost:8000/v1"
    assert validate_loopback_url("http://127.0.0.1:9123/v1") == "http://127.0.0.1:9123/v1"
    for bad in ("https://api.openai.com/v1", "https://openrouter.ai/api/v1", "ftp://localhost/v1"):
        with pytest.raises(ValueError):
            validate_loopback_url(bad)


class _DeterministicHashEmbedder:
    """Fast local bag-of-words hash embedder for unit tests (zero model download)."""

    def __init__(self, dims: int = 32) -> None:
        self.dims = dims
        self.config = SimpleNamespace(model="test-hash-embedder", embedding_dims=dims)

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        vec = np.zeros(self.dims, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", str(text).lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            vec[h % self.dims] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:
        return [self.embed(t, memory_action) for t in texts]


def _start_fake_openai_server():
    """Localhost copy-through stub speaking OpenAI /v1/chat/completions for Mem0 V3 extraction.

    Copies input lines and all ``SYNTH-<hadm>-D<day>`` markers from ``## New Messages``
    verbatim into extracted memories so Check A detects any same-day, future, or
    cross-admission leak mechanically.
    """
    call_log = {"count": 0}
    lock = threading.Lock()
    day_re = re.compile(r"=== Hospital day (\d+) ===")
    synth_re = re.compile(r"SYNTH-\d+-D\d+")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # silence stderr noise
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                call_log["count"] += 1
            user_content = "\n".join(
                m.get("content", "") for m in body.get("messages", []) if m.get("role") == "user"
            )
            # Extract from the New Messages section only (copy-through stub).
            new_part = user_content.split("## New Messages")[-1].split("## Observation Date")[0]
            m = day_re.search(new_part)
            day_num = int(m.group(1)) if m else 0
            markers = sorted(set(synth_re.findall(new_part)))
            # Copy vitals/labs line + exact SYNTH markers verbatim from the input day.
            vitals_line = next(
                (ln.strip() for ln in new_part.splitlines() if ln.strip().startswith("Vitals")),
                "",
            )
            marker_str = " ".join(markers) if markers else f"day-{day_num}"
            copied = f"Hospital day {day_num}: {marker_str} {vitals_line}".strip()
            extracted = {
                "memory": [
                    {
                        "id": "0",
                        "text": copied,
                        "attributed_to": "user",
                    }
                ]
            }
            resp = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "stub"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(extracted)},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, call_log


def test_check_b_event_log_audit_catches_violations():
    ok = EventLog(101)
    ok.record("add", 1)
    ok.record("snapshot", 2)
    ok.record("add", 2)
    ok.record("snapshot", 3)
    res_ok = audit_event_log(ok.to_dataframe())
    assert res_ok["admissions_processed"] == 1
    assert res_ok["snapshots_taken"] == 2
    assert res_ok["violations"] == 0

    # Violation: snapshot day 2 happens AFTER add day 2 (same-day leak).
    bad_leak = pd.DataFrame([
        {"hadm_id": 202, "seq": 0, "action": "add", "day_index": 1},
        {"hadm_id": 202, "seq": 1, "action": "add", "day_index": 2},
        {"hadm_id": 202, "seq": 2, "action": "snapshot", "day_index": 2},
    ], columns=EVENT_COLUMNS)
    res_bad = audit_event_log(bad_leak)
    assert res_bad["violations"] == 1
    assert res_bad["violation_snapshot_after_same_or_future_add"] == 1

    # Violation: snapshot day 3 without add day 2.
    bad_miss = pd.DataFrame([
        {"hadm_id": 303, "seq": 0, "action": "add", "day_index": 1},
        {"hadm_id": 303, "seq": 1, "action": "snapshot", "day_index": 3},
    ], columns=EVENT_COLUMNS)
    res_miss = audit_event_log(bad_miss)
    assert res_miss["violations"] == 1
    assert res_miss["violation_missing_prior_add"] == 1


def test_check_e_grounding_score():
    src = ["Vitals: Temp 38.9 C, WBC 16.4, central venous line, vancomycin IV started."]
    grounded = ["Temp 38.9 with WBC 16.4, central venous line, vancomycin started."]
    hallucinated = ["Bilateral pulmonary embolism treated with alteplase thrombolysis."]
    assert grounding_score(grounded, src) == pytest.approx(1.0)
    assert grounding_score(hallucinated, src) < 0.2


def test_mem0_writer_checks_a_to_f_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("mem0")
    import mem0.memory.main as mem0_main
    import mem0.memory.telemetry as mem0_telemetry

    # Check F: telemetry strictly off in mem0ai source modules.
    assert mem0_telemetry.MEM0_TELEMETRY is False
    assert mem0_main.MEM0_TELEMETRY is False

    data = make_dataset(n_pos=8, n_neg=8, seed=11)
    # Guarantee day 2 is scored for selected admissions so Check A day-2 purity is exercised.
    s0_adms = select_memory_admissions(
        data["ms_sample_adm"], data["ms_days"], n_per_class=200, max_admissions=6
    )
    d2_mask = (data["ms_days"]["hadm_id"].isin(s0_adms)) & (data["ms_days"]["day_index"] == 2)
    data["ms_days"].loc[d2_mask, "scored"] = True
    data["ms_days"].loc[d2_mask, "w_s0"] = data["ms_days"].loc[d2_mask, "w_s0"].fillna(1.0)
    data["ms_days"].loc[d2_mask, "w_s1"] = data["ms_days"].loc[d2_mask, "w_s1"].fillna(1.0)

    d_path = str(tmp_path / "data")
    o_serial = str(tmp_path / "run_serial")
    o_conc = str(tmp_path / "run_conc")
    write_dataset(data, Store(d_path))

    scored_s0 = data["ms_days"][
        data["ms_days"]["scored"] & data["ms_days"]["in_stage0"]
        & data["ms_days"]["hadm_id"].isin(s0_adms)
    ]

    server, call_log = _start_fake_openai_server()
    port = server.server_address[1]
    embedder = SharedEmbedder(_DeterministicHashEmbedder(dims=32))
    logs: list[str] = []

    try:
        base_argv = [
            "--data", d_path,
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--model", "stub-8b",
            "--max-admissions", "6",
            "--top-k", "10",
            "--threshold", "0.0",
        ]
        # Serial run (--workers 1)
        agg_ser = run_mem0_writer(
            base_argv + ["--out", o_serial, "--workers", "1"],
            embedder=embedder,
            log=logs.append,
        )
        # Concurrent run (--workers 3)
        agg_conc = run_mem0_writer(
            base_argv + ["--out", o_conc, "--workers", "3"],
            embedder=embedder,
            log=logs.append,
        )

        for agg in (agg_ser, agg_conc):
            assert agg["admissions_selected"] == 6
            assert agg["admissions_done_now"] == 6
            assert agg["admissions_failed"] == 0
            assert agg["admissions_unfinished"] == 0
            assert agg["failures_now"] == 0
            assert agg["empty_adds_now"] == 0
            assert agg["share_empty_adds"] == 0.0
            assert agg["truncated_completions_now"] == 0
            assert agg["tokens_per_second"] > 0
            assert agg["event_audit"]["violations"] == 0
            assert agg["quality"]["grounding_mean"] > 0.95
            assert agg["quality"]["grounding_p10"] > 0.90
            assert agg["quality"]["share_empty_memory"] == 0.0
            assert agg["quality"]["share_empty_adds"] == 0.0

        # Check A: mechanical leak assertions on both serial and concurrent outputs + equivalence.
        adms = build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])
        mem_serial = str(tmp_path / "run_serial" / "memories")
        mem_conc = str(tmp_path / "run_conc" / "memories")
        chk_ser = check_synthetic_leaks(mem_serial, "mem0", scored_s0, admissions=adms)
        chk_conc = check_synthetic_leaks(mem_conc, "mem0", scored_s0, admissions=adms)
        assert chk_ser["day2_rows_checked"] == 6
        assert chk_ser["day2_with_d1_marker"] > 0
        assert chk_ser["markers_checked"] > 0
        assert chk_conc["event_violations"] == 0
        check_concurrency_equivalence(mem_serial, mem_conc, "mem0", strict_order=True)

        # Check E / Privacy: logs contain aggregates only, never patient IDs or text.
        printed = "\n".join(logs)
        assert "SYNTH-" not in printed
        assert "Vitals" not in printed
        for hid in data["ms_sample_adm"]["hadm_id"].unique():
            assert str(hid) not in printed
        for sid in data["ms_sample_adm"]["subject_id"].unique():
            assert str(sid) not in printed

        # Verify Phase B SavedMemory reads the exact Parquet written by Phase A.
        monkeypatch.setenv(MEMORY_DIR_ENV, mem_conc)
        loaded = load_saved_memories(mem_conc, "mem0")
        ctx = Context(TokenCounter(None), cap=130_000)
        sample_key = next(iter(loaded))
        bp = get_condition("mem0").build(ctx, adms[sample_key[0]], sample_key[1], 4000, "both")
        assert bp.n_tokens <= 4000
        assert P.SAVED_MEMORY_LABEL in bp.user_text
        assert loaded[sample_key][0] in bp.user_text

        # Verify checkpoint resume skips all 6 completed admissions with zero new LLM calls.
        calls_before = call_log["count"]
        agg_resume = run_mem0_writer(
            base_argv + ["--out", o_conc, "--workers", "3"],
            embedder=embedder,
            log=logs.append,
        )
        assert agg_resume["admissions_done_before"] == 6
        assert agg_resume["admissions_done_now"] == 0
        assert agg_resume["admissions_unfinished"] == 0
        assert call_log["count"] == calls_before
        assert agg_resume["event_audit"]["violations"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_mem0_writer_tracks_silent_empty_adds_and_truncated_json(tmp_path):
    """When vLLM truncates JSON mid-object (finish_reason='length'), Mem0 swallows it silently;
    verify mem0_writer detects and reports both empty_adds and truncated_completions."""
    pytest.importorskip("mem0")

    class BrokenJsonHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = {
                "id": "chatcmpl-trunc",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "stub"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"memory": [{"id": "0", "text": "cut off'},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2048, "total_tokens": 2148},
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), BrokenJsonHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        data = make_dataset(n_pos=4, n_neg=4, seed=13)
        d_path = str(tmp_path / "data")
        o_path = str(tmp_path / "run_trunc")
        write_dataset(data, Store(d_path))
        embedder = SharedEmbedder(_DeterministicHashEmbedder(dims=32))
        agg = run_mem0_writer(
            [
                "--data", d_path, "--out", o_path,
                "--base-url", f"http://127.0.0.1:{server.server_address[1]}/v1",
                "--model", "stub-8b", "--max-admissions", "2", "--workers", "1",
            ],
            embedder=embedder,
            log=lambda _: None,
        )
        assert agg["days_added_now"] > 0
        assert agg["empty_adds_now"] == agg["days_added_now"]
        assert agg["share_empty_adds"] == pytest.approx(1.0)
        assert agg["truncated_completions_now"] == agg["days_added_now"]
        assert agg["quality"]["share_empty_adds"] == pytest.approx(1.0)
        assert agg["quality"]["share_empty_memory"] == pytest.approx(1.0)
        assert agg["event_audit"]["violations"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_mem0_salvage_truncated_json_and_defaults(tmp_path):
    """Verify --max-tokens=4096 default, salvage_truncated_memory_json, and live Mem0 salvage."""
    pytest.importorskip("mem0")
    from memstudy.mem0_writer import build_parser, salvage_truncated_memory_json

    defaults = build_parser().parse_args(["--data", "d", "--out", "o"])
    assert defaults.max_tokens == 4096
    assert defaults.embed_threads == 1
    assert defaults.salvage_truncated_json is True

    # Already-valid JSON -> None (no-op)
    assert salvage_truncated_memory_json('{"memory": [{"text": "ok"}]}') is None
    # Cut off before first object completes -> None
    assert salvage_truncated_memory_json('{"memory": [{"text": "incomp') is None
    # Two complete objects + third truncated -> recovers the two complete objects
    partial = '{"memory": [{"text": "Day 1: central line placed."}, {"text": "Day 1: temp 38.8C."}, {"text": "Day 1: vancomyc'
    recovered = salvage_truncated_memory_json(partial)
    assert recovered is not None
    parsed = json.loads(recovered)
    assert [m["text"] for m in parsed["memory"]] == [
        "Day 1: central line placed.",
        "Day 1: temp 38.8C.",
    ]

    call_counter = {"n": 0}

    class PartialTruncHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            call_counter["n"] += 1
            k = call_counter["n"]
            unique_partial = (
                f'{{"memory": [{{"text": "Call {k}: central line placed."}}, '
                f'{{"text": "Call {k}: temp 38.8C."}}, {{"text": "Call {k}: vancomyc'
            )
            resp = {
                "id": "chatcmpl-partial",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "stub"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": unique_partial},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 4096, "total_tokens": 4196},
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), PartialTruncHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        data = make_dataset(n_pos=4, n_neg=4, seed=15)
        d_path = str(tmp_path / "data")
        write_dataset(data, Store(d_path))
        embedder = SharedEmbedder(_DeterministicHashEmbedder(dims=32))
        base = [
            "--data", d_path,
            "--base-url", f"http://127.0.0.1:{server.server_address[1]}/v1",
            "--model", "stub-8b", "--max-admissions", "2", "--workers", "1",
        ]
        agg_salv = run_mem0_writer(base + ["--out", str(tmp_path / "salv")], embedder=embedder, log=lambda _: None)
        assert agg_salv["truncated_completions_now"] == agg_salv["days_added_now"] > 0
        assert agg_salv["truncated_salvaged_now"] == agg_salv["days_added_now"]
        assert agg_salv["empty_adds_now"] == 0
        assert agg_salv["memories_created_now"] > 0

        agg_nosalv = run_mem0_writer(
            base + ["--out", str(tmp_path / "nosalv"), "--no-salvage-truncated-json"],
            embedder=embedder, log=lambda _: None,
        )
        assert agg_nosalv["truncated_completions_now"] == agg_nosalv["days_added_now"] > 0
        assert agg_nosalv["truncated_salvaged_now"] == 0
        assert agg_nosalv["empty_adds_now"] == agg_nosalv["days_added_now"]
    finally:
        server.shutdown()
        server.server_close()


def test_mem0_redo_admissions_with_failures(tmp_path):
    """--redo-admissions-with-failures reprocesses ONLY saved admissions with n_failures > 0."""
    pytest.importorskip("mem0")
    from memstudy.memory_io import admissions_with_failures, load_saved_memories, load_saved_stats

    data = make_dataset(n_pos=6, n_neg=6, seed=29)
    chosen = select_memory_admissions(
        data["ms_sample_adm"], data["ms_days"], n_per_class=200, max_admissions=4
    )
    d2_mask = data["ms_days"]["hadm_id"].isin(chosen) & (data["ms_days"]["day_index"] == 2)
    data["ms_days"].loc[d2_mask, "scored"] = True
    data["ms_days"].loc[d2_mask, "w_s0"] = data["ms_days"].loc[d2_mask, "w_s0"].fillna(1.0)
    data["ms_days"].loc[d2_mask, "w_s1"] = data["ms_days"].loc[d2_mask, "w_s1"].fillna(1.0)

    d_path = str(tmp_path / "data")
    out_dir = str(tmp_path / "run_redo")
    write_dataset(data, Store(d_path))

    scored_s0 = data["ms_days"][
        data["ms_days"]["scored"] & data["ms_days"]["in_stage0"] & data["ms_days"]["hadm_id"].isin(chosen)
    ]
    adms = build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])

    server, call_log = _start_fake_openai_server()
    port = server.server_address[1]
    embedder = SharedEmbedder(_DeterministicHashEmbedder(dims=32))
    try:
        base_argv = [
            "--data", d_path,
            "--out", out_dir,
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--model", "stub-8b",
            "--max-admissions", "4",
            "--top-k", "10",
            "--threshold", "0.0",
            "--workers", "2",
        ]
        agg0 = run_mem0_writer(base_argv, embedder=embedder, log=lambda _: None)
        assert agg0["admissions_done_now"] == 4
        assert agg0["admissions_with_failures_after"] == 0

        mem_store = Store(f"{out_dir}/memories")
        assert admissions_with_failures(mem_store, "mem0") == set()

        # Simulate 2 admissions having had transient failures, 1 untouched clean admission,
        # and 1 unfinished admission (deleted checkpoint) to verify unfinished ones are NOT touched.
        failed_hadms = {chosen[0], chosen[1]}
        clean_hadm = chosen[2]
        unfinished_hadm = chosen[3]

        for h in failed_hadms:
            st = mem_store.read_parquet(f"mem0/stats/adm_{h}.parquet")
            st.loc[st.index[0], "n_failures"] = 2
            mem_store.write_parquet(f"mem0/stats/adm_{h}.parquet", st)
            stale_items = pd.DataFrame(
                [{"hadm_id": int(h), "day_index": 2, "rank": 0, "text": "STALE_CORRUPTED_ITEM"}]
            )
            mem_store.write_parquet(f"mem0/items/adm_{h}.parquet", stale_items)

        # Remove unfinished_hadm's stats so it is unfinished (must NOT be run in redo mode)
        os.remove(f"{out_dir}/memories/mem0/stats/adm_{unfinished_hadm}.parquet")
        clean_stats_path = f"{out_dir}/memories/mem0/stats/adm_{clean_hadm}.parquet"
        clean_items_path = f"{out_dir}/memories/mem0/items/adm_{clean_hadm}.parquet"
        clean_stats_mtime = os.path.getmtime(clean_stats_path)
        clean_items_mtime = os.path.getmtime(clean_items_path)

        assert admissions_with_failures(mem_store, "mem0") == failed_hadms

        calls_before_redo = call_log["count"]
        redo_logs: list[str] = []
        agg_redo = run_mem0_writer(
            base_argv + ["--redo-admissions-with-failures"],
            embedder=embedder,
            log=redo_logs.append,
        )
        calls_after_redo = call_log["count"]

        assert agg_redo["redo_admissions_with_failures"] is True
        assert agg_redo["admissions_with_failures_before"] == 2
        assert agg_redo["admissions_done_before"] == 1  # clean_hadm only
        assert agg_redo["admissions_done_now"] == 2     # failed_hadms only
        assert agg_redo["admissions_unfinished"] == 1   # unfinished_hadm left untouched
        assert agg_redo["admissions_with_failures_after"] == 0
        assert calls_after_redo > calls_before_redo
        assert admissions_with_failures(mem_store, "mem0") == set()

        # Clean admission's files were not rewritten; unfinished admission still has no stats file
        assert os.path.getmtime(clean_stats_path) == clean_stats_mtime
        assert os.path.getmtime(clean_items_path) == clean_items_mtime
        assert not os.path.exists(f"{out_dir}/memories/mem0/stats/adm_{unfinished_hadm}.parquet")

        # Redone admissions' items and stats were replaced cleanly
        loaded_items = load_saved_memories(f"{out_dir}/memories", "mem0")
        loaded_stats = load_saved_stats(f"{out_dir}/memories", "mem0")
        assert int(loaded_stats["n_failures"].sum()) == 0
        for h in failed_hadms:
            assert all("STALE_CORRUPTED_ITEM" not in t for t in loaded_items.get((h, 2), []))

        # Check A passes on the 3 completed admissions (clean + 2 redone)
        done_scored = scored_s0[scored_s0["hadm_id"].isin(failed_hadms | {clean_hadm})]
        chk = check_synthetic_leaks(f"{out_dir}/memories", "mem0", done_scored, admissions=adms)
        assert chk["event_violations"] == 0

        # Zero patient IDs in stdout logs (counts only)
        printed = "\n".join(redo_logs)
        for col in ("hadm_id", "subject_id"):
            for v in data["ms_sample_adm"][col].unique():
                assert str(v) not in printed

        # Re-running --redo-admissions-with-failures when none have failures makes 0 LLM calls
        agg_noop = run_mem0_writer(
            base_argv + ["--redo-admissions-with-failures"],
            embedder=embedder,
            log=lambda _: None,
        )
        assert agg_noop["admissions_with_failures_before"] == 0
        assert agg_noop["admissions_done_now"] == 0
        assert call_log["count"] == calls_after_redo
    finally:
        server.shutdown()
        server.server_close()
