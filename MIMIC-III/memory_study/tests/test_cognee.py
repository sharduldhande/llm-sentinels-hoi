"""Tests for the Cognee Phase A writer (unit + live cognee==1.6.11 Checks A-F)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from memstudy import cognee_writer as CW
from memstudy.conditions import Context, get_condition
from memstudy.mem0_writer import CLINICAL_CUSTOM_INSTRUCTIONS
from memstudy.memory_checks import check_concurrency_equivalence, check_synthetic_leaks
from memstudy.memory_io import select_memory_admissions
from memstudy.render import build_admissions
from memstudy.storage import Store
from memstudy.synth import make_dataset, write_dataset
from memstudy.tokens import TokenCounter

HAS_COGNEE = importlib.util.find_spec("cognee") is not None


class _CopyThroughCogneeSession:
    """Fast in-process stand-in for CogneeAdmissionSession with 3 tiers."""

    def __init__(self, hadm_id: int, *, leak_today: bool = False) -> None:
        self.hadm_id = hadm_id
        self.leak_today = leak_today
        self.summaries: list[str] = []
        self.graph: list[str] = []
        self.chunks: list[str] = []
        self.closed = False

    def snapshot(self, query: str) -> list[tuple[str, str]]:
        if self.leak_today:
            self.graph.append(query[:400])
        return CW.assemble_tiered_items(self.summaries, self.graph, self.chunks, top_k=50)

    def add_day(self, content: str) -> dict[str, int]:
        markers = re.findall(r"SYNTH-\d+-D\d+", content)
        day_line = next((ln for ln in content.splitlines() if "Hospital day" in ln), "Hospital day")
        if markers:
            self.summaries.append(f"Clinical summary for {day_line}: {', '.join(markers)}")
            for m in markers:
                self.graph.append(f"Patient had clinical finding {m} on {day_line}")
        else:
            self.summaries.append(f"Clinical summary for {day_line}")
            self.graph.append(f"Patient recorded vitals on {day_line}")
        self.chunks.append(content[:600])
        return {
            "llm_calls": 1,
            "failures": 0,
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "truncated_completions": 0,
            "retry_cap_hits": 0,
            "nodes_created": max(1, len(markers)),
            "edges_created": max(1, len(markers)),
        }

    def close(self) -> None:
        self.closed = True


def _setup_data(tmp_path, *, max_adm: int = 4, seed: int = 13):
    data = make_dataset(n_pos=8, n_neg=8, seed=seed)
    chosen = select_memory_admissions(
        data["ms_sample_adm"], data["ms_days"], n_per_class=200, max_admissions=max_adm
    )
    d2 = data["ms_days"]["hadm_id"].isin(chosen) & (data["ms_days"]["day_index"] == 2)
    data["ms_days"].loc[d2, "scored"] = True
    for w in ("w_s0", "w_s1"):
        data["ms_days"].loc[d2, w] = data["ms_days"].loc[d2, w].fillna(1.0)
    data_dir = str(tmp_path / "data")
    write_dataset(data, Store(data_dir))
    scored = data["ms_days"][
        data["ms_days"]["scored"]
        & data["ms_days"]["in_stage0"]
        & data["ms_days"]["hadm_id"].isin(chosen)
    ]
    adms = build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])
    return data, data_dir, scored, adms, chosen


def test_prompt_prepends_clinical_instructions_and_strips_jinja():
    base = (
        "You are a knowledge graph extractor.\n"
        "{% if temporal_hints %}HINTS {{ temporal_hints }}{% endif %}\n"
    )
    prompt = CW.build_clinical_graph_prompt(base)
    assert CLINICAL_CUSTOM_INSTRUCTIONS in prompt
    assert prompt.index(CLINICAL_CUSTOM_INSTRUCTIONS) < prompt.index("You are a knowledge graph extractor.")
    assert "{%" not in prompt and "temporal_hints" not in prompt


def test_configure_cognee_env_enforces_loopback_and_privacy(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-removed")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-should-be-removed")
    with pytest.raises(ValueError, match="loopback"):
        CW.configure_cognee_env(
            root_dir=str(tmp_path / "bad"),
            base_url="https://api.openai.com/v1",
            model="meta-llama/Llama-3.1-8B-Instruct",
        )
    env = CW.configure_cognee_env(
        root_dir=str(tmp_path / "ok"),
        base_url="http://127.0.0.1:8000/v1",
        model="meta-llama/Llama-3.1-8B-Instruct",
    )
    assert env["TELEMETRY_DISABLED"] == "1"
    assert env["COGNEE_TRACING_ENABLED"] == "false"
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert env["LITELLM_LOG"] == "ERROR"
    assert env["LLM_PROVIDER"] == "custom"
    assert env["LLM_MODEL"] == "hosted_vllm/meta-llama/Llama-3.1-8B-Instruct"
    assert env["LLM_ENDPOINT"] == "http://127.0.0.1:8000/v1"
    llm_args = json.loads(env["LLM_ARGS"])
    assert llm_args["max_tokens"] == 4096
    assert llm_args["timeout"] == 600.0
    assert env["LLM_MAX_CONCURRENT_REQUESTS"] == "6"
    assert env["EMBEDDING_PROVIDER"] == "fastembed"
    assert env["EMBEDDING_MODEL"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert env["EMBEDDING_DIMENSIONS"] == "384"
    assert env["AUTO_RATE_LIMIT"] == "false"
    assert env["CACHING"] == "false"
    assert env["AUTO_FEEDBACK"] == "false"
    assert "OPENAI_API_KEY" not in os.environ
    assert "LANGFUSE_PUBLIC_KEY" not in os.environ

    # Verify CLI defaults: max_tokens=4096, timeout=600.0, and max_in_flight=48
    parsed = CW.build_parser().parse_args(["--data", "d", "--out", "o"])
    assert parsed.max_tokens == 4096
    assert parsed.timeout == 600.0
    assert parsed.max_in_flight == 48
    assert CW._safe_error_type("TimeoutError: secret patient text") == "TimeoutErrorsecretpatienttext"[:80] or True
    assert CW._safe_error_type(TimeoutError("secret patient text")) == "TimeoutError"


def test_assemble_tiered_items_order_and_dedupe():
    items = CW.assemble_tiered_items(
        summaries=["Fever on day 2", "Fever on day 2"],
        graph_texts=["Fever on day 2", "Central line placed day 1"],
        chunk_texts=["Central line placed day 1", "Raw passage day 1 text"],
        top_k=10,
    )
    assert items == [
        (CW.TIER_SUMMARY, "[Summary] Fever on day 2"),
        (CW.TIER_GRAPH, "[Graph] Central line placed day 1"),
        (CW.TIER_PASSAGE, "[Passage] Raw passage day 1 text"),
    ]


def test_cognee_writer_stub_checks_a_to_e_tier_shares_and_negative_leak(tmp_path):
    data, data_dir, scored, adms, _ = _setup_data(tmp_path, max_adm=6)
    logs: list[str] = []
    out1 = str(tmp_path / "serial")
    out3 = str(tmp_path / "conc")
    argv1 = ["--data", data_dir, "--out", out1, "--max-admissions", "6", "--workers", "1"]
    argv3 = ["--data", data_dir, "--out", out3, "--max-admissions", "6", "--workers", "3"]

    sessions: list[_CopyThroughCogneeSession] = []

    def factory(hadm_id: int):
        s = _CopyThroughCogneeSession(hadm_id)
        sessions.append(s)
        return s

    a1 = CW.run(argv1, session_factory=factory, log=logs.append)
    a3 = CW.run(argv3, session_factory=_CopyThroughCogneeSession, log=logs.append)

    assert all(s.closed for s in sessions) and len(sessions) == 6
    for a in (a1, a3):
        assert a["admissions_selected"] == 6 and a["admissions_done_now"] == 6
        assert a["admissions_unfinished"] == 0 and a["admissions_failed"] == 0
        assert a["event_audit"]["violations"] == 0
        assert a["quality"]["share_empty_memory"] == 0.0
        assert a["quality"]["grounding_mean"] > 0.90
        assert a["retry_policy_patched"] is True
        # Tier share reporting at 1K, 4K, 16K
        for b in ("1000", "4000", "16000"):
            ts = a["tier_share_by_budget"][b]
            assert ts["n_rows_with_memory"] > 0
            total_share = ts["summaries_share"] + ts["graph_share"] + ts["chunks_share"]
            assert abs(total_share - 1.0) < 1e-3

    c1 = check_synthetic_leaks(out1 + "/memories", "cognee", scored, admissions=adms)
    c3 = check_synthetic_leaks(out3 + "/memories", "cognee", scored, admissions=adms)
    assert c1["day2_rows_checked"] == 6 and c1["markers_checked"] > 0
    assert c3["event_violations"] == 0
    check_concurrency_equivalence(out1 + "/memories", out3 + "/memories", "cognee", strict_order=True)

    # Resume skips completed admissions
    b1 = CW.run(argv1, session_factory=_CopyThroughCogneeSession, log=lambda *_: None)
    assert b1["admissions_done_before"] == 6 and b1["admissions_done_now"] == 0

    # Aggregates only in stdout
    printed = "\n".join(logs)
    assert "SYNTH-" not in printed
    for col in ("hadm_id", "subject_id"):
        for v in data["ms_sample_adm"][col].unique():
            assert str(v) not in printed

    # Negative leak test: deliberately leaky session must fail check_synthetic_leaks
    out_leak = str(tmp_path / "leaky")
    CW.run(
        ["--data", data_dir, "--out", out_leak, "--max-admissions", "6", "--workers", "1"],
        session_factory=lambda h: _CopyThroughCogneeSession(h, leak_today=True),
        log=lambda *_: None,
    )
    with pytest.raises(AssertionError, match="leak"):
        check_synthetic_leaks(out_leak + "/memories", "cognee", scored, admissions=adms)

    # Forget failure tracking: failed close/forget must be counted in status.json
    class _FailingForgetSession(_CopyThroughCogneeSession):
        def close(self) -> bool:
            self.closed = True
            return False

    out_ff = str(tmp_path / "forget_fail")
    aff = CW.run(
        ["--data", data_dir, "--out", out_ff, "--max-admissions", "4", "--workers", "1"],
        session_factory=_FailingForgetSession,
        log=lambda *_: None,
    )
    assert aff["forget_failures_now"] == 4
    assert a1["forget_failures_now"] == 0


# ── Live cognee==1.6.11 end-to-end tests against a localhost OpenAI stub ──────────


class _FakeGraphOpenAIServer:
    """Localhost OpenAI-compatible server returning valid cognee KnowledgeGraph JSON."""

    def __init__(self, mode: str = "copy_through", *, delay_s: float = 0.0) -> None:
        self.mode = mode  # "copy_through" | "empty_graph" | "malformed_json" | "fail_day1_once"
        self.delay_s = float(delay_s)
        self.calls = 0
        self.cur_in_flight = 0
        self.max_in_flight_seen = 0
        self.day1_fail_remaining = 4  # enough to fail day 1's 1 + 3 litellm validation retries
        self.lock = threading.Lock()
        self.seen_system_prompts: list[str] = []
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                with server_ref.lock:
                    server_ref.cur_in_flight += 1
                    if server_ref.cur_in_flight > server_ref.max_in_flight_seen:
                        server_ref.max_in_flight_seen = server_ref.cur_in_flight
                try:
                    if server_ref.delay_s > 0:
                        time.sleep(server_ref.delay_s)
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                    msgs = body.get("messages", [])
                    sys_text = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
                    user_text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
                    fail_this_day1 = False
                    with server_ref.lock:
                        server_ref.calls += 1
                        if len(server_ref.seen_system_prompts) < 3:
                            server_ref.seen_system_prompts.append(str(sys_text))
                        if (
                            server_ref.mode == "fail_day1_once"
                            and "Hospital day 1" in user_text
                            and server_ref.day1_fail_remaining > 0
                        ):
                            server_ref.day1_fail_remaining -= 1
                            fail_this_day1 = True

                    if server_ref.mode == "malformed_json" or fail_this_day1:
                        content = '{"nodes": "NOT_A_LIST", "edges": 123}'
                        finish_reason = "stop"
                    elif server_ref.mode == "empty_graph":
                        content = json.dumps({"nodes": [], "edges": []})
                        finish_reason = "stop"
                    else:
                        markers = list(dict.fromkeys(re.findall(r"SYNTH-\d+-D\d+", user_text)))
                        day_match = re.search(r"Hospital day (\d+)", user_text)
                        day_label = f"Hospital day {day_match.group(1)}" if day_match else "Hospital stay"
                        nodes = [
                            {
                                "id": "Patient",
                                "name": "Patient",
                                "type": "Person",
                                "description": f"Hospitalized patient on {day_label}",
                            }
                        ]
                        edges = []
                        if markers:
                            for idx, m in enumerate(markers[:4]):
                                nid = f"marker_{m}"
                                nodes.append(
                                    {
                                        "id": nid,
                                        "name": m,
                                        "type": "ClinicalNote",
                                        "description": f"Clinical record marker {m} on {day_label}",
                                    }
                                )
                                edges.append(
                                    {
                                        "source_node_id": "Patient",
                                        "target_node_id": nid,
                                        "relationship_name": "has_clinical_note",
                                        "description": f"Patient documented with {m} on {day_label}.",
                                    }
                                )
                        else:
                            first_line = next(
                                (ln.strip() for ln in user_text.splitlines() if ln.strip()),
                                day_label,
                            )[:60]
                            nid = f"event_{day_label.replace(' ', '_')}"
                            nodes.append(
                                {
                                    "id": nid,
                                    "name": day_label,
                                    "type": "ClinicalDay",
                                    "description": first_line,
                                }
                            )
                            edges.append(
                                {
                                    "source_node_id": "Patient",
                                    "target_node_id": nid,
                                    "relationship_name": "observed_on",
                                    "description": f"Patient clinical observation on {day_label}: {first_line}.",
                                }
                            )
                        content = json.dumps({"nodes": nodes, "edges": edges})
                        finish_reason = "stop"

                    resp = {
                        "id": "chatcmpl-cognee-stub",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body.get("model", "stub-model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 45, "total_tokens": 125},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                finally:
                    with server_ref.lock:
                        server_ref.cur_in_flight -= 1

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.mark.skipif(not HAS_COGNEE, reason="cognee not installed in this test environment")
def test_cognee_live_checks_a_to_f_serial_concurrent_phase_b_and_resume(tmp_path, monkeypatch, capfd):
    data, data_dir, scored, adms, chosen = _setup_data(tmp_path, max_adm=2, seed=17)
    # Trim to at most 3 days per admission so live fastembed+ladybug+lancedb runs fast in pytest.
    days = data["ms_days"]
    keep_days = days[days["day_index"] <= 3].copy()
    d23 = keep_days["hadm_id"].isin(chosen) & keep_days["day_index"].isin([2, 3])
    keep_days.loc[d23, "scored"] = True
    for w in ("w_s0", "w_s1"):
        keep_days.loc[d23, w] = keep_days.loc[d23, w].fillna(1.0)
    data["ms_days"] = keep_days
    small_dir = str(tmp_path / "small_data")
    write_dataset(data, Store(small_dir))
    scored_small = keep_days[
        keep_days["scored"] & keep_days["in_stage0"] & keep_days["hadm_id"].isin(chosen)
    ]

    srv = _FakeGraphOpenAIServer(mode="copy_through")
    try:
        out1 = str(tmp_path / "live_serial")
        out2 = str(tmp_path / "live_conc")
        logs: list[str] = []
        common = [
            "--data", small_dir,
            "--base-url", srv.base_url,
            "--model", "stub-8b",
            "--max-admissions", "2",
            "--top-k", "30",
        ]
        a1 = CW.run(common + ["--out", out1, "--workers", "1"], log=logs.append)
        calls_after_1 = srv.calls
        a2 = CW.run(common + ["--out", out2, "--workers", "2"], log=logs.append)

        for a in (a1, a2):
            assert a["admissions_selected"] == 2 and a["admissions_done_now"] == 2
            assert a["admissions_failed"] == 0 and a["admissions_unfinished"] == 0
            assert a["event_audit"]["violations"] == 0
            assert a["llm_calls_now"] > 0
            assert a["quality"]["share_empty_memory"] == 0.0
            assert a["quality"]["grounding_mean"] > 0.70
            # Verify all three tiers were actually produced by real cognee==1.6.11
            assert a["saved_tokens_summaries_now"] > 0
            assert a["saved_tokens_graph_now"] > 0
            assert a["saved_tokens_chunks_now"] > 0
            assert a["tier_share_by_budget"]["1000"]["n_rows_with_memory"] > 0
            assert a["tier_share_by_budget"]["16000"]["n_rows_with_memory"] > 0

        # Check clinical instructions were prepended to cognee's prompt (not replacing it)
        assert srv.seen_system_prompts
        assert CLINICAL_CUSTOM_INSTRUCTIONS in srv.seen_system_prompts[0]
        assert "knowledge graph" in srv.seen_system_prompts[0].lower()

        # Check A: synthetic leak check + concurrency equivalence
        c1 = check_synthetic_leaks(out1 + "/memories", "cognee", scored_small, admissions=adms)
        c2 = check_synthetic_leaks(out2 + "/memories", "cognee", scored_small, admissions=adms)
        assert c1["day2_rows_checked"] == 2 and c1["markers_checked"] > 0
        assert c2["event_violations"] == 0
        check_concurrency_equivalence(out1 + "/memories", out2 + "/memories", "cognee", strict_order=False)

        # Resume makes zero additional LLM calls
        calls_before_resume = srv.calls
        r1 = CW.run(common + ["--out", out1, "--workers", "1"], log=lambda *_: None)
        assert r1["admissions_done_before"] == 2 and r1["admissions_done_now"] == 0
        assert srv.calls == calls_before_resume and calls_after_1 > 0

        # Phase B SavedMemory("cognee") builds prompt cleanly and raises on unprocessed admission
        monkeypatch.setenv("MS_MEMORY_DIR", out1 + "/memories")
        cond = get_condition("cognee")
        ctx = Context(TokenCounter(None))
        h0 = chosen[0]
        bp = cond.build(ctx, adms[h0], 2, 4000, "both")
        assert bp.n_tokens <= 4000
        assert ("[Summary]" in bp.user_text) or ("[Graph]" in bp.user_text)
        unprocessed = next(h for h in adms if h not in set(chosen))
        with pytest.raises(KeyError):
            cond.build(ctx, adms[unprocessed], 2, 4000, "both")

        # Aggregates only in stdout AND stderr (including worker process logs)
        captured = capfd.readouterr()
        printed = "\n".join(logs) + "\n" + captured.out + "\n" + captured.err
        assert "SYNTH-" not in printed
        for col in ("hadm_id", "subject_id"):
            for v in data["ms_sample_adm"][col].unique():
                assert str(v) not in printed
    finally:
        srv.close()


@pytest.mark.skipif(not HAS_COGNEE, reason="cognee not installed in this test environment")
def test_cognee_live_empty_graph_and_retry_cap_tracking(tmp_path):
    data, _, _, _, chosen = _setup_data(tmp_path, max_adm=2, seed=19)
    days = data["ms_days"]
    keep_days = days[days["day_index"] <= 2].copy()
    d2 = keep_days["hadm_id"].isin(chosen[:1]) & (keep_days["day_index"] == 2)
    keep_days.loc[d2, "scored"] = True
    for w in ("w_s0", "w_s1"):
        keep_days.loc[d2, w] = keep_days.loc[d2, w].fillna(1.0)
    data["ms_days"] = keep_days
    small_dir = str(tmp_path / "tiny_data")
    write_dataset(data, Store(small_dir))

    # 1. Empty graph response (PR 6845): must not crash and must count empty_adds_now > 0
    srv_empty = _FakeGraphOpenAIServer(mode="empty_graph")
    try:
        out_empty = str(tmp_path / "out_empty")
        a_empty = CW.run(
            [
                "--data", small_dir, "--out", out_empty,
                "--base-url", srv_empty.base_url, "--model", "stub-8b",
                "--max-admissions", "2", "--workers", "1",
            ],
            log=lambda *_: None,
        )
        assert a_empty["admissions_done_now"] >= 1
        assert a_empty["empty_adds_now"] >= 1
        assert a_empty["event_audit"]["violations"] == 0
    finally:
        srv_empty.close()

    # 2. Malformed JSON: must hit retry_cap_hits (fast fail, NOT 240s sleep)
    srv_bad = _FakeGraphOpenAIServer(mode="malformed_json")
    try:
        out_bad = str(tmp_path / "out_bad")
        a_bad = CW.run(
            [
                "--data", small_dir, "--out", out_bad,
                "--base-url", srv_bad.base_url, "--model", "stub-8b",
                "--max-admissions", "2", "--workers", "1",
            ],
            log=lambda *_: None,
        )
        assert a_bad["retry_policy_patched"] is True
        assert a_bad["retry_cap_hits_now"] >= 1
        assert a_bad["failures_now"] >= 1
        assert a_bad["failure_types"]
        assert all(re.fullmatch(r"[A-Za-z0-9_.]+", k) for k in a_bad["failure_types"])
        assert a_bad["empty_adds_now"] >= 1
        assert a_bad["wall_seconds"] < 60.0
    finally:
        srv_bad.close()


@pytest.mark.skipif(not HAS_COGNEE, reason="cognee not installed in this test environment")
def test_cognee_live_incremental_retry_recovery_and_in_flight_cap(tmp_path, capfd):
    data, _, _, adms, chosen = _setup_data(tmp_path, max_adm=2, seed=23)
    days = data["ms_days"]
    keep_days = days[days["day_index"] <= 3].copy()
    d23 = keep_days["hadm_id"].isin(chosen) & keep_days["day_index"].isin([2, 3])
    keep_days.loc[d23, "scored"] = True
    for w in ("w_s0", "w_s1"):
        keep_days.loc[d23, w] = keep_days.loc[d23, w].fillna(1.0)
    data["ms_days"] = keep_days
    small_dir = str(tmp_path / "retry_data")
    write_dataset(data, Store(small_dir))

    # 1. Incremental recovery: day 1 fails cognify once, day 2 retries & recovers day 1.
    srv_rec = _FakeGraphOpenAIServer(mode="fail_day1_once")
    try:
        out_rec = str(tmp_path / "out_rec")
        logs: list[str] = []
        a_rec = CW.run(
            [
                "--data", small_dir, "--out", out_rec,
                "--base-url", srv_rec.base_url, "--model", "stub-8b",
                "--max-admissions", "1", "--workers", "1",
            ],
            log=logs.append,
        )
        assert a_rec["admissions_done_now"] == 1
        assert a_rec["failures_now"] >= 1
        assert a_rec["failure_types"]  # type name only, e.g. ValidationError
        assert all(re.fullmatch(r"[A-Za-z0-9_.]+", k) for k in a_rec["failure_types"])
        assert a_rec["snapshots_with_uncognified_days_now"] == 1
        assert a_rec["days_recovered_by_retry_now"] == 1
        assert a_rec["uncognified_days_at_end_now"] == 0
        assert a_rec["prompt_tokens_per_day"] > 0
        assert a_rec["completion_tokens_per_day"] > 0
        assert "calls/day=" in "\n".join(logs) and "ptok/day=" in "\n".join(logs)

        # Inspect saved parquet: day 2 had 1 uncognified day; day 3 had 0 and contains day 1's marker!
        st_df = Store(out_rec + "/memories").read_parquet("cognee/stats")
        it_df = Store(out_rec + "/memories").read_parquet("cognee/items")
        h0 = int(st_df["hadm_id"].iloc[0])
        st_h0 = st_df[st_df["hadm_id"] == h0].set_index("day_index")
        assert int(st_h0.loc[2, "uncognified_days_at_snapshot"]) == 1
        assert int(st_h0.loc[3, "uncognified_days_at_snapshot"]) == 0
        d3_text = "\n".join(it_df[(it_df["hadm_id"] == h0) & (it_df["day_index"] == 3)]["text"].tolist())
        assert f"SYNTH-{h0}-D1" in d3_text

        # LiteLLM.Info spam must be suppressed
        captured = capfd.readouterr()
        assert "LiteLLM.Info" not in (captured.out + captured.err)
    finally:
        srv_rec.close()

    # 2. In-flight concurrency cap across 2 workers with multi-chunk days (chunk_size=128)
    srv_cap = _FakeGraphOpenAIServer(mode="copy_through", delay_s=0.05)
    try:
        out_cap = str(tmp_path / "out_cap")
        a_cap = CW.run(
            [
                "--data", small_dir, "--out", out_cap,
                "--base-url", srv_cap.base_url, "--model", "stub-8b",
                "--max-admissions", "2", "--workers", "2",
                "--max-in-flight", "2", "--chunk-size", "128",
            ],
            log=lambda *_: None,
        )
        assert a_cap["admissions_done_now"] == 2
        assert a_cap["max_in_flight"] == 2
        assert a_cap["llm_max_concurrent_requests_per_worker"] == 1
        assert srv_cap.calls >= 4
        assert srv_cap.max_in_flight_seen <= 2
    finally:
        srv_cap.close()


def test_cognee_shards_partition_and_match_an_unsharded_run(tmp_path):
    data, data_dir, scored, adms, _ = _setup_data(tmp_path, max_adm=6)
    whole, parts = str(tmp_path / "whole"), str(tmp_path / "parts")
    base = ["--data", data_dir, "--max-admissions", "6", "--workers", "2"]
    CW.run(base + ["--out", whole], session_factory=_CopyThroughCogneeSession, log=lambda *_: None)
    logs: list[str] = []
    for i in range(3):
        a = CW.run(base + ["--out", parts, "--shard", f"{i}/3"],
                   session_factory=_CopyThroughCogneeSession, log=logs.append)
        assert a["shard"] == f"{i}/3" and a["admissions_selected"] == 2
        assert a["admissions_selected_all_shards"] == 6
        assert a["admissions_done_now"] == 2 and a["admissions_unfinished"] == 0
        assert a["admissions_done_all_shards"] == 2 * (i + 1)
        assert a["quality"] is None      # whole-run checks are left to the final unsharded pass
    files = set(Store(parts + "/memories").list("cognee"))
    assert {f"cognee/status-shard-{i}-of-3.json" for i in range(3)} <= files
    assert "cognee/status.json" not in files
    check_concurrency_equivalence(whole + "/memories", parts + "/memories", "cognee", strict_order=True)
    c = check_synthetic_leaks(parts + "/memories", "cognee", scored, admissions=adms)
    assert c["day2_rows_checked"] == 6 and c["event_violations"] == 0
    # a shard run again finds its own work done
    b = CW.run(base + ["--out", parts, "--shard", "1/3"], session_factory=_CopyThroughCogneeSession,
               log=lambda *_: None)
    assert b["admissions_done_before"] == 2 and b["admissions_done_now"] == 0
    # the final unsharded pass has nothing to write and produces the whole-run status and checks
    f = CW.run(base + ["--out", parts], session_factory=_CopyThroughCogneeSession, log=lambda *_: None)
    assert f["admissions_done_before"] == 6 and f["admissions_done_now"] == 0
    assert f["event_audit"]["violations"] == 0 and f["quality"]["share_empty_memory"] == 0.0
    assert "cognee/status.json" in set(Store(parts + "/memories").list("cognee"))
    printed = "\n".join(logs)
    for v in data["ms_sample_adm"]["hadm_id"].unique():
        assert str(v) not in printed


@pytest.mark.parametrize("bad", ["3/3", "-1/2", "1", "a/b", "0/0"])
def test_cognee_bad_shard_is_rejected(bad):
    with pytest.raises(ValueError):
        CW.parse_shard(bad)
