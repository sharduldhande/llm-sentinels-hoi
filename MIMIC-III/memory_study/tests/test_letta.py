"""Tests for the Letta phase A writer with a copy-through fake agent (no Letta server, no model)."""

from __future__ import annotations

import threading

import pytest

from memstudy import letta_writer as LW
from memstudy.memory_checks import check_concurrency_equivalence, check_synthetic_leaks
from memstudy.memory_io import select_memory_admissions
from memstudy.render import build_admissions
from memstudy.storage import Store
from memstudy.synth import make_dataset, write_dataset


class CopyThroughSession:
    """Stands in for one Letta agent: 'remembers' by copying each day's text into memory.

    Day markers in the synthetic text therefore survive into whatever is saved, which is what
    the leak checks look for. ``leak_today`` simulates the bug where the read goes through an
    agent turn, so the query (today's block) ends up in memory before the snapshot.
    """

    created = 0
    lock = threading.Lock()

    def __init__(self, leak_today: bool = False) -> None:
        self.state: list[str] = []
        self.archive: list[str] = []
        self.leak_today = leak_today
        self.closed = False
        with CopyThroughSession.lock:
            CopyThroughSession.created += 1

    def read_state(self) -> str:
        return "\n".join(self.state)

    def search_archival(self, query: str, top_k: int) -> list[str]:
        if self.leak_today:
            self.archive.append(query)
        words = set(query.split())
        ranked = sorted(range(len(self.archive)),
                        key=lambda i: (-len(words & set(self.archive[i].split())), i))
        return [self.archive[i] for i in ranked[:top_k]]

    def send_day(self, content: str) -> dict[str, int]:
        body = content[len(LW.DAY_PREFIX):] if content.startswith(LW.DAY_PREFIX) else content
        first = next((ln for ln in body.splitlines() if ln.startswith("=== Hospital day")), "day")
        self.state.append(first.strip("= "))
        self.archive.append(body)
        return {"steps": 2, "prompt_tokens": 100, "completion_tokens": 20, "tool_calls": 2,
                "tool_errors": 0, "memory_edits": 2}

    def close(self) -> None:
        self.closed = True


def _setup(tmp_path):
    data = make_dataset(n_pos=8, n_neg=8, seed=11)
    chosen = select_memory_admissions(data["ms_sample_adm"], data["ms_days"], n_per_class=200,
                                      max_admissions=6)
    d2 = data["ms_days"]["hadm_id"].isin(chosen) & (data["ms_days"]["day_index"] == 2)
    data["ms_days"].loc[d2, "scored"] = True
    for w in ("w_s0", "w_s1"):
        data["ms_days"].loc[d2, w] = data["ms_days"].loc[d2, w].fillna(1.0)
    path = str(tmp_path / "data")
    write_dataset(data, Store(path))
    scored = data["ms_days"][data["ms_days"]["scored"] & data["ms_days"]["in_stage0"]
                             & data["ms_days"]["hadm_id"].isin(chosen)]
    adms = build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])
    return data, path, scored, adms


def _argv(path, out, workers):
    return ["--data", path, "--out", out, "--max-admissions", "6", "--top-k", "10",
            "--workers", str(workers)]


def test_letta_writer_passes_shared_leak_checks_serial_and_concurrent(tmp_path):
    data, path, scored, adms = _setup(tmp_path)
    logs: list[str] = []
    out1, out3 = str(tmp_path / "serial"), str(tmp_path / "conc")
    a1 = LW.run(_argv(path, out1, 1), session_factory=CopyThroughSession, log=logs.append)
    a3 = LW.run(_argv(path, out3, 3), session_factory=CopyThroughSession, log=logs.append)
    for a in (a1, a3):
        assert a["admissions_selected"] == 6 and a["admissions_done_now"] == 6
        assert a["admissions_failed"] == 0 and a["admissions_unfinished"] == 0
        assert a["failures_now"] == 0 and a["empty_adds_now"] == 0
        assert a["event_audit"]["violations"] == 0
        assert a["quality"]["share_empty_memory"] == 0.0
        assert a["quality"]["grounding_mean"] > 0.95
    m1, m3 = out1 + "/memories", out3 + "/memories"
    c1 = check_synthetic_leaks(m1, "letta", scored, admissions=adms)
    c3 = check_synthetic_leaks(m3, "letta", scored, admissions=adms)
    assert c1["day2_rows_checked"] == 6 and c1["markers_checked"] > 0
    assert c3["event_violations"] == 0
    check_concurrency_equivalence(m1, m3, "letta", strict_order=True)

    printed = "\n".join(logs)   # aggregates only
    assert "SYNTH-" not in printed
    for col in ("hadm_id", "subject_id"):
        for v in data["ms_sample_adm"][col].unique():
            assert str(v) not in printed


def test_shared_leak_check_catches_a_same_day_leak(tmp_path):
    _, path, scored, adms = _setup(tmp_path)
    out = str(tmp_path / "leaky")
    LW.run(_argv(path, out, 1), session_factory=lambda: CopyThroughSession(leak_today=True),
           log=lambda *_: None)
    with pytest.raises(AssertionError, match="leak"):
        check_synthetic_leaks(out + "/memories", "letta", scored, admissions=adms)


def test_resume_skips_finished_admissions_and_every_agent_is_closed(tmp_path):
    _, path, _, _ = _setup(tmp_path)
    out = str(tmp_path / "run")
    sessions: list[CopyThroughSession] = []

    def factory():
        s = CopyThroughSession()
        sessions.append(s)
        return s

    a = LW.run(_argv(path, out, 2), session_factory=factory, log=lambda *_: None)
    assert a["admissions_done_now"] == 6 and len(sessions) == 6 and all(s.closed for s in sessions)
    b = LW.run(_argv(path, out, 2), session_factory=factory, log=lambda *_: None)
    assert b["admissions_done_before"] == 6 and b["admissions_done_now"] == 0 and len(sessions) == 6


def test_state_lines_and_url_and_handle_guards(tmp_path):
    assert LW.state_lines("- Day 2: line in\n\n* Day 3: fever\nDay 2: line in\n" + LW.EMPTY_STATE) == [
        "Day 2: line in", "Day 3: fever"]
    assert LW.state_lines(None) == []
    for bad in ("http://example.com:8283", "ftp://localhost", "http://10.0.0.5:8000/v1"):
        with pytest.raises(ValueError):
            LW.validate_loopback_url(bad, "url")
    assert LW.validate_loopback_url("http://127.0.0.1:8283/", "url") == "http://127.0.0.1:8283"
    _, path, _, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="letta/"):
        LW.run(["--data", path, "--out", str(tmp_path / "o"), "--model", "letta/letta-free"],
               session_factory=CopyThroughSession, log=lambda *_: None)
    with pytest.raises(ValueError):
        LW.run(["--data", path, "--out", str(tmp_path / "o"), "--embed-url", "https://embeddings.example.com/v1"],
               session_factory=CopyThroughSession, log=lambda *_: None)


def test_turn_stats_counts_tool_use_without_keeping_text():
    class M:
        def __init__(self, kind, name=None, status=None):
            self.message_type = kind
            self.tool_call = type("C", (), {"name": name})() if name else None
            self.status = status

    class U:
        step_count, prompt_tokens, completion_tokens = 3, 900, 40

    resp = type("R", (), {"usage": U(), "messages": [
        M("tool_call_message", "core_memory_append"), M("tool_return_message", status="success"),
        M("tool_call_message", "archival_memory_search"), M("tool_return_message", status="error"),
        M("assistant_message")]})()
    assert LW._turn_stats(resp) == {"steps": 3, "prompt_tokens": 900, "completion_tokens": 40,
                                    "tool_calls": 2, "tool_errors": 1, "memory_edits": 1}


def test_shards_partition_the_admissions_and_match_an_unsharded_run(tmp_path):
    data, path, scored, adms = _setup(tmp_path)
    whole, parts = str(tmp_path / "whole"), str(tmp_path / "parts")
    LW.run(_argv(path, whole, 2), session_factory=CopyThroughSession, log=lambda *_: None)
    done_now, logs = [], []
    for i in range(3):
        a = LW.run(_argv(path, parts, 2) + ["--shard", f"{i}/3"], session_factory=CopyThroughSession,
                   log=logs.append)
        assert a["shard"] == f"{i}/3" and a["admissions_selected"] == 2
        assert a["admissions_selected_all_shards"] == 6 and a["admissions_unfinished"] == 0
        assert a["admissions_done_all_shards"] == 2 * (i + 1)
        assert a["event_audit"]["violations"] == 0
        done_now.append(a["admissions_done_now"])
    assert done_now == [2, 2, 2]
    store = Store(parts + "/memories")
    files = set(store.list("letta"))
    assert {f"letta/status-shard-{i}-of-3.json" for i in range(3)} <= files
    assert "letta/status.json" not in files
    # same saved memories as one unsharded run, and the shared leak check still passes
    check_concurrency_equivalence(whole + "/memories", parts + "/memories", "letta", strict_order=True)
    c = check_synthetic_leaks(parts + "/memories", "letta", scored, admissions=adms)
    assert c["day2_rows_checked"] == 6 and c["event_violations"] == 0
    # a shard that is run again finds its own work done and touches nothing else
    b = LW.run(_argv(path, parts, 2) + ["--shard", "1/3"], session_factory=CopyThroughSession,
               log=lambda *_: None)
    assert b["admissions_done_before"] == 2 and b["admissions_done_now"] == 0
    # an unsharded pass afterwards has nothing left to do and writes the whole-run status
    f = LW.run(_argv(path, parts, 2), session_factory=CopyThroughSession, log=lambda *_: None)
    assert f["admissions_done_before"] == 6 and f["admissions_done_now"] == 0
    assert f["quality"]["share_empty_memory"] == 0.0
    printed = "\n".join(logs)
    for v in data["ms_sample_adm"]["hadm_id"].unique():
        assert str(v) not in printed


@pytest.mark.parametrize("bad", ["3/3", "-1/2", "1", "a/b", "0/0"])
def test_bad_shard_is_rejected(bad):
    with pytest.raises(ValueError):
        LW.parse_shard(bad)
