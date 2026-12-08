"""Tests for storage, rendering, conditions, features and the resumable runner (synthetic data)."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from memstudy import prompt as P
from memstudy import runner as R
from memstudy.conditions import NO_LIMIT, Context, get_condition
from memstudy.features import build_features
from memstudy.render import build_admissions, render_structured
from memstudy.storage import Store, split_gcs
from memstudy.synth import make_dataset, write_dataset
from memstudy.tokens import TokenCounter

SCHEMA = {
    "ms_sample_adm": ["subject_id", "hadm_id", "admittime", "dischtime", "at_risk_end", "onset_time",
                      "y_adm", "icu", "diabetes", "ckd", "copd", "los_days", "age", "gender",
                      "admission_type", "n_class", "p_adm_s1", "p_adm_s0", "in_stage0"],
    "ms_days": ["hadm_id", "subject_id", "cutoff_time", "day_index", "y", "in_stage0", "scored",
                "p_day", "w_s1", "w_s0"],
    "ms_events": ["hadm_id", "block_date", "hosp_day", "kind", "name", "n", "v_min", "v_max",
                  "v_first", "v_last", "abn_any", "txt"],
    "ms_notes": ["hadm_id", "source", "note_id", "category", "description", "chart_time",
                 "avail_time", "block_date", "hosp_day", "days_before_admit", "text"],
}
MARK = re.compile(r"SYNTH-(\d+)-D(\d+)")
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]  # memory_study/


@pytest.fixture(scope="module")
def data():
    return make_dataset(n_pos=12, n_neg=12, seed=3, long_history=2)


@pytest.fixture(scope="module")
def adms(data):
    return build_admissions(data["ms_sample_adm"], data["ms_events"], data["ms_notes"])


@pytest.fixture()
def ctx():
    return Context(TokenCounter(None), cap=130_000)


# -- schema ------------------------------------------------------------------------------------
def test_synthetic_tables_match_schema(data):
    for name, cols in SCHEMA.items():
        assert list(data[name].columns) == cols, name


def test_schema_md_lists_every_column():
    text = (ROOT / "SCHEMA.md").read_text()
    for name, cols in SCHEMA.items():
        assert f"`{name}`" in text
        for c in cols:
            assert f"`{c}`" in text, (name, c)


def test_sql_creates_documented_tables():
    sql = "".join((ROOT / "sql" / f).read_text() for f in ("01_sample.sql", "02_notes.sql", "03_events.sql"))
    for name in SCHEMA:
        assert f"epi_project.{name}" in sql


def test_synthetic_label_structure(data):
    days = data["ms_days"]
    per_adm = days.groupby("hadm_id")["y"].sum()
    assert per_adm.max() <= 1
    assert not ((days["day_index"] == 1) & (days["y"] == 1)).any()
    assert not ((days["day_index"] < 2) & days["scored"] & (days["y"] == 0)).any()
    assert days.loc[days["scored"], "w_s1"].notna().all()


# -- storage -----------------------------------------------------------------------------------
def test_local_store_roundtrip(tmp_path):
    s = Store(str(tmp_path / "root"))
    s.write_json("a/status.json", {"x": 1})
    assert s.read_json("a/status.json") == {"x": 1}
    df = pd.DataFrame({"a": [1, 2]})
    s.write_parquet("t/part-1.parquet", df)
    s.write_parquet("t/part-2.parquet", df)
    assert len(s.read_parquet("t")) == 4
    assert s.list("t") == ["t/part-1.parquet", "t/part-2.parquet"]
    assert not s.exists("nope.json")
    (tmp_path / "root" / "t" / "._part-1.parquet").write_bytes(b"macOS metadata")  # from tar
    assert len(s.read_parquet("t")) == 4


def test_gcs_path_parsing():
    assert split_gcs("gs://bucket/a/b/") == ("bucket", "a/b")
    assert split_gcs("gs://bucket") == ("bucket", "")
    with pytest.raises(ValueError):
        split_gcs("/local/path")


# -- rendering ---------------------------------------------------------------------------------
def test_structured_block_shows_only_that_day(data):
    ev = data["ms_events"]
    h = int(ev["hadm_id"].iloc[0])
    one = ev[(ev["hadm_id"] == h) & (ev["hosp_day"] == 2)]
    text = render_structured(one)
    assert "Vitals" in text
    assert "days in place" not in text
    assert render_structured(ev.iloc[0:0]) == ""


def test_structured_block_renders_continuing_abx_without_duplicating_starts():
    day_ev = pd.DataFrame([
        {"kind": "abx", "name": "cefepime", "n": 1, "v_min": np.nan, "v_max": np.nan,
         "v_first": np.nan, "v_last": np.nan, "abn_any": 0, "txt": "IV"},
        {"kind": "abx_active", "name": "cefepime", "n": 1, "v_min": np.nan, "v_max": np.nan,
         "v_first": np.nan, "v_last": np.nan, "abn_any": 0, "txt": "IV"},
        {"kind": "abx_active", "name": "vancomycin", "n": 1, "v_min": np.nan, "v_max": np.nan,
         "v_first": np.nan, "v_last": np.nan, "abn_any": 0, "txt": "IV"},
        {"kind": "note_meta", "name": "nursing", "n": 2, "v_min": 50.0, "v_max": 100.0,
         "v_first": 50.0, "v_last": 100.0, "abn_any": 0, "txt": None},
    ])
    text = render_structured(day_ev)
    assert "Antibiotics started: cefepime (iv)" in text
    assert "Continuing antibiotics: vancomycin (iv)" in text
    assert "Continuing antibiotics: cefepime" not in text
    assert "note_meta" not in text and "nursing" not in text


def test_prompt_v2_yes_no_instruction_matches():
    assert P.PROMPT_VERSION == "v2"
    suffix = "Answer with exactly one word: Yes or No."
    assert P.SYSTEM.endswith(suffix)
    assert P.QUESTION.endswith(suffix)
    assert "withheld" in P.SYSTEM.lower()
    assert "first new" in P.QUESTION.lower()


def test_empty_day_renders(adms):
    a = next(iter(adms.values()))
    missing_day = max(a.blocks) + 50
    txt = a.block(missing_day).render("both")
    assert "No structured data recorded." in txt and "No notes written." in txt


def test_variants(adms):
    a = next(a for a in adms.values() if any(b.notes for b in a.blocks.values()))
    b = next(b for b in a.blocks.values() if b.notes and b.structured)
    assert "SYNTH-" not in b.render("structured")
    assert "Vitals" not in b.render("notes")
    assert "SYNTH-" in b.render("both") and "Vitals" in b.render("both")
    with pytest.raises(ValueError):
        b.render("everything")


# -- conditions --------------------------------------------------------------------------------
def _days_shown(text: str) -> list[int]:
    return [int(m) for m in re.findall(r"=== Hospital day (\d+) ===", text)]


def test_no_block_after_cutoff_is_ever_shown(data, adms, ctx):
    rows = data["ms_days"]
    for cond, budget in [("no_memory", NO_LIMIT), ("full_history", NO_LIMIT), ("recent_window", 2048)]:
        c = get_condition(cond)
        for h, n in zip(rows["hadm_id"], rows["day_index"]):
            bp = c.build(ctx, adms[int(h)], int(n), budget, "both")
            assert max(_days_shown(bp.user_text)) <= n
            for mh, md in MARK.findall(bp.user_text):
                assert int(mh) == int(h) and int(md) <= n


def test_no_memory_shows_only_today(adms, ctx):
    a = next(a for a in adms.values() if max(a.blocks) >= 4)
    bp = get_condition("no_memory").build(ctx, a, 4, NO_LIMIT, "both")
    assert _days_shown(bp.user_text) == [4]
    assert P.NO_EARLIER in bp.user_text and "hospital day 4" in bp.user_text
    assert bp.n_days_shown == 0


def test_full_history_shows_all_days_in_order(adms, ctx):
    a = next(a for a in adms.values() if max(a.blocks) >= 6)
    bp = get_condition("full_history").build(ctx, a, 6, NO_LIMIT, "both")
    assert _days_shown(bp.user_text) == [1, 2, 3, 4, 5, 6]
    assert not bp.truncated


def test_full_history_newest_first_order_and_trim(adms, ctx):
    a = next(a for a in adms.values() if max(a.blocks) >= 6)
    bp = get_condition("full_history_newest_first").build(ctx, a, 6, NO_LIMIT, "both")
    assert _days_shown(bp.user_text) == [5, 4, 3, 2, 1, 6]
    assert P.EARLIER_LABEL_NEWEST_FIRST in bp.user_text
    assert not bp.truncated
    # Under a tight cap, trims oldest earlier days from the tail while keeping the most recent ones.
    long_adm = max(adms.values(), key=lambda x: len(x.blocks))
    n = max(long_adm.blocks)
    small = Context(TokenCounter(None), cap=1500)
    bp_cap = get_condition("full_history_newest_first").build(small, long_adm, n, NO_LIMIT, "both")
    assert bp_cap.n_tokens <= 1500 and bp_cap.truncated
    shown = _days_shown(bp_cap.user_text)
    assert shown[-1] == n
    earlier = shown[:-1]
    assert earlier == sorted(earlier, reverse=True)
    if earlier:
        assert earlier[0] == n - 1


def test_budgets_are_respected_and_monotone(adms, ctx):
    long_adm = max(adms.values(), key=lambda a: len(a.blocks))
    n = max(long_adm.blocks)
    prev = -1
    for budget in (1024, 2048, 4096, 8192, 16384):
        bp = get_condition("recent_window").build(ctx, long_adm, n, budget, "both")
        assert bp.n_tokens <= budget
        shown = _days_shown(bp.user_text)
        assert shown[-1] == n                      # today always present
        assert shown == sorted(shown)              # time order
        assert shown == list(range(shown[0], n + 1)) or bp.truncated  # contiguous recent window
        assert len(shown) >= prev
        prev = len(shown)
    assert prev > 1


def test_today_is_trimmed_when_it_alone_exceeds_budget(adms, ctx):
    long_adm = max(adms.values(), key=lambda a: sum(len(n.text) for b in a.blocks.values() for n in b.notes))
    day = max(long_adm.blocks, key=lambda d: sum(len(x.text) for x in long_adm.block(d).notes))
    bp = get_condition("recent_window").build(ctx, long_adm, day, 600, "both")
    assert bp.n_tokens <= 600 and bp.truncated


def test_cap_applies_to_no_limit(adms):
    small = Context(TokenCounter(None), cap=1500)
    long_adm = max(adms.values(), key=lambda a: len(a.blocks))
    bp = get_condition("full_history").build(small, long_adm, max(long_adm.blocks), NO_LIMIT, "both")
    assert bp.n_tokens <= 1500 and bp.truncated


def test_consecutive_days_share_a_prefix(adms, ctx):
    a = next(a for a in adms.values() if max(a.blocks) >= 5)
    c = get_condition("full_history")
    p4 = c.build(ctx, a, 4, NO_LIMIT, "both").user_text
    p5 = c.build(ctx, a, 5, NO_LIMIT, "both").user_text
    cut = p4.index(P.today_label(4))          # day 4's prompt up to its "most recent day" label
    assert p5.startswith(p4[:cut])            # day 5 repeats days 1-3 verbatim
    assert cut > len(p4) // 3


# -- features ----------------------------------------------------------------------------------
def test_features_use_only_visible_days(data):
    feats, sets = build_features(data["ms_events"], data["ms_days"], data["ms_sample_adm"])
    assert len(feats) == len(data["ms_days"])
    assert set(sets["current"]) < set(sets["history"])
    ev = data["ms_events"]
    h = int(data["ms_days"]["hadm_id"].iloc[0])
    t = ev[(ev["hadm_id"] == h) & (ev["name"] == "temp_c")].sort_values("hosp_day")
    f = feats[feats["hadm_id"] == h].set_index("day_index")
    for d in f.index:
        visible = t[t["hosp_day"] <= d]["v_max"]
        if len(visible):
            assert f.loc[d, "h_temp_c_max"] == pytest.approx(visible.max())


# -- runner ------------------------------------------------------------------------------------
def test_rows_scored_by_another_job_meanwhile_are_not_scored_again(tmp_path, data, monkeypatch):
    from memstudy.backends import FakeBackend

    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d, o = _write(tmp_path, data)
    first, second = "no_memory:both:-1", "recent_window:both:2048"
    # a reference run, to borrow finished score rows from
    ref = str(tmp_path / "ref")
    R.run(["--data", d, "--out", ref, "--stage", "s1", "--backend", "fake", "--configs", second])
    ref_scores = Store(ref).read_parquet("scores")
    half = ref_scores.iloc[: len(ref_scores) // 2]
    state = {"written": False, "texts": 0}
    real = FakeBackend.score

    def score(self, texts):
        if not state["written"]:      # while the first configuration is being scored,
            state["written"] = True   # "another job" saves half of the second one
            Store(o).write_parquet("scores/recent_window__both__2048/part-other.parquet", half)
        state["texts"] += len(texts)
        return real(self, texts)

    monkeypatch.setattr(FakeBackend, "score", score)
    logs = []
    st = R.run(["--data", d, "--out", o, "--stage", "s1", "--backend", "fake",
                "--configs", f"{first},{second}"], log=logs.append)
    n = st["rows_total"]
    assert st["state"] == "completed"
    assert state["texts"] == n + (n - len(half))            # nothing scored twice
    assert st["jobs_done_now"] == n + (n - len(half))
    assert st["progress"]["recent_window__both__2048"] == {"total": n, "done": n}
    assert any("scored by another job" in line for line in logs)
    sc = Store(o).read_parquet("scores")
    assert not sc.duplicated(R.KEY).any() and len(sc) == 2 * n


def test_primary_only_scores_only_rows_without_a_recent_culture(tmp_path, data, monkeypatch):
    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d2 = {k: v.copy() for k, v in data.items()}
    days = d2["ms_days"]
    days["cx_72h"] = (days["day_index"] % 3 == 0)
    store = Store(str(tmp_path / "data"))
    write_dataset(d2, store)
    d, cfg = str(tmp_path / "data"), "no_memory:both:-1"
    scored = days[days["scored"].astype(bool)]
    want = {(int(h), int(x)) for h, x in zip(scored["hadm_id"], scored["day_index"]) if x % 3 != 0}
    assert 0 < len(want) < len(scored)
    o = str(tmp_path / "out")
    st = R.run(["--data", d, "--out", o, "--stage", "s1", "--backend", "fake", "--configs", cfg])
    assert st["state"] == "completed" and st["rows_total"] == len(scored)
    # saved prompts of the full run, rescored on primary rows only: the same scores on those rows
    o2 = str(tmp_path / "out2")
    st = R.run(["--data", d, "--out", o2, "--stage", "s1", "--backend", "fake", "--configs", cfg,
                "--from-prompts", o, "--primary-only"])
    assert st["state"] == "completed" and st["primary_only"] is True and st["rows_total"] == len(want)
    full = Store(o).read_parquet("scores").set_index(["hadm_id", "day_index"])["score"]
    part = Store(o2).read_parquet("scores").set_index(["hadm_id", "day_index"])["score"]
    assert {(int(h), int(x)) for h, x in part.index} == want
    assert np.allclose(part.sort_index(), full.loc[part.index].sort_index())
    # no cx_72h column: an error, not a silent full run
    d3 = {k: v.copy() for k, v in data.items()}
    d3["ms_days"] = d3["ms_days"].drop(columns=["cx_72h"], errors="ignore")
    write_dataset(d3, Store(str(tmp_path / "data3")))
    st = R.run(["--data", str(tmp_path / "data3"), "--out", str(tmp_path / "out3"), "--stage", "s1",
                "--backend", "fake", "--configs", cfg, "--primary-only"])
    assert st["state"] == "error"


def _write(tmp_path, data):
    store = Store(str(tmp_path / "data"))
    write_dataset(data, store)
    return str(tmp_path / "data"), str(tmp_path / "out")


CONFIGS = "no_memory:both:-1,full_history:both:-1,recent_window:both:2048"


def test_runner_end_to_end_and_resume(tmp_path, data, monkeypatch, capsys):
    released = []
    monkeypatch.setattr(R, "release_gpu", lambda log=print: released.append(1) or "test")
    d, o = _write(tmp_path, data)
    args = ["--data", d, "--out", o, "--stage", "s1", "--backend", "fake", "--configs", CONFIGS,
            "--group-size", "7"]
    # first session dies after a few groups
    real_score = None
    calls = {"n": 0}

    from memstudy import backends

    orig = backends.FakeBackend.score

    def flaky(self, texts):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("simulated preemption")
        return orig(self, texts)

    monkeypatch.setattr(backends.FakeBackend, "score", flaky)
    st1 = R.run(args)
    assert st1["state"] == "error" and released == [1]
    assert st1["groups_written"] == 3
    # second session finishes without rescoring finished rows
    monkeypatch.setattr(backends.FakeBackend, "score", orig)
    st2 = R.run(args)
    assert st2["state"] == "completed" and released == [1, 1]
    assert st2["jobs_done_before"] == st1["jobs_done_now"] > 0   # nothing rescored
    out = Store(o)
    scores = out.read_parquet("scores")
    n_rows = int(data["ms_days"]["scored"].sum())
    assert len(scores) == 3 * n_rows
    assert not scores.duplicated(R.KEY).any()
    status = out.read_json("status.json")
    assert status["state"] == "completed"
    assert all(v["done"] == v["total"] for v in status["progress"].values())
    # nothing patient-level on stdout
    printed = capsys.readouterr().out
    assert "SYNTH-" not in printed
    for h in data["ms_days"]["hadm_id"].unique():
        assert str(h) not in printed


def test_runner_time_guard_pauses(tmp_path, data, monkeypatch):
    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d, o = _write(tmp_path, data)
    st = R.run(["--data", d, "--out", o, "--stage", "s0", "--backend", "fake",
                "--configs", "no_memory:both:-1", "--max-hours", "0.01"])
    assert st["state"] == "paused_time_limit"
    assert st["jobs_done_now"] == 0


def test_runner_stage0_subset_and_no_release(tmp_path, data, monkeypatch):
    called = []
    monkeypatch.setattr(R, "release_gpu", lambda log=print: called.append(1) or "test")
    d, o = _write(tmp_path, data)
    st = R.run(["--data", d, "--out", o, "--stage", "s0", "--backend", "fake",
                "--configs", "no_memory:both:-1", "--no-release-when-done"])
    expected = int((data["ms_days"]["scored"] & data["ms_days"]["in_stage0"]).sum())
    assert st["state"] == "completed" and st["rows_total"] == expected and called == []


def test_shards_partition_the_work(tmp_path, data, monkeypatch):
    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d, o = _write(tmp_path, data)
    totals = []
    for i in range(3):
        st = R.run(["--data", d, "--out", o, "--stage", "s1", "--backend", "fake",
                    "--configs", "no_memory:both:-1", "--shard", f"{i}/3"])
        assert st["state"] == "completed"
        totals.append(st["rows_total"])
    out = Store(o)
    scores = out.read_parquet("scores")
    assert sum(totals) == int(data["ms_days"]["scored"].sum()) == len(scores)
    assert not scores.duplicated(R.KEY).any()
    assert out.exists("status-shard-0-of-3.json") and out.exists("status-shard-2-of-3.json")
    with pytest.raises(ValueError):
        R.parse_shard("3/3")


def test_prompts_are_saved_and_can_be_rescored(tmp_path, data, monkeypatch):
    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d, o = _write(tmp_path, data)
    cfg = "full_history:both:-1,recent_window:both:2048"
    R.run(["--data", d, "--out", o, "--stage", "s1", "--backend", "fake", "--configs", cfg])
    out = Store(o)
    scores = out.read_parquet("scores").sort_values(R.KEY).reset_index(drop=True)
    prompts = out.read_parquet("prompts").sort_values(R.KEY).reset_index(drop=True)
    assert len(prompts) == len(scores)
    assert (prompts[R.KEY].to_numpy() == scores[R.KEY].to_numpy()).all()
    assert set(prompts["prompt_version"]) == {P.PROMPT_VERSION}
    assert prompts["user_text"].str.contains("Question:").all()
    # score the saved prompts into a new run without rebuilding them: identical inputs, identical scores
    o2 = str(tmp_path / "out2")
    st = R.run(["--data", d, "--out", o2, "--stage", "s1", "--backend", "fake", "--configs", cfg,
                "--from-prompts", o])
    assert st["state"] == "completed" and st["from_prompts"] == o
    again = Store(o2).read_parquet("scores").sort_values(R.KEY).reset_index(drop=True)
    assert np.allclose(again["score"], scores["score"])
    # prompt-only mode rebuilds identical prompts without scoring
    o4 = str(tmp_path / "out4")
    st = R.run(["--data", d, "--out", o4, "--stage", "s1", "--backend", "none", "--configs", cfg])
    assert st["state"] == "completed" and not Store(o4).list("scores")
    rebuilt = Store(o4).read_parquet("prompts").sort_values(R.KEY).reset_index(drop=True)
    assert (rebuilt["user_text"] == prompts["user_text"]).all()
    # a config with no saved prompts is an error, not a silent rebuild
    st = R.run(["--data", d, "--out", str(tmp_path / "out3"), "--stage", "s1", "--backend", "fake",
                "--configs", "no_memory:both:-1", "--from-prompts", o])
    assert st["state"] == "error"


def test_api_backend_scores_saved_prompts_only(tmp_path, data, monkeypatch):
    import math

    from memstudy.backends import APIBackend

    monkeypatch.setattr(R, "release_gpu", lambda log=print: "test")
    d, o = _write(tmp_path, data)
    cfg = "no_memory:both:-1"
    R.run(["--data", d, "--out", o, "--stage", "s1", "--backend", "none", "--configs", cfg])
    sent = []

    def fake_post(self, payload):
        sent.append(payload["messages"][-1]["content"])
        return {"choices": [{"logprobs": {"content": [{"token": "No", "top_logprobs": [
            {"token": "No", "logprob": math.log(0.8)}, {"token": "Yes", "logprob": math.log(0.2)}]}]}}],
            "usage": {"prompt_tokens": 7}}

    monkeypatch.setattr(APIBackend, "_http_post", fake_post)
    monkeypatch.setenv("MS_API_KEY", "k")
    base = ["--data", d, "--stage", "s1", "--backend", "api", "--model", "big", "--configs", cfg]
    # no saved prompts given: refuses before any request
    st = R.run(base + ["--out", str(tmp_path / "a1"), "--api-base-url", "https://example.invalid/v1"])
    assert st["state"] == "error" and not sent
    # no URL: refuses
    st = R.run(base + ["--out", str(tmp_path / "a2"), "--from-prompts", o])
    assert st["state"] == "error" and not sent
    o3 = str(tmp_path / "a3")
    st = R.run(base + ["--out", o3, "--from-prompts", o, "--api-base-url", "https://example.invalid/v1"])
    assert st["state"] == "completed" and st["api_host"] == "example.invalid"
    scores = Store(o3).read_parquet("scores")
    prompts = Store(o).read_parquet("prompts")
    assert len(scores) == len(prompts) == len(sent)
    assert sorted(sent) == sorted(prompts["user_text"])
    assert np.allclose(scores["score"], math.log(0.2) - math.log(0.8))
    assert (scores["model_tokens"] == 7).all() and (scores["forced"] == 0).all()


def test_config_parsing():
    c = R.Config.parse("recent_window:notes:4096")
    assert c.slug == "recent_window__notes__4096"
    assert R.Config.parse("full_history:both:-1").budget == NO_LIMIT
    assert R.Config.parse("retrieval:both:4000").slug == "retrieval__both__4000"
    with pytest.raises(KeyError):
        R.Config.parse("magic:both:-1")
    with pytest.raises(ValueError):
        R.Config.parse("no_memory:both")


# -- retrieval ---------------------------------------------------------------------------------
def _retrieval_excerpt_days(text: str) -> list[int]:
    return [int(m) for m in re.findall(r"\[Hospital day (\d+) \|", text)]


def test_retrieval_no_future_days_and_chronological(data, adms, ctx):
    rows = data["ms_days"]
    c = get_condition("retrieval")
    for h, n in zip(rows["hadm_id"], rows["day_index"]):
        adm = adms[int(h)]
        c.begin_admission(adm)
        bp = c.build(ctx, adm, int(n), 2048, "both")
        assert bp.n_tokens <= 2048
        excerpt_days = _retrieval_excerpt_days(bp.user_text)
        assert excerpt_days == sorted(excerpt_days)
        if excerpt_days:
            assert max(excerpt_days) < int(n)
            assert P.RETRIEVAL_LABEL in bp.user_text
        for mh, md in MARK.findall(bp.user_text):
            assert int(mh) == int(h) and int(md) <= int(n)


def test_retrieval_budgets_and_determinism(adms, ctx):
    long_adm = max(adms.values(), key=lambda a: len(a.blocks))
    n = max(long_adm.blocks)
    c1 = get_condition("retrieval")
    c2 = type(c1)()
    for budget in (1024, 2048, 4096, 8192, 16384, NO_LIMIT):
        bp1 = c1.build(ctx, long_adm, n, budget, "both")
        bp2 = c2.build(ctx, long_adm, n, budget, "both")
        assert bp1 == bp2
        if budget != NO_LIMIT:
            assert bp1.n_tokens <= budget
        assert f"=== Hospital day {n} ===" in bp1.user_text
        days = _retrieval_excerpt_days(bp1.user_text)
        assert days == sorted(days)
        if days:
            assert max(days) < n


def test_retrieval_day1_and_empty_earlier_fallback(adms, ctx):
    from memstudy.render import Admission, DayBlock

    a = next(iter(adms.values()))
    c = get_condition("retrieval")
    bp1 = c.build(ctx, a, 1, 2048, "both")
    assert P.NO_EARLIER in bp1.user_text
    assert P.RETRIEVAL_LABEL not in bp1.user_text
    assert not bp1.truncated and bp1.n_days_shown == 0

    sparse = Admission(
        hadm_id=99999991,
        subject_id=8888881,
        header="Patient: 65-year-old female. Admission type: emergency.",
        blocks={3: DayBlock(hosp_day=3, structured="Vitals (min-max): HR 80-90 (last 85)")},
    )
    bp3 = c.build(ctx, sparse, 3, 2048, "both")
    assert P.NO_EARLIER in bp3.user_text
    assert not bp3.truncated and bp3.n_days_shown == 0


def test_retrieval_bm25_ranks_relevant_and_chunks_long_notes(ctx):
    from memstudy.render import Admission, DayBlock, Note

    long_relevant = " ".join(
        ["bronchoalveolar pseudomonas tracheostomy purulent secretions"] * 45
        + ["stable hemodynamic monitoring routine respiratory care"] * 120
    )
    filler = " ".join(["routine morning telemetry diet mobility physical therapy"] * 70)
    blocks = {
        1: DayBlock(
            hosp_day=1,
            structured="Vitals (min-max): Temp 37.0-37.2 C (last 37.1)",
            notes=[Note(category="Physician", time="09:00", text=long_relevant)],
        ),
    }
    for d in range(2, 9):
        blocks[d] = DayBlock(
            hosp_day=d,
            structured="Vitals (min-max): HR 72-78 (last 75)",
            notes=[Note(category="Nursing", time="08:00", text=filler)],
        )
    blocks[9] = DayBlock(
        hosp_day=9,
        structured="Vitals (min-max): Temp 38.9-39.1 C (last 39.0)",
        notes=[Note(category="Physician", time="14:00",
                    text="New fever with purulent secretions from tracheostomy; concern for pseudomonas.")],
    )
    adm = Admission(
        hadm_id=99999992,
        subject_id=8888882,
        header="Patient: 70-year-old male. Admission type: emergency.",
        blocks=blocks,
    )
    c = get_condition("retrieval")
    # Tight budget (~1000 tokens): cannot fit all earlier days, must pull day 1's relevant chunk.
    bp = c.build(ctx, adm, 9, 1000, "both")
    assert bp.n_tokens <= 1000 and bp.truncated
    assert P.RETRIEVAL_LABEL in bp.user_text
    assert "[Hospital day 1 | Physician note, 09:00, part 1/" in bp.user_text
    assert "pseudomonas" in bp.user_text.split(P.today_label(9))[0]
    days = _retrieval_excerpt_days(bp.user_text)
    assert days == sorted(days) and days[0] == 1 and max(days) < 9

    # Verify chunk sizes for the ~900-token note stay near the 200-300 token window.
    chunks = c._get_day_chunks(ctx, adm, 1, "notes")
    assert len(chunks) >= 3
    for ch in chunks:
        assert ch.text.startswith("[Hospital day 1 | Physician note, 09:00, part ")
        assert ch.tokens <= 360
