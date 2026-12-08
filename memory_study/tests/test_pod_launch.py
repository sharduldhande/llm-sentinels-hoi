"""Tests for the Runpod launcher's argument building and run-folder guard (no GPU, no network)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]  # memory_study/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pod_launch as L  # noqa: E402
from memstudy import runner as R  # noqa: E402
from memstudy.storage import Store  # noqa: E402

BASE = {"MS_RUN": "s0-test-v2", "MS_DATA": "v2", "MS_CONFIGS": "no_memory:both:-1,full_history:both:-1"}


def test_build_args_parses_with_the_runner():
    out, args = L.build_args(BASE)
    assert out == f"{L.BUCKET}/runs/s0-test-v2"
    a = R.build_parser().parse_args(args)
    assert a.data == f"{L.BUCKET}/data/v2" and a.out == out
    assert a.model == L.DEFAULT_MODEL and a.stage == "s0" and a.backend == "vllm"
    assert a.configs == BASE["MS_CONFIGS"]
    assert a.release is True and a.max_admissions is None and a.from_prompts is None


def test_build_args_optional_settings():
    env = dict(BASE, MS_MODEL="org/big-model", MS_DTYPE="bfloat16", MS_MAX_MODEL_LEN="65536",
               MS_MAX_ADM="160", MS_SHARD="1/4", MS_FROM_PROMPTS="s0-llama31-8b-v2",
               MS_NO_RELEASE="1", MS_STAGE="s1", MS_GPU_UTIL="0.95", MS_SEED="3")
    _, args = L.build_args(env)
    a = R.build_parser().parse_args(args)
    assert (a.model, a.dtype, a.max_model_len) == ("org/big-model", "bfloat16", 65536)
    assert (a.max_admissions, a.shard, a.stage, a.seed) == (160, "1/4", "s1", 3)
    assert a.from_prompts == f"{L.BUCKET}/runs/s0-llama31-8b-v2"
    assert a.primary_only is False and a.tensor_parallel_size == 1
    _, args = L.build_args(dict(env, MS_TP="2"))
    assert R.build_parser().parse_args(args).tensor_parallel_size == 2
    assert R.build_parser().parse_args(args).enforce_eager is False
    _, args = L.build_args(dict(env, MS_ENFORCE_EAGER="1"))
    assert R.build_parser().parse_args(args).enforce_eager is True
    assert R.build_parser().parse_args(args).single_bos is False
    _, args = L.build_args(dict(env, MS_SINGLE_BOS="1"))
    assert R.build_parser().parse_args(args).single_bos is True
    _, args = L.build_args(dict(env, MS_PRIMARY_ONLY="1"))
    assert R.build_parser().parse_args(args).primary_only is True
    assert a.release is False and a.gpu_memory_utilization == 0.95


@pytest.mark.parametrize("drop", ["MS_RUN", "MS_DATA", "MS_CONFIGS"])
def test_required_settings_have_no_defaults(drop):
    env = {k: v for k, v in BASE.items() if k != drop}
    with pytest.raises(SystemExit):
        L.build_args(env)


@pytest.mark.parametrize("bad", ["a/b", "../x", ".hidden", "two words"])
def test_names_must_be_plain_folders(bad):
    with pytest.raises(SystemExit):
        L.build_args(dict(BASE, MS_RUN=bad))
    with pytest.raises(SystemExit):
        L.build_args(dict(BASE, MS_FROM_PROMPTS=bad))


def test_folder_guard_flags_other_data_or_model(tmp_path):
    store = Store(str(tmp_path / "run"))
    data, model = f"{L.BUCKET}/data/v2", L.DEFAULT_MODEL
    assert L.folder_conflicts(store, data, model) == []          # new folder
    store.write_json("runs/aaa/args.json", {"backend": "vllm", "data": data, "model": model})
    assert L.folder_conflicts(store, data, model) == []          # same settings: resume is fine
    store.write_json("runs/bbb/args.json", {"backend": "none", "data": "elsewhere", "model": "x"})
    assert L.folder_conflicts(store, data, model) == []          # prompt-only sessions do not score
    store.write_json("runs/ccc/args.json", {"backend": "vllm", "data": f"{L.BUCKET}/data/v1", "model": model})
    assert L.folder_conflicts(store, data, model) == [f"data {L.BUCKET}/data/v1"]
    assert L.folder_conflicts(store, data, "org/big-model") == [
        f"data {L.BUCKET}/data/v1", f"model {model}"]


def test_error_locations_carry_no_message_or_values():
    secret = "PATIENT-TEXT-12345"
    try:
        raise KeyError(secret)
    except KeyError as e:
        where = R.error_locations(e)
    assert where and all(secret not in line for line in where)
    assert where[-1].startswith("test_pod_launch.py:") and where[-1].endswith(
        "test_error_locations_carry_no_message_or_values")


def test_runner_error_status_has_locations(tmp_path):
    st = R.run(["--data", str(tmp_path / "missing"), "--out", str(tmp_path / "out"), "--backend", "fake",
                "--no-release-when-done"], log=lambda *_: None)
    assert st["state"] == "error"
    assert st["error"]["where"] and all(":" in w for w in st["error"]["where"])


def test_wrapper_is_valid_bash_and_stops_the_pod_first():
    for name in ("pod_stage0.sh", "pod_setup.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / name)]).returncode == 0
    text = (ROOT / "pod_stage0.sh").read_text()
    assert "memstudy.post" not in text.split("set -u", 1)[1]  # no CPU work on the paid GPU
    assert text.index("trap stop_pod EXIT") < text.index(': "${MS_RUN:?')


def test_restrict_rows_to_memory_keeps_only_rows_every_system_wrote(tmp_path):
    import pandas as pd
    from memstudy.memory_io import write_admission_memories

    store = Store(str(tmp_path / "memories"))

    def write(system, hadm, days):
        items = pd.DataFrame({"hadm_id": hadm, "day_index": days, "rank": 0, "text": "x"})
        stats = pd.DataFrame({"hadm_id": hadm, "day_index": days, "n_llm_calls": 1, "n_failures": 0,
                              "seconds": 0.1, "n_items": 1, "prompt_tokens": 1, "completion_tokens": 1})
        write_admission_memories(store, system, hadm, items, stats)

    write("mem0", 1, [2, 3]); write("mem0", 2, [2])
    write("letta", 1, [2, 3])
    rows = pd.DataFrame({"hadm_id": [1, 1, 1, 2, 3], "day_index": [2, 3, 4, 2, 2], "y": 0})
    root = str(tmp_path / "memories")
    both = R.restrict_rows_to_memory(rows, "mem0,letta", root)
    assert list(zip(both["hadm_id"], both["day_index"])) == [(1, 2), (1, 3)]
    one = R.restrict_rows_to_memory(rows, "mem0", root)
    assert list(zip(one["hadm_id"], one["day_index"])) == [(1, 2), (1, 3), (2, 2)]
    with pytest.raises(RuntimeError):
        R.restrict_rows_to_memory(rows, "cognee", root)   # nothing written for it


def test_memory_wrapper_is_valid_bash_and_stops_the_pod_first():
    assert subprocess.run(["bash", "-n", str(ROOT / "pod_memory.sh")]).returncode == 0
    text = (ROOT / "pod_memory.sh").read_text()
    assert text.index("trap finish EXIT") < text.index(': "${MS_RUN:?')
    assert "--host 127.0.0.1" in text   # the model server is never exposed outside the pod


def test_max_admissions_applies_after_memory_restriction(tmp_path, monkeypatch):
    import pandas as pd
    from memstudy.memory_io import MEMORY_DIR_ENV, write_admission_memories
    from memstudy.synth import make_dataset, write_dataset

    data = make_dataset(n_pos=10, n_neg=10, seed=5)
    write_dataset(data, Store(str(tmp_path / "data")))
    scored = data["ms_days"][data["ms_days"]["scored"] & data["ms_days"]["in_stage0"]]
    last = sorted(scored["hadm_id"].unique())[-3:]          # the opposite end from "first N by id"
    mem = Store(str(tmp_path / "memories"))
    for h in last:
        days = sorted(scored.loc[scored["hadm_id"] == h, "day_index"])
        items = pd.DataFrame({"hadm_id": h, "day_index": days, "rank": 0, "text": "x"})
        stats = pd.DataFrame({"hadm_id": h, "day_index": days, "n_llm_calls": 1, "n_failures": 0,
                              "seconds": 0.1, "n_items": 1, "prompt_tokens": 1, "completion_tokens": 1})
        write_admission_memories(mem, "mem0", int(h), items, stats)
    monkeypatch.setenv(MEMORY_DIR_ENV, str(tmp_path / "memories"))
    st = R.run(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--stage", "s0",
                "--backend", "fake", "--configs", "mem0:both:4000", "--restrict-to-memory", "mem0",
                "--max-admissions", "2", "--no-release-when-done"], log=lambda *_: None)
    assert st["state"] == "completed", st.get("error", {}).get("where")
    assert st["admissions"] == 2 and st["rows_total"] > 0
