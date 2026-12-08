"""Runpod launcher: turns ``MS_*`` environment variables into one ``memstudy.runner`` call.

Required (no defaults, so a run can never land in the wrong folder by accident):

    MS_RUN       run folder name under ``runs/``, e.g. ``s0-llama31-8b-v2``
    MS_DATA      data version under ``data/``, e.g. ``v2``
    MS_CONFIGS   comma-separated ``condition:variant:budget``

Optional:

    MS_STAGE (s0)   MS_MODEL (Llama 3.1 8B Instruct)   MS_DTYPE (auto)   MS_MAX_MODEL_LEN
    MS_GPU_UTIL     MS_SEED (0)   MS_MAX_HOURS (11)   MS_MAX_ADM   MS_SHARD (i/k)
    MS_TP           number of GPUs to split the model across (default 1)
    MS_SINGLE_BOS   set to send one start-of-text token instead of two (new models only)
    MS_ENFORCE_EAGER  set to skip CUDA graph capture (less GPU memory; for a card the model barely fits)
    MS_FROM_PROMPTS run folder name whose saved prompts are scored instead of rebuilding them
    MS_NO_RELEASE   set when a wrapper script stops the pod itself
    MS_RESTRICT_TO_MEMORY  memory systems (mem0,letta,cognee): score only rows all of them wrote;
                    needs MS_MEMORY_DIR (the run's memories/ folder), which the conditions also read
    MS_PRIMARY_ONLY set to score only primary-analysis rows (no culture in the previous 72 h)
    MS_ALLOW_MIX    set to write into a folder that already holds another data version or model

Prints aggregates only. The ``__main__`` guard is required: vLLM starts its engine with
multiprocessing spawn, which re-imports this file.
"""

import json
import os
import sys

BUCKET = "gs://YOUR-BUCKET"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def _name(env, key: str) -> str:
    """A required single path component (no slashes, not hidden)."""
    v = (env.get(key) or "").strip()
    if not v:
        raise SystemExit(f"{key} is required")
    if "/" in v or v.startswith(".") or " " in v:
        raise SystemExit(f"{key} must be a plain folder name, got {v!r}")
    return v


def build_args(env) -> tuple[str, list[str]]:
    """``(run folder url, runner argv)`` from the environment. No side effects."""
    run, data = _name(env, "MS_RUN"), _name(env, "MS_DATA")
    configs = (env.get("MS_CONFIGS") or "").strip()
    if not configs:
        raise SystemExit("MS_CONFIGS is required")
    out = f"{BUCKET}/runs/{run}"
    args = ["--data", f"{BUCKET}/data/{data}", "--out", out, "--stage", env.get("MS_STAGE") or "s0",
            "--backend", "vllm", "--model", env.get("MS_MODEL") or DEFAULT_MODEL,
            "--dtype", env.get("MS_DTYPE") or "auto", "--configs", configs,
            "--seed", env.get("MS_SEED") or "0", "--max-hours", env.get("MS_MAX_HOURS") or "11"]
    if env.get("MS_MAX_MODEL_LEN"):
        args += ["--max-model-len", env["MS_MAX_MODEL_LEN"]]
    if env.get("MS_GPU_UTIL"):
        args += ["--gpu-memory-utilization", env["MS_GPU_UTIL"]]
    if env.get("MS_TP"):
        args += ["--tensor-parallel-size", env["MS_TP"]]
    if env.get("MS_ENFORCE_EAGER"):
        args += ["--enforce-eager"]
    if env.get("MS_SINGLE_BOS"):
        args += ["--single-bos"]
    if env.get("MS_CHAT_KWARGS"):
        args += ["--chat-kwargs", env["MS_CHAT_KWARGS"]]
    if env.get("MS_THINK_MAX_TOKENS"):
        args += ["--think-max-tokens", env["MS_THINK_MAX_TOKENS"]]
    if env.get("MS_VLLM_KWARGS"):
        args += ["--vllm-kwargs", env["MS_VLLM_KWARGS"]]
    if env.get("MS_NO_PREFIX_CACHE"):
        args += ["--no-prefix-caching"]
    if env.get("MS_GROUP_SIZE"):
        args += ["--group-size", env["MS_GROUP_SIZE"]]
    if env.get("MS_GROUP_SECONDS"):
        args += ["--target-group-seconds", env["MS_GROUP_SECONDS"]]
    if env.get("MS_MAX_ADM"):
        args += ["--max-admissions", env["MS_MAX_ADM"]]
    if env.get("MS_SHARD"):
        args += ["--shard", env["MS_SHARD"]]
    if env.get("MS_RESTRICT_TO_MEMORY"):
        args += ["--restrict-to-memory", env["MS_RESTRICT_TO_MEMORY"]]
    if env.get("MS_PRIMARY_ONLY"):
        args += ["--primary-only"]
    if env.get("MS_FROM_PROMPTS"):
        args += ["--from-prompts", f"{BUCKET}/runs/{_name(env, 'MS_FROM_PROMPTS')}"]
    if env.get("MS_NO_RELEASE"):
        args += ["--no-release-when-done"]
    return out, args


def folder_conflicts(store, data_url: str, model: str) -> list[str]:
    """Earlier sessions in this run folder that used another data version or model.

    The runner resumes by skipping rows already in ``scores/``, so mixing two data versions or
    two models in one folder would silently keep the old scores. Each session saves its
    arguments to ``runs/<id>/args.json``; compare against those.
    """
    found = []
    for path in store.list("runs"):
        if not path.endswith("/args.json"):
            continue
        old = store.read_json(path)
        if old.get("backend") != "vllm":
            continue
        if old.get("data") != data_url:
            found.append(f"data {old.get('data')}")
        if old.get("model") != model:
            found.append(f"model {old.get('model')}")
    return sorted(set(found))


def main() -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from memstudy.runner import run
    from memstudy.storage import Store

    out, args = build_args(os.environ)
    data_url, model = args[args.index("--data") + 1], args[args.index("--model") + 1]
    bad = folder_conflicts(Store(out), data_url, model)
    if bad and not os.environ.get("MS_ALLOW_MIX"):
        print(f"refusing to run: {out} already has sessions with {', '.join(bad)}; "
              f"choose a new MS_RUN or set MS_ALLOW_MIX=1")
        return 2
    try:
        import vllm

        print("vllm", vllm.__version__)
    except Exception:
        pass
    st = run(args)
    print(json.dumps({k: st.get(k) for k in (
        "state", "gpu", "model", "admissions", "rows_total", "rows_positive", "jobs_done_now",
        "tokens_per_second", "token_counter", "prompt_version", "release")}, default=str))
    if st.get("error"):
        print("error type:", st["error"]["type"])
        for line in st["error"].get("where", []):
            print("  at", line)
        return 1
    sc = Store(out).read_parquet("scores")
    agg = sc.groupby(["condition", "variant", "budget"]).agg(
        n=("score", "size"), n_distinct=("score", "nunique"), mean=("score", "mean"), sd=("score", "std"),
        forced=("forced", "sum"), mean_tok=("model_tokens", "mean"),
        p90_tok=("model_tokens", lambda s: s.quantile(0.9)), max_tok=("model_tokens", "max"),
        truncated=("truncated", "sum"))
    print(agg.round(3).to_string())
    return 0 if st.get("state") == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())
