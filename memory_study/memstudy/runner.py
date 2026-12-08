"""Resumable scoring runs.

A run scores every (scored row, configuration) pair, where a configuration is a condition, an
input variant and a token budget. Results go to ``<out>/scores/<config>/part-*.parquet`` after
every group of prompts, and ``<out>/status.json`` is rewritten after every group, so:

* a killed or reclaimed session loses at most one group (groups are sized to take about two
  minutes);
* rerunning the same command skips everything already scored;
* progress can be read from the bucket without the session (see README.md).

At the end (finished, failed or stopped by ``--max-hours``) the GPU is released unless
``--no-release-when-done`` is given.

Data rule: stdout gets aggregates only (counts, rates, timings). Prompts, note text, ids and
per-row scores go only to the output store. Error details go only to ``status.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
import traceback
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backends import Score, make_backend
from .conditions import DEFAULT_CAP, NO_LIMIT, BuiltPrompt, Context, get_condition
from .release import release_gpu, where
from .render import build_admissions
from .storage import Store
from .prompt import PROMPT_VERSION
from .tokens import TokenCounter

KEY = ["hadm_id", "day_index", "condition", "variant", "budget"]


@dataclass(frozen=True)
class Config:
    condition: str
    variant: str
    budget: int

    @property
    def slug(self) -> str:
        b = "nolimit" if self.budget == NO_LIMIT else str(self.budget)
        return f"{self.condition}__{self.variant}__{b}"

    @staticmethod
    def parse(text: str) -> "Config":
        parts = text.strip().split(":")
        if len(parts) != 3:
            raise ValueError(f"config must be condition:variant:budget, got {text!r}")
        cond, variant, budget = parts
        get_condition(cond)
        b = NO_LIMIT if budget in ("-1", "none", "nolimit") else int(budget)
        return Config(cond, variant, b)


STAGE0_CONFIGS = ["no_memory:both:-1", "full_history:both:-1", "full_history:notes:-1",
                  "full_history:structured:-1"]


def load_tables(data: Store) -> dict[str, pd.DataFrame]:
    return {name: data.read_parquet(name) for name in ("ms_sample_adm", "ms_days", "ms_events", "ms_notes")}


def parse_shard(text: str | None) -> tuple[int, int]:
    """``"i/k"`` -> (i, k) with 0 <= i < k; ``None`` -> (0, 1)."""
    if not text:
        return 0, 1
    i, _, k = text.partition("/")
    i, k = int(i), int(k)
    if k < 1 or not 0 <= i < k:
        raise ValueError(f"shard must be i/k with 0 <= i < k, got {text!r}")
    return i, k


def select_rows(days: pd.DataFrame, stage: str, max_admissions: int | None = None,
                shard: tuple[int, int] = (0, 1)) -> pd.DataFrame:
    """Scored rows for the stage. A shard ``(i, k)`` keeps whole admissions with
    ``hadm_id % k == i``, so parallel pods never score the same row and each admission's
    days stay together (needed by stateful memory conditions and prefix caching)."""
    rows = days[days["scored"].astype(bool)]
    if stage == "s0":
        rows = rows[rows["in_stage0"].astype(bool)]
    elif stage != "s1":
        raise ValueError("stage must be s0 or s1")
    i, k = shard
    if k > 1:
        rows = rows[rows["hadm_id"] % k == i]
    rows = rows.sort_values(["hadm_id", "day_index"]).reset_index(drop=True)
    if max_admissions:
        keep = rows["hadm_id"].drop_duplicates().iloc[:max_admissions]
        rows = rows[rows["hadm_id"].isin(keep)].reset_index(drop=True)
    return rows


def done_rows(out: Store, folder: str) -> set[tuple[int, int]]:
    """(hadm_id, day_index) already saved under one configuration's folder."""
    rows: set[tuple[int, int]] = set()
    for p in out.list(folder):
        if p.endswith(".parquet"):
            df = out.read_parquet(p, columns=["hadm_id", "day_index"])
            rows.update((int(h), int(d)) for h, d in zip(df["hadm_id"], df["day_index"]))
    return rows


def done_keys(out: Store, folder: str = "scores") -> set[tuple]:
    files = [p for p in out.list(folder) if p.endswith(".parquet")]
    keys: set[tuple] = set()
    for p in files:
        df = out.read_parquet(p, columns=KEY)
        keys.update(map(tuple, df[KEY].itertuples(index=False, name=None)))
    return keys


def load_saved_prompts(store: Store, cfg: "Config") -> dict[tuple[int, int], dict]:
    """Saved prompts for one configuration, keyed by (hadm_id, day_index)."""
    files = [p for p in store.list(f"prompts/{cfg.slug}") if p.endswith(".parquet")]
    out: dict[tuple[int, int], dict] = {}
    for p in files:
        df = store.read_parquet(p)
        for r in df.itertuples(index=False):
            out[(int(r.hadm_id), int(r.day_index))] = {
                "user_text": r.user_text, "prompt_tokens": int(r.prompt_tokens),
                "truncated": bool(r.truncated), "n_days_shown": int(r.n_days_shown)}
    return out


def restrict_rows_to_memory(rows: pd.DataFrame, systems: str, memory_dir: str | None = None) -> pd.DataFrame:
    """Keep only rows that every named memory system processed in phase A.

    A memory method is compared with the others on exactly the patient-days it was built for,
    so an admission that was never written cannot be scored as an empty memory.
    """
    from .memory_io import MEMORY_DIR_ENV, load_saved_memory_bundle

    root = memory_dir or os.environ.get(MEMORY_DIR_ENV)
    if not root:
        raise RuntimeError(f"--restrict-to-memory needs {MEMORY_DIR_ENV}")
    keys: set[tuple[int, int]] | None = None
    for system in [s.strip() for s in systems.split(",") if s.strip()]:
        _, processed = load_saved_memory_bundle(root, system)
        if not processed:
            raise RuntimeError(f"no saved phase A records for memory system {system!r}")
        keys = set(processed) if keys is None else keys & set(processed)
    if not keys:
        raise RuntimeError("no rows are shared by the named memory systems")
    mask = [(int(h), int(d)) in keys for h, d in zip(rows["hadm_id"], rows["day_index"])]
    return rows[np.array(mask, dtype=bool)].reset_index(drop=True)


def error_locations(e: BaseException) -> list[str]:
    """Where an exception was raised, as ``file:line function`` per frame.

    Unlike the full traceback, this has no exception message and no source text, so it cannot
    carry prompt text, ids or values. It is the part of an error that is safe to print.
    """
    return [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}"
            for f in traceback.extract_tb(e.__traceback__)]


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "none"


def _max_model_len(configs: list[Config], cap: int) -> int:
    budgets = [c.budget for c in configs]
    if any(b == NO_LIMIT for b in budgets):
        return min(cap + 1_024, 131_072)
    return min(max(budgets) + 1_024, 131_072)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="dir or gs:// prefix with the four ms_* tables")
    p.add_argument("--out", required=True, help="dir or gs:// prefix for this run")
    p.add_argument("--stage", default="s0", choices=["s0", "s1"])
    p.add_argument("--configs", default=",".join(STAGE0_CONFIGS),
                   help="comma-separated condition:variant:budget (budget -1 = no limit)")
    p.add_argument("--backend", default="vllm", choices=["vllm", "fake", "none", "api"],
                   help="none = build and save prompts only (no GPU); use --tokenizer for exact budgets; "
                        "api = hosted OpenAI-compatible endpoint (needs --from-prompts and --api-base-url)")
    p.add_argument("--api-base-url", default=None,
                   help="https base URL of the hosted endpoint, e.g. https://host/v1 (backend api only)")
    p.add_argument("--api-key-env", default="MS_API_KEY",
                   help="name of the environment variable that holds the API key")
    p.add_argument("--api-concurrency", type=int, default=8)
    p.add_argument("--api-timeout", type=float, default=300.0)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--cap", type=int, default=DEFAULT_CAP, help="token cap for no-limit runs")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--single-bos", action="store_true", default=False,
                   help="send one start-of-text token instead of two (off for the Llama runs, which "
                        "were scored with two; turn on for a model scored for the first time)")
    p.add_argument("--chat-kwargs", default=None,
                   help='JSON of extra chat-template variables, e.g. {"enable_thinking": false}')
    p.add_argument("--think-max-tokens", type=int, default=0,
                   help="reasoning models: let the model reason up to this many tokens before the answer")
    p.add_argument("--vllm-kwargs", default=None, help="JSON of extra vLLM engine arguments")
    p.add_argument("--no-prefix-caching", dest="prefix_caching", action="store_false", default=True)
    p.add_argument("--enforce-eager", action="store_true", default=False,
                   help="skip CUDA graph capture in vLLM (saves about 2 GiB of GPU memory; same scores)")
    p.add_argument("--tensor-parallel-size", type=int, default=1,
                   help="number of GPUs the model is split across (vLLM tensor parallelism)")
    p.add_argument("--tokenizer", default=None, help="tokenizer for the fake backend (default chars/4)")
    p.add_argument("--max-admissions", type=int, default=None, help="limit for smoke tests")
    p.add_argument("--restrict-to-memory", default=None,
                   help="comma-separated memory systems (e.g. mem0,letta); score only the rows every "
                        "one of them has a saved phase A record for (reads MS_MEMORY_DIR)")
    p.add_argument("--primary-only", action="store_true", default=False,
                   help="score only primary-analysis rows (cx_72h false: no culture in the previous "
                        "72 h); applied after every other row restriction")
    p.add_argument("--shard", default=None,
                   help="i/k: score only admissions with hadm_id %% k == i (one pod per shard)")
    p.add_argument("--group-size", type=int, default=32, help="first group size; adapts after")
    p.add_argument("--target-group-seconds", type=float, default=120.0)
    p.add_argument("--max-hours", type=float, default=11.0)
    p.add_argument("--release-when-done", dest="release", action="store_true", default=True)
    p.add_argument("--no-release-when-done", dest="release", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-save-prompts", dest="save_prompts", action="store_false", default=True,
                   help="do not save each scored prompt under prompts/ next to scores/")
    p.add_argument("--from-prompts", default=None,
                   help="dir or gs:// prefix whose saved prompts are scored as they are instead of "
                        "rebuilding them (e.g. to score the same inputs with another model)")
    return p


def run(argv: list[str] | None = None, log=print) -> dict:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    out = Store(args.out)
    shard = parse_shard(args.shard)
    status_file = "status.json" if shard[1] == 1 else f"status-shard-{shard[0]}-of-{shard[1]}.json"
    configs = [Config.parse(c) for c in args.configs.split(",") if c.strip()]
    status: dict = {
        "run_id": uuid.uuid4().hex[:12], "state": "starting", "stage": args.stage,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "host": socket.gethostname(), "place": where(), "python": platform.python_version(),
        "gpu": _gpu_name(), "backend": args.backend, "model": args.model,
        "configs": [c.slug for c in configs], "progress": {}, "rows_total": 0,
        "jobs_total": 0, "jobs_done_before": 0, "jobs_done_now": 0,
        "model_tokens_now": 0, "scoring_seconds_now": 0.0, "tokens_per_second": None,
        "eta_hours": None, "groups_written": 0, "release": None, "error": None,
        "shard": f"{shard[0]}/{shard[1]}",
    }

    def save(state: str | None = None):
        if state:
            status["state"] = state
        status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status["elapsed_hours"] = round((time.time() - t_start) / 3600, 3)
        out.write_json(status_file, status)

    save()
    out.write_json(f"runs/{status['run_id']}/args.json", vars(args))
    try:
        tables = load_tables(Store(args.data))
        if args.restrict_to_memory:
            # Restrict first, then apply --max-admissions: the memory admissions are chosen by
            # hash, so the first N by id and the memory set would otherwise barely overlap.
            rows = select_rows(tables["ms_days"], args.stage, None, shard)
            rows = restrict_rows_to_memory(rows, args.restrict_to_memory)
            if args.max_admissions:
                keep = rows["hadm_id"].drop_duplicates().iloc[:args.max_admissions]
                rows = rows[rows["hadm_id"].isin(keep)].reset_index(drop=True)
            if not len(rows):
                raise RuntimeError("no rows left after --restrict-to-memory")
            status["restrict_to_memory"] = args.restrict_to_memory
        else:
            rows = select_rows(tables["ms_days"], args.stage, args.max_admissions, shard)
        if args.primary_only:
            if "cx_72h" not in rows.columns or rows["cx_72h"].isna().any():
                raise RuntimeError("--primary-only needs a cx_72h value on every row")
            rows = rows[~rows["cx_72h"].astype(bool)].reset_index(drop=True)
            if not len(rows):
                raise RuntimeError("no rows left after --primary-only")
            status["primary_only"] = True
        admissions = build_admissions(tables["ms_sample_adm"], tables["ms_events"],
                                      tables["ms_notes"], rows["hadm_id"].unique())
        del tables
        status["rows_total"] = int(len(rows))
        status["rows_positive"] = int(rows["y"].sum())
        status["admissions"] = int(rows["hadm_id"].nunique())

        if args.backend == "vllm":
            mml = args.max_model_len or _max_model_len(configs, args.cap)
            if args.tensor_parallel_size < 1:
                raise ValueError("--tensor-parallel-size must be 1 or more")
            backend = make_backend("vllm", model=args.model, max_model_len=mml, dtype=args.dtype,
                                   gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
                                   tensor_parallel_size=args.tensor_parallel_size,
                                   enforce_eager=args.enforce_eager, single_bos=args.single_bos,
                                   chat_kwargs=json.loads(args.chat_kwargs) if args.chat_kwargs else None,
                                   think_max_tokens=args.think_max_tokens,
                                   llm_kwargs=json.loads(args.vllm_kwargs) if args.vllm_kwargs else None,
                                   prefix_caching=args.prefix_caching)
            status["single_bos"] = bool(args.single_bos)
            status["chat_kwargs"] = args.chat_kwargs
            status["think_max_tokens"] = args.think_max_tokens
            status["tensor_parallel_size"] = args.tensor_parallel_size
            status["enforce_eager"] = bool(args.enforce_eager)
            tc = TokenCounter(backend.tok)
            cap = min(args.cap, mml - 64)
        elif args.backend == "api":
            # Saved prompts only: budgets were cut with the tokenizer of the run that built them,
            # and nothing is rebuilt against a tokenizer we cannot load here.
            if not args.from_prompts:
                raise ValueError("--backend api needs --from-prompts")
            from urllib.parse import urlparse

            backend = make_backend("api", model=args.model, base_url=args.api_base_url or "",
                                   api_key=os.environ.get(args.api_key_env, ""),
                                   concurrency=args.api_concurrency, timeout=args.api_timeout,
                                   seed=args.seed)
            status["api_host"] = urlparse(args.api_base_url).hostname
            tc = TokenCounter(args.tokenizer)
            cap = args.cap
        else:
            backend = make_backend("fake", seed=args.seed) if args.backend == "fake" else None
            tc = TokenCounter(args.tokenizer)
            cap = args.cap
        prompts_only = backend is None
        if prompts_only and not args.save_prompts:
            raise ValueError("--backend none with --no-save-prompts would do nothing")
        ctx = Context(tc, cap=cap)
        status["token_counter"] = tc.kind

        done = done_keys(out, "prompts" if prompts_only else "scores")
        pending: dict[Config, pd.DataFrame] = {}
        for cfg in configs:
            k = pd.Series(list(zip(rows["hadm_id"], rows["day_index"])))
            mask = [(h, d, cfg.condition, cfg.variant, cfg.budget) not in done for h, d in k]
            pending[cfg] = rows[np.array(mask, dtype=bool)].reset_index(drop=True)
            status["progress"][cfg.slug] = {"total": int(len(rows)),
                                            "done": int(len(rows) - len(pending[cfg]))}
        status["jobs_total"] = int(len(rows) * len(configs))
        status["jobs_done_before"] = int(sum(v["done"] for v in status["progress"].values()))
        save("running")
        log(f"run {status['run_id']}: {status['admissions']} admissions, {status['rows_total']} rows "
            f"({status['rows_positive']} positive), {len(configs)} configs, "
            f"{status['jobs_done_before']}/{status['jobs_total']} jobs already done")

        saved_store = Store(args.from_prompts) if args.from_prompts else None
        status["prompt_version"] = PROMPT_VERSION
        status["from_prompts"] = args.from_prompts
        group = max(1, args.group_size)
        last_group_seconds = 0.0
        stopped_for_time = False
        for cfg in configs:
            # Start each configuration from the small group size: a size tuned on short prompts
            # would make one very large, unsaved group on long prompts.
            group = max(1, args.group_size)
            cond = get_condition(cfg.condition)
            todo = pending[cfg]
            if len(todo) and not prompts_only:
                # Another job may have scored this configuration since this run started (several
                # jobs can share a run folder). Look again, so the same row is not scored twice.
                fresh = done_rows(out, f"scores/{cfg.slug}")
                keep = np.array([(int(h), int(d)) not in fresh
                                 for h, d in zip(todo["hadm_id"], todo["day_index"])], dtype=bool)
                if not keep.all():
                    skipped = int((~keep).sum())
                    todo = todo[keep].reset_index(drop=True)
                    status["progress"][cfg.slug]["done"] += skipped
                    status["jobs_done_before"] += skipped
                    log(f"[{cfg.slug}] {skipped} rows were scored by another job meanwhile; skipped")
            saved = load_saved_prompts(saved_store, cfg) if saved_store and len(todo) else None
            if saved is not None:
                missing = sum((int(h), int(d)) not in saved
                              for h, d in zip(todo["hadm_id"], todo["day_index"]))
                if missing:
                    raise RuntimeError(f"{missing} rows of {cfg.slug} have no saved prompt")
            i, current = 0, None
            while i < len(todo):
                remaining = args.max_hours * 3600 - (time.time() - t_start)
                if remaining < max(300.0, 1.5 * last_group_seconds):
                    stopped_for_time = True
                    break
                chunk = todo.iloc[i:i + group]
                texts, built = [], []
                for h, d in zip(chunk["hadm_id"], chunk["day_index"]):
                    if saved is not None:
                        sp = saved[(int(h), int(d))]
                        bp = BuiltPrompt(sp["user_text"], sp["prompt_tokens"], sp["truncated"],
                                         sp["n_days_shown"])
                    else:
                        adm = admissions[int(h)]
                        if current is not adm:
                            cond.begin_admission(adm)
                            current = adm
                        bp = cond.build(ctx, adm, int(d), cfg.budget, cfg.variant)
                    built.append(bp)
                    texts.append(bp.user_text)
                t0 = time.time()
                if prompts_only:
                    nan = float("nan")
                    scores = [Score(nan, nan, 0, 0) for _ in texts]
                else:
                    scores = backend.score(texts)
                dt = time.time() - t0
                df = pd.DataFrame({
                    "hadm_id": chunk["hadm_id"].to_numpy(), "day_index": chunk["day_index"].to_numpy(),
                    "condition": cfg.condition, "variant": cfg.variant, "budget": cfg.budget,
                    "score": [s.score for s in scores], "lp_yes": [s.lp_yes for s in scores],
                    "lp_no": [s.lp_no for s in scores], "forced": [s.forced for s in scores],
                    "prompt_tokens": [b.n_tokens for b in built],
                    "model_tokens": [s.model_tokens for s in scores],
                    "reasoning_tokens": [s.reasoning_tokens for s in scores],
                    "reasoning_capped": [s.reasoning_capped for s in scores],
                    "truncated": [b.truncated for b in built],
                    "n_days_shown": [b.n_days_shown for b in built],
                })
                part_id = f"part-{int(time.time()*1000):d}-{uuid.uuid4().hex[:6]}.parquet"
                if args.save_prompts:  # prompts first: a scores part never exists without its prompts
                    out.write_parquet(f"prompts/{cfg.slug}/{part_id}", pd.DataFrame({
                        **{c: df[c] for c in KEY}, "user_text": texts,
                        "prompt_tokens": df["prompt_tokens"], "truncated": df["truncated"],
                        "n_days_shown": df["n_days_shown"], "prompt_version": PROMPT_VERSION}))
                if not prompts_only:
                    out.write_parquet(f"scores/{cfg.slug}/{part_id}", df)
                n = len(df)
                i += n
                ntok = int(df["model_tokens"].sum())
                status["progress"][cfg.slug]["done"] += n
                status["jobs_done_now"] += n
                status["model_tokens_now"] += ntok
                status["scoring_seconds_now"] += dt
                status["groups_written"] += 1
                tps = status["model_tokens_now"] / max(status["scoring_seconds_now"], 1e-9)
                status["tokens_per_second"] = round(tps, 1)
                left = status["jobs_total"] - status["jobs_done_before"] - status["jobs_done_now"]
                per_job = status["scoring_seconds_now"] / max(status["jobs_done_now"], 1)
                status["eta_hours"] = round(left * per_job / 3600, 2)
                save()
                p = status["progress"][cfg.slug]
                log(f"[{cfg.slug}] {p['done']}/{p['total']} rows | group {n} in {dt:.0f}s | "
                    f"{tps:,.0f} tok/s | forced {int(df['forced'].sum())} | "
                    f"truncated {int(df['truncated'].sum())} | ETA {status['eta_hours']} h")
                last_group_seconds = dt
                if dt > 0:
                    # at most double per step: one fast small group must not make the next
                    # group a whole configuration that runs unsaved for many minutes
                    group = int(min(2048, 2 * group, max(8, group * args.target_group_seconds / dt)))
            if stopped_for_time:
                break
        save("paused_time_limit" if stopped_for_time else "completed")
        log(f"run {status['run_id']} {status['state']}: {status['jobs_done_now']} jobs scored this session")
    except Exception as e:  # details to the private status file only
        status["error"] = {"type": type(e).__name__, "where": error_locations(e),
                           "traceback": traceback.format_exc()}
        save("error")
        log(f"run {status['run_id']} failed: {type(e).__name__} (details in status.json)")
    finally:
        if args.release:
            status["release"] = "requested"
            save()
            try:
                status["release"] = release_gpu(log)
                save()
            except Exception as e:
                status["release"] = f"failed: {type(e).__name__}"
                save()
    return status


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
