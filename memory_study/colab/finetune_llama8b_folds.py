"""Fine-tune Llama 3.1 8B (4-bit QLoRA) on the 200 memory admissions, 5 patient-grouped folds, one Colab L4.

Same folds as the tabular "200 admissions only" models (small_rows.parquet, fold_small). Per fold:
  1. baseline: score the fold's held-out primary days with the LoRA adapter at zero (= the 4-bit base
     model, same code path), on 8 prompt formats;
  2. train one LoRA adapter on the other folds' days (all days of those admissions, as the tabular
     models), each day shown once in a randomly chosen format (prompt <= 16,000 tokens), loss on the
     single answer token (Yes/No) only;
  3. score the same held-out days again with the trained adapter.
Formats (prompts saved by the 8B run, identical to the zero-shot runs): today only; Mem0 and cognee at
1K / 4K / 16K; entire raw history (scored in full; trained only where it fits in 16,000 tokens).
Score = log P(Yes) - log P(No) of the next token, spellings summed as in VLLMBackend (here from the full
softmax, so no forced look-ups are needed). Scores go to the private bucket after each fold; a rerun
skips finished folds. Nothing is pushed to the Hugging Face Hub. Prints aggregates only.

Upload: /content/sa.json, /content/hf_token, /content/code.tgz (memory_study/memstudy, pod_launch.py).
"""
import gc, os, subprocess, sys, tempfile, time, json, math, random
T0 = time.time()
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True).stdout.strip().splitlines()
print("GPUs:", q, flush=True)
if len(q) != 1 or int(q[0].split(",")[1]) < 22000:
    raise SystemExit("WRONG_GPU")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth", "google-cloud-storage"], capture_output=True, text=True)
print("pip rc", r.returncode, "\n".join((r.stderr or "").splitlines()[-10:]) if r.returncode else "", flush=True)
if r.returncode:
    raise SystemExit("PIP_FAILED")
code = tempfile.mkdtemp(prefix="code_")
subprocess.run(["tar", "xzf", "/content/code.tgz", "-C", code], check=True)
sys.path.insert(0, os.path.join(code, "memory_study"))
os.environ.update({"GOOGLE_APPLICATION_CREDENTIALS": "/content/sa.json", "HF_HOME": "/content/hf",
                   "HF_TOKEN": open("/content/hf_token").read().strip(), "HF_HUB_DISABLE_TELEMETRY": "1",
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})

from unsloth import FastLanguageModel  # noqa: E402  (must come before transformers)
import numpy as np, pandas as pd, torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from memstudy.storage import Store  # noqa: E402
from memstudy import prompt as P  # noqa: E402
from memstudy.backends import YES_WORDS, NO_WORDS  # noqa: E402

B = "gs://YOUR-BUCKET"
KEY = ["hadm_id", "day_index"]
FORMATS = ["no_memory__both__nolimit", "mem0__both__1000", "cognee__both__1000", "mem0__both__4000",
           "cognee__both__4000", "mem0__both__16000", "cognee__both__16000", "full_history__both__nolimit"]
TRAIN_MAX = 16000
SEED = 0
OUT = {"base": Store(f"{B}/runs/s0-llama31-8b-bnb4-v2"), "ft": Store(f"{B}/runs/s0-llama31-8b-qlora-ft-v2")}

# ---- rows, folds, labels, prompts
small = Store(f"{B}/runs/v2-tabular-compare").read_parquet("inputs/small_rows.parquet")
days = Store(f"{B}/data/v2").read_parquet("ms_days")
need = [c for c in ("subject_id", "y", "cx_72h") if c in days.columns]
rows = small[KEY + ["fold_small"]].merge(days[KEY + need], on=KEY, how="left")
print("rows", len(rows), "| folds", sorted(rows["fold_small"].unique().tolist()), "| positives", int(rows["y"].sum()),
      "| primary", int((~rows["cx_72h"].astype(bool)).sum()), "| missing y", int(rows["y"].isna().sum()), flush=True)
src = Store(f"{B}/runs/s0-llama31-8b-v2")
prompts = {}
for f in FORMATS:
    p = src.read_parquet(f"prompts/{f}").drop_duplicates(KEY, keep="last")
    prompts[f] = {(int(h), int(d)): (t, int(n)) for h, d, t, n in zip(p["hadm_id"], p["day_index"], p["user_text"], p["prompt_tokens"])}
    have = np.array([(int(h), int(d)) in prompts[f] for h, d in zip(rows["hadm_id"], rows["day_index"])])
    print(f"prompts {f}: {len(p)} saved, cover {int(have.sum())}/{len(rows)} rows "
          f"(primary {int((have & ~rows['cx_72h'].astype(bool).to_numpy()).sum())}), "
          f"tokens mean {p['prompt_tokens'].mean():.0f} max {p['prompt_tokens'].max()}", flush=True)

# ---- model: 4-bit Llama 3.1 8B; the tokenizer/template from the same Meta repo as the zero-shot runs
model, _ = FastLanguageModel.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", max_seq_length=96000,
                                             dtype=None, load_in_4bit=True)
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                         use_gradient_checkpointing=True, random_state=SEED)
init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
assert init and all(float(v.abs().sum()) == 0 for k, v in init.items() if "lora_B" in k), "LoRA B must start at zero"
lm = model.get_base_model()
yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in YES_WORDS if len(tok.encode(w, add_special_tokens=False)) == 1})
no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in NO_WORDS if len(tok.encode(w, add_special_tokens=False)) == 1})
assert yes_ids and no_ids and not set(yes_ids) & set(no_ids)
print("yes ids", yes_ids, "no ids", no_ids, f"| setup {(time.time() - T0) / 60:.1f} min", flush=True)


def ids_for(user_text: str) -> list[int]:
    # Same as the zero-shot vLLM runs: template text (starts with <|begin_of_text|>), then the tokenizer
    # adds one more start token (the Llama runs were scored with this doubled token).
    text = tok.apply_chat_template(P.messages(user_text), tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=True)
    assert ids[:2] == [tok.bos_token_id, tok.bos_token_id], "expected the doubled start token of the zero-shot runs"
    return ids


def last_logprobs(ids: list[int]) -> torch.Tensor:
    x = torch.tensor([ids], device="cuda")
    h = lm.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
    return torch.log_softmax(lm.lm_head(h.to(lm.lm_head.weight.dtype)).float(), dim=-1)[0]


def score(df: pd.DataFrame, fmt: str) -> pd.DataFrame:
    model.eval()
    out = []
    keys = sorted(((int(h), int(d)) for h, d in zip(df["hadm_id"], df["day_index"]) if (int(h), int(d)) in prompts[fmt]),
                  key=lambda kd: -prompts[fmt][kd][1])  # longest first: one memory high-water mark
    for h, d in keys:
        with torch.inference_mode():
            ids = ids_for(prompts[fmt][(h, d)][0])
            lp = last_logprobs(ids)
            ly, ln = torch.logsumexp(lp[yes_ids], 0).item(), torch.logsumexp(lp[no_ids], 0).item()
        out.append((h, d, ly - ln, ly, ln, len(ids)))
    cond, variant, budget = fmt.split("__")
    s = pd.DataFrame(out, columns=["hadm_id", "day_index", "score", "lp_yes", "lp_no", "model_tokens"])
    s["condition"], s["variant"], s["budget"], s["forced"] = cond, variant, -1 if budget == "nolimit" else int(budget), 0
    return s


def train(tr: pd.DataFrame, rng: random.Random):
    model.load_state_dict(init, strict=False)  # fresh adapter (B = 0) for every fold
    model.train()
    ex = []
    for h, d, y in zip(tr["hadm_id"], tr["day_index"], tr["y"]):
        h, d = int(h), int(d)
        ok = [f for f in FORMATS if (h, d) in prompts[f] and prompts[f][(h, d)][1] <= TRAIN_MAX - 512]
        if ok:
            ex.append((rng.choice(ok), h, d, int(y)))
    rng.shuffle(ex)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    accum, steps = 8, math.ceil(len(ex) / 8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.0, 1 - s / steps))
    tot, n, t0 = 0.0, 0, time.time()
    for i, (f, h, d, y) in enumerate(ex):
        lp = last_logprobs(ids_for(prompts[f][(h, d)][0]))
        # two-way softmax over the summed Yes / No spellings: the loss only cares about this choice
        two = torch.stack([torch.logsumexp(lp[no_ids], 0), torch.logsumexp(lp[yes_ids], 0)])
        loss = -torch.log_softmax(two, 0)[y] / accum
        loss.backward()
        tot += loss.item() * accum; n += 1
        if (i + 1) % accum == 0 or i + 1 == len(ex):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    fmt_counts = pd.Series([e[0] for e in ex]).value_counts().to_dict()
    return {"examples": len(ex), "positives": int(sum(e[3] for e in ex)), "mean_loss": tot / max(n, 1),
            "minutes": (time.time() - t0) / 60, "formats": fmt_counts}


def flush():
    gc.collect(); torch.cuda.empty_cache()


# ---- startup check: memory and speed on the longest raw history (scoring) and a ~16K prompt (training)
fh = prompts["full_history__both__nolimit"]
longest = max(fh, key=lambda kd: fh[kd][1])
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
with torch.inference_mode():
    model.eval(); _ = last_logprobs(ids_for(fh[longest][0]))
print(f"SMOKE scoring longest prompt ({fh[longest][1]} tokens): {time.time() - t0:.1f}s, "
      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
flush()
cand = [(f, kd, v[1]) for f in FORMATS for kd, v in prompts[f].items() if v[1] <= TRAIN_MAX - 512]
f16, kd16, n16 = max(cand, key=lambda c: c[2])
torch.cuda.reset_peak_memory_stats(); t0 = time.time(); model.train()
lp = last_logprobs(ids_for(prompts[f16][kd16][0])); lp[yes_ids[0]].backward()
model.zero_grad(set_to_none=True); model.load_state_dict(init, strict=False)
print(f"SMOKE training step on {n16} tokens: {time.time() - t0:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
flush()

FOLDS = [int(x) for x in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
for k in FOLDS:
    rng = random.Random(SEED + k)
    torch.manual_seed(SEED + k)
    done = f"folds_done/fold{k}.json"
    if OUT["ft"].exists(done):
        print(f"fold {k}: already done, skipped", flush=True)
        continue
    te = rows[(rows["fold_small"] == k) & ~rows["cx_72h"].astype(bool)]
    tr = rows[rows["fold_small"] != k]
    t0 = time.time()
    model.load_state_dict(init, strict=False)
    for f in FORMATS:  # baseline: adapter switched off = the 4-bit base model
        if OUT["base"].exists(f"scores/{f}/fold{k}.parquet"):
            continue
        with model.disable_adapter():
            s = score(te, f)
        s["fold"] = k
        OUT["base"].write_parquet(f"scores/{f}/fold{k}.parquet", s)
        flush()
    tb = (time.time() - t0) / 60
    apath = f"adapters/fold{k}.pt"
    if OUT["ft"].exists(apath):  # resume: adapter already trained
        with tempfile.NamedTemporaryFile(suffix=".pt") as fh2:
            fh2.write(OUT["ft"].read_bytes(apath)); fh2.flush()
            model.load_state_dict({kk: v for kk, v in torch.load(fh2.name).items()}, strict=False)
        info = json.loads(OUT["ft"].read_bytes(f"adapters/fold{k}.json"))
    else:
        info = train(tr, rng)
        adapter = {kk: v.detach().cpu() for kk, v in model.state_dict().items() if "lora_" in kk}
        with tempfile.NamedTemporaryFile(suffix=".pt") as fh2:
            torch.save(adapter, fh2.name)
            OUT["ft"].write_bytes(apath, open(fh2.name, "rb").read())
        OUT["ft"].write_bytes(f"adapters/fold{k}.json", json.dumps(info).encode())
    flush()
    t1 = time.time()
    for f in FORMATS:
        if OUT["ft"].exists(f"scores/{f}/fold{k}.parquet"):
            continue
        s = score(te, f)
        s["fold"] = k
        OUT["ft"].write_parquet(f"scores/{f}/fold{k}.parquet", s)
        flush()
    info.update({"fold": int(k), "test_days": len(te), "baseline_scoring_min": tb, "ft_scoring_min": (time.time() - t1) / 60})
    OUT["ft"].write_bytes(done, json.dumps(info).encode())
    print(f"FOLD {k} DONE:", json.dumps(info), f"| total {(time.time() - T0) / 60:.1f} min", flush=True)
print("FINETUNE_DONE", f"{(time.time() - T0) / 60:.1f} min", flush=True)
