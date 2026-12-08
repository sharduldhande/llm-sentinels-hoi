"""Scoring backends: log P(Yes) - log P(No) for the first answer token.

``VLLMBackend`` runs the model inside the GPU runtime (no hosted API). It reads the next-token
log-probabilities of the answer's first token. If a Yes or No token is not among the top-k
returned, it asks once more with that token forced (``allowed_token_ids``); vLLM reports the
raw (unmasked) log-probability of the sampled token, so the value is the model's own.

Reasoning models (``think_max_tokens`` > 0): the model first writes its reasoning (sampled with the
settings its model card recommends, up to ``think_max_tokens``), the reasoning is closed with the
end-of-thinking token if the model did not close it itself, and the answer's first token is then read
exactly as above, from the prompt plus the model's own reasoning tokens.

``FakeBackend`` is deterministic and needs no GPU; tests and dry runs use it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from . import prompt as P

YES_WORDS = ["Yes", " Yes", "yes", " yes", "YES"]
NO_WORDS = ["No", " No", "no", " no", "NO"]


def logsumexp(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


@dataclass
class Score:
    lp_yes: float
    lp_no: float
    model_tokens: int   # prompt length in model tokens (0 when unknown)
    forced: int         # number of answer tokens that needed the forced second pass
    reasoning_tokens: int = 0   # tokens of reasoning before the answer (reasoning runs only)
    reasoning_capped: int = 0   # 1 when we closed the reasoning (cap, length limit or end of turn), not the model

    @property
    def score(self) -> float:
        return self.lp_yes - self.lp_no


class FakeBackend:
    """Deterministic stand-in: a weak keyword signal plus hash noise."""

    name = "fake"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.calls = 0

    def score(self, user_texts: list[str]) -> list[Score]:
        self.calls += 1
        out = []
        for u in user_texts:
            h = hashlib.sha256(f"{self.seed}:{u}".encode()).digest()
            noise = int.from_bytes(h[:4], "big") / 2**32 - 0.5
            signal = 0.8 * u.count("Temp 38") + 0.6 * u.count("Cultures sent") + 0.3 * u.count("central venous line")
            z = signal + noise - 2.0
            out.append(Score(lp_yes=-math.log1p(math.exp(-z)), lp_no=-math.log1p(math.exp(z)),
                             model_tokens=math.ceil(len(u) / 4), forced=0))
        return out


class VLLMBackend:
    name = "vllm"

    def __init__(self, model: str, max_model_len: int = 131_072, dtype: str = "auto",
                 gpu_memory_utilization: float = 0.90, tensor_parallel_size: int = 1,
                 top_logprobs: int = 20, seed: int = 0, enforce_eager: bool = False,
                 download_dir: str | None = None, single_bos: bool = False,
                 chat_kwargs: dict | None = None, think_max_tokens: int = 0,
                 think_temperature: float = 1.0, think_top_p: float = 0.95,
                 think_end: str = "</think>", prefix_caching: bool = True,
                 llm_kwargs: dict | None = None):
        from vllm import LLM  # imported here so the package works without vLLM installed

        # Extra chat-template variables (e.g. {"enable_thinking": false}); empty for the earlier models,
        # so their prompts render exactly as before.
        self.chat_kwargs = dict(chat_kwargs or {})
        self.think_max_tokens = int(think_max_tokens)
        self.think_temperature, self.think_top_p = float(think_temperature), float(think_top_p)
        self.seed = seed
        self.max_model_len = int(max_model_len)

        # The chat template already starts with the start-of-text token and vLLM adds one more
        # when it tokenizes the prompt. The Llama runs were scored that way (doubled token), so
        # the default keeps them comparable. single_bos drops the template's copy; use it for a
        # model scored for the first time.
        self.single_bos = bool(single_bos)

        kwargs = dict(model=model, max_model_len=max_model_len, dtype=dtype,
                      gpu_memory_utilization=gpu_memory_utilization,
                      tensor_parallel_size=tensor_parallel_size, enable_prefix_caching=bool(prefix_caching),
                      seed=seed, enforce_eager=enforce_eager, max_logprobs=max(top_logprobs, 20))
        kwargs.update(llm_kwargs or {})
        if download_dir:
            kwargs["download_dir"] = download_dir
        try:
            self.llm = LLM(logprobs_mode="raw_logprobs", **kwargs)
        except TypeError:  # older vLLM without logprobs_mode: its default is already raw
            self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()
        self.top_logprobs = top_logprobs
        self.yes_ids = self._single_token_ids(YES_WORDS)
        self.no_ids = self._single_token_ids(NO_WORDS)
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("tokenizer has no single-token Yes/No")
        self.think_end_id = None
        if self.think_max_tokens > 0:
            enc = self.tok.encode(think_end, add_special_tokens=False)
            if len(enc) != 1:
                raise RuntimeError(f"{think_end!r} is not a single token for this tokenizer")
            self.think_end_id = enc[0]

    def _single_token_ids(self, words: list[str]) -> list[int]:
        ids = []
        for w in words:
            enc = self.tok.encode(w, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        return ids

    def render(self, user_text: str) -> str:
        text = self.tok.apply_chat_template(P.messages(user_text), tokenize=False,
                                            add_generation_prompt=True, **self.chat_kwargs)
        bos = getattr(self.tok, "bos_token", None)
        if self.single_bos and bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def count_tokens(self, user_text: str) -> int:
        return len(self.tok.encode(self.render(user_text), add_special_tokens=False))

    def _forced(self, prompts: list, token_id: int) -> list[float]:
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=1, allowed_token_ids=[token_id])
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        vals = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            vals.append(lp[token_id].logprob if token_id in lp else float("nan"))
        return vals

    def score(self, user_texts: list[str]) -> list[Score]:
        prompts = [self.render(u) for u in user_texts]
        if self.think_max_tokens > 0:
            return self._score_after_reasoning(prompts)
        return self._score_next(prompts)

    def _score_after_reasoning(self, prompts: list[str]) -> list[Score]:
        """Let the model reason, close the reasoning if needed, then read the answer's first token."""
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=self.think_max_tokens, temperature=self.think_temperature,
                            top_p=self.think_top_p, seed=self.seed, stop_token_ids=[self.think_end_id])
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        # End-of-turn tokens the model may emit before closing its reasoning (Nemotron stops on both
        # </s> and <|im_end|>, and only the latter is in all_special_ids).
        eos = set(getattr(self.tok, "all_special_ids", None) or [])
        eos.add(getattr(self.tok, "eos_token_id", None))
        for t in ("</s>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            try:
                i = self.tok.convert_tokens_to_ids(t)
            except Exception:
                i = None
            if isinstance(i, int) and i != getattr(self.tok, "unk_token_id", None):
                eos.add(i)
        eos -= {self.think_end_id, None}
        conts, ntok, rtok, capped = [], [], [], []
        for o in outs:
            p_ids = list(o.prompt_token_ids or [])
            g_ids = list(o.outputs[0].token_ids)
            closed = (o.outputs[0].stop_reason == self.think_end_id) or (bool(g_ids) and g_ids[-1] == self.think_end_id)
            while g_ids and g_ids[-1] in eos:  # an end-of-turn token before closing the reasoning
                g_ids.pop()
            # Room for prompt + reasoning + </think> + the answer token within max_model_len.
            room = self.max_model_len - 1 - len(p_ids)
            if room < 1:
                raise ValueError(f"prompt of {len(p_ids)} tokens leaves no room within max_model_len={self.max_model_len}")
            need_close = not g_ids or g_ids[-1] != self.think_end_id
            if len(g_ids) + (1 if need_close else 0) > room:
                g_ids, closed, need_close = g_ids[:room - 1], False, True
            if need_close:
                g_ids.append(self.think_end_id)
            conts.append({"prompt_token_ids": p_ids + g_ids})
            ntok.append(len(p_ids))
            rtok.append(len(g_ids) - 1)
            capped.append(0 if closed else 1)
        scores = self._score_next(conts)
        return [Score(lp_yes=s.lp_yes, lp_no=s.lp_no, model_tokens=n, forced=s.forced,
                      reasoning_tokens=r, reasoning_capped=c)
                for s, n, r, c in zip(scores, ntok, rtok, capped)]

    def _score_next(self, prompts: list) -> list[Score]:
        """Yes/No log-probabilities of the next token; prompts are strings or token-id prompts."""
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=self.top_logprobs)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        yes, no, ntok = [], [], []
        need_yes, need_no = [], []
        for i, o in enumerate(outs):
            lp = o.outputs[0].logprobs[0]
            y = [lp[t].logprob for t in self.yes_ids if t in lp]
            n = [lp[t].logprob for t in self.no_ids if t in lp]
            yes.append(logsumexp(y) if y else None)
            no.append(logsumexp(n) if n else None)
            ntok.append(len(o.prompt_token_ids or []))
            if not y:
                need_yes.append(i)
            if not n:
                need_no.append(i)
        forced = [0] * len(prompts)
        if need_yes:
            for i, v in zip(need_yes, self._forced([prompts[i] for i in need_yes], self.yes_ids[0])):
                yes[i], forced[i] = v, forced[i] + 1
        if need_no:
            for i, v in zip(need_no, self._forced([prompts[i] for i in need_no], self.no_ids[0])):
                no[i], forced[i] = v, forced[i] + 1
        return [Score(lp_yes=float(y), lp_no=float(n), model_tokens=t, forced=f)
                for y, n, t, f in zip(yes, no, ntok, forced)]


def _norm_token(tok: str) -> str:
    """Map tokenizer space markers to a plain space so " Yes" matches whatever the provider prints."""
    return tok.replace("Ġ", " ").replace("▁", " ")


def yes_no_from_top_logprobs(top: list[dict]) -> tuple[float | None, float | None, float]:
    """(lp_yes, lp_no, lowest log-probability listed) from one position's ``top_logprobs``.

    A side is None when none of its spellings is listed. Spellings are the same five the vLLM
    backend uses; several listed spellings are summed.
    """
    yes, no, floor = [], [], float("inf")
    for item in top:
        lp = float(item["logprob"])
        floor = min(floor, lp)
        tok = _norm_token(str(item.get("token", "")))
        if tok in YES_WORDS:
            yes.append(lp)
        elif tok in NO_WORDS:
            no.append(lp)
    return (logsumexp(yes) if yes else None, logsumexp(no) if no else None, floor)


class APIBackend:
    """OpenAI-compatible chat endpoint that returns ``top_logprobs`` for the first answer token.

    Optional, for a larger-model check with a hosted provider that is
    confirmed to keep no data (check your data-use agreement first). There is no default URL and the key is read from an environment
    variable, so it cannot be used by accident. Nothing from a request or a response is logged:
    errors carry the exception type and HTTP status only.

    Hosted endpoints cannot force a token, so when Yes or No is not among the listed tokens its
    log-probability is set to the lowest listed value (an upper bound) and ``forced`` counts it.
    """

    name = "api"

    def __init__(self, model: str, base_url: str, api_key: str, top_logprobs: int = 20,
                 concurrency: int = 8, timeout: float = 300.0, retries: int = 5, seed: int = 0,
                 transport=None):
        if not base_url or not base_url.startswith("https://"):
            raise ValueError("APIBackend needs an explicit https:// base URL")
        if not api_key:
            raise ValueError("APIBackend needs an API key (read from the environment)")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.top_logprobs = top_logprobs
        self.concurrency = max(1, concurrency)
        self.timeout = timeout
        self.retries = max(0, retries)
        self.seed = seed
        self._transport = transport or self._http_post
        self.tok = None
        self.calls = 0

    def _http_post(self, payload: dict) -> dict:
        import json
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # keep the status, drop the body (it may echo the prompt)
            raise APIError(e.code) from None
        except Exception as e:
            raise APIError(0, type(e).__name__) from None

    def _one(self, user_text: str) -> Score:
        import time

        payload = {"model": self.model, "messages": P.messages(user_text), "max_tokens": 1,
                   "temperature": 0.0, "logprobs": True, "top_logprobs": self.top_logprobs,
                   "seed": self.seed}
        last: APIError | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self._transport(payload)
                break
            except APIError as e:
                last = e
                if e.status not in (0, 408, 409, 429) and e.status < 500:
                    raise
                if attempt == self.retries:
                    raise
                time.sleep(min(60.0, 2.0 * 2 ** attempt))
        else:  # pragma: no cover
            raise last or APIError(0)
        try:
            content = resp["choices"][0]["logprobs"]["content"]
            top = content[0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            raise APIError(0, "no_top_logprobs") from None
        y, n, floor = yes_no_from_top_logprobs(top)
        forced = int(y is None) + int(n is None)
        usage = resp.get("usage") or {}
        return Score(lp_yes=float(floor if y is None else y), lp_no=float(floor if n is None else n),
                     model_tokens=int(usage.get("prompt_tokens") or 0), forced=forced)

    def score(self, user_texts: list[str]) -> list[Score]:
        from concurrent.futures import ThreadPoolExecutor

        self.calls += 1
        if not user_texts:
            return []
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(user_texts))) as ex:
            return list(ex.map(self._one, user_texts))


class APIError(RuntimeError):
    """HTTP status and a short reason only; never the request or response text."""

    def __init__(self, status: int, reason: str = ""):
        super().__init__(f"api error status={status} {reason}".strip())
        self.status = int(status)
        self.reason = reason


def make_backend(kind: str, **kwargs):
    if kind == "fake":
        return FakeBackend(seed=kwargs.get("seed", 0))
    if kind == "vllm":
        return VLLMBackend(**kwargs)
    if kind == "api":
        return APIBackend(**kwargs)
    raise ValueError(f"unknown backend {kind!r}")
