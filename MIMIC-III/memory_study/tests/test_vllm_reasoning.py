"""VLLMBackend reasoning path, with a stand-in for vLLM (no GPU needed)."""

import math
import sys
import types

import pytest

from memstudy import backends as B

THINK_END, EOS, YES, NO = 13, 11, 16860, 4753


class _Lp:
    def __init__(self, v):
        self.logprob = v


class _Out:
    def __init__(self, token_ids=(), stop_reason=None, logprobs=None):
        self.token_ids, self.stop_reason, self.logprobs = list(token_ids), stop_reason, logprobs


class _Req:
    def __init__(self, prompt_token_ids, out):
        self.prompt_token_ids, self.outputs = prompt_token_ids, [out]


class _SP:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _LLM:
    """Reasoning pass: scripted outputs per prompt. Readout pass: Yes/No log-probabilities."""

    def __init__(self, reasoning):
        self.reasoning, self.readout_prompts = reasoning, []

    def generate(self, prompts, sp, use_tqdm=False):
        if sp.max_tokens > 1:  # reasoning pass
            assert sp.stop_token_ids == [THINK_END] and sp.temperature == 1.0 and sp.top_p == 0.95
            return [_Req([1, 2, 3], _Out(*self.reasoning[p])) for p in prompts]
        self.readout_prompts.extend(prompts)
        if getattr(sp, "allowed_token_ids", None):  # forced look-up
            return [_Req(p["prompt_token_ids"], _Out(logprobs=[{sp.allowed_token_ids[0]: _Lp(-9.0)}])) for p in prompts]
        return [_Req(p["prompt_token_ids"], _Out(logprobs=[{YES: _Lp(-0.1), NO: _Lp(-2.5)}])) for p in prompts]


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=_SP))
    b = object.__new__(B.VLLMBackend)
    b.chat_kwargs, b.single_bos, b.seed = {"enable_thinking": True}, False, 0
    b.think_max_tokens, b.think_temperature, b.think_top_p, b.think_end_id = 8, 1.0, 0.95, THINK_END
    b.top_logprobs, b.yes_ids, b.no_ids = 20, [YES], [NO]
    b.tok = types.SimpleNamespace(all_special_ids=[0, 1, EOS, THINK_END], bos_token=None, eos_token_id=EOS, unk_token_id=None,
                                  convert_tokens_to_ids=lambda t: {"</s>": 2}.get(t))
    b.render = lambda u: u
    b.max_model_len = 1000
    return b


def test_reasoning_closed_capped_and_early_end(backend):
    backend.llm = _LLM({
        "closed": ((50, 51, THINK_END), THINK_END),   # the model closed its reasoning
        "capped": ((50, 51, 52, 53, 54, 55, 56, 57), None),  # hit the cap: we close it
        "eos": ((50, EOS), EOS),                       # ended its turn without closing
        "eos2": ((50, 51, 2), 2),                      # </s>, not in all_special_ids
    })
    s = backend.score(["closed", "capped", "eos", "eos2"])
    got = [p["prompt_token_ids"] for p in backend.llm.readout_prompts]
    assert got[0] == [1, 2, 3, 50, 51, THINK_END]
    assert got[1] == [1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 57, THINK_END]
    assert got[2] == [1, 2, 3, 50, THINK_END]
    assert got[3] == [1, 2, 3, 50, 51, THINK_END]
    assert [x.reasoning_tokens for x in s] == [2, 8, 1, 2]
    assert [x.reasoning_capped for x in s] == [0, 1, 1, 1]
    assert all(x.model_tokens == 3 for x in s)  # prompt length, not prompt + reasoning
    assert all(math.isclose(x.score, 2.4) and x.forced == 0 for x in s)


def test_forced_lookup_after_reasoning(backend):
    backend.llm = _LLM({"a": ((50, THINK_END), THINK_END)})
    backend.no_ids = [999]  # No never listed: the forced pass must run on the token-id prompt
    (s,) = backend.score(["a"])
    assert s.forced == 1 and math.isclose(s.lp_no, -9.0) and s.reasoning_capped == 0
    assert backend.llm.readout_prompts[-1] == {"prompt_token_ids": [1, 2, 3, 50, THINK_END]}


def test_no_reasoning_path_unchanged(backend):
    backend.think_max_tokens = 0
    backend.llm = _LLM({})
    backend.llm.generate = lambda prompts, sp, use_tqdm=False: [
        _Req([7, 8], _Out(logprobs=[{YES: _Lp(-1.0), NO: _Lp(-0.5)}])) for _ in prompts]
    (s,) = backend.score(["x"])
    assert math.isclose(s.score, -0.5) and s.model_tokens == 2 and s.reasoning_tokens == 0


def test_reasoning_trimmed_to_fit_max_model_len(backend):
    # prompt 3 tokens, max_model_len 8: room for 4 reasoning-or-close tokens + 1 answer token
    backend.max_model_len = 8
    backend.llm = _LLM({"long": ((50, 51, 52, 53, 54, 55), None)})
    (s,) = backend.score(["long"])
    assert backend.llm.readout_prompts[-1]["prompt_token_ids"] == [1, 2, 3, 50, 51, 52, THINK_END]
    assert s.reasoning_tokens == 3 and s.reasoning_capped == 1
