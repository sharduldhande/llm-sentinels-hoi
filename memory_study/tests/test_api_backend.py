"""APIBackend: hosted OpenAI-compatible scoring. Synthetic text only; no network."""

from __future__ import annotations

import math

import pytest

from memstudy.backends import APIBackend, APIError, make_backend, yes_no_from_top_logprobs


def _resp(top, prompt_tokens=11):
    return {"choices": [{"logprobs": {"content": [{"token": top[0]["token"], "top_logprobs": top}]}}],
            "usage": {"prompt_tokens": prompt_tokens}}


def _backend(transport, **kw):
    return APIBackend(model="m", base_url="https://example.invalid/v1", api_key="k",
                      transport=transport, retries=kw.pop("retries", 0), **kw)


def test_yes_no_sums_spellings_and_reports_floor():
    top = [{"token": "No", "logprob": math.log(0.6)}, {"token": " No", "logprob": math.log(0.1)},
           {"token": "ĠYes", "logprob": math.log(0.2)}, {"token": "Maybe", "logprob": math.log(0.05)}]
    y, n, floor = yes_no_from_top_logprobs(top)
    assert y == pytest.approx(math.log(0.2))
    assert n == pytest.approx(math.log(0.7))
    assert floor == pytest.approx(math.log(0.05))


def test_score_sends_one_token_request_and_keeps_order():
    seen = []

    def transport(payload):
        seen.append(payload)
        p = 0.9 if "fever" in payload["messages"][-1]["content"] else 0.1
        return _resp([{"token": "Yes", "logprob": math.log(p)}, {"token": "No", "logprob": math.log(1 - p)}])

    b = _backend(transport, concurrency=4)
    out = b.score(["fever day", "quiet day", "fever again"])
    assert [s.score > 0 for s in out] == [True, False, True]
    assert all(s.forced == 0 and s.model_tokens == 11 for s in out)
    for p in seen:
        assert p["max_tokens"] == 1 and p["logprobs"] is True and p["top_logprobs"] == 20
        assert p["temperature"] == 0.0 and p["messages"][0]["role"] == "system"


def test_missing_side_gets_floor_and_is_counted():
    def transport(payload):
        return _resp([{"token": "No", "logprob": -0.01}, {"token": "The", "logprob": -7.0}])

    s = _backend(transport).score(["x"])[0]
    assert s.forced == 1 and s.lp_yes == pytest.approx(-7.0) and s.lp_no == pytest.approx(-0.01)


def test_retries_on_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def transport(payload):
        calls["n"] += 1
        if calls["n"] < 3:
            raise APIError(429)
        return _resp([{"token": "Yes", "logprob": -1.0}, {"token": "No", "logprob": -0.5}])

    assert _backend(transport, retries=3).score(["x"])[0].forced == 0
    assert calls["n"] == 3


def test_client_error_is_not_retried_and_carries_no_text():
    calls = {"n": 0}

    def transport(payload):
        calls["n"] += 1
        raise APIError(400)

    with pytest.raises(APIError) as e:
        _backend(transport, retries=3).score(["SECRET PATIENT TEXT"])
    assert calls["n"] == 1 and "SECRET" not in str(e.value)


def test_response_without_logprobs_fails_without_text():
    with pytest.raises(APIError) as e:
        _backend(lambda p: {"choices": [{"message": {"content": "SECRET"}}]}).score(["x"])
    assert "no_top_logprobs" in str(e.value) and "SECRET" not in str(e.value)


@pytest.mark.parametrize("url,key", [("", "k"), ("http://host/v1", "k"), ("https://host/v1", "")])
def test_needs_https_url_and_key(url, key):
    with pytest.raises(ValueError):
        make_backend("api", model="m", base_url=url, api_key=key)
