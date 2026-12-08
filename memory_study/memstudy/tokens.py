"""Token counting with the real tokenizer when available, characters / 4 otherwise."""

from __future__ import annotations

import math


class TokenCounter:
    """Counts tokens of plain text.

    ``tokenizer`` may be a Hugging Face tokenizer object, a model name to load with
    ``transformers.AutoTokenizer``, or ``None`` for the characters / 4 fallback. The fallback is
    what the BigQuery memory-pressure queries used, so budgets stay comparable.
    """

    def __init__(self, tokenizer=None):
        self.tok = None
        self.kind = "chars/4"
        if tokenizer is None:
            return
        if isinstance(tokenizer, str):
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(tokenizer)
            except Exception:  # missing package, gated model or offline: fall back
                tokenizer = None
        if tokenizer is not None:
            self.tok = tokenizer
            self.kind = "tokenizer"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tok is None:
            return math.ceil(len(text) / 4)
        return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int, keep: str = "head") -> str:
        """Cut ``text`` to at most ``max_tokens`` tokens, keeping the head or the tail."""
        if max_tokens <= 0:
            return ""
        if self.count(text) <= max_tokens:
            return text
        if self.tok is None:
            n = max_tokens * 4
            return text[:n] if keep == "head" else text[-n:]
        ids = self.tok.encode(text, add_special_tokens=False)
        ids = ids[:max_tokens] if keep == "head" else ids[-max_tokens:]
        return self.tok.decode(ids)
