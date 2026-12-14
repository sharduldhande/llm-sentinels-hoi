"""Memory conditions.

Every condition turns (admission, cutoff day ``n``, token budget, input variant) into a prompt.
The whole prompt must fit the budget; the most recent day (block ``n``) is always included in
full unless it alone exceeds the budget, in which case its oldest notes are dropped first.
Nothing from after the cutoff is ever shown: only blocks ``1..n`` are read.

Adding a condition: subclass :class:`Condition`, implement :meth:`Condition.memory`, and
register it in :data:`CONDITIONS`. Stateful memory systems (retrieval index, Mem0, Letta,
clinical-state memory) get :meth:`Condition.begin_admission` once per admission and are called
in increasing ``day_index`` order, so they can update their memory day by day.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass

from . import prompt as P
from .memory_io import MEMORY_DIR_ENV, load_saved_memory_bundle
from .render import Admission, DayBlock, Note
from .tokens import TokenCounter

NO_LIMIT = -1
DEFAULT_CAP = 130_000  # Llama 3.1 context is 131,072 tokens; leave room for template and answer


@dataclass
class BuiltPrompt:
    user_text: str
    n_tokens: int          # tokens of the user text plus the template overhead
    truncated: bool        # something visible at the cutoff was left out
    n_days_shown: int      # number of earlier days fully or partly shown


class Context:
    """Per-run helpers: token counting with a cache keyed by block identity."""

    def __init__(self, tc: TokenCounter, cap: int = DEFAULT_CAP):
        self.tc = tc
        self.cap = cap
        self._cache: dict[tuple, int] = {}

    def count(self, text: str) -> int:
        return self.tc.count(text)

    def block_tokens(self, adm: Admission, block: DayBlock, variant: str) -> int:
        key = (adm.hadm_id, block.hosp_day, variant)
        if key not in self._cache:
            self._cache[key] = self.tc.count(block.render(variant))
        return self._cache[key]

    def limit(self, budget: int) -> int:
        return self.cap if budget is None or budget == NO_LIMIT else min(budget, self.cap)


def _fixed_tokens(ctx: Context, adm: Admission, n: int) -> int:
    # Upper bound on everything except the memory parts and today's block; labels counted once.
    sep = ctx.count(P.SEP) or 1
    earlier_lbl = max(
        ctx.count(P.EARLIER_LABEL),
        ctx.count(P.EARLIER_LABEL_NEWEST_FIRST),
        ctx.count(P.RETRIEVAL_LABEL),
        ctx.count(P.SAVED_MEMORY_LABEL),
    )
    return (P.TEMPLATE_OVERHEAD_TOKENS + ctx.count(P.SYSTEM) + ctx.count(adm.header)
            + earlier_lbl + ctx.count(P.today_label(n)) + ctx.count(P.QUESTION)
            + 6 * sep)


def fit_today(ctx: Context, adm: Admission, n: int, variant: str, room: int) -> tuple[str, bool]:
    """Render block ``n`` within ``room`` tokens. Returns (text, truncated)."""
    block = adm.block(n)
    text = block.render(variant)
    if ctx.count(text) <= room:
        return text, False
    notes: list[Note] = list(block.notes)
    while notes:
        notes = notes[1:]  # drop the oldest note first
        text = block.render(variant, notes=notes)
        if ctx.count(text) <= room:
            return text, True
    return ctx.tc.truncate(text, max(room, 0), keep="head"), True


class Condition:
    name = "base"
    trim_from_end = False

    def begin_admission(self, adm: Admission) -> None:  # stateful conditions override
        pass

    def memory(self, ctx: Context, adm: Admission, n: int, variant: str, room: int
               ) -> tuple[list[str], str | None, bool, int]:
        """Return (memory parts, memory label, truncated, n_days_shown) within ``room`` tokens."""
        raise NotImplementedError

    def build(self, ctx: Context, adm: Admission, n: int, budget: int, variant: str
              ) -> BuiltPrompt:
        if n < 1:
            raise ValueError("day_index must be >= 1")
        limit = ctx.limit(budget)
        fixed = _fixed_tokens(ctx, adm, n)
        today_text, today_cut = fit_today(ctx, adm, n, variant, limit - fixed)
        room = limit - fixed - ctx.count(today_text)
        parts, label, mem_cut, shown = self.memory(ctx, adm, n, variant, max(room, 0))
        # Exact check on the assembled text; drop the oldest memory part if a rounding
        # difference between summed and joined token counts pushed it over the limit.
        while True:
            user = P.assemble(adm.header, parts, label, today_text, n)
            total = ctx.count(user) + ctx.count(P.SYSTEM) + P.TEMPLATE_OVERHEAD_TOKENS
            if total <= limit or not parts:
                break
            parts = parts[:-1] if self.trim_from_end else parts[1:]
            shown -= 1
            mem_cut = True
        return BuiltPrompt(user_text=user, n_tokens=total, truncated=today_cut or mem_cut,
                           n_days_shown=max(shown, 0))


class NoMemory(Condition):
    """Only the most recent day and the hospital day number."""

    name = "no_memory"

    def memory(self, ctx, adm, n, variant, room):
        return [], None, False, 0


class RecentWindow(Condition):
    """As many of the most recent earlier days as fit, newest first, shown in time order.

    When the next older day does not fit whole, its structured part is added if that fits
    (structured data is short and dense); the window stops there.
    """

    name = "recent_window"

    def memory(self, ctx, adm, n, variant, room):
        sep = ctx.count(P.SEP) or 1
        chosen: list[str] = []
        truncated = False
        for d in range(n - 1, 0, -1):
            block = adm.block(d)
            t = ctx.block_tokens(adm, block, variant) + sep
            if t <= room:
                chosen.append(block.render(variant))
                room -= t
                continue
            truncated = True
            if variant == "both":
                s_text = block.render("structured")
                t_s = ctx.count(s_text) + sep
                if t_s <= room:
                    chosen.append(s_text)
            break
        chosen.reverse()
        return chosen, P.EARLIER_LABEL, truncated, len(chosen)


class FullHistory(RecentWindow):
    """Every earlier day. With no budget it is capped only by the model context."""

    name = "full_history"


class FullHistoryNewestFirst(RecentWindow):
    """Every earlier day rendered most recent first (for ordering A/B tests)."""

    name = "full_history_newest_first"
    trim_from_end = True

    def memory(self, ctx, adm, n, variant, room):
        chosen, _, truncated, shown = super().memory(ctx, adm, n, variant, room)
        chosen.reverse()
        return chosen, P.EARLIER_LABEL_NEWEST_FIRST, truncated, shown


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "by",
    "with", "is", "are", "was", "were", "be", "this", "that", "as", "it", "from",
})
_CHUNK_TARGET_TOKENS = 250
_CHUNK_MAX_TOKENS = 300
_CHUNK_MIN_TAIL_TOKENS = 60


@dataclass(frozen=True)
class _Chunk:
    hosp_day: int
    order_in_day: int
    text: str
    tokens: int
    tf: Counter
    dl: int


def _bm25_terms(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _split_note_text(text: str, ctx: Context,
                     target_tokens: int = _CHUNK_TARGET_TOKENS,
                     max_tokens: int = _CHUNK_MAX_TOKENS) -> list[str]:
    """Split a note body into ~200-300 token pieces along line/word boundaries."""
    body = text.strip()
    if not body:
        return []
    total_tok = ctx.count(body)
    if total_tok <= max_tokens:
        return [body]

    chars_per_tok = max(len(body) / max(total_tok, 1), 1.0)
    target_chars = max(int(target_tokens * chars_per_tok), 40)
    max_chars = max(int(max_tokens * chars_per_tok), target_chars)

    # Break into line-preserving units, subdividing any overly long line by words.
    units: list[str] = []
    for raw_line in body.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            units.append(line)
            continue
        words = line.split()
        cur: list[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > target_chars:
                units.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            units.append(" ".join(cur))

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for u in units:
        add = len(u) + (1 if buf else 0)
        if buf and buf_len + add > target_chars:
            chunks.append("\n".join(buf))
            buf = [u]
            buf_len = len(u)
        else:
            buf.append(u)
            buf_len += add
    if buf:
        chunks.append("\n".join(buf))

    # Avoid tiny trailing orphan chunks when merging keeps the previous chunk near max_tokens.
    if len(chunks) >= 2 and ctx.count(chunks[-1]) < _CHUNK_MIN_TAIL_TOKENS:
        merged = chunks[-2] + "\n" + chunks[-1]
        if ctx.count(merged) <= max_tokens + 25:
            chunks[-2] = merged
            chunks.pop()
    return chunks


def _day_chunks(ctx: Context, block: DayBlock, variant: str) -> list[_Chunk]:
    """Build retrieval chunks for one earlier hospital day."""
    d = block.hosp_day
    out: list[_Chunk] = []
    order = 0
    if variant in ("both", "structured") and block.structured:
        rendered = f"[Hospital day {d} | structured]\n{block.structured}"
        terms = _bm25_terms(block.structured)
        out.append(_Chunk(
            hosp_day=d, order_in_day=order, text=rendered,
            tokens=ctx.count(rendered), tf=Counter(terms), dl=len(terms),
        ))
        order += 1
    if variant in ("both", "notes"):
        for note in block.notes:
            pieces = _split_note_text(note.text, ctx)
            n_parts = len(pieces)
            for idx, piece in enumerate(pieces, start=1):
                part_tag = f", part {idx}/{n_parts}" if n_parts > 1 else ""
                header = f"[Hospital day {d} | {note.category} note, {note.time}{part_tag}]"
                rendered = f"{header}\n{piece}"
                terms = _bm25_terms(f"{note.category} {piece}")
                out.append(_Chunk(
                    hosp_day=d, order_in_day=order, text=rendered,
                    tokens=ctx.count(rendered), tf=Counter(terms), dl=len(terms),
                ))
                order += 1
    return out


def _bm25_scores(chunks: list[_Chunk], query_terms: list[str],
                 k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 scores over ``chunks`` with non-negative Lucene IDF."""
    n_docs = len(chunks)
    if n_docs == 0 or not query_terms:
        return [0.0] * n_docs
    q_unique = sorted(set(query_terms))
    df: dict[str, int] = {t: 0 for t in q_unique}
    for c in chunks:
        for t in q_unique:
            if t in c.tf:
                df[t] += 1
    idf = {
        t: math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
        for t in q_unique if df[t] > 0
    }
    if not idf:
        return [0.0] * n_docs
    avgdl = max(sum(c.dl for c in chunks) / n_docs, 1.0)
    scores: list[float] = []
    for c in chunks:
        denom_base = k1 * (1.0 - b + b * (c.dl / avgdl))
        s = 0.0
        for t, w_idf in idf.items():
            f = c.tf.get(t, 0)
            if f:
                s += w_idf * (f * (k1 + 1.0)) / (f + denom_base)
        scores.append(s)
    return scores


class Retrieval(Condition):
    """Plain BM25 retrieval over earlier-day structured blocks and ~250-token note chunks.

    Ranks earlier-day chunks (strictly ``hosp_day < n``) against today's block using Okapi BM25
    with deterministic tie-breaking (most recent day, then earlier chunk within day), packs
    top-ranked chunks within the remaining token budget, and renders chosen excerpts in
    chronological order.
    """

    name = "retrieval"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._adm_id: int | None = None
        self._chunk_cache: dict[tuple[int, str, str], list[_Chunk]] = {}

    def begin_admission(self, adm: Admission) -> None:
        self._adm_id = adm.hadm_id
        self._chunk_cache.clear()

    def _get_day_chunks(self, ctx: Context, adm: Admission, hosp_day: int,
                        variant: str) -> list[_Chunk]:
        if self._adm_id != adm.hadm_id:
            self._adm_id = adm.hadm_id
            self._chunk_cache.clear()
        key = (hosp_day, variant, ctx.tc.kind)
        if key not in self._chunk_cache:
            self._chunk_cache[key] = _day_chunks(ctx, adm.block(hosp_day), variant)
        return self._chunk_cache[key]

    def memory(self, ctx, adm, n, variant, room):
        if n <= 1:
            return [], None, False, 0

        chunks: list[_Chunk] = []
        for d in range(1, n):
            chunks.extend(self._get_day_chunks(ctx, adm, d, variant))
        if not chunks:
            return [], None, False, 0

        today = adm.block(n)
        query_parts: list[str] = []
        if variant in ("both", "structured") and today.structured:
            query_parts.append(today.structured)
        if variant in ("both", "notes"):
            query_parts.extend(note.text for note in today.notes if note.text)
        query_terms = _bm25_terms("\n".join(query_parts))

        scores = _bm25_scores(chunks, query_terms, k1=self.k1, b=self.b)
        ranked = sorted(
            range(len(chunks)),
            key=lambda i: (-scores[i], -chunks[i].hosp_day, chunks[i].order_in_day),
        )

        sep = ctx.count(P.SEP) or 1
        chosen: list[_Chunk] = []
        truncated = False
        for i in ranked:
            c = chunks[i]
            cost = c.tokens + sep
            if cost <= room:
                chosen.append(c)
                room -= cost
            else:
                truncated = True

        chosen.sort(key=lambda c: (c.hosp_day, c.order_in_day))
        days_shown = len({c.hosp_day for c in chosen})
        return [c.text for c in chosen], P.RETRIEVAL_LABEL, truncated, days_shown


class SavedMemory(Condition):
    """Phase B condition that reads ranked memory items written in Phase A (Mem0 or Letta).

    Reads ``memories/<system>/`` under ``memory_dir`` (or the ``MS_MEMORY_DIR`` environment
    variable, which may be a local directory or a ``gs://`` URI). Fills the remaining token
    budget in strict ascending rank order (keeping today's block in full), and falls back to
    ``NO_EARLIER`` when no saved items exist for ``(hadm_id, day_index)``.
    """

    trim_from_end = True

    def __init__(
        self,
        system: str,
        memory_dir: str | None = None,
        label: str = P.SAVED_MEMORY_LABEL,
    ) -> None:
        self.name = system
        self.system = system
        self._explicit_dir = memory_dir
        self.label = label
        self._loaded_dir: str | None = None
        self._memories: dict[tuple[int, int], list[str]] = {}
        self._processed: set[tuple[int, int]] = set()

    def _get_bundle(self) -> tuple[dict[tuple[int, int], list[str]], set[tuple[int, int]]]:
        target_dir = self._explicit_dir or os.environ.get(MEMORY_DIR_ENV)
        if not target_dir:
            raise RuntimeError(
                f"SavedMemory({self.system!r}) requires {MEMORY_DIR_ENV} to point to the "
                f"run's memories/ directory (local path or gs:// URI)."
            )
        if self._loaded_dir != target_dir:
            self._memories, self._processed = load_saved_memory_bundle(target_dir, self.system)
            self._loaded_dir = target_dir
        return self._memories, self._processed

    def memory(self, ctx, adm, n, variant, room):
        if n <= 1:
            return [], None, False, 0
        memories, processed = self._get_bundle()
        key = (int(adm.hadm_id), int(n))
        if key not in processed:
            raise KeyError(
                f"SavedMemory({self.system!r}): row {key} has no saved Phase A stats record; "
                f"restrict scoring to admissions present in memories/{self.system}/stats/"
            )
        items = memories.get(key, ())
        if not items:
            return [], None, False, 0

        sep = ctx.count(P.SEP) or 1
        chosen: list[str] = []
        truncated = False
        for item in items:
            text = item if item.startswith("- ") else f"- {item}"
            cost = ctx.count(text) + sep
            if cost <= room:
                chosen.append(text)
                room -= cost
            else:
                truncated = True
                break
        if not chosen:
            return [], None, truncated, 0
        return chosen, self.label, truncated, len(chosen)


class Prebuilt(Condition):
    """A condition whose prompts are built ahead of time by another module (``memstudy.icl``) and
    scored with ``runner --from-prompts``. It exists so the runner accepts the name."""

    def __init__(self, name: str):
        self.name = name

    def build(self, ctx, adm, n, budget, variant):
        raise RuntimeError(f"{self.name} prompts are prebuilt; run the scorer with --from-prompts")


ICL_CONDITIONS = ("icl_similar_k4", "icl_flipped_k4", "icl_nolabel_k4", "icl_random_k4", "icl_randflip_k4",
                  # memory mode (memstudy.icl --memory): targets and reference cases carry saved memory
                  "iclm_similar_k4", "iclm_flipped_k4", "iclm_nolabel_k4", "iclm_random_k4", "iclm_randflip_k4")

CONDITIONS: dict[str, Condition] = {
    c.name: c for c in (
        NoMemory(),
        RecentWindow(),
        FullHistory(),
        FullHistoryNewestFirst(),
        Retrieval(),
        SavedMemory("mem0"),
        SavedMemory("letta"),
        SavedMemory("cognee"),
        *(Prebuilt(n) for n in ICL_CONDITIONS),
    )
}


def get_condition(name: str) -> Condition:
    try:
        return CONDITIONS[name]
    except KeyError:
        raise KeyError(f"unknown condition {name!r}; known: {sorted(CONDITIONS)}") from None
