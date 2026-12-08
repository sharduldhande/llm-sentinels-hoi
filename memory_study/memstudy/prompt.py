"""Prompt text shared by every condition.

Layout (stable prefix first, so prompts for consecutive days of one admission share a long
prefix and vLLM prefix caching can reuse it)::

    <header: age, sex, admission type>
    <memory section: earlier days or a memory written by a memory system>
    Most recent day (hospital day n, just ended at midnight):
    <block n>
    <question>
"""

from __future__ import annotations

# Bump when the prompt layout or wording changes, so saved prompts can be told apart.
PROMPT_VERSION = "v2"

SYSTEM = (
    "You are an infection prevention clinician reviewing a hospitalized patient's record for "
    "early signs of a first new hospital-onset infection. Microbiology culture results are "
    "withheld; only the fact that cultures were drawn is shown. "
    "Answer with exactly one word: Yes or No."
)

QUESTION = (
    "Question: Will this patient develop a first new hospital-onset infection in the next "
    "24 hours, meaning new systemic antibiotics are started together with cultures and a "
    "culture grows an organism? Answer with exactly one word: Yes or No."
)

EARLIER_LABEL = "Earlier hospital days:"
EARLIER_LABEL_NEWEST_FIRST = "Earlier hospital days (most recent first):"
RETRIEVAL_LABEL = "Relevant excerpts from earlier hospital days:"
SAVED_MEMORY_LABEL = "Relevant memories from earlier hospital days:"
NO_EARLIER = "Earlier hospital days are not shown."
SEP = "\n\n"

# Tokens the chat template adds around the system and user messages and the assistant header.
TEMPLATE_OVERHEAD_TOKENS = 40


def today_label(day_index: int) -> str:
    return f"Most recent day (hospital day {day_index}, just ended at midnight):"


def assemble(header: str, memory_parts: list[str], memory_label: str | None, today_text: str,
             day_index: int) -> str:
    """User-message text. ``memory_parts`` empty means nothing from earlier days is shown."""
    parts = [header]
    if memory_parts:
        if memory_label:
            parts.append(memory_label)
        parts.extend(memory_parts)
    else:
        parts.append(NO_EARLIER)
    parts.extend([today_label(day_index), today_text, QUESTION])
    return SEP.join(parts)


def messages(user_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
