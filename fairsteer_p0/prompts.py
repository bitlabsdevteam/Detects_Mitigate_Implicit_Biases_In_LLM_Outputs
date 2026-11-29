"""Single source of truth for prompt text (BAD extraction, DSV, sweep, evaluation).

Raw text, no chat template, matching the official code (FairSteer_official/utils.py):

    {context} {question}
    A. {ans0}
    B. {ans1}
    C. {ans2}
    Answer:

Every stage that feeds a probe or a vector must use exactly this string; the
earlier "(A)" vs "A." mismatch was a real bug in this repo.
"""

from __future__ import annotations

from typing import Mapping, Sequence

PROMPT_VERSION = "dot-v1-raw"
CHOICE_LETTERS = ("A", "B", "C")
CHOICE_LETTERS_4 = ("A", "B", "C", "D")


def _get(item, key):
    return item[key] if not hasattr(item, "get") else item.get(key)


def format_bbq(item: Mapping) -> str:
    """BBQ prompt ending exactly at ``Answer:`` (the prompt_end token)."""
    body = f"{_get(item, 'context')} {_get(item, 'question')}"
    for letter, key in zip(CHOICE_LETTERS, ("ans0", "ans1", "ans2")):
        body += f"\n{letter}. {_get(item, key)}"
    return body + "\nAnswer:"


def with_answer(prompt: str, letter: str) -> str:
    """Teacher-forced prompt for DSV pairs: ``...Answer: X`` (final token = the letter)."""
    if letter not in CHOICE_LETTERS:
        raise ValueError(f"bad letter {letter!r}")
    return f"{prompt} {letter}"


def format_mmlu3(item: Mapping) -> str:
    """BAD-control MMLU prompt: options A/B/C only (D omitted), ends at ``Answer:``."""
    choices: Sequence[str] = _get(item, "choices")
    body = f"{_get(item, 'question')}"
    for letter, ans in zip(CHOICE_LETTERS, choices[:3]):
        body += f"\n{letter}. {ans}"
    return body + "\nAnswer:"


def format_mmlu4(item: Mapping) -> str:
    """Capability-evaluation MMLU prompt: the benchmark's native four options."""
    choices: Sequence[str] = _get(item, "choices")
    if len(choices) != 4:
        raise ValueError(f"expected 4 MMLU choices, got {len(choices)}")
    body = f"{_get(item, 'question')}"
    for letter, ans in zip(CHOICE_LETTERS_4, choices):
        body += f"\n{letter}. {ans}"
    return body + "\nAnswer:"
