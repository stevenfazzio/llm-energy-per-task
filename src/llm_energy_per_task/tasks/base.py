"""What a task is: a prompt for each item and a score for each answer."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    name: str
    # What `score` measures, so a results file says what its number means.
    metric: str
    # Generous for a right answer, tight enough that a rambling one is cut off.
    max_tokens: int
    prompt: Callable[[dict], str]
    # None when an answer cannot be scored where it is measured: answers that are
    # programs are run afterwards, by score_code.py, and are None until then.
    score: Callable[[dict, str], float] | None
    # Other ways of scoring the same answer, by name. Recorded beside the score,
    # never held against a bar.
    also: Mapping[str, Callable[[dict, str], float]] = field(default_factory=dict)
    # What an item belongs with, where items are not independent of each other.
    # Score intervals are then worked out over these groups and not over items.
    group: Callable[[str], str] | None = None


# How the models here mark their reasoning: most with <think>, Gemma 4 with a channel.
_THINKING = re.compile(r"<think>.*?(?:</think>|\Z)|<\|channel>.*?(?:<channel\|>|\Z)", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drop a reasoning block, closed or cut off, so only the answer is scored."""
    return _THINKING.sub("", text).strip()
