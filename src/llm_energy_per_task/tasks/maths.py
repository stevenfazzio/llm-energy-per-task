"""Maths word problems: a short story, one question, a whole number to work out.

The problems are drawn from this repo's own templates (maths_templates.py), eight
draws of each, so that no model has seen them and the reference answers are
worked out and not annotated. There are three sets, one a level of difficulty,
frozen together before any was run. `maths` is the middle one, and the others
are there for one reason: to switch to, once, if the headline reference model
finds the middle one too easy or too hard to be told apart from the rest.

Draws of one template are one problem with different numbers, and a model that
gets one right mostly gets them all, so intervals are over templates.
"""

from __future__ import annotations

import random
import re

from .base import Task
from .maths_templates import TEMPLATES

DRAWS = 8
LEVELS = ("easier", "standard", "harder")


class _Whole(int):
    """A whole number that refuses a division that does not come out whole."""

    def __add__(self, other):
        return _Whole(int(self) + int(other))

    def __sub__(self, other):
        return _Whole(int(self) - int(other))

    def __mul__(self, other):
        return _Whole(int(self) * int(other))

    def __pow__(self, other):
        return _Whole(int(self) ** int(other))

    def __truediv__(self, other):
        if int(other) == 0 or int(self) % int(other):
            raise ArithmeticError("not whole")
        return _Whole(int(self) // int(other))

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return _Whole(int(other) - int(self))


def work_out(expression: str, numbers: dict[str, int]) -> int | None:
    """The answer to one of this repo's own expressions, or None if it is not
    whole and positive all the way."""
    wrapped = re.sub(r"\b(\d+)\b", r"whole(\1)", expression)
    names = {name: _Whole(value) for name, value in numbers.items()}
    try:
        value = eval(wrapped, {"__builtins__": {}, "whole": _Whole}, names)
    except ArithmeticError:
        return None
    return int(value) if value > 0 else None


def _choices(spec: str) -> dict[str, range]:
    choices = {}
    for part in spec.split():
        name, _, limits = part.partition(":")
        ends, _, step = limits.partition(":")
        low, high = map(int, ends.split("-"))
        choices[name] = range(low, high + 1, int(step or 1))
    return choices


def draw(rng: random.Random) -> dict[str, list[dict]]:
    """Every template's draws at each level. The levels share their numbers."""
    items: dict[str, list[dict]] = {level: [] for level in LEVELS}
    for name, spec, story, *levels in TEMPLATES:
        choices = _choices(spec)
        seen: set[tuple[str, ...]] = set()
        for _ in range(200_000):
            numbers = {key: rng.choice(values) for key, values in choices.items()}
            answers = [work_out(expression, numbers) for _, _, expression in levels]
            if None in answers:
                continue
            told, problems = story, []
            for sentence, question, _ in levels:
                told += sentence
                problems.append(f"{told} {question}".format(**numbers))
            # Two draws may differ only in a number that an easier level leaves out.
            if any(problem in seen for problem in problems):
                continue
            seen.update(problems)
            n = len(items["easier"]) % DRAWS
            for level, problem, answer in zip(LEVELS, problems, answers, strict=True):
                items[level].append({"id": f"{name}-{n}", "problem": problem, "answer": answer})
            if n == DRAWS - 1:
                break
        else:
            raise ValueError(f"{name}: too few draws whose answers are all whole and positive")
    return items


def prompt(item: dict) -> str:
    return (
        f"{item['problem']}\n\nWork it out, then finish with a line of the form:\nAnswer: <number>"
    )


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANSWER = re.compile(r"answer([^\n]*)", re.IGNORECASE)


def _value(text: str) -> float:
    return float(text.replace(",", ""))


def stated(output: str) -> float | None:
    """The number on the last line that says "Answer", if there is one."""
    for rest in reversed(_ANSWER.findall(output)):
        # "Answer: 3 x 4 = 12" states 12; "Answer: 12 rolls in 3 bags" states 12.
        numbers = _NUMBER.findall(rest.rsplit("=", 1)[-1])
        if numbers:
            return _value(numbers[0])
    return None


def given(output: str) -> float | None:
    """The answer a reply gives: the stated one, or else the last number in it."""
    answer = stated(output)
    if answer is None:
        numbers = _NUMBER.findall(output)
        answer = _value(numbers[-1]) if numbers else None
    return answer


def score(item: dict, output: str) -> float:
    return float(given(output) == item["answer"])


def as_asked(item: dict, output: str) -> float:
    """The stricter score: right, and on an answer line as the prompt asked."""
    return float(stated(output) == item["answer"])


def template(item_id: str) -> str:
    return item_id.rpartition("-")[0]


def _task(name: str) -> Task:
    return Task(
        name=name,
        metric="accuracy",
        max_tokens=1024,
        prompt=prompt,
        score=score,
        also={"answer_line": as_asked},
        group=template,
    )


TASK = _task("maths")
EASIER = _task("maths_easier")
HARDER = _task("maths_harder")
