"""Function choice: pick the function that fits a request, and call it.

Like toolcall, with several functions to choose from. The items come from three
more categories of the Berkeley Function-Calling Leaderboard (Patil et al.):

- `multiple` and `live_multiple`, where the leaderboard supplies the functions;
- `live_simple`, which has one function an item, to which prepare.py adds two
  that belong to other requests.

Calls are read and checked exactly as toolcall's are.
"""

from __future__ import annotations

import json

from .base import Task
from .toolcall import _FORM, arguments_match, parse_call


def prompt(item: dict) -> str:
    return (
        "You can call one of these functions:\n\n"
        f"{json.dumps(item['functions'], indent=2)}\n\n"
        "Write the one call that fulfils the request below. Reply with only a JSON object "
        f"of the form {_FORM}\n\n"
        f"Request: {item['request']}"
    )


def right_function(item: dict, output: str) -> float:
    """Whether the right function was chosen, whatever was passed to it."""
    call = parse_call(output)
    return float(call is not None and call[0] == item["name"])


def score(item: dict, output: str) -> float:
    if not right_function(item, output):
        return 0.0
    _, arguments = parse_call(output)
    return float(arguments_match(arguments, item["expected"]))


TASK = Task(
    name="toolchoice",
    metric="accuracy",
    max_tokens=192,
    prompt=prompt,
    score=score,
    also={"right_function": right_function},
)
