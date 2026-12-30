"""Coding: write one Python function, judged by running it against tests.

Items are the whole of MBPP+ and HumanEval+ (Liu et al., 2023), which take the
problems of MBPP and HumanEval and test each far more thoroughly. An answer is
right when the function passes every test.

An answer here is a program that nobody has read, so it is never run where it
was measured. score_code.py runs it afterwards, shut in a container.
"""

from __future__ import annotations

import re

from .base import Task


def prompt(item: dict) -> str:
    if "test" in item:
        # The example is there for the function's name and the shape of its input,
        # which the sentence alone does not give.
        ask = f"{item['text']}\n\nIt has to pass this test:\n\n```python\n{item['test']}\n```"
    else:
        ask = f"Complete this Python function:\n\n```python\n{item['text'].strip()}\n```"
    return (
        f"{ask}\n\nReply with only the complete code, imports included, in one Python code block."
    )


# A block's end may be missing, when the reply was cut off.
_BLOCK = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.DOTALL)


def program(item: dict, output: str) -> str:
    """The code to test: the first block that defines the function, or the whole reply.

    What came before the function in the question (imports, a helper) is put back
    in front, because a reply that leaves it out has still written the function.
    """
    defines = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(item['function'])}\b", re.MULTILINE)
    blocks = _BLOCK.findall(output)
    code = next((block for block in blocks if defines.search(block)), None)
    if code is None:
        code = "\n".join(blocks) if blocks else output
    return f"{item['before']}\n{code}\n"


TASK = Task(name="code", metric="passes_all_tests", max_tokens=768, prompt=prompt, score=None)
