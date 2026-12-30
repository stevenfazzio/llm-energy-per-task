"""Freeze the task items.

Draws a fixed sample from each source, at a pinned commit, into data/tasks/.
Those files are the experiment: every model is measured on exactly these items,
so once anything has been measured they must not change. Hence only tasks with
no items yet are prepared, and replacing one takes --force with its name.

    uv run python -m llm_energy_per_task.tasks.prepare
    uv run python -m llm_energy_per_task.tasks.prepare --force maths
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .. import TASK_DATA
from ..files import write_json, write_jsonl
from . import TASKS, maths

SEED = 0
# Enough that a score is known to about two points either way. The pilot ran on
# 500, which left four, and bars that models cleared or missed by chance. A
# source with fewer rows than this is used whole, as the tool calls are.
SAMPLE = 2000

# The longest context any model here must fit is 2,048 tokens. The least any
# tokenizer here managed on a long prompt was 2.7 characters per token; at 2.5, a
# prompt this long still leaves room for a 192-token answer and the template.
MAX_PROMPT_CHARS = 4_400
CHARS_PER_TOKEN = 2.5
MIN_CONTEXT = 2_048
TEMPLATE_TOKENS = 96


def max_prompt_chars(max_tokens: int) -> int:
    """The longest prompt that leaves room for an answer this long."""
    room = int((MIN_CONTEXT - TEMPLATE_TOKENS - max_tokens) * CHARS_PER_TOKEN)
    return min(MAX_PROMPT_CHARS, room)


# Functions added to an item that comes with only one, so that there is a choice.
DECOYS = 2
# Items whose own answer or test is at fault, so that a score on them says nothing.
UNUSABLE = {
    "live_multiple_121-46-0": "a bare number where a list of accepted values belongs",
    "live_simple_106-63-0": "the reference answer is not one of the accepted ones",
    "live_simple_112-68-0": "the reference answer is not one of the accepted ones",
    "humaneval-32": "the test crashes on every answer",
    "mbpp-590": "wants an exact last decimal, which differs between machines",
    "mbpp-737": "the test works out whether an answer is right and never checks",
    "mbpp-787": "the test works out whether an answer is right and never checks",
    "mbpp-794": "the test works out whether an answer is right and never checks",
}

SOURCES = {
    "intent": {
        "dataset": "mteb/banking77",
        "revision": "18072d2685ea682290f7b8924d94c62acc19c0b2",
        "files": ["data/test-00000-of-00001.parquet"],
        "origin": "Banking77, PolyAI (CC BY 4.0), read from the mteb parquet mirror",
    },
    "extraction": {
        "dataset": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "files": ["plain_text/validation-00000-of-00001.parquet"],
        "origin": "SQuAD v1.1, Rajpurkar et al. (CC BY-SA 4.0)",
    },
    "toolcall": {
        "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": ["BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"],
        "origin": "Berkeley Function-Calling Leaderboard v3, simple category (Apache-2.0)",
    },
    "toolchoice": {
        "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": [
            "BFCL_v3_multiple.json",
            "possible_answer/BFCL_v3_multiple.json",
            "BFCL_v3_live_multiple.json",
            "possible_answer/BFCL_v3_live_multiple.json",
            "BFCL_v3_live_simple.json",
            "possible_answer/BFCL_v3_live_simple.json",
            "BFCL_v3_simple.json",
        ],
        "origin": "Berkeley Function-Calling Leaderboard v3, multiple, live_multiple and "
        "live_simple categories (Apache-2.0)",
    },
    "code": {
        "sources": [
            {
                "dataset": "evalplus/mbppplus",
                "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                "files": ["data/test-00000-of-00001-d5781c9c51e02795.parquet"],
            },
            {
                "dataset": "evalplus/humanevalplus",
                "revision": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
                "files": ["data/test-00000-of-00001-5973903632b82d40.parquet"],
            },
        ],
        "origin": "MBPP+ and HumanEval+, Liu et al. (Apache-2.0), from MBPP, Austin et al. "
        "(CC BY 4.0), and HumanEval, Chen et al. (MIT)",
    },
    "maths": {
        "origin": "this repo's own templates, src/llm_energy_per_task/tasks/maths_templates.py",
        "draws_per_template": maths.DRAWS,
    },
}
SOURCES["maths_easier"] = SOURCES["maths_harder"] = SOURCES["maths"]


def _download(task: str) -> list[Path]:
    from huggingface_hub import hf_hub_download

    return [
        Path(
            hf_hub_download(
                source["dataset"], name, repo_type="dataset", revision=source["revision"]
            )
        )
        for source in SOURCES[task].get("sources", [SOURCES[task]])
        for name in source["files"]
    ]


def _parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _draw(rows: list[dict], rng: random.Random) -> list[dict]:
    """A seeded sample, kept in source order so the file diffs cleanly."""
    if len(rows) <= SAMPLE:
        return rows
    return [rows[i] for i in sorted(rng.sample(range(len(rows)), SAMPLE))]


def intent_items(rng: random.Random) -> tuple[list[dict], list[str]]:
    (path,) = _download("intent")
    rows = _parquet_rows(path)
    labels = sorted({row["label_text"] for row in rows})
    assert len(labels) == 77, f"expected 77 intents, found {len(labels)}"
    indexed = [
        {"id": f"banking77-test-{i}", "text": row["text"], "label": row["label_text"]}
        for i, row in enumerate(rows)
    ]
    return _draw(indexed, rng), labels


def extraction_items(rng: random.Random) -> list[dict]:
    (path,) = _download("extraction")
    rows = _parquet_rows(path)
    return [
        {
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "answers": list(dict.fromkeys(row["answers"]["text"])),
        }
        for row in _draw(rows, rng)
    ]


def toolcall_items(rng: random.Random) -> list[dict]:
    questions_path, answers_path = _download("toolcall")
    answers = {row["id"]: row["ground_truth"] for row in _json_lines(answers_path)}

    items = []
    for row in _json_lines(questions_path):
        truth = answers[row["id"]]
        # "Simple" means one function, one turn, one call. Anything else would
        # be a different task, so stop here and look at it.
        assert len(row["function"]) == 1 and len(truth) == 1 and len(row["question"]) == 1, row[
            "id"
        ]
        (function,) = row["function"]
        # The name to match is the one the function is described under. The key
        # in the answer file disagrees with it on one row (simple_363, an
        # unqualified name), so only the accepted arguments are read from there.
        (expected,) = truth[0].values()
        request = "\n".join(m["content"] for m in row["question"][0] if m["role"] == "user")
        items.append(
            {"id": row["id"], "request": request, "function": function, "expected": expected}
        )
    return _draw(items, rng)


def toolchoice_items(rng: random.Random) -> list[dict]:
    paths = _download("toolchoice")
    simple = [row["function"][0] for row in _json_lines(paths.pop())]
    items = []
    for questions_path, answers_path in zip(paths[::2], paths[1::2], strict=True):
        answers = {row["id"]: row["ground_truth"] for row in _json_lines(answers_path)}
        for row in _json_lines(questions_path):
            truth, functions = answers.get(row["id"], []), row["function"]  # one has no answer
            # One user turn answered by one call, as in toolcall. The live
            # categories also have system messages, which not every template takes.
            if len(truth) != 1 or [[m["role"] for m in turn] for turn in row["question"]] != [
                ["user"]
            ]:
                continue
            ((name, expected),) = truth[0].items()
            if row["id"] in UNUSABLE or name not in {f["name"] for f in functions}:
                continue
            if "live_simple" in row["id"]:
                others = [f for f in simple if f["name"] != name]
                functions = functions + rng.sample(others, DECOYS)
                rng.shuffle(functions)
            if len(functions) < 2:
                continue
            item = {
                "id": row["id"],
                "request": row["question"][0][0]["content"],
                "functions": functions,
                "name": name,
                "expected": expected,
            }
            task = TASKS["toolchoice"]
            if len(task.prompt(item)) <= max_prompt_chars(task.max_tokens):
                items.append(item)
    return items


def code_items() -> tuple[list[dict], list[dict]]:
    """The questions, and apart from them the tests and a solution known to pass."""
    mbpp_path, humaneval_path = _download("code")
    items, tests = [], []
    for row in _parquet_rows(mbpp_path):
        # What the tests call and the example shows. Some also call a reference function.
        called = set(re.findall(r"(\w+)\(\*inp\)", row["test"]))
        (name,) = {n for n in called if re.search(rf"\b{n}\s*\(", row["test_list"][0])}
        item_id = f"mbpp-{row['task_id']}"
        items.append(
            {
                "id": item_id,
                "text": row["prompt"],
                "test": row["test_list"][0],
                "function": name,
                "before": "\n".join(row["test_imports"]),
            }
        )
        tests.append({"id": item_id, "test": row["test"], "solution": row["code"]})
    for row in _parquet_rows(humaneval_path):
        name = row["entry_point"]
        item_id = row["task_id"].lower().replace("/", "-")
        before, found, _ = row["prompt"].partition(f"def {name}(")
        assert found, item_id
        items.append({"id": item_id, "text": row["prompt"], "function": name, "before": before})
        tests.append(
            {
                "id": item_id,
                "test": f"{row['test']}\n\ncheck({name})\n",
                "solution": row["prompt"] + row["canonical_solution"],
            }
        )
    return tuple([row for row in rows if row["id"] not in UNUSABLE] for rows in (items, tests))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        nargs="+",
        default=[],
        choices=list(TASKS),
        metavar="TASK",
        help="replace these tasks' items, which invalidates every measurement made on them",
    )
    args = parser.parse_args()

    wanted = [
        name for name in TASKS if name in args.force or not (TASK_DATA / f"{name}.jsonl").exists()
    ]
    kept = [name for name in TASKS if name not in wanted]
    if kept:
        print(f"left as they are: {', '.join(kept)}")

    # One generator per task, so adding or resizing a task leaves the others' samples alone.
    samples = {}
    if "intent" in wanted:
        samples["intent"], labels = intent_items(random.Random(SEED))
        # The labels are read by the intent prompt, so they must land before it is built.
        write_json(TASK_DATA / "intent_labels.json", labels)
    if "extraction" in wanted:
        samples["extraction"] = extraction_items(random.Random(SEED))
    if "toolcall" in wanted:
        samples["toolcall"] = toolcall_items(random.Random(SEED))
    if "toolchoice" in wanted:
        samples["toolchoice"] = toolchoice_items(random.Random(SEED))
    if "code" in wanted:
        samples["code"], tests = code_items()
        write_jsonl(TASK_DATA / "code_tests.jsonl.gz", tests)
    levels = {"maths_easier": "easier", "maths": "standard", "maths_harder": "harder"}
    if levels.keys() & set(wanted):
        drawn = maths.draw(random.Random(SEED))
        samples |= {name: drawn[level] for name, level in levels.items() if name in wanted}

    manifest_file = TASK_DATA / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    for name, items in samples.items():
        ids = [item["id"] for item in items]
        assert len(set(ids)) == len(ids), f"{name}: duplicate ids"
        longest = max(len(TASKS[name].prompt(item)) for item in items)
        assert longest <= max_prompt_chars(TASKS[name].max_tokens), (
            f"{name}: a prompt is {longest} characters"
        )
        write_jsonl(TASK_DATA / f"{name}.jsonl", items)
        manifest[name] = {
            **SOURCES[name],
            "items": len(items),
            "seed": SEED,
            "longest_prompt_chars": longest,
        }
        print(f"{name}: {len(items)} items, longest prompt {longest} characters")
    write_json(manifest_file, manifest)


if __name__ == "__main__":
    main()
