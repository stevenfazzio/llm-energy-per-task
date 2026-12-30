"""From measurements to the chart's lines.

A line is the least energy per item among models released to date that do a task
well enough: a running minimum, stepping down only when something more frugal
qualifies. Fixing the quality is what makes energy comparable over time, since
the most frugal model is always a weak one.

"Well enough" is set in two ways. The rule since 2026-12-30 is to do at least as
well as a given 2023 model, on the same items:

- matched.csv has a line for each task and each of five reference models, which
  are named below and do not change when more models are measured.
- A step whose score interval, paired by item against the reference, reaches
  below it is marked as straddling. Near misses are recorded and left off.
- A model that can reason before it answers has two entries, one with that on and
  one with it off. Either can be a step, and all its reasoning is paid for.
- Where items come in groups, as the maths problems do, intervals are worked out
  over the groups: eight draws of one problem are not eight independent answers.
- falls.csv has how far each line falls, so that the headline reference's fall
  can always be given with the range across all five.

The first rule was a percentage. Which bars, and what counts as clearing one or
as a step, were settled before the models were measured, so that the result
could not choose them:

- frontier.csv has the line at every bar from 0.05 to 0.95.
- Two bars a task are marked for the chart: the highest that some model released
  in 2023 clears, and the highest that at least three models clear.
- A model clears a bar when its score is at or above it. A step by a model whose
  score interval reaches below the bar is marked as straddling it. A model just
  under a bar, whose interval reaches it and which would have been a step, is
  recorded as a near miss and left off the line.
- A new low is a step only when it is 3% or more below the last one. Energy
  repeats to within 1%.

    uv run python -m llm_energy_per_task.frontier
    uv run python -m llm_energy_per_task.frontier --results results/2026-10
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

from . import RESULTS
from .files import answers_file, read_jsonl, write_atomic
from .models import THINKING_SUFFIX, load_models
from .tasks import TASKS

GRID = [n / 20 for n in range(1, 20)]
# The first year with models in the dataset, and so where a line can start.
BASE_YEAR = "2023"
# A bar only one or two models clear says more about them than about a trend.
MIN_CLEARING = 3
# A new low has to be under this share of the last step to count as one.
STEP = 0.97

# The 2023 models a line can be matched to, the same on every task. They are the
# measured 2023 models with at least half the best 2023 score on each of intent,
# extraction and toolcall. The list is named, not worked out, so that measuring
# another model cannot move a line's level.
HEADLINE = "mistralai/Mistral-7B-Instruct-v0.1"
REFERENCES = (
    "meta-llama/Llama-2-7b-chat-hf",
    HEADLINE,
    "HuggingFaceH4/zephyr-7b-beta",
    "stabilityai/stablelm-zephyr-3b",
    "mistralai/Mistral-7B-Instruct-v0.2",
)
# Matching a reference that gets fewer than this right would mean little.
FLOOR = 0.20

# Columns since the second run, left out of a file in which no row fills them, so
# that the first run's files stay as they were published.
SECOND_RUN = {
    "thinking",
    "original_label",
    "right_function",
    "answer_line",
    "preemptions_per_item",
}
COLUMNS = [
    "task",
    "model",
    "thinking",
    "released",
    "params",
    "metric",
    "items",
    "score",
    "score_low",
    "score_high",
    "token_f1",
    "first_line",
    "original_label",
    "right_function",
    "answer_line",
    "joules_per_item",
    "wh_per_1000_items",
    "prompt_tokens_per_item",
    "output_tokens_per_item",
    "preemptions_per_item",
    "mean_watts",
    "joules_per_billion_params_per_1000_tokens",
    "energy_source",
    "gpu",
]
MATCHED_COLUMNS = [
    "reference",
    "headline",
    "kind",
    "date",
    "difference",
    "difference_low",
    "difference_high",
    *COLUMNS,
]
FALLS_COLUMNS = [
    "task",
    "reference",
    "headline",
    "reference_score",
    "start",
    "start_joules",
    "end_2023_joules",
    "latest_joules",
    "fall",
    "fall_since_2023",
]


def per_unit_of_work(joules_per_item: float, params: int | None, tokens: float) -> float | None:
    """Energy per item with model size and tokens processed divided out.

    Roughly level across models when energy tracks the work done. A model well
    above the rest is paying for something that is not the model, which is what
    happens at the small end: the card and the serving stack waiting on it.
    """
    if not params:
        return None
    return joules_per_item / (params / 1e9) / (tokens / 1000)


def interval(score: float, items: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval for a share of `items` answers that were right."""
    scale = 1 + z * z / items
    middle = (score + z * z / (2 * items)) / scale
    half = z * math.sqrt(score * (1 - score) / items + z * z / (4 * items * items)) / scale
    return middle - half, middle + half


def spread(values: list[float], groups: list[str] | None = None) -> float:
    """The standard error of a mean, over the groups where the values come in groups."""
    n, mean = len(values), sum(values) / len(values)
    if groups is None:
        return math.sqrt(sum((value - mean) ** 2 for value in values) / (n - 1) / n)
    totals: dict[str, float] = defaultdict(float)
    for value, group in zip(values, groups, strict=True):
        totals[group] += value - mean
    k = len(totals)
    return math.sqrt(sum(total**2 for total in totals.values()) * k / (k - 1)) / n


def effective_items(scores: list[float], groups: list[str]) -> float:
    """How many independent items would have pinned the score down as well as these.

    Never more than there are items, and never fewer than there are groups.
    """
    mean = sum(scores) / len(scores)
    if mean in (0, 1):  # nothing varies, so nothing shows that items are independent
        return len(set(groups))
    error = spread(scores, groups)
    worth = mean * (1 - mean) / error**2 if error else len(scores)
    return min(max(worth, len(set(groups))), len(scores))


def groups_of(task: str, ids: list[str]) -> list[str] | None:
    group = TASKS[task].group
    return [group(item_id) for item_id in ids] if group else None


def key(row: dict) -> str:
    """What tells entries apart: the model, and whether its reasoning was on."""
    return f"{row['model']}{THINKING_SUFFIX if row.get('thinking') else ''}"


def summary(root: Path) -> list[dict]:
    """One row per entry and task, from every run file of a model in the dataset."""
    # The registry's date wins over the one stamped at measurement, so a release
    # date corrected in models.toml takes effect without measuring again.
    models = load_models()
    released = {m.id: m.released for m in models}
    always = {m.id for m in models if m.thinking == "always"}
    rows = []
    for path in sorted((root / "runs").glob("*.json")):
        run = json.loads(path.read_text())
        thinking = run.get("thinking", False)
        if run["model"] in always and not thinking:
            # Its reasoning was on all the same, and cut off by caps meant for answers.
            print(f"left out: {run['model']} (always reasons, and was measured as if it did not)")
            continue
        for name, task in run["tasks"].items():
            if task["score"] is None:
                raise SystemExit(f"{path.stem}: {name} is not scored; run score_code.py first")
            also = task.get("also", {})
            tokens = task["prompt_tokens_per_item"] + task["output_tokens_per_item"]
            items = task["items"]
            if TASKS[name].group:
                stored = read_jsonl(answers_file(root, path.stem, name))
                groups = groups_of(name, [answer["id"] for answer in stored])
                items = effective_items([answer["score"] for answer in stored], groups)
            low, high = interval(task["score"], items)
            rows.append(
                {
                    "task": name,
                    "model": run["model"],
                    "thinking": "yes" if thinking else "",
                    "released": released.get(run["model"], run["released"]),
                    "params": run["params"],
                    "metric": task["metric"],
                    "items": task["items"],
                    "score": task["score"],
                    "score_low": low,
                    "score_high": high,
                    # Each kept beside one task's score, and blank for the others.
                    "token_f1": also.get("token_f1"),  # SQuAD's metric, for extraction
                    "first_line": also.get("first_line"),  # a stricter match, for intent
                    "original_label": also.get("original_label"),  # intent, no second label
                    "right_function": also.get("right_function"),  # for toolchoice
                    "answer_line": also.get("answer_line"),  # answered as asked, for maths
                    "joules_per_item": task["joules_per_item"],
                    "wh_per_1000_items": task["joules_per_item"] / 3.6,
                    "prompt_tokens_per_item": task["prompt_tokens_per_item"],
                    "output_tokens_per_item": task["output_tokens_per_item"],
                    "preemptions_per_item": task.get("preemptions_per_item"),
                    "mean_watts": task["mean_watts"],
                    "joules_per_billion_params_per_1000_tokens": per_unit_of_work(
                        task["joules_per_item"], run["params"], tokens
                    ),
                    "energy_source": task["energy_source"],
                    "gpu": run["environment"]["gpu"],
                }
            )
    return sorted(rows, key=lambda r: (r["task"], r["released"], r["joules_per_item"]))


def line(rows: list[dict], bar: float) -> list[tuple[str, dict]]:
    """One task's line at `bar`, in order of release, with the near misses beside it.

    Each row comes with its kind: "step", "step_straddling" for a step whose
    score interval reaches below the bar, or "near_miss" for a model under the
    bar whose interval reaches it and which would otherwise have been a step.
    A near miss does not move the line.
    """
    marked = []
    best = float("inf")
    for row in sorted(rows, key=lambda r: (r["released"], r["joules_per_item"])):
        if row["joules_per_item"] >= best * STEP:
            continue
        if row["score"] >= bar:
            best = row["joules_per_item"]
            marked.append(("step" if row["score_low"] >= bar else "step_straddling", row))
        elif row["score_high"] >= bar:
            marked.append(("near_miss", row))
    return marked


def chart_bars(rows: list[dict]) -> dict[float, str]:
    """The bars of one task that a chart shows, each with what picked it."""
    base_year = [row["score"] for row in rows if row["released"].startswith(BASE_YEAR)]
    picks = {
        BASE_YEAR: [bar for bar in GRID if any(score >= bar for score in base_year)],
        "three_models": [
            bar for bar in GRID if sum(row["score"] >= bar for row in rows) >= MIN_CLEARING
        ],
    }
    bars: dict[float, str] = {}
    for why, cleared in picks.items():
        if cleared:
            bars[max(cleared)] = f"{bars[max(cleared)]}+{why}" if max(cleared) in bars else why
    return bars


def difference(
    scores: list[float], reference: list[float], groups: list[str] | None = None
) -> tuple[float, float, float]:
    """How much better than the reference, with its 95% interval, paired by item.

    Both answered the same items, so what they get right or wrong together
    cancels, and the interval is about the items on which they differ.
    """
    gaps = [ours - theirs for ours, theirs in zip(scores, reference, strict=True)]
    mean = sum(gaps) / len(gaps)
    half = 1.96 * spread(gaps, groups)
    return mean, mean - half, mean + half


def matched_line(
    rows: list[dict],
    answers: dict[str, list[float]],
    reference: str,
    groups: list[str] | None = None,
) -> list[dict]:
    """One task's line for doing at least as well as `reference`, in order of date.

    `answers` has each entry's score on every item. The line starts on the
    reference's release date, at the least energy among the models out by then
    that match it, so a row's `date` is when it counts from and can be later
    than its model's release. Kinds are as in `line`; the reference matches
    itself by definition, so it never straddles.
    """
    start = next(row["released"] for row in rows if row["model"] == reference)
    marked = []
    for row in rows:
        mean, low, high = difference(answers[key(row)], answers[reference], groups)
        if mean >= 0:
            kind = "step" if low >= 0 or key(row) == reference else "step_straddling"
        elif high >= 0:
            kind = "near_miss"
        else:
            continue
        gap = {"difference": mean, "difference_low": low, "difference_high": high}
        marked.append({"kind": kind, "date": max(row["released"], start), **gap, **row})

    # Of the models out by the start, the most frugal match is the only step.
    matches = [m for m in marked if m["date"] == start and m["kind"] != "near_miss"]
    first = min(matches, key=lambda m: m["joules_per_item"])
    best = first["joules_per_item"]
    out = [first]
    for row in sorted(marked, key=lambda m: (m["date"], m["released"], m["joules_per_item"])):
        if row["joules_per_item"] >= best * STEP:
            continue
        if row["kind"] == "near_miss":
            out.append(row)
        elif row["date"] > start:
            best = row["joules_per_item"]
            out.append(row)
    return out


def fall(rows: list[dict], answers: dict[str, list[float]], reference: str) -> dict:
    """How far a matched line falls: from its start, and from the end of 2023.

    Few 2023 models are measured, so a fall inside that year may only show which
    ones were. The second figure leaves it out.
    """
    steps = [m for m in matched_line(rows, answers, reference) if m["kind"] != "near_miss"]
    latest = steps[-1]["joules_per_item"]
    in_base_year = min(
        row["joules_per_item"]
        for row in rows
        if row["released"][:4] <= BASE_YEAR
        and difference(answers[key(row)], answers[reference])[0] >= 0
    )
    return {
        "reference_score": sum(answers[reference]) / len(answers[reference]),
        "start": steps[0]["date"],
        "start_joules": steps[0]["joules_per_item"],
        "end_2023_joules": in_base_year,
        "latest_joules": latest,
        "fall": steps[0]["joules_per_item"] / latest,
        "fall_since_2023": in_base_year / latest,
    }


def load_answers(root: Path, rows: list[dict]) -> tuple[dict[str, list[float]], list[str]]:
    """Each entry's score on every item of one task, and the items' ids."""
    answers, ids = {}, None
    for row in rows:
        name = answers_file(root, key(row).replace("/", "__"), row["task"])
        stored = read_jsonl(name)
        if ids is None:
            ids = [answer["id"] for answer in stored]
        elif ids != [answer["id"] for answer in stored]:
            raise ValueError(f"{name}: not the same items, in the same order, as the others")
        scores = [answer["score"] for answer in stored]
        if not math.isclose(sum(scores) / len(scores), row["score"], abs_tol=1e-9):
            raise ValueError(f"{name}: the answers do not average to the score in the run file")
        answers[key(row)] = scores
    return answers, ids or []


def _csv(rows: list[dict], columns: list[str]) -> str:
    buffer = io.StringIO()
    filled = [
        c for c in columns if c not in SECOND_RUN or any(row[c] not in (None, "") for row in rows)
    ]
    writer = csv.DictWriter(buffer, fieldnames=filled, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="which results to read")
    root = parser.parse_args().results

    rows = summary(root)
    if not rows:
        raise SystemExit(f"no run files in {root / 'runs'} yet")
    gpus = sorted({row["gpu"] for row in rows})
    if len(gpus) > 1:
        print(f"WARNING: runs span {gpus}; energy is only comparable on one card\n")

    print(f"{'task':11s} {'released':10s} {'model':50s} {'score':>6s} {'J/item':>9s}")
    for row in rows:
        print(
            f"{row['task']:11s} {row['released']:10s} {key(row):50s} "
            f"{row['score']:6.3f} {row['joules_per_item']:9.3f}"
        )
    write_atomic(root / "summary.csv", _csv(rows, COLUMNS))

    marked = []
    for task in sorted({row["task"] for row in rows}):
        of_task = [row for row in rows if row["task"] == task]
        shown = chart_bars(of_task)
        for bar in GRID:
            at_bar = line(of_task, bar)
            head = {"bar": f"{bar:.2f}", "chart": shown.get(bar, "")}
            marked += [{**head, "kind": kind, **row} for kind, row in at_bar]
            # Only the bars a chart shows are printed; frontier.csv has the rest.
            if bar in shown:
                print(f"\n{task}, at least {bar:.2f} ({shown[bar]})")
                for kind, row in at_bar:
                    print(
                        f"  {row['released']:10s} {key(row):50s} {row['score']:.3f} "
                        f"[{row['score_low']:.3f}, {row['score_high']:.3f}] "
                        f"{row['joules_per_item']:8.3f} J  {kind}"
                    )
    write_atomic(root / "frontier.csv", _csv(marked, ["bar", "chart", "kind", *COLUMNS]))

    matched, falls = [], []
    for task in sorted({row["task"] for row in rows}):
        of_task = [row for row in rows if row["task"] == task]
        # With no reference measured there is nothing to match, and no need of the answers.
        measured = {key(row) for row in of_task}
        answers, ids = load_answers(root, of_task) if measured & set(REFERENCES) else ({}, [])
        groups = groups_of(task, ids)
        usable = [
            r for r in REFERENCES if r in answers and sum(answers[r]) >= FLOOR * len(answers[r])
        ]
        if HEADLINE not in usable:
            print(f"\nWARNING: {task} has no headline line; it needs a rule of its own")
        for reference in usable:
            head = {"reference": reference, "headline": "yes" if reference == HEADLINE else ""}
            at_reference = matched_line(of_task, answers, reference, groups)
            matched += [{**head, **row} for row in at_reference]
            falls.append({"task": task, **head, **fall(of_task, answers, reference)})
        print(f"\n{task}, at least as good as a 2023 model")
        for row in (row for row in falls if row["task"] == task):
            print(
                f"  {row['reference']:42s} {row['reference_score']:.3f} "
                f"{row['start_joules']:8.3f} -> {row['latest_joules']:7.3f} J  "
                f"{row['fall']:5.1f}x  {row['fall_since_2023']:5.1f}x since 2023  {row['headline']}"
            )
    write_atomic(root / "matched.csv", _csv(matched, MATCHED_COLUMNS))
    write_atomic(root / "falls.csv", _csv(falls, FALLS_COLUMNS))


if __name__ == "__main__":
    main()
