"""Which routing messages have a second right answer, and the check on who said so.

Banking77 gives each message one intent, and some messages fit two. Where many
models gave the same other label, that label was judged: does it fit the message
too? Claude judged all of them, from the message and the intents' names alone,
with the options in random order and without being told which label was the
dataset's own or that models had chosen the others.

Those judgements count only if a person agrees with them. This asks for a random
100 of them, blind in the same way, and compares. With more than 10 disagreements
Claude's judgements are not used and scoring stays as it was. Otherwise the
labels that fit are written to data/tasks/intent_accepted.json, where the intent
scorer reads them. The dataset's own label always stays right.

    uv run python -m llm_energy_per_task.label_review          # answer, stopping any time
    uv run python -m llm_energy_per_task.label_review --status  # how far along, no answers shown
"""

from __future__ import annotations

import argparse
import json
import random

from . import ROOT
from .files import write_json
from .tasks.intent import ACCEPTED_FILE

REVIEW = ROOT / "data" / "label_review"
# Every flagged message: its options in the order shown, which of them models
# chose, and which of them Claude found to fit.
JUDGED = REVIEW / "judged.json"
CHECKED = REVIEW / "checked.json"
SAMPLE = 100
SEED = 0
MOST_DISAGREEMENTS = 10

HOW = """
For each message, type the letters of every intent that fits it: a, ab, or - for none.
An intent fits when a careful support agent, given only the message and the names, could
reasonably route it there. It does not fit when it is only on a related topic, assumes
something the message does not say, or needs a stretch.
< goes back one, q stops and keeps your answers.
"""


def sampled(judged: list[dict]) -> list[tuple[dict, list[str]]]:
    """The messages to check, each with the labels on it that count towards the 100."""
    pairs = [(n, label) for n, row in enumerate(judged) for label in row["alternatives"]]
    chosen: dict[int, list[str]] = {}
    for n, label in random.Random(SEED).sample(pairs, SAMPLE):
        chosen.setdefault(n, []).append(label)
    return [(judged[n], labels) for n, labels in chosen.items()]


def disagreements(
    sample: list[tuple[dict, list[str]]], checked: dict[str, list[str]]
) -> list[tuple[dict, str]]:
    """The sampled labels that one judge found to fit and the other did not."""
    return [
        (row, label)
        for row, labels in sample
        for label in labels
        if (label in row["fits"]) != (label in checked[row["id"]])
    ]


def accepted(judged: list[dict]) -> dict[str, list[str]]:
    fits = {
        row["id"]: [label for label in row["alternatives"] if label in row["fits"]]
        for row in judged
    }
    return {item_id: labels for item_id, labels in fits.items() if labels}


def ask(sample: list[tuple[dict, list[str]]], checked: dict[str, list[str]]) -> bool:
    """Ask about each message not yet answered. False if stopped before the end."""
    n = next((i for i, (row, _) in enumerate(sample) if row["id"] not in checked), len(sample))
    while n < len(sample):
        row, _ = sample[n]
        letters = "abcdefg"[: len(row["options"])]
        print(f"\n{n + 1} of {len(sample)}\n\n  {row['text'].strip()}\n")
        for letter, option in zip(letters, row["options"], strict=True):
            print(f"    {letter}  {option.replace('_', ' ')}")
        reply = input("\n  fits: ").strip().lower().replace(" ", "")
        if reply == "q":
            return False
        if reply == "<":
            n = max(0, n - 1)
        elif reply == "-" or (reply and set(reply) <= set(letters)):
            checked[row["id"]] = [
                option
                for letter, option in zip(letters, row["options"], strict=True)
                if letter in reply
            ]
            write_json(CHECKED, checked)
            n += 1
        else:
            print(f"  Type letters from {letters}, or - for none, < for back, q to stop.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--status", action="store_true", help="say how far along it is")
    args = parser.parse_args()

    judged = json.loads(JUDGED.read_text())
    sample = sampled(judged)
    checked = json.loads(CHECKED.read_text()) if CHECKED.exists() else {}
    if args.status:
        done = sum(row["id"] in checked for row, _ in sample)
        print(f"{done} of {len(sample)} messages checked")
        return

    print(HOW)
    if not ask(sample, checked):
        print("\nStopped. Your answers are kept; run this again to go on.")
        return

    apart = disagreements(sample, checked)
    print(f"\nYou and Claude disagree on {len(apart)} of {SAMPLE} labels.")
    for row, label in apart:
        who = "Claude" if label in row["fits"] else "you"
        print(f"  {label.replace('_', ' ')}: only {who} said it fits\n    {row['text'].strip()}")
    if len(apart) > MOST_DISAGREEMENTS:
        ACCEPTED_FILE.unlink(missing_ok=True)
        print(f"\nThat is more than {MOST_DISAGREEMENTS}, so scoring stays as it was.")
        return
    labels = accepted(judged)
    write_json(ACCEPTED_FILE, labels)
    print(f"\n{len(labels)} messages now accept a second label. Commit {ACCEPTED_FILE.name}.")


if __name__ == "__main__":
    main()
