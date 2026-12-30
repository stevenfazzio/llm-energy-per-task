"""Checks on the frozen items and the registry, skipped until they have been generated."""

import json
import random

import pytest

from llm_energy_per_task import RESULTS, TASK_DATA, label_review
from llm_energy_per_task.files import read_jsonl
from llm_energy_per_task.models import LOCK, load_models
from llm_energy_per_task.tasks import TASKS, intent, load_items, maths
from llm_energy_per_task.tasks.prepare import SEED, UNUSABLE, max_prompt_chars

prepared = pytest.mark.skipif(
    not (TASK_DATA / "manifest.json").exists(), reason="tasks not prepared"
)
locked = pytest.mark.skipif(not LOCK.exists(), reason="models not locked")


@prepared
@pytest.mark.parametrize("name", list(TASKS))
def test_items_are_unique_and_every_prompt_fits(name):
    items = load_items(name)
    assert len(items) >= 400
    assert len({item["id"] for item in items}) == len(items)
    longest = max(len(TASKS[name].prompt(item)) for item in items)
    assert longest <= max_prompt_chars(TASKS[name].max_tokens)


@prepared
def test_every_intent_label_is_one_the_prompt_offers():
    offered = set(intent.labels())
    assert len(offered) == 77
    assert {item["label"] for item in load_items("intent")} <= offered


@prepared
def test_a_perfect_answer_scores_one():
    for item in load_items("intent")[:50]:
        assert intent.score(item, item["label"]) == 1.0
    for item in load_items("extraction")[:50]:
        assert TASKS["extraction"].score(item, item["answers"][0]) == 1.0


@locked
def test_the_pilot_is_ungated_models_of_three_sizes():
    pilot = [m for m in load_models() if m.pilot]
    assert len(pilot) == 4
    assert all(m.chat_template and not m.gated and m.params for m in pilot)
    # Two of them are 7B: one for each of the ways vLLM loads a Mistral repo.
    small, mid, large, also_large = sorted(m.params for m in pilot)
    assert small * 2 < mid and mid * 2 < large
    assert also_large < large * 1.1


@locked
def test_october_s_records_are_kept_for_every_model_no_longer_measured_that_way():
    models = load_models()
    always = {m.id for m in models if m.thinking == "always"}
    assert always == {"LiquidAI/LFM2.5-8B-A1B", "LiquidAI/LFM2.5-2.6B"}
    october = RESULTS / "2026-10"
    if not october.exists():
        pytest.skip("no results here")
    for model in models:
        if model.retired or model.id in always:
            assert (october / "runs" / f"{model.slug}.json").exists()
            assert (october / "outputs" / model.slug / "intent.jsonl").exists()


@locked
def test_the_next_run_is_the_one_planned():
    models = load_models()
    run = [m for m in models if not m.retired and m.chat_template and m.thinking != "always"]
    assert sum(m.retired is not None for m in models) == 11
    assert sum(m.thinking is not None for m in models) == 16
    assert all(m.params and m.params <= 16_500_000_000 for m in run)


@prepared
def test_maths_answers_are_drawn_afresh_from_the_templates_and_match():
    drawn = maths.draw(random.Random(SEED))
    for name, level in (("maths_easier", 0), ("maths", 1), ("maths_harder", 2)):
        items = load_items(name)
        assert items == drawn[maths.LEVELS[level]]
        assert len({TASKS[name].group(item["id"]) for item in items}) == 125


@prepared
def test_every_function_choice_has_the_right_one_among_others():
    for item in load_items("toolchoice"):
        names = [function["name"] for function in item["functions"]]
        assert item["name"] in names and len(names) == len(set(names)) >= 2, item["id"]


@prepared
def test_every_coding_item_has_a_test_and_no_unusable_one_is_left():
    tests = {row["id"] for row in read_jsonl(TASK_DATA / "code_tests.jsonl.gz")}
    assert tests == {item["id"] for item in load_items("code")}
    kept = tests | {item["id"] for item in load_items("toolchoice")}
    assert not kept & set(UNUSABLE)


def test_the_label_review_s_judgements_are_whole_and_its_sample_fixed():
    judged = json.loads(label_review.JUDGED.read_text())
    assert sum(len(row["alternatives"]) for row in judged) == 707
    labels = {intent.normalise(label) for label in intent.labels()}
    own = {item["id"]: intent.normalise(item["label"]) for item in load_items("intent")}
    for row in judged:
        assert set(row["fits"]) <= set(row["options"]) <= labels
        assert set(row["options"]) - set(row["alternatives"]) == {own[row["id"]]}
    sample = label_review.sampled(judged)
    assert sum(len(labels) for _, labels in sample) == label_review.SAMPLE
