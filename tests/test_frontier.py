import pytest

from llm_energy_per_task.frontier import (
    HEADLINE,
    REFERENCES,
    chart_bars,
    difference,
    effective_items,
    fall,
    interval,
    line,
    matched_line,
)
from llm_energy_per_task.models import load_models


def row(model, released, score, joules, spread=0.0):
    return {
        "model": model,
        "released": released,
        "score": score,
        "score_low": score - spread,
        "score_high": score + spread,
        "joules_per_item": joules,
    }


ROWS = [
    row("big-2023", "2023-06-01", 0.85, 10.0),
    row("small-2023", "2023-09-01", 0.60, 1.0),  # frugal, but below the bar
    row("mid-2024", "2024-04-01", 0.82, 3.0),
    row("mid-2024-worse", "2024-06-01", 0.90, 4.0),  # clears the bar, but not a new low
    row("small-2025", "2025-03-01", 0.80, 0.5),
]


def steps(rows, bar):
    return [r["model"] for kind, r in line(rows, bar) if kind != "near_miss"]


def test_steps_down_only_on_a_new_low_at_or_above_the_bar():
    assert steps(ROWS, 0.8) == ["big-2023", "mid-2024", "small-2025"]


def test_a_lower_bar_admits_the_earlier_frugal_model():
    assert steps(ROWS, 0.6) == ["big-2023", "small-2023", "small-2025"]


def test_a_bar_nothing_clears_gives_no_line():
    assert line(ROWS, 0.95) == []


def test_same_day_releases_yield_one_step():
    rows = [row("a", "2024-01-01", 0.9, 2.0), row("b", "2024-01-01", 0.9, 1.0)]
    assert steps(rows, 0.8) == ["b"]


def test_a_new_low_within_three_percent_of_the_last_step_is_not_a_step():
    rows = [
        row("first", "2023-01-01", 0.9, 10.0),
        row("a-hair-lower", "2024-01-01", 0.9, 9.8),
        # Measured against the last step, not against the low that did not count.
        row("another-hair", "2024-06-01", 0.9, 9.6),
        row("clearly-lower", "2025-01-01", 0.9, 9.0),
    ]
    assert steps(rows, 0.8) == ["first", "another-hair", "clearly-lower"]


def test_a_step_whose_interval_reaches_below_the_bar_is_marked():
    rows = [row("sure", "2023-01-01", 0.90, 10.0, 0.02), row("just", "2024-01-01", 0.81, 5.0, 0.02)]
    assert [(kind, r["model"]) for kind, r in line(rows, 0.8)] == [
        ("step", "sure"),
        ("step_straddling", "just"),
    ]


def test_a_near_miss_is_recorded_and_does_not_move_the_line():
    rows = [
        row("first", "2023-01-01", 0.90, 10.0),
        row("just-under", "2024-01-01", 0.79, 2.0, 0.02),
        row("well-under", "2024-02-01", 0.70, 1.0, 0.02),  # its interval does not reach
        row("under-and-costly", "2024-03-01", 0.79, 11.0, 0.02),  # would not have been a step
        # A step, because the near miss before it left the line where it was.
        row("later", "2025-01-01", 0.85, 5.0),
    ]
    assert [(kind, r["model"]) for kind, r in line(rows, 0.8)] == [
        ("step", "first"),
        ("near_miss", "just-under"),
        ("step", "later"),
    ]


def test_the_chart_bars_are_the_highest_2023_clears_and_the_highest_three_clear():
    rows = [
        row("old", "2023-06-01", 0.62, 10.0),
        row("a", "2024-01-01", 0.91, 5.0),
        row("b", "2025-01-01", 0.87, 4.0),
        row("c", "2026-01-01", 0.86, 3.0),
    ]
    assert chart_bars(rows) == {0.60: "2023", 0.85: "three_models"}
    # One bar can be both, and a task with nothing from 2023 has only the other.
    same = [row(name, "2023-06-01", 0.62, 10.0) for name in "abc"]
    assert chart_bars(same) == {0.60: "2023+three_models"}
    assert chart_bars([r for r in rows if r["model"] != "old"]) == {0.85: "three_models"}


def test_the_interval_narrows_with_more_items_and_stays_inside_zero_and_one():
    low, high = interval(0.5, 2000)
    assert (low, high) == pytest.approx((0.478, 0.522), abs=0.001)
    wide_low, wide_high = interval(0.5, 400)
    assert wide_low < low and wide_high > high
    assert interval(1.0, 400)[1] == pytest.approx(1.0)
    assert interval(0.0, 400)[0] == pytest.approx(0.0)
    assert 0.98 < interval(1.0, 400)[0] < 1.0


def matched(rows, answers, reference="ref"):
    return [(m["kind"], m["model"], m["date"]) for m in matched_line(rows, answers, reference)]


def right(share, items=1000):
    """Answers to `items` items, the first `share` of them right."""
    return [1.0] * round(share * items) + [0.0] * (items - round(share * items))


def test_a_matched_line_steps_down_on_models_at_least_as_good_as_the_reference():
    rows = [
        row("ref", "2023-06-01", 0.5, 10.0),
        row("better", "2024-01-01", 0.6, 5.0),
        row("frugal-but-worse", "2024-06-01", 0.3, 1.0),
        row("costlier", "2025-01-01", 0.9, 6.0),
        row("a-hair-lower", "2025-02-01", 0.9, 4.9),
        row("tied", "2025-06-01", 0.5, 2.0),
    ]
    answers = {r["model"]: right(r["score"]) for r in rows}
    # The same score from different items: matched, but not surely.
    answers["tied"] = answers["tied"][::-1]
    assert matched(rows, answers) == [
        ("step", "ref", "2023-06-01"),
        ("step", "better", "2024-01-01"),
        ("step_straddling", "tied", "2025-06-01"),
    ]


def test_a_matched_line_starts_at_the_least_energy_out_by_the_references_release():
    rows = [
        row("early-costly", "2023-01-01", 0.6, 9.0),
        row("early-frugal", "2023-02-01", 0.6, 4.0),
        row("ref", "2023-06-01", 0.5, 10.0),
        row("later", "2024-01-01", 0.6, 2.0),
    ]
    answers = {r["model"]: right(r["score"]) for r in rows}
    # The start is dated from the reference, not from the model that sets it.
    assert matched(rows, answers) == [
        ("step", "early-frugal", "2023-06-01"),
        ("step", "later", "2024-01-01"),
    ]


def test_a_matched_near_miss_is_recorded_and_does_not_move_the_line():
    rows = [
        row("early-miss", "2023-01-01", 0.5, 3.0),
        row("ref", "2023-06-01", 0.5, 10.0),
        row("later", "2024-01-01", 0.6, 5.0),
    ]
    answers = {r["model"]: right(r["score"]) for r in rows}
    answers["early-miss"] = [0.0] + right(0.5, 999)[::-1]  # 500 right against 500
    answers["early-miss"][-1] = 0.0  # and now 499
    assert matched(rows, answers) == [
        ("step", "ref", "2023-06-01"),
        ("near_miss", "early-miss", "2023-06-01"),
        ("step", "later", "2024-01-01"),
    ]


def test_the_fall_is_given_from_the_start_and_from_the_end_of_2023():
    rows = [
        row("ref", "2023-06-01", 0.5, 12.0),
        row("same-year", "2023-11-01", 0.6, 6.0),
        row("latest", "2025-01-01", 0.6, 2.0),
    ]
    got = fall(rows, {r["model"]: right(r["score"]) for r in rows}, "ref")
    assert (got["fall"], got["fall_since_2023"]) == (6.0, 3.0)
    assert (got["start"], got["reference_score"]) == ("2023-06-01", 0.5)


def test_the_paired_interval_is_about_the_items_that_differ():
    same = right(0.5)
    assert difference(same, same) == (0.0, 0.0, 0.0)
    mean, low, high = difference(right(0.6), same)
    assert mean == pytest.approx(0.1)
    assert low == pytest.approx(0.0814, abs=0.001) and high == pytest.approx(0.1186, abs=0.001)


def test_the_references_are_in_the_registry():
    assert HEADLINE in REFERENCES
    # In every run, and never with a second entry that could be taken for the first.
    assert set(REFERENCES) <= {m.id for m in load_models() if not m.retired and not m.thinking}


def test_reasoning_is_an_entry_of_its_own_and_either_can_be_a_step():
    rows = [
        row(HEADLINE, "2023-09-27", 0.5, 10.0),
        row("both", "2025-01-01", 0.5, 4.0),
        {**row("both", "2025-01-01", 1.0, 6.0), "thinking": "yes"},
        {**row("only-reasoning", "2026-01-01", 1.0, 2.0), "thinking": "yes"},
        row("only-reasoning", "2026-01-01", 0.0, 1.0),  # cheaper, and wrong without it
    ]
    half = [1.0, 0.0] * 50
    answers = {
        HEADLINE: half,
        "both": half,
        "both__thinking": [1.0] * 100,
        "only-reasoning__thinking": [1.0] * 100,
        "only-reasoning": [0.0] * 100,
    }
    line = matched_line(rows, answers, HEADLINE)
    assert [(m["model"], m.get("thinking", "")) for m in line] == [
        (HEADLINE, ""),
        ("both", ""),
        ("only-reasoning", "yes"),
    ]


def test_grouped_items_count_for_as_much_as_they_tell():
    groups = [f"g{n // 8}" for n in range(800)]
    # Every draw of a problem goes the same way: 100 independent answers, not 800.
    together = [float(n // 8 % 2) for n in range(800)]
    assert effective_items(together, groups) == pytest.approx(100, rel=0.02)
    # Half of every problem's draws are right: no worse than independent, and capped.
    apart = [float(n % 2) for n in range(800)]
    assert effective_items(apart, groups) == 800
    # All right is no evidence of independence, so only the problems count.
    assert effective_items([1.0] * 800, groups) == 100

    nothing = [0.0] * 800
    _, low, high = difference(together, nothing, groups)
    _, low_each, high_each = difference(together, nothing)
    assert high - low == pytest.approx((high_each - low_each) * 8**0.5, rel=0.01)
