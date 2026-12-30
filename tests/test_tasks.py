import json

from llm_energy_per_task.tasks import (
    code,
    extraction,
    intent,
    maths,
    strip_thinking,
    toolcall,
    toolchoice,
)


def test_strip_thinking_removes_closed_and_unclosed_blocks():
    assert strip_thinking("<think>hmm</think>\ncard_arrival") == "card_arrival"
    assert strip_thinking("<think>never finished") == ""
    assert strip_thinking("no reasoning here") == "no reasoning here"
    # Gemma's way of marking it.
    assert strip_thinking("<|channel>thought\nhm\n<channel|>Answer: 4") == "Answer: 4"
    assert strip_thinking("<|channel>thought\nnever finished 12") == ""


def test_intent_credits_the_right_label_however_it_is_wrapped():
    item = {"label": "card_arrival"}
    for answer in [
        "card_arrival",
        " Card Arrival.",
        "`card_arrival`",
        "Intent: card-arrival\nbecause",
        'The intent of the customer message is "card_arrival".',
        "Sure! Based on the message you provided, the intent is:\n\ncard_arrival",
    ]:
        assert intent.score(item, answer) == 1.0, answer
    for answer in [
        "card_delivery_estimate",
        "",
        # Two names are a hedge and not a classification, whichever comes first.
        "card_arrival\ncard_delivery_estimate",
        # The label's words used as ordinary words name nothing.
        "Your card arrival is expected within five working days.",
        # Nor does a made-up name that happens to contain the label.
        "Intent: new_card_arrival_date",
    ]:
        assert intent.score(item, answer) == 0.0, answer


def test_intent_keeps_the_stricter_first_line_match_beside_the_score():
    strict = intent.TASK.also["first_line"]
    item = {"label": "card_arrival"}
    assert strict(item, " Card Arrival.") == 1.0
    assert strict(item, "Intent: card-arrival\nbecause") == 1.0
    assert strict(item, 'The intent is "card_arrival".') == 0.0
    # It credits the first of several names, which the score does not.
    assert strict(item, "card_arrival\ncard_delivery_estimate") == 1.0


def test_intent_matches_the_datasets_irregular_labels():
    assert intent.score({"label": "Refund_not_showing_up"}, "refund_not_showing_up") == 1.0
    assert intent.score({"label": "reverted_card_payment?"}, "reverted_card_payment") == 1.0
    assert intent.score({"label": "reverted_card_payment?"}, "reverted_card_payment?") == 1.0


def test_extraction_credits_a_reference_wherever_it_appears_in_the_reply():
    item = {"answers": ["Denver Broncos", "the Broncos"]}
    for answer in [
        "The Denver Broncos.",
        "The AFC champion Denver Broncos won Super Bowl 50.",
        "It was the Broncos, according to the passage.",
    ]:
        assert extraction.score(item, answer) == 1.0, answer
    assert extraction.score(item, "Carolina Panthers") == 0.0
    assert extraction.score(item, "") == 0.0
    # The words have to be the reference's own, whole, in order and unbroken.
    one = {"answers": ["Denver Broncos"]}
    for answer in ["Denver, home of the Broncos' rivals", "Broncos Denver", "Denver"]:
        assert extraction.score(one, answer) == 0.0, answer
    assert extraction.score({"answers": ["8000"]}, "It holds 18000 CDs") == 0.0
    assert extraction.score({"answers": ["8000"]}, "It holds 8,000 CDs") == 1.0


def test_extraction_keeps_squads_f1_beside_the_score():
    item = {"answers": ["Denver Broncos", "the Broncos"]}
    f1 = extraction.TASK.also["token_f1"]
    assert f1(item, "The Denver Broncos.") == 1.0
    assert f1(item, "Carolina Panthers") == 0.0
    # Two right tokens among four, against a two-token reference: P 0.5, R 1.0.
    assert abs(f1(item, "Denver Broncos won it") - 2 / 3) < 1e-9
    assert f1(item, "") == 0.0


FUNCTION = {"name": "calculate_triangle_area", "parameters": {}}
ITEM = {"function": FUNCTION, "expected": {"base": [10], "height": [5], "unit": ["units", ""]}}


def call(arguments, name="calculate_triangle_area"):
    import json

    return json.dumps({"name": name, "arguments": arguments})


def test_toolcall_accepts_a_right_call_however_it_is_wrapped():
    assert toolcall.score(ITEM, call({"base": 10, "height": 5})) == 1.0
    assert toolcall.score(ITEM, call({"base": 10.0, "height": 5, "unit": "Units"})) == 1.0
    fenced = "```json\n" + call({"base": 10, "height": 5}) + "\n```"
    assert toolcall.score(ITEM, "Here you go:\n" + fenced) == 1.0
    encoded = (
        '{"name": "calculate_triangle_area", "arguments": "{\\"base\\": 10, \\"height\\": 5}"}'
    )
    assert toolcall.score(ITEM, encoded) == 1.0


def test_toolcall_rejects_wrong_calls():
    assert toolcall.score(ITEM, call({"base": 10})) == 0.0  # height is required
    assert toolcall.score(ITEM, call({"base": 10, "height": 6})) == 0.0
    assert (
        toolcall.score(ITEM, call({"base": "10", "height": 5})) == 0.0
    )  # a string is not a number
    assert toolcall.score(ITEM, call({"base": 10, "height": 5, "colour": "red"})) == 0.0
    assert toolcall.score(ITEM, call({"base": 10, "height": 5}, name="area")) == 0.0
    assert toolcall.score(ITEM, "I would call calculate_triangle_area(10, 5)") == 0.0


def test_toolcall_keeps_true_apart_from_one():
    item = {"function": {"name": "f"}, "expected": {"flag": [True]}}
    assert toolcall.score(item, '{"name": "f", "arguments": {"flag": true}}') == 1.0
    assert toolcall.score(item, '{"name": "f", "arguments": {"flag": 1}}') == 0.0


def test_toolcall_checks_dict_arguments_key_by_key():
    item = {
        "function": {"name": "f"},
        "expected": {"where": [{"city": ["Paris"], "zip": ["", 75001]}]},
    }
    assert toolcall.score(item, '{"name": "f", "arguments": {"where": {"city": "paris"}}}') == 1.0
    assert toolcall.score(item, '{"name": "f", "arguments": {"where": {"city": "Lyon"}}}') == 0.0


def test_toolcall_checks_a_list_of_dicts_element_by_element():
    conditions = [{"field": ["age"], "value": ["25"]}, {"field": ["job"], "value": ["engineer"]}]
    item = {"function": {"name": "f"}, "expected": {"conditions": [conditions]}}

    def answer(*pairs):
        import json

        rows = [{"field": field, "value": value} for field, value in pairs]
        return json.dumps({"name": "f", "arguments": {"conditions": rows}})

    assert toolcall.score(item, answer(("age", "25"), ("job", "Engineer"))) == 1.0
    assert toolcall.score(item, answer(("age", "25"))) == 0.0
    assert toolcall.score(item, answer(("age", "30"), ("job", "engineer"))) == 0.0


def test_intent_accepts_a_second_label_only_where_a_review_found_one(monkeypatch):
    monkeypatch.setattr(intent, "_also_accepted", lambda: {"a": ["card_delivery_estimate"]})
    reviewed, other = ({"id": i, "label": "card_arrival"} for i in ("a", "b"))
    assert intent.score(reviewed, "card_delivery_estimate") == 1.0
    assert intent.score(reviewed, "card_arrival") == 1.0
    assert intent.score(other, "card_delivery_estimate") == 0.0
    # Naming both is still a hedge, and the old score is kept beside the new one.
    assert intent.score(reviewed, "card_arrival or card_delivery_estimate") == 0.0
    assert intent.TASK.also["original_label"](reviewed, "card_delivery_estimate") == 0.0


def test_maths_reads_the_answer_line_and_falls_back_on_the_last_number():
    item = {"answer": 1234}
    for answer in [
        "First 1000, then 234 more.\nAnswer: 1234",
        "**Answer:** $1,234.00.",
        "Answer: 1000 + 234 = 1234 dollars",
        "The answer is 1234 rolls in 5 bags.",
        "So she has \\boxed{1234}",
        "1000 plus 234 is 1234.",
        "Answer: 7\nThat was wrong.\nAnswer: 1234",
    ]:
        assert maths.score(item, answer) == 1.0, answer
    for answer in ["", "no idea", "Answer: 123", "Answer: 1234.5", "Answer: -1234", "1234 or 7"]:
        assert maths.score(item, answer) == 0.0, answer
    assert maths.as_asked(item, "1000 plus 234 is 1234.") == 0.0


def test_maths_works_out_whole_answers_or_none():
    assert maths.work_out("(a*b-c)/d", {"a": 5, "b": 12, "c": 20, "d": 4}) == 10
    assert maths.work_out("(a*b-c)/d", {"a": 5, "b": 12, "c": 21, "d": 4}) is None
    # Whole in the end and not on the way: half a box was paid for.
    assert maths.work_out("a/2*c", {"a": 3, "c": 2}) is None
    assert maths.work_out("a-c", {"a": 3, "c": 5}) is None
    assert maths.template("two_trains-3") == "two_trains"


def test_toolchoice_wants_the_right_function_and_the_right_arguments():
    functions = [{"name": "add"}, {"name": "take"}]
    item = {"functions": functions, "name": "take", "expected": {"n": [2]}, "request": "take 2"}

    def call(name, n):
        return json.dumps({"name": name, "arguments": {"n": n}})

    assert toolchoice.score(item, call("take", 2)) == 1.0
    assert toolchoice.score(item, call("take", 3)) == 0.0
    assert toolchoice.score(item, call("add", 2)) == 0.0
    assert toolchoice.right_function(item, call("take", 3)) == 1.0
    assert toolchoice.score(item, "take two") == 0.0


def test_code_finds_the_program_in_a_reply():
    item = {"function": "area", "before": "import math\n"}
    wanted = "def area(r):\n    return math.pi * r * r\n"
    for reply in [
        f"Sure:\n```python\n{wanted}```\nThis uses pi.",
        f"```\nprint('usage')\n```\n```py\n{wanted}```",
        f"```python\n{wanted}",  # cut off before the block was closed
        wanted,
    ]:
        assert code.program(item, reply).strip() == f"import math\n\n{wanted}".strip(), reply
    # An answer that never defines it still goes to the tests, which it fails.
    assert "42" in code.program(item, "```python\n42\n```")
