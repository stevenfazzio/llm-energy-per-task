"""The check on the label judgements: what is compared, and what comes of it."""

import json

import pytest

from llm_energy_per_task import label_review


@pytest.fixture
def review(tmp_path, monkeypatch):
    """120 messages with one other label each; Claude found that it fits on every third."""
    judged = [
        {
            "id": f"m{n}",
            "text": f"message {n}",
            "options": ["own", "other"],
            "alternatives": ["other"],
            "fits": ["own", "other"] if n % 3 == 0 else ["own"],
        }
        for n in range(120)
    ]
    for name in ("JUDGED", "CHECKED", "ACCEPTED_FILE"):
        monkeypatch.setattr(label_review, name, tmp_path / f"{name}.json")
    label_review.JUDGED.write_text(json.dumps(judged))
    monkeypatch.setattr("sys.argv", ["label_review"])
    return judged


def answer(monkeypatch, judged, differ):
    """Answer as Claude did, except on the first `differ` messages asked about."""
    replies = []
    for n, (row, _) in enumerate(label_review.sampled(judged)):
        replies.append("ab" if ("other" in row["fits"]) != (n < differ) else "a")
    monkeypatch.setattr("builtins.input", lambda _: replies.pop(0))


def test_ten_disagreements_are_allowed_and_the_labels_are_accepted(review, monkeypatch):
    answer(monkeypatch, review, differ=10)
    label_review.main()
    accepted = json.loads(label_review.ACCEPTED_FILE.read_text())
    assert accepted == {f"m{n}": ["other"] for n in range(0, 120, 3)}


def test_eleven_are_not_and_nothing_is(review, monkeypatch, capsys):
    answer(monkeypatch, review, differ=11)
    label_review.main()
    assert not label_review.ACCEPTED_FILE.exists()
    assert "disagree on 11 of 100" in capsys.readouterr().out


def test_stopping_keeps_the_answers_and_a_slip_can_be_undone(review, monkeypatch):
    replies = ["a", "zz", "b", "<", "-", "q"]
    monkeypatch.setattr("builtins.input", lambda _: replies.pop(0))
    label_review.main()
    first, second = (row["id"] for row, _ in label_review.sampled(review)[:2])
    assert json.loads(label_review.CHECKED.read_text()) == {first: ["own"], second: []}
    assert not label_review.ACCEPTED_FILE.exists()
