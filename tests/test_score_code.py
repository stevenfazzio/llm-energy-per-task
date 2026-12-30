"""Coding answers are scored after the run, by programs run in a container."""

import json
import shutil
import subprocess

import pytest

from llm_energy_per_task import TASK_DATA, score_code
from llm_energy_per_task.files import answers_file, read_jsonl, write_json, write_jsonl
from llm_energy_per_task.tasks import load_items

pytestmark = pytest.mark.skipif(
    not (TASK_DATA / "code_tests.jsonl.gz").exists(), reason="tasks not prepared"
)


def docker_works() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def test_verdicts_become_scores_once(tmp_path, monkeypatch):
    items = load_items("code")[:3]
    rows = [{"id": i["id"], "output": "x", "score": None, "output_tokens": 5} for i in items]
    write_jsonl(answers_file(tmp_path, "example__m", "code"), rows)
    path = tmp_path / "runs" / "example__m.json"
    task = {"metric": "passes_all_tests", "score": None, "also": {}, "joules_per_item": 2.0}
    write_json(path, {"model": "example/m", "tasks": {"code": task}})
    said = dict(zip((i["id"] for i in items), ("passed", "wrong", "timeout"), strict=True))
    monkeypatch.setattr(score_code, "verdicts", lambda programs: said)

    assert score_code.score_run(tmp_path, path) == pytest.approx(1 / 3)
    stored = read_jsonl(answers_file(tmp_path, "example__m", "code"))
    assert [row["score"] for row in stored] == [1.0, 0.0, 0.0]
    assert [row["verdict"] for row in stored] == list(said.values())
    entry = json.loads(path.read_text())["tasks"]["code"]
    assert entry["score"] == pytest.approx(1 / 3) and entry["joules_per_item"] == 2.0
    assert score_code.score_run(tmp_path, path) is None  # scored, so left alone


@pytest.mark.skipif(not docker_works(), reason="Docker is not running")
def test_the_sandbox_keeps_a_program_in(monkeypatch, tmp_path):
    score_code.build()
    tests = tmp_path / "code_tests.jsonl.gz"
    programs = {
        "right": "def f(): return 1",
        "wrong": "def f(): return 2",
        "leaves early": "import os\nos._exit(0)",
        "says it passed": "import sys\nprint('passed')\nsys.exit(0)",
        "hangs": "while True: pass",
        "eats memory": "f = lambda: 1\nx = [0] * 10**10",
        "calls out": "import socket\nsocket.create_connection(('1.1.1.1', 53), 2)\nf = lambda: 1",
        "writes": "open('/judge.py', 'a')\nf = lambda: 1",
        "reads the job": "open('/job/programs.jsonl', 'a')\nf = lambda: 1",
    }
    write_jsonl(tests, [{"id": i, "test": "assert f() == 1"} for i in programs])
    monkeypatch.setattr(score_code, "TASK_DATA", tmp_path)
    monkeypatch.setattr(score_code, "TIMEOUT_S", 3)
    found = score_code.verdicts(programs)
    assert found.pop("right") == "passed"
    assert found.pop("wrong") == "wrong"
    assert found.pop("hangs") in ("timeout", "failed")  # whichever limit is reached first
    assert set(found.values()) == {"failed"}, found
