"""Score the coding answers, by running them against their tests.

The answers are programs written by models, which nobody has read, so they run
in a container that has no network, no files of this machine's but a read-only
copy of the job, and limits on memory, processes and time. Needs Docker, which
the pod does not have: this is done afterwards, on the stored answers.

    uv run python -m llm_energy_per_task.score_code           # every answer not yet scored
    uv run python -m llm_energy_per_task.score_code --check   # the reference solutions
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from . import RESULTS, ROOT, TASK_DATA
from .files import answers_file, read_jsonl, write_json, write_jsonl
from .run import task_scores
from .tasks import TASKS, load_items, strip_thinking
from .tasks.code import program

IMAGE = "llm-energy-per-task-sandbox"
SANDBOX = ROOT / "sandbox"
# Generous: the slowest reference solution takes a small part of it.
TIMEOUT_S = 20
WORKERS = 6


def build() -> None:
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(SANDBOX)], check=True)


def verdicts(programs: dict[str, str]) -> dict[str, str]:
    """What became of each item's program: "passed", "failed", "timeout", ..."""
    tests = {row["id"]: row["test"] for row in read_jsonl(TASK_DATA / "code_tests.jsonl.gz")}
    with tempfile.TemporaryDirectory() as job:
        rows = [{"id": i, "code": code, "test": tests[i]} for i, code in programs.items()]
        write_jsonl(Path(job) / "programs.jsonl", rows)
        Path(job).chmod(0o755)  # the container's user is not this one
        done = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL"]
            + ["--security-opt", "no-new-privileges", "--user", "65534:65534"]
            + ["--memory", "6g", "--memory-swap", "6g", "--cpus", str(WORKERS)]
            + ["--pids-limit", "512", "--tmpfs", "/tmp:rw,size=512m,mode=1777"]
            + ["-v", f"{job}:/job:ro", IMAGE, str(TIMEOUT_S), str(WORKERS)],
            capture_output=True,
            text=True,
        )
    if done.returncode:
        raise RuntimeError(f"the sandbox stopped with {done.returncode}: {done.stderr[-2000:]}")
    found = json.loads(done.stdout)
    if found.keys() != programs.keys():
        raise RuntimeError(f"the sandbox judged {len(found)} of {len(programs)} programs")
    return found


def score_run(root: Path, path: Path) -> float | None:
    """Score one run's coding answers. None if it has none, or they are scored."""
    run = json.loads(path.read_text())
    if run["tasks"].get("code", {}).get("score", 0) is not None:
        return None
    items = {item["id"]: item for item in load_items("code")}
    answers = answers_file(root, path.stem, "code")
    rows = read_jsonl(answers)
    found = verdicts(
        {row["id"]: program(items[row["id"]], strip_thinking(row["output"])) for row in rows}
    )
    for row in rows:
        row["verdict"] = found[row["id"]]
        row["score"] = float(row["verdict"] == "passed")
    run["tasks"]["code"].update(task_scores(TASKS["code"], rows))
    # Answers first, as everywhere: a run file never claims what they do not show.
    write_jsonl(answers, rows)
    write_json(path, run)
    return run["tasks"]["code"]["score"]


def check() -> None:
    """Every reference solution has to pass, and a function that does nothing to fail."""
    items = {item["id"]: item for item in load_items("code")}
    known = {row["id"]: row["solution"] for row in read_jsonl(TASK_DATA / "code_tests.jsonl.gz")}
    right = verdicts({i: program(items[i], f"```python\n{code}\n```") for i, code in known.items()})
    wrong = verdicts(
        {i: f"def {item['function']}(*a, **k):\n    return None\n" for i, item in items.items()}
    )
    print("reference solutions:", dict(Counter(right.values())))
    print("functions that return nothing:", dict(Counter(wrong.values())))
    bad = [i for i, verdict in right.items() if verdict != "passed"]
    lax = [i for i, verdict in wrong.items() if verdict == "passed"]
    if bad or lax:
        raise SystemExit(f"references that do not pass: {bad}; tests that pass nothing: {lax}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the reference solutions")
    parser.add_argument("--results", type=Path, default=RESULTS, help="which results to score")
    args = parser.parse_args()
    build()
    if args.check:
        check()
        return
    for path in sorted((args.results / "runs").glob("*.json")):
        score = score_run(args.results, path)
        if score is not None:
            print(f"{path.stem:50s} {score:.3f}", flush=True)


if __name__ == "__main__":
    main()
