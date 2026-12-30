"""Runs INSIDE THE CONTAINER: each program in a process of its own, against its tests.

Prints {id: verdict}. A program passes only if it is still going after its last
test and says so with a word it was not told, so leaving early is not passing.
"""

import json
import os
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TIMEOUT_S, WORKERS = int(sys.argv[1]), int(sys.argv[2])
# One reference solution needs more than 2 GB.
MEMORY = 4 << 30


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S + 1, TIMEOUT_S + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def judge(row):
    word = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryFile() as said:
        path = os.path.join(home, "program.py")
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(f"{row['code']}\n\n{row['test']}\n\nprint('\\n{word}')\n")
        process = subprocess.Popen(
            [sys.executable, "-I", path],
            cwd=home,
            stdin=subprocess.DEVNULL,
            stdout=said,
            stderr=subprocess.PIPE,
            preexec_fn=limits,
            start_new_session=True,
            env={"HOME": home, "PATH": os.environ["PATH"], "OPENBLAS_NUM_THREADS": "1"},
        )
        try:
            _, errors = process.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return row["id"], "timeout"
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        said.seek(max(0, said.seek(0, os.SEEK_END) - 256))
        if process.returncode == 0 and word.encode() in said.read():
            return row["id"], "passed"
    last = (errors.decode(errors="replace").strip().splitlines() or [""])[-1]
    return row["id"], "wrong" if last.startswith("AssertionError") else "failed"


with open("/job/programs.jsonl", encoding="utf-8") as jobs:
    rows = [json.loads(line) for line in jobs if line.strip()]
with ThreadPoolExecutor(WORKERS) as pool:
    print(json.dumps(dict(pool.map(judge, rows))))
