"""The measuring path end to end, with the engine and the GPU faked.

This cannot say whether vLLM or NVML behave as assumed -- only a pod can -- but
it does run every line between them, so a typo is found here and not on rented
hardware.
"""

import json
import sys
import types
from dataclasses import replace

import pytest
from fakes import FakeNvml

from llm_energy_per_task import TASK_DATA, calibrate, run
from llm_energy_per_task.energy import GpuMeter
from llm_energy_per_task.files import answers_file, read_jsonl
from llm_energy_per_task.models import Model

pytestmark = pytest.mark.skipif(
    not (TASK_DATA / "manifest.json").exists(), reason="tasks not prepared"
)

MODEL = Model(
    id="example/tiny-1B-instruct",
    released="2025-01-01",
    params=1_000_000_000,
    revision="abc123",
    gated=False,
    chat_template=True,
    license="apache-2.0",
)


class FakeLLM:
    """Answers every prompt the same way, and remembers how it was configured."""

    engine_args: dict = {}
    calls: list = []
    params: list = []
    templates: set = set()
    # What the prompt ends with, which some templates use to open the reasoning.
    prompt_end = "assistant\n"
    text = "<think>hm</think>card_arrival"

    def __init__(self, **engine_args):
        FakeLLM.engine_args = engine_args
        FakeLLM.calls = []
        FakeLLM.params = []
        FakeLLM.templates = set()

    def get_metrics(self):
        # One answer pushed out of memory every batch, among counters that are not that.
        count = types.SimpleNamespace(name="vllm:num_preemptions", value=len(FakeLLM.calls))
        return [types.SimpleNamespace(name="vllm:prompt_tokens", value=999), count]

    def get_tokenizer(self):
        return types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens: self.prompt_end, chat_template="its own"
        )

    def chat(self, conversations, params, use_tqdm, chat_template_kwargs, chat_template=None):
        FakeLLM.templates.add(chat_template)
        FakeLLM.params.append(params)
        FakeLLM.calls.append((len(conversations), params.max_tokens, chat_template_kwargs))
        completion = types.SimpleNamespace(
            text=self.text, token_ids=[1, 2, 3], finish_reason="stop"
        )
        return [
            types.SimpleNamespace(
                prompt_token_ids=list(range(len(c[0]["content"]) // 4)),
                outputs=[completion],
                num_cached_tokens=0,
            )
            for c in conversations
        ]


@pytest.fixture
def fake_gpu(monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kwargs: types.SimpleNamespace(**kwargs)
    vllm.__version__ = "0.0-fake"
    torch = types.ModuleType("torch")
    torch.__version__ = "0.0-fake"
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(run, "GpuMeter", lambda: GpuMeter(nvml=FakeNvml(), interval=0.01))
    monkeypatch.setattr(run, "SETTLE_S", 0.0)
    monkeypatch.setattr(run, "IDLE_S", 0.05)


def test_measure_builds_a_complete_record(fake_gpu):
    record, outputs = run.measure(MODEL, list(run.DEFAULT), limit=8, min_window_s=0.05)

    assert FakeLLM.engine_args["enable_prefix_caching"] is False
    assert FakeLLM.engine_args["revision"] == "abc123"
    # The batch limits are set, not left to the engine, and the record says what they were.
    for limit in ("max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization"):
        assert FakeLLM.engine_args[limit] == record["environment"][limit] > 0
    assert all(kwargs == {"enable_thinking": False} for _, _, kwargs in FakeLLM.calls)

    json.dumps(record)  # everything in it must be writable
    assert record["idle_watts"] == pytest.approx(200, rel=0.05)
    assert record["environment"]["gpu"] == "Fake L40S"
    assert record["thinking"] is False
    assert set(record["tasks"]) == set(run.DEFAULT) == set(outputs)

    for name, task in record["tasks"].items():
        assert task["items"] == len(outputs[name]) == 8
        assert task["passes"] >= 1
        # Energy is spread over every pass, not just the one that was scored.
        expected = task["counter_joules"] / (task["passes"] * 8)
        assert task["joules_per_item"] == pytest.approx(expected)
        assert task["energy_source"] == "counter"
        assert task["output_tokens_per_item"] == 3
        assert task["cached_prompt_tokens"] == 0
        assert task["preemptions_per_item"] == pytest.approx(1 / 8)
        if name == "code":  # programs are not run where they are measured
            assert task["score"] is None
            assert all(row["score"] is None for row in outputs[name])
        else:
            assert 0.0 <= task["score"] <= 1.0

    # The reasoning block is stripped before scoring but kept in the raw output.
    labelled = {row["id"]: row for row in outputs["intent"]}
    assert all(row["output"].startswith("<think>") for row in labelled.values())
    # A task's other scores are kept per answer and averaged, like the score itself.
    assert record["tasks"]["extraction"]["also"] == {"token_f1": 0.0}
    assert all("token_f1" in row for row in outputs["extraction"])
    # The fake's answer is a bare label, which both of intent's scores read the same way.
    intent = record["tasks"]["intent"]
    assert intent["metric"] == "names_intent"
    assert intent["also"] == {"first_line": intent["score"], "original_label": intent["score"]}
    assert record["tasks"]["toolcall"]["score"] == 0.0


def test_a_setting_the_engine_misreads_is_handed_over_and_recorded(fake_gpu):
    record, _ = run.measure(MODEL, ["toolcall"], limit=2, min_window_s=0.05)
    assert "hf_overrides" not in FakeLLM.engine_args
    assert "hf_overrides" not in record["environment"]

    misread = replace(MODEL, hf_overrides={"rotary_dim": 64})
    record, _ = run.measure(misread, ["toolcall"], limit=2, min_window_s=0.05)
    assert FakeLLM.engine_args["hf_overrides"] == {"rotary_dim": 64}
    assert record["environment"]["hf_overrides"] == {"rotary_dim": 64}


def test_a_template_without_the_start_token_gets_it_and_the_record_says_so(fake_gpu):
    record, _ = run.measure(MODEL, ["toolcall"], limit=2, min_window_s=0.05)
    assert FakeLLM.templates == {None}
    assert "add_bos" not in record["environment"]

    record, _ = run.measure(replace(MODEL, add_bos=True), ["toolcall"], limit=2, min_window_s=0.05)
    assert FakeLLM.templates == {"{{ bos_token }}its own"}
    assert record["environment"]["add_bos"] is True


def test_reasoning_has_its_own_limits_and_keeps_the_marks_it_is_known_by(fake_gpu, monkeypatch):
    # A template that opens the block itself, and a reply cut off inside it that
    # happens to have a number in it. Unmarked, it would pass for an answer.
    monkeypatch.setattr(FakeLLM, "prompt_end", "assistant\n<think>\n")
    monkeypatch.setattr(FakeLLM, "text", "so far that makes 12")
    record, outputs = run.measure(
        MODEL, list(run.THINKING), limit=4, min_window_s=0.05, thinking=True
    )

    assert record["thinking"] is True
    assert set(outputs) == {"maths", "code"}
    assert FakeLLM.engine_args["max_model_len"] == run.THINKING_MODEL_LEN
    assert record["environment"]["max_model_len"] == run.THINKING_MODEL_LEN
    assert all(kwargs == {"enable_thinking": True} for _, _, kwargs in FakeLLM.calls)
    assert all(cap == run.THINKING_MAX_TOKENS for _, cap, _ in FakeLLM.calls)
    assert all(params.skip_special_tokens is False for params in FakeLLM.params)
    assert all(row["output"] == "<think>so far that makes 12" for row in outputs["maths"])
    assert record["tasks"]["maths"]["score"] == 0.0


def test_a_model_is_only_measured_in_a_mode_it_has(fake_gpu, monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    argv = ["run", "--model", MODEL.id, "--limit", "2", "--min-window", "0.01", "--tasks", "maths"]
    written = tmp_path / "smoke" / "runs"
    for how, off, on in ((None, True, False), ("switch", True, True), ("always", False, True)):
        monkeypatch.setattr(run, "load_models", lambda how=how: [replace(MODEL, thinking=how)])
        for flags, allowed in (([], off), (["--thinking"], on)):
            monkeypatch.setattr(sys, "argv", [*argv, *flags])
            if allowed:
                run.main()
            else:
                with pytest.raises(SystemExit):
                    run.main()
    assert {path.stem for path in written.glob("*.json")} == {
        MODEL.slug,
        f"{MODEL.slug}__thinking",
    }


def test_a_smoke_run_writes_outside_the_real_results(fake_gpu, monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "load_models", lambda: [MODEL])
    monkeypatch.setattr(
        sys, "argv", ["run", "--model", MODEL.id, "--limit", "4", "--min-window", "0.05"]
    )
    run.main()

    written = json.loads((tmp_path / "smoke" / "runs" / f"{MODEL.slug}.json").read_text())
    assert written["model"] == MODEL.id
    for name in run.DEFAULT:
        assert len(read_jsonl(answers_file(tmp_path / "smoke", MODEL.slug, name))) == 4
    assert not (tmp_path / "runs").exists()


def test_calibration_traces_the_card_empty_then_quiet_after_the_usual_warm_up(
    fake_gpu, monkeypatch
):
    monkeypatch.setattr(calibrate, "GpuMeter", lambda: GpuMeter(nvml=FakeNvml(), interval=0.01))
    record = calibrate.calibrate(MODEL, empty_s=0.1, quiet_s=0.2)

    json.dumps(record)
    # The engine is the one every measurement uses, and so is the warm-up before the quiet.
    assert FakeLLM.engine_args["max_num_seqs"] == run.MAX_NUM_SEQS
    warm_ups = [(run.WARMUP_ITEMS, run.TASKS[name].max_tokens) for name in run.DEFAULT]
    assert [(asked, cap) for asked, cap, _ in FakeLLM.calls] == warm_ups
    for key in ("empty_watts", "loaded_watts", "idle_watts_as_recorded"):
        assert record[key] == pytest.approx(200, rel=0.05), key
    assert record["empty_trace"][-1][0] >= 0.1
    assert record["loaded_trace"][-1][0] >= 0.2


def test_mean_watts_prefers_the_counter_and_falls_back_to_the_samples():
    rows = [(0.0, 100.0, 0.0), (1.0, 100.0, 150.0), (2.0, 100.0, 300.0)]
    assert calibrate.mean_watts(rows, 0, 2) == 150
    assert calibrate.mean_watts([(at, watts, None) for at, watts, _ in rows], 0, 2) == 100
    assert calibrate.mean_watts(rows, 5, 9) is None  # nothing was read in that stretch
