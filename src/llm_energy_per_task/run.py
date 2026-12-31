"""Measure one model: answer every task's items on the GPU while metering it.

Runs on the pod. One model per process, because the simplest way to hand a GPU
back clean is to exit; run_all.py is the loop over models.

    uv run python -m llm_energy_per_task.run --model Qwen/Qwen2.5-0.5B-Instruct
    uv run python -m llm_energy_per_task.run --model ... --thinking   # with its reasoning on
    uv run python -m llm_energy_per_task.run --model ... --limit 20   # a smoke test, not a result
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import fmean

from . import RESULTS
from .energy import GpuMeter, Reading
from .files import answers_file, write_json, write_jsonl
from .models import Model, load_models
from .tasks import DEFAULT, TASKS, THINKING, Task, load_items, strip_thinking

# The protocol. Changing any of these changes what the numbers mean, so they are
# written into every result.
DTYPE = "bfloat16"
# The shortest context window among the models listed; every prompt fits in it.
MAX_MODEL_LEN = 2048
# How many items the engine works on at once, and how many tokens it takes per
# step. Left unset, vLLM picks both from the card's memory; these are what it
# picks for a 48 GB card, set here so a different card cannot change them.
MAX_NUM_SEQS = 256
MAX_NUM_BATCHED_TOKENS = 8192
# The share of the card's memory the engine may use, which decides how many long
# answers fit in it at once. This is what the first run had, by vLLM's default
# then. Since 0.36 the default is all of it, sized as it goes, which would leave
# a little more room for answers and none for anything it did not foresee.
GPU_MEMORY_UTILIZATION = 0.92
# A tiny model clears a task in a second or two, too short to meter. The batch
# is repeated until the window is at least this long.
MIN_WINDOW_S = 30.0
# Let the card settle after warm-up before reading its idle draw.
SETTLE_S = 2.0
IDLE_S = 5.0
WARMUP_ITEMS = 16
# Reasoning is switched off wherever a template has the switch; templates
# without one ignore it. A model that can reason is measured a second time with
# it on, as an entry of its own. Reasoning is long, so that entry has a longer
# context and a higher cap, the same for every task and model.
THINKING_MODEL_LEN = 8192
THINKING_MAX_TOKENS = 4096


def timed_passes(
    generate: Callable[[], list],
    meter: GpuMeter,
    min_window_s: float,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list, int, Reading]:
    """Run the batch under the meter, repeating it until the window is long enough.

    Returns the first pass's outputs, the number of passes, and the reading over
    all of them.
    """
    meter.start()
    try:
        began = clock()
        first = generate()
        passes = 1
        while clock() - began < min_window_s:
            generate()
            passes += 1
    except BaseException:
        meter.stop()
        raise
    return first, passes, meter.stop()


def answer_row(task: Task, item: dict, output: str, **measured) -> dict:
    """One answer as it is stored: the raw text, its scores, and what was measured.

    The scores are worked out from the raw text alone, which is what lets
    rescore.py redo them later without a GPU.
    """
    answer_text = strip_thinking(output)
    return {
        "id": item["id"],
        "output": output,
        # None for an answer that has to be run to be scored; see score_code.py.
        "score": task.score(item, answer_text) if task.score else None,
        **{metric: scorer(item, answer_text) for metric, scorer in task.also.items()},
        **measured,
    }


def task_scores(task: Task, rows: list[dict]) -> dict:
    """A task's scores over its answers, as the head of its entry in a run file."""
    scores = [row["score"] for row in rows]
    return {
        "metric": task.metric,
        "score": None if None in scores else fmean(scores),
        "also": {metric: fmean(row[metric] for row in rows) for metric in task.also},
    }


def reopened(prompt_end: str, output: str) -> str:
    """The output with its reasoning marked, where the prompt opened the block.

    Some templates end the prompt with <think>, so the model's own text closes a
    block it never opened. Stored that way, a cut-off reply would look like an answer.
    """
    return f"<think>{output}" if prompt_end.rstrip().endswith("<think>") else output


@dataclass
class Engine:
    """A loaded model, asked the way every measurement asks."""

    llm: object
    thinking: bool
    # Used in place of the model's own template, when that one needs mending.
    template: str | None = None

    def answer(self, prompts: list[str], max_tokens: int) -> list:
        from vllm import SamplingParams

        # Gemma marks its reasoning with special tokens, which are dropped unless kept.
        keep = {"skip_special_tokens": False} if self.thinking else {}
        mended = {"chat_template": self.template} if self.template else {}
        return self.llm.chat(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            SamplingParams(temperature=0.0, max_tokens=max_tokens, **keep),
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": self.thinking},
            **mended,
        )

    def text(self, result) -> str:
        """The reply to one prompt, as it is stored."""
        output = result.outputs[0].text
        if not self.thinking:
            return output
        end = self.llm.get_tokenizer().decode(
            result.prompt_token_ids[-8:], skip_special_tokens=False
        )
        return reopened(end, output)

    def preemptions(self) -> int:
        """How many half-finished answers have been pushed out of memory so far.

        The engine starts them again from the beginning, which costs energy.
        """
        return sum(
            int(metric.value)
            for metric in self.llm.get_metrics()
            if metric.name == "vllm:num_preemptions"
        )


def load_engine(model: Model, thinking: bool = False) -> Engine:
    """Start the engine as every measurement uses it."""
    from vllm import LLM

    overrides = {"hf_overrides": model.hf_overrides} if model.hf_overrides else {}
    llm = LLM(
        model=model.id,
        revision=model.revision,
        dtype=DTYPE,
        max_model_len=THINKING_MODEL_LEN if thinking else MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        # On by default, and it would make every repeated pass nearly free.
        enable_prefix_caching=False,
        trust_remote_code=model.trust_remote_code,
        seed=0,
        # Off by default offline; the count of preemptions comes from them.
        disable_log_stats=False,
        **overrides,
    )

    template = None
    if model.add_bos:
        template = "{{ bos_token }}" + llm.get_tokenizer().chat_template
    return Engine(llm, thinking, template)


def measure(
    model: Model,
    task_names: list[str],
    limit: int | None,
    min_window_s: float,
    thinking: bool = False,
) -> tuple[dict, dict[str, list[dict]]]:
    import torch
    import vllm

    meter = GpuMeter()

    loading = time.perf_counter()
    engine = load_engine(model, thinking)
    load_seconds = time.perf_counter() - loading

    batches = {}
    for name in task_names:
        items = load_items(name)[:limit]
        batches[name] = (items, [TASKS[name].prompt(item) for item in items])

    caps = {
        name: THINKING_MAX_TOKENS if thinking else TASKS[name].max_tokens for name in task_names
    }
    for name, (_, prompts) in batches.items():
        engine.answer(prompts[:WARMUP_ITEMS], caps[name])
    time.sleep(SETTLE_S)
    idle_watts = meter.idle_watts(IDLE_S)

    measured, outputs = {}, {}
    for name, (items, prompts) in batches.items():
        task = TASKS[name]
        preempted = engine.preemptions()
        results, passes, reading = timed_passes(
            lambda prompts=prompts, cap=caps[name]: engine.answer(prompts, cap),
            meter,
            min_window_s,
        )
        preempted = engine.preemptions() - preempted

        rows = []
        for item, result in zip(items, results, strict=True):
            completion = result.outputs[0]
            rows.append(
                answer_row(
                    task,
                    item,
                    engine.text(result),
                    prompt_tokens=len(result.prompt_token_ids),
                    output_tokens=len(completion.token_ids),
                    finish_reason=completion.finish_reason,
                )
            )
        outputs[name] = rows
        measured[name] = {
            **task_scores(task, rows),
            "items": len(rows),
            "max_tokens": caps[name],
            "joules_per_item": reading.joules / (passes * len(rows)),
            "energy_source": reading.source,
            "passes": passes,
            "window_seconds": reading.seconds,
            "counter_joules": reading.counter_joules,
            "sampled_joules": reading.sampled_joules,
            "mean_watts": reading.mean_watts,
            "peak_watts": reading.peak_watts,
            "prompt_tokens_per_item": fmean(row["prompt_tokens"] for row in rows),
            "output_tokens_per_item": fmean(row["output_tokens"] for row in rows),
            "truncated": fmean(row["finish_reason"] == "length" for row in rows),
            # Answers started again for want of memory, whose energy is counted too.
            "preemptions_per_item": preempted / (passes * len(rows)),
            # Should be zero with prefix caching off; recorded so a nonzero value is seen.
            "cached_prompt_tokens": sum(result.num_cached_tokens or 0 for result in results),
        }
        scored = measured[name]["score"]
        print(
            f"  {name}: {task.metric} {'not scored yet' if scored is None else f'{scored:.3f}'}, "
            f"{measured[name]['joules_per_item']:.3f} J/item "
            f"({passes} passes, {reading.seconds:.0f} s, {reading.mean_watts:.0f} W)",
            flush=True,
        )

    record = {
        "model": model.id,
        "revision": model.revision,
        "released": model.released,
        "params": model.params,
        "thinking": thinking,
        "measured": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {
            **meter.describe(),
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "dtype": DTYPE,
            "max_model_len": THINKING_MODEL_LEN if thinking else MAX_MODEL_LEN,
            "max_num_seqs": MAX_NUM_SEQS,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "prefix_caching": False,
            "min_window_s": min_window_s,
            **({"hf_overrides": model.hf_overrides} if model.hf_overrides else {}),
            **({"add_bos": True} if model.add_bos else {}),
        },
        "load_seconds": load_seconds,
        "idle_watts": idle_watts,
        "tasks": measured,
    }
    return record, outputs


def results_root(limit: int | None):
    """Smoke runs go somewhere they cannot be mistaken for measurements."""
    return RESULTS / "smoke" if limit else RESULTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a model id from models.toml")
    parser.add_argument("--tasks", help="comma-separated task names")
    parser.add_argument("--thinking", action="store_true", help="with the model's reasoning on")
    parser.add_argument("--limit", type=int, help="use only the first N items (smoke test)")
    parser.add_argument("--min-window", type=float, default=MIN_WINDOW_S)
    args = parser.parse_args()

    model = next((m for m in load_models() if m.id == args.model), None)
    if model is None:
        parser.error(f"{args.model} is not in models.toml")
    if args.thinking != (model.thinking == "always") and model.thinking != "switch":
        parser.error(f"{args.model}: reasoning is {model.thinking or 'not something it does'}")
    defaults = THINKING if args.thinking else DEFAULT
    task_names = args.tasks.split(",") if args.tasks else list(defaults)
    for name in task_names:
        if name not in TASKS:
            parser.error(f"unknown task {name!r}; choose from {list(TASKS)}")

    mode = ", reasoning on" if args.thinking else ""
    print(f"{model.id} ({model.released}){mode}", flush=True)
    record, outputs = measure(model, task_names, args.limit, args.min_window, args.thinking)

    # Raw answers first: the run file is what marks a model as done, so it must
    # never exist without the answers it was scored from.
    root = results_root(args.limit)
    entry = model.entry(args.thinking)
    for name, rows in outputs.items():
        write_jsonl(answers_file(root, entry, name), rows)
    write_json(root / "runs" / f"{entry}.json", record)


if __name__ == "__main__":
    main()
