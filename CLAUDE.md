# llm-energy-per-task

Measures the GPU energy open-weight LLMs need per task, to chart the least
energy that reaches a fixed score over time. The README has the method and its
caveats; this file has what a session needs that the README does not.

The question, in Steven's words: are models getting more energy efficient at
doing the same tasks at the same level of quality? Quality is held fixed and
energy is what moves. It is not "are models getting better at the task", and a
choice that lets quality drift with a model's style fails it.

Size is no part of it either (Steven, 2026-10-12). The models here stop at
about 15B parameters because that is what one 48 GB card holds at 16 bits a
weight, not because the question is about small models: if the most frugal
model to clear a bar is a large one, it is in scope. His picture is that for
any task there was a time when only the biggest models could do it, and this
dataset catches each line after that expensive beginning. The README says so
under "Not every open model".

## State (2026-12-31): the second run is measured, and nothing is rented

All 88 models on six tasks, and 16 with thinking on, ran on one pod on 2026-12-30
(`9cnkcnu52gkapi`: one L40S, driver 595.112.13, vLLM 0.36.0, EPYC 7702). No model
crashed. The results, exceptions and falls are in the README. The CSVs in `results/`
are the new run's, and the `ai-trends` chart reads them from `main`, so **pushing
them changes the live chart**: see "Next steps" first.

What is where:

- October's records are in `results/2026-10/`. `frontier.py --results
  results/2026-10` still writes its four CSVs.
- The second run is in `results/`, with answers compressed (`.jsonl.gz`). A model
  measured with thinking on has `__thinking` after its slug.
- **Second labels on `intent` are settled: not used.** Steven judged his 100 on
  2026-12-30 and disagreed with Claude on 26, where 10 was the limit, so
  `data/tasks/intent_accepted.json` must not exist and the intent score is the
  old one. Do not reword the instructions and judge again until it passes. If
  better labels ever turn up, stored answers can be rescored without a GPU.
- `code` has no score until `score_code.py` has run here, in Docker, and
  `frontier.py` stops and says so. Never run those programs outside it. It took
  about 40 minutes for 94 sets of answers, and already uses six cores: running two at
  once risks false timeouts.

What the run taught:

- **Read the answers behind any score near zero.** Ling-mini-2.0 and MiniChat-3B
  each came back as pure noise with exit code 0. Both had a cause outside the model
  and were fixed with a setting (`hf_overrides`, `add_bos`). The tiny SmolLMs' zeros
  are real: they repeat October's.
- **Noise with cut-off 1.00 on every task is the sign.** The causes were a rotary
  setting that transformers 5 moved and vLLM still read from the old place, and a
  chat template without the start token.
- **The smallest models are held back by the machine, not the card,** and more so
  here than in October. The README has the figures. The host's processor was not
  recorded in October, so record it (`lscpu`) next time. A faster processor would
  matter more for the smallest models than a faster card.
- **Thinking was longer than the smoke run said:** a median of about 750 tokens an
  answer on `maths` and 1,800 on `code`, against 284 to 513 and 1,250 to 1,654 for three
  models on ten items. Qwen3.5-0.8B averaged 4,040 of the 4,096 allowed. So `code` was dropped
  with thinking on for nine models, under the plan's 11.5-hour rule. That change
  also moved the two models that always think to the front, with both tasks, and
  Qwen3.5-2B and 4B to the back.
- vLLM keeps its Triton kernel cache per model, so every model spent about 30
  seconds compiling the same two kernels. `pod_run.sh` now sets one shared
  `TRITON_CACHE_DIR`.
- `uv sync` on the pod stalled near 1 MB/s on the largest wheels. Fetching those
  with parallel `curl`, and checking them against the hashes in `uv.lock`, got past
  it.
- A copy loop that is still running overwrites `score_code.py`'s results with the
  pod's unscored files. Stop it and see it gone before scoring.

What was learnt in preparing it, before the run:

- Two Claude judges, each reading blind, differed on 4 of the 100 labels where
  Steven and Claude differed on 26. Claude agreeing with itself says nothing
  about whether a person would agree.
- vLLM 0.36.0 takes all of a CUDA card's memory by default, where 0.31.0 took
  0.92. `run.py` sets 0.92, which October's models are known to load with. If
  the references show many preemptions, that is the first setting to look at,
  before anything else is measured. Its wheels are built for CUDA 13.0.
- Some templates open `<think>` in the prompt (LFM2.5-2.6B, Qwen3.5, granite-4.2
  and others). `run.py` puts the mark back on the stored answer, or a cut-off
  thought would be scored as an answer. Gemma 4 marks thinking with special
  tokens, which is why they are kept in that mode.
- Two of the 21 need `trust_remote_code`: Ling-mini-2.0 and Nanbeige4.3-3B. Their
  configuration files were read at the pinned commits and only set numbers. The
  modelling files beside them were not read; vLLM has its own.
- Nanbeige4.3-3B runs its 22 layers twice, so its energy per parameter will look
  about double.
- 256 long answers at once overfill the card for a few models without grouped
  attention, Llama-2-7b above all, at 0.43 restarts an item on `code`. At 0.92 of the
  card's memory it was rare enough to leave.

## State (2026-10-12)

The dataset is measured. All 80 loadable models ran on one pod on 2026-10-11
(`hr1nmckg7ts46y`: one L40S, driver 580.126.09, vLLM 0.31.0), on 2,000 intent
items, 2,000 extraction items and the 400 tool calls. None failed and none
timed out. `results/2026-10/` has the 80 records in `runs/`, every raw answer in
`outputs/`, and what the card draws doing nothing in `calibration.json`.
Two of the 80 always think and are left out (see below), so the
dataset is 78 models. `frontier.py` has the bar rule and has been run:
`results/summary.csv` has 234 rows and `results/frontier.csv` 418 (321 steps,
36 straddling steps, 61 near misses). Steven is making the chart in an
`ai-trends` session, so it is not this repo's work.

A four-model pilot came first, on 500 items a task. Its rows are not
comparable and sit under `results/2026-10/pilot/`, which `frontier.py` does not read.
That folder also holds the two extra runs of the 0.5B model made for noise.

What the pilot and the full run confirmed:

- vLLM 0.31.0 loads all 80 with the arguments `run.py` passes, including the
  five repos that go through the Mistral path described below.
- The energy counter agrees with sampled power to within 2.1% on every task of
  every model. No prompt tokens were served from cache.
- Energy repeats on one pod: `joules_per_item` spread by under 1% across three
  fresh runs in the pilot. Scores do not quite: tool-call accuracy ran 0.805 to
  0.815, because greedy decoding in a batch is not exactly repeatable. A bar
  needs that much margin.
- **A different pod reads about 3% differently.** Qwen2.5-0.5B on the same 400
  tool calls, same software and same throughput, cost 1.063 J an item on the
  full run's pod against 1.096 to 1.100 J across the pilot's three runs. That
  is one comparison, and the driver differed too (580 against 595). It does
  not touch this dataset, which is all one card. It does mean a model measured
  later, on another pod, needs two or three models from this run measured
  beside it, since 3% is the size of a step.
- The card is busy for nearly everything: mean draw was 276 to 350 W, median
  341 W. The exception is the 90M Falcon, at 200 W on extraction and 212 W on
  tool calls.
- Pace: 5.13 hours for the 80. About 2.5 minutes a model under 2B, 3 at 3B, 4
  at 7 to 8B, 6 at 14B; the slowest was Llama-2-13b at 8.7. The first model on
  a pod takes about two minutes longer, half of it a one-time kernel build.
  Disk was never seen above 36 GB.
- `scripts/pod_guard.sh` works: both pods were terminated with it.

Decided, with what the full run added:

- **Extraction scorer, 2026-10-11.** The score is whether a reference answer
  appears in the reply (`contains_answer`); SQuAD's token F1 is kept as the
  `token_f1` column. Under F1 both Mistrals, which answer in sentences, scored
  below the 0.5B model in the pilot though their replies held a reference 93%
  of the time against its 76%. The prompt and the 48-token cap stay. The
  pilot's own files still carry F1 as their score.
- **Score bars, agreed 2026-10-11 and built 2026-10-12.** The rule was agreed
  with Steven before the full run, so the trend could not steer it:
  1. `frontier.csv` carries every bar on a 0.05 grid, 0.05 to 0.95.
  2. A chart shows two bars per task: the highest that some model released in
     2023 clears, and the highest that at least three models clear. The
     `chart` column names them.
  3. A model clears a bar when its score is at or above it. A step whose score
     interval reaches below the bar has kind `step_straddling`. The interval
     is Wilson's 95%, from the score and the item count.
  4. A new low is a step only when it is under 0.97 of the last counted step.
  Added on 2026-10-12, after the data, on Steven's say and as a record only: a
  model under a bar whose interval reaches it, and which would have been a
  step, is kept as kind `near_miss`. It does not move a line.
  The bars came out as intent 0.55 and 0.70, extraction 0.90 and 0.95, tool
  calls 0.85 and 0.95. Two start on a straddling step: intent 0.55 rests on
  one 2023 model (Mistral-7B v0.2, 0.5545), and no 2023 model clears tool
  calls 0.85 with its whole interval. That was left alone on purpose: the
  rule chose plain "at or above" with a mark, and changing the selection
  after seeing the data is what the rule was written to prevent. On the two
  tool-call chart bars 9 of 10 steps straddle; 400 items is the reason.
  From first step to last, the chart bars' lines fall by: intent 3.7x (0.55)
  and 2.0x (0.70), extraction 4.2x (0.90) and 3.2x (0.95), tool calls 22.8x
  (0.85, from Llama-2-13b at 38 J; 7.2x from the next step) and 2.7x (0.95).
- **Lines match a 2023 model, 2026-12-30.** Steven chose this over a fixed
  percentage and adopted the rule as drafted. It is in the README under
  "Matching a 2023 model", and `frontier.py` writes it to `matched.csv` and
  `falls.csv`. The reason: the 2023 percentage bar turned out to pick the
  smallest fall of any bar starting in 2023 on all three tasks (extraction falls
  4.2x at 0.90 but 22.5x at 0.80), and 90%, 55% and 85% are not alike. The rule
  came after the data and the README says so; it counts as set in advance only
  for what is measured from here on, so do not adjust it after a new run.
  `frontier.csv` was left unchanged, byte for byte, because the `ai-trends`
  chart read it at the time. Quote a headline fall only with its range.
- **Intent scorer, 2026-10-12.** The score is whether the reply names the right
  intent and no other (`names_intent`). A name counts wherever it is written as
  the label is, underscores and all, or when the first line is nothing but the
  name. The rule it replaced, first line only, is kept as the `first_line`
  column. It gave Llama-2-7b, Llama-2-13b and gemma-7b-it 0.045, 0.000 and
  0.000 for wrapping the label in a sentence; they now have 0.399, 0.257 and
  0.351. Over the 78 models 2,127 answers gained and 50 lost, the losses being
  replies that list several intents. Steven chose this over counting the
  label's words anywhere, which also credits replies that only echo the
  customer ("the current exchange rate is...") and so favours rambling.
  The 24-token cap still costs two of them: Llama-2-13b is cut off before
  naming any intent in 27% of replies and gemma-7b-it in 36%. Only measuring
  again with a longer cap would fix that, and neither would set a line.
  On the lines: zephyr-7b-beta fell from 0.5515 to 0.541, so the 0.55 bar now
  rests on one 2023 model, Mistral-7B v0.2 at 0.5545 (1,109 of 2,000).
- **`idle_watts` is a fair reading after all.** The calibration at the end of
  the run (`bash scripts/pod_run.sh calibrate`, which now has run on hardware)
  read 33.3 W with the card empty, 94.2 W with a model loaded and quiet, and
  92.7 W over the stretch `idle_watts` reads. The loaded card is steady within
  10 seconds. Across the 80 runs `idle_watts` was 95 to 104 W. The earlier
  worry came from comparing it with the empty card: a loaded engine holds the
  card about 60 W above empty. Nothing is subtracted from any figure.
- **Reasoning is out of scope for the moment, 2026-10-12.** Steven's call; he
  may take up reasoning models or tasks later. `LiquidAI/LFM2.5-8B-A1B` and
  `LiquidAI/LFM2.5-2.6B` always reason and have no switch: their cards say so,
  and the 2.6B's template opens `<think>` itself. The token caps cut off every
  intent and extraction answer mid-thought, so their rows said "could not
  answer inside the cap", not "cannot do the task". They are marked
  `thinking = "always"` in `models.toml` (until 2026-12-30, `excluded`), which
  keeps October's rows for them out of `summary.csv`; their records stay in
  `results/2026-10/`. **Brought back 2026-12-30:** the second run measures both
  with room to think. Neither set a step at any bar on the
  0.05 grid, so excluding them moved no line. The 8B is capable given room: of
  the 155 tool calls it finished inside 192 tokens, 96.8% were right. No other
  model is a case of this: 17 templates take `enable_thinking` and ran with it
  off, and none of the other 78 put a thinking marker in an answer.
- **The small end is overcharged.** In the pilot, energy per item followed
  model size times tokens to within 12% across the 3B and 7B models, and the
  0.5B model sat 8 to 37% above them. That biases against the smallest models,
  so it understates the trend. `summary.csv` carries `mean_watts` and
  `joules_per_billion_params_per_1000_tokens` to show it. Not yet looked at
  across the 80.

What reading vLLM 0.31.0 showed, since it shapes the code:

- The engine runs in a child process of `run.py`, so `run_all.py` kills the
  whole process group. That the child would outlive a timeout was inferred from
  finding no parent-death handling; no model has timed out yet.
- Batch limits default from the card's memory, so `run.py` sets them.
- A repo holding `consolidated*.safetensors` and a Mistral tokenizer file is
  loaded through `mistral_common`, which ignores the repo's chat template and
  `enable_thinking`. That is Mistral-7B-Instruct-v0.3, Mistral-Nemo and the
  three Ministrals; v0.1 and v0.2 take the ordinary path.

## Budget

Steven has set **$20 total** of RunPod spend for this project. Before anything
billable: state the hourly price and the estimate, and wait for a yes. Give every
pod a guard that terminates it. The account carries other projects' spend, so
count by pod, not by account total.

Spent so far: **about $18.80**, by pod, so there is about $1 left:

- `rm2ki4tybbbtyc`, the pilot: $0.37 billed. Secure cloud, 20 minutes on
  2026-10-11.
- `hr1nmckg7ts46y`, the full run: about $5.88. Secure cloud, $1.09/hr plus
  disk, alive 5.33 hours from 19:47 UTC on 2026-10-11. The billing API had
  posted $4.89 of it, for 4.43 hours, when this was written; `runpodctl
  billing pods --grouping podId` has the final figure.
- `9cnkcnu52gkapi`, the second run: about $12.50. Secure cloud, $1.09/hr plus
  disk, alive 11.4 hours from 16:33 UTC on 2026-12-30. $12.19 had been posted when
  this was written.

The guard is two timers, because nothing RunPod offers does it: `runpodctl pod
create` has no terminate-after flag through 2.15.0 (the RunPod plugin's docs say
it does), and neither has the MCP `create-pod`. The API's GraphQL input does
define `terminateAfter`; that is untried. So `scripts/pod_guard.sh` runs on the
pod and a `sleep && runpodctl pod delete` runs here. **The local one would have failed
on 2026-12-31:** `runpodctl` 2.12.0 calls `rest.runpod.io`, which had stopped
resolving. The pod's own 1.14.15 calls `api.runpod.io`, which still did. The MCP
`delete-pod` worked. Before relying on a local timer, check that `runpodctl pod list`
answers, and check again near the end. Terminating deletes the
pod's disk, so on a long run copy `results/` back as it goes.

## Running on a pod

The commands are in the README under "Running it", and all of them have now run.
What they do not say:

- Template `runpod-torch-v280` works: it has `rsync`, `uv` and `runpodctl`
  1.14.15. That `runpodctl` gets its key from PID 1's environment, which
  `pod_guard.sh` reads. The key can terminate its own pod but cannot list pods.
- Steven's SSH key has a passphrase and works through the agent. If the agent
  does not hold it, SSH fails without prompting.
- Start the run with `cd DIR; setsid ... &`, not `cd DIR && setsid ... &`. The
  second form leaves a shell holding the SSH channel and `ssh` never returns.
- `run_all.py` sets `HF_HUB_DISABLE_SHARED_BLOBS`. Without it huggingface_hub
  1.33 keeps weights in a store shared across repos, deleting a model's folder
  frees nothing, and four models left 34 GB behind.
- On 2026-10-11 an L40S was $0.79/hr community and $1.09/hr secure, on hosts
  reporting CUDA 13.0 or 13.2. Community had none free above the CUDA floor.
- The Bash tool here is zsh, which does not split a command kept in a
  variable. Put the pod's host and port in an ssh config file and use
  `ssh -F`.
- `pgrep -f run_all` sent over SSH matches the remote shell carrying it, so it
  never reports the run as over. Write the pattern as `"[r]un_all"`.
- For a long run, a local loop copied `results/` back every 10 minutes. The
  machine has to stay awake for it; `caffeinate -i` on the local guard does
  that while the lid is open.

## Next steps

**Publishing the second run** is the next step, and has to be done with the chart in
one go. The new CSVs have six tasks, and by rule 13 of the README the chart's
function-call line is now `toolchoice`, not `toolcall`. The site's loader names
October's three tasks and ignores the rest, so it would go on working, but with
`toolcall` for the function-call line and a note that quotes October's falls.

The `ai-trends` chart is live and, since 2026-12-30, reads `results/matched.csv`:
the headline line for each task, with the range across the five references
shaded. It reads `summary.csv` for the newest model's date, and no longer reads
`frontier.csv`. Its note quotes the falls by hand, so when `falls.csv` changes,
update the note in that repo's `registry.py`. The one extension discussed, large
models, is described under "Where this is going".

All 14 gated models are measured. The read-only token went to the pod as a
file piped over SSH, so its value was never shown, and it went with the pod's
disk. Meta approved the last three Llama 3.x requests while the run was under
way.

Adding a model later means another pod, and so another physical card: measure
two or three models from this run beside it, and see the 3% above.

## Rules that protect the measurements

- **Do not change the protocol constants in `run.py` or the items in
  `data/tasks/` once real results exist.** Either one makes old and new rows
  incomparable. If one must change, every model is measured again.
- **One GPU model for every run.** Energy on different cards is not comparable;
  `frontier.py` warns if runs span more than one.
- **Fix scoring bugs by rescoring, not rerunning.** `outputs/` holds
  every raw answer for that reason, and `python -m llm_energy_per_task.rescore`
  redoes the scores from them (`--dry-run` first). Run with no scorer changed
  it reports nothing moved and leaves every file byte for byte as it was; that
  was checked on all 80 records before its first use. It does not touch
  the pilot. Leave October's scores as published: `--results results/2026-10` is
  there for `--dry-run`.
- Smoke runs (`--limit N`) write to `results/smoke/`, which is ignored by git.

## Where this is going

`ai-trends` (`~/repos/ai-trends`) plots the result as a chart, ingesting a
CSV published from this repo like any other upstream. That site's rule is that
it plots other people's published numbers, so this repo is the publisher and
needs to stand on its own: method, caveats and data all here.

Published on 2026-10-12 as a public repo, `origin`:
https://github.com/stevenfazzio/llm-energy-per-task. The whole history was
scanned for tokens and keys before the push and held none.

The repo is MIT (`LICENSE`, added 2026-10-12), which covers the code and the
measurements. The README says what it does not cover: the task items keep
their datasets' licences (the SQuAD sample is CC BY-SA), and the raw answers
in `outputs/` stay under whatever each model's licence says of its
outputs.

The models' licences were reviewed on 2026-10-12 for anything against
publishing scores or raw outputs, and none has it. The 14 the Hub lists as
"other" were read: LiquidAI's LFM Open License (6 models; Apache-like, with a
revenue cap on commercial use), Tongyi Qianwen (Qwen1.5 7B and 14B), the two
Qwen research licences (Qwen1.5 0.5B, 1.8B, 4B and Qwen2.5 3B; research and
evaluation only, so they hold only while this stays non-commercial),
Stability AI Community (stablelm-zephyr-3b; the user owns outputs) and TII's
Falcon licence (Falcon-H1-Tiny; its card links a page of several TII
licences without saying which, and the Falcon 3 one was read). The Llama and
Gemma terms were searched for the same clauses, not read end to end. What
several do restrict is using outputs to train or improve another model, which
is why the README keeps the raw answers out of the MIT grant. The seven of the
second run's 21 with terms of their own were read on 2026-12-30, and none limits
publishing either: LFM Open License (LFM2-8B-A1B, LFM3), Tongyi Qianwen
(Qwen1.5-MoE), DeepSeek's (V2-Lite, coder-1.3b), Llama 2 (CodeLlama) and Stability
AI's non-commercial research licence (stablelm-2-zephyr). This is a
reading, not legal advice.

Discussed on 2026-10-12 and put off: measuring a handful of large open models,
the biggest from each year, to recover the start of each line. They would run
on two or four L40S cards with the energy summed, which keeps one card model
for every row and the existing rows valid. Untested here: vLLM splitting a
model across cards. A rough guess is $6 to $10, most of what is left of the
budget. It cannot recover everything: the first models to do these tasks were
probably closed ones, whose energy cannot be metered.

Still open: a summarisation task (left out because a
fixed quality bar needs a judge model or a weak overlap metric).

## Commands

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```
