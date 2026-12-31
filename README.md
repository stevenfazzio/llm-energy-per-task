# llm-energy-per-task

How much GPU energy an open-weight LLM needs to do an everyday task, and
whether that has kept falling.

For each task the question is: among open models released by a given date, what
is the least energy per item that still does the task at least as well as a
given 2023 model? Plotted over time that is a running minimum, stepping down
only when a more frugal model is good enough. Fixing the quality is what makes
the comparison mean something, since the most frugal model is always a weak one.

**Status: measured twice.** The numbers in `results/` come from the second run, on
30 December 2026: 90 models on one NVIDIA L40S, over six tasks, 16 of them with
thinking on. It measured October's three tasks again, so nothing here mixes the
two runs. The first run, 80 models on three tasks on 11 October 2026, is kept
whole in `results/2026-10/`. Two charts on AI Trends draw the headline lines, with
the range across the five references shaded: one for the
[short tasks](https://stevenfazzio.com/ai-trends/#energy-per-task) and one for
[maths and code](https://stevenfazzio.com/ai-trends/#energy-maths-code).

`results/summary.csv` has every model's scores and energy, and
`results/matched.csv` the lines.

## What gets measured

Every model in `models.toml` answers the same frozen items on the same GPU while
the card's energy is metered. One row comes out per model and task: its score,
and joules per item.

| Task | Items | Source | Scored by |
|---|---|---|---|
| `intent` — route a customer message to one of 77 intents | 2,000 | Banking77, test split | the reply names the right intent and no other |
| `extraction` — answer a question with a span from a passage | 2,000 | SQuAD v1.1, validation split | a reference answer appears in the reply |
| `toolcall` — turn a request into one call to a described function | 400 | Berkeley Function-Calling Leaderboard v3, "simple" | name and arguments match |
| `toolchoice` — pick the right function out of several and call it | 910 | Berkeley Function-Calling Leaderboard v3, "multiple", "live_multiple" and "live_simple" | name and arguments match |
| `maths` — solve a word problem | 1,000 | written for this repo | the number given is right |
| `code` — write a Python function | 537 | MBPP+ and HumanEval+ | the function passes every test |

These stand in for everyday work a language model is put to: routing, pulling an
answer out of retrieved text, and filling in a function call. The tool-call
scorer is this repo's own, modelled on the leaderboard's argument check, so a
score here is not a leaderboard score.

The extraction score is not SQuAD's either. SQuAD's metric, token F1, was built
for models that could only return a span of the passage. A chat model that
wraps the right answer in a sentence loses most of its credit there: in the
pilot, 93% of Mistral-7B-Instruct-v0.2's replies contained a reference answer
and its F1 was 0.37, below a 0.5B model's. Holding quality fixed needs a score
that does not move with how a model talks, and the extra words are already paid
for in energy. So the score is whether a reference answer appears in the reply,
word for word. F1 is published beside it as `token_f1`.

That score errs both ways. A long reply can mention the reference in passing:
in the pilot the wordiest model's replies also held the answer to a different
question on the same passage 13% of the time, against 3% for the tersest. And a
right answer in other words is missed. The first favours older, wordier models,
so it understates how far energy has fallen.

The intent score was also changed for the way models talk, after they had run,
by rescoring their stored answers. The first rule read only the first line of
the reply. Llama-2-7b scored 0.045 under it, because it wraps the label in a
sentence: `The intent of the customer message is "card_arrival".` The score is
now whether the reply names the right intent and no other. A name counts
wherever it is written as the label is, underscores and all, or when the first
line is nothing but the name. The same words as ordinary words elsewhere do
not count, because the labels read like phrases a reply can use without
classifying anything, and a reply that names two intents gets nothing. Four of
October's 78 models moved by more than 0.02: Llama-2-7b to 0.399, gemma-7b-it from 0
to 0.351, Llama-2-13b from 0 to 0.257 and gemma-2b-it from 0.170 to 0.207. The
first rule's score is published beside the new one as `first_line`.

Rescoring cannot give back what the 24-token cap took. Llama-2-13b was cut off
before naming any intent in 27% of its replies and gemma-7b-it in 36%, so those
two are still understated on intent.

### The tasks added in December

- **`maths`** is eight draws from each of 125 templates, which are in
  `tasks/maths_templates.py`. No model can have seen them, and each answer is
  worked out in code. Fresh readers solved every template at every level: 369 of
  375 answers matched, the misses were faulty wording, and what was reworded was
  read again. The prompt asks for a last line of `Answer: <number>`. Without one,
  the last number in the reply counts; `answer_line` is the score that insists.
  Easier and harder sets were frozen at the same time, to switch to if the headline
  reference got under 30% or over 80% of the middle set right. It got 52.5%, so
  the middle set is the one used.
- **`code`** answers are programs nobody has read, so they are stored on the pod
  and run afterwards, by `score_code.py`, in a container with no network and
  limits on time and memory. All 537 reference solutions pass there. Five more
  problems were dropped because their own tests are broken: three never check the
  answer, one crashes on every answer, and one wants an exact last decimal that
  differs between machines.
- **`toolchoice`** items with one function get two more from other requests.
  Three with faulty reference answers were dropped, as were prompts too long for
  the 2,048 tokens that the oldest models hold.

**Second labels on `intent` were tried, and are not used.** Some messages fit
two of the 77 intents. Where many models gave the same other label (657
messages, 707 labels), Claude judged whether it fits too, without being told
which label was the dataset's or that models had picked the others. It found
that 269 do. They were to count only if a person agreed on a random 100, blind
in the same way, with at most 10 disagreements. There were 26: the person found
that 51 of the 100 fit and Claude 35, with 30 in common. So only the dataset's
own label is right, as in October, and `original_label` equals the score.

It would have changed little. With Claude's 269 accepted, October's line for
matching Mistral-7B-Instruct-v0.1 has the same models at every step and falls
6.0 times, as it does without them. With all 707 accepted it falls 5.0 times.
Both sets of judgements are in `data/label_review/`.

## The protocol

Held fixed for every model, and written into every result file:

- **One GPU, one serving stack.** vLLM, pinned by `uv.lock`, on a single card.
- **16-bit weights** (`bfloat16`), whatever precision the model was published in.
- **One prompt shape.** Each item is a single user turn through the model's own
  chat template. No system prompt, because several templates reject one.
- **Thinking off** wherever a template has the switch. 14 models that have one, and
  two that always think, are also measured with it on, with a 4,096-token cap and
  an 8,192-token context: all 16 on `maths`, and seven on `code` (see "Thinking").
- **Greedy decoding**, with a per-task cap on answer length.
- **Batched hard.** All of a task's items are submitted together and the engine
  works on up to 256 of them at a time. That is vLLM's own choice for a 48 GB
  card, set explicitly so a different card cannot change it. This is the most
  favourable regime; serving one request at a time would cost several times
  more per item.
- **A fixed share of the card's memory,** 92%. Long answers can fill it, and the
  engine then drops some and starts them again. That energy is counted, and
  `preemptions_per_item` shows how often it happened: not at all in 500 of the
  551 results, and most in Llama-2-7b's `code`, at 0.43 an item without thinking.
- **Prefix caching off.** It is on by default in vLLM and would make every
  repeated pass nearly free.
- **A window of at least 30 seconds.** A tiny model clears a task in a second or
  two, too short to meter, so the batch is repeated and the energy divided over
  every pass.

Energy comes from NVML: the driver's cumulative energy counter, cross-checked by
integrating sampled power over the same window. Both are recorded.

Nothing is subtracted for idling: joules per item is everything the card drew
during the window. For scale, October's card drew 33 W empty and 94 W with a
model loaded and nothing to do (`results/2026-10/calibration.json`), against about
340 W while answering. Each run also records `idle_watts`, read for five seconds
shortly after warm-up. It was 95 to 104 W in October and 104 to 111 W in December,
on another card of the same kind. The two energy readings agree to within 6.2%
on every result.

### Exceptions

Two models gave only noise as published, and are measured with one setting
changed. The change is in `models.toml` and in the run file's `environment`:

- **Ling-mini-2.0.** This vLLM reads one of its settings from a place the pinned
  transformers no longer keeps it, and so turns twice as much of each attention
  head as it should. It is given the right number (`rotary_dim = 64`).
- **MiniChat-3B.** Its chat template leaves out the start token that its authors'
  own code adds. It is put back.

Two more are measured as published, and behave oddly:

- **LFM3-1.7B** sometimes thinks with thinking switched off. That costs it most on
  `extraction`, where the cap cuts off 79% of its answers.
- **Llama-3.2** puts today's date in its prompt. The 1B model is so easily tipped
  that it scored 0.46 on `toolcall` with October's date and 0.55 with December's,
  with nothing else changed. It is far from any line.

## Bars and lines

`results/summary.csv` has one row per model and task. The lines are built from
it in two ways: by matching a 2023 model, which is the rule since 30 December
2026, and by percentage bars, which came first.

### Matching a 2023 model

`results/matched.csv` has the lines and `results/falls.csv` how far each one
falls. The rule:

1. **The question.** Among open models released to date, what is the least
   energy per item that does the task at least as well as a given 2023 model?
2. **The references are five named models, the same on every task:**
   Llama-2-7b-chat, Mistral-7B-Instruct-v0.1, zephyr-7b-beta,
   stablelm-zephyr-3b and Mistral-7B-Instruct-v0.2. They are the measured 2023
   models that score at least half the best 2023 score on all three tasks. The
   list is fixed. A 2023 model measured later can set a step but does not become
   a reference.
3. **The headline reference is Mistral-7B-Instruct-v0.1.** By score it is the
   middle one of the five on extraction and intent, and the best on tool calls.
4. **Matching means scoring at or above the reference** on the same items.
5. **A line starts on its reference's release date,** at the least energy among
   the models out by then that match it. That need not be the reference itself.
   The `date` column is when a row counts from.
6. **A step has to be 3% or more below the last one.** Energy repeats to within
   1% on one card.
7. **Uncertainty is judged item by item against the reference.** A step is
   `step_straddling` when the 95% interval for the difference in score, paired
   by item, reaches below zero. A `near_miss` is a model that scores below the
   reference, but whose interval reaches zero, and that would otherwise have
   been a step. It does not move the line.
8. **The range is always given with the headline.** Any fall quoted for the
   headline comes with the smallest and largest across the five references.
9. **Falls are quoted twice:** from the start of the line, and from the least
   energy at the end of 2023. Only eight 2023 models are measured, so a fall
   within that year may only show which models were included.
10. **New tasks use the same references.** One that gets under 20% right on a
    new task has no line there, because matching it would mean little. If that
    happens to the headline model, the task needs a rule of its own, written
    before any other model is measured on it.

Added on 30 December 2026, before the second run:

11. **A model that can think has two entries,** one with it on and one with it
    off, and either can set a step. All its thinking is charged for. An answer
    cut off at the cap is scored as it stands.
12. **Intervals on `maths` are worked out by template,** because eight draws of
    one problem are not eight independent answers.
13. **`toolchoice` is the chart's function-call line** from the second run on,
    whatever it shows. `toolcall` is still measured and published.
14. **The second run replaces October's numbers.** No line mixes the two.

The rule gives:

| Task | Fall from start | Range | Fall since end of 2023 | Range |
|---|---|---|---|---|
| `intent` | 7.2x | 2.9x to 11.9x | 7.2x | 2.9x to 7.3x |
| `extraction` | 5.5x | 1.6x to 6.7x | 2.3x | 1.6x to 3.7x |
| `toolchoice` | 5.5x | 5.5x to 22.6x | 5.5x | 5.5x to 14.0x |
| `toolcall` | 5.3x | 5.3x to 38.3x | 5.3x | 5.3x to 19.9x |
| `maths` | 3.4x | 2.7x to 13.1x | 2.8x | 2.7x to 7.2x |
| `code` | 11.2x | 4.8x to 42.6x | 4.8x | 4.8x to 9.4x |

What to know when reading it:

- **For October's three tasks, the rule was written after their results were in.**
  The percentage bars below were settled before measuring, so that the results
  could not choose them. This rule can claim that only for `toolchoice`, `maths`
  and `code`, and for the models measured for the first time in December.
- **What moved since October.** `intent` went from 6.0x to 7.2x and `extraction` from
  4.2x to 5.5x, both because of Ling-mini-2.0, a mixture of experts from September
  2025 that October did not measure. `toolcall` went from 7.2x to 5.3x: its last
  step had been an exact tie, Qwen3-0.6B now gets one item fewer than the
  reference, and that is enough to remove it.
- **`maths` and `code` have not stepped down since September 2024.** Both end on
  Qwen2.5-0.5B, whose figure is too high for the reason given under "Not
  hardware-neutral at the small end".
- **No line steps on a model that is thinking.** See the next section.
- **The headline is the low end of the range on both function-call tasks.** On
  `toolcall` its reference has the best score of the five.
- **Seven of the 23 later steps on the headline lines straddle,** including the last
  one on `extraction` and on `code`.
- **Other definitions of matching move some of these.** Allowing a score one point
  below the reference makes `toolchoice` 6.4x and `toolcall` 7.4x, and leaves the
  rest. Requiring the paired interval to stay above minus two points makes `code`
  8.2x. Requiring it to stay above zero makes `code` 6.6x and `extraction` 3.9x.
- **Llama-2-13b is not a reference because of its intent score,** 46% of the
  best 2023 score in October, which the 24-token cap understates.

### Thinking

Thinking on was measured for 16 models on `maths`. It never sets a step. For the 14
that can also answer directly it costs 2.2 to 16 times the energy, and the most it
adds is 8.5 points, to Qwen3-0.6B. Nine of the 14 already get over 95% without it.

Four do worse with it on, by more than a point: Qwen3.5-0.8B, 2B and 4B and
MiniCPM5-2B. The cap is why for at least the first two and the last: 98%, 37% and
18% of their answers were still unfinished at 4,096 tokens. Those are scored as
they stand.

On `code` only seven were measured with thinking on, because the answers ran
longer than a trial had suggested and the time was limited. They are the five
smallest and the two that always think (LFM2.5-2.6B and LFM2.5-8B-A1B). Thinking
there costs the five 7.5 to 46 times as much. The choice was made on time, before any
code answer given with thinking on was scored.

### Percentage bars

`results/frontier.csv` has a line for each task and each bar from 0.05 to 0.95:
the models that set a new low in energy at or above the bar, in order of
release. These were replaced as the main rule for three reasons. On each of October's
tasks, the bar the rule picks from 2023 has the smallest fall of any whose line
starts that year. The bars it picks are not equally hard, so slopes cannot be compared
across tasks. And measuring another 2023 model could raise a bar and redraw its
line.

How a bar is chosen and what counts as clearing one were settled before the
models were measured, so the result could not pick its own bars:

- **Two bars a task were meant for a chart**, named in the `chart` column. One
  is the highest bar that some model released in 2023 clears (`2023`), so the
  line starts where the dataset does. The other is the highest that at least
  three models clear (`three_models`). They came out as 0.60 and 0.65 for
  `intent`, 0.90 and 0.95 for `toolcall`, 0.75 and 0.85 for `toolchoice`, 0.85 and 0.95
  for `maths`, 0.55 and 0.75 for `code`, and 0.95 for both on `extraction`.
- **A score is only good to a few points.** Each has a 95% interval
  (`score_low`, `score_high`): one to two points either way on 2,000 items,
  two to five on the 400 tool calls. A model clears a bar when its score is at
  or above it. A step by a model whose interval reaches below the bar has the
  kind `step_straddling`.
- **A step has to be 3% or more below the last one.** Energy repeats to within
  1% on one card.

One thing was added after the models ran: near misses. A model just under a
bar, whose interval reaches it and which would otherwise have been a step, is
recorded with the kind `near_miss`. It does not move the line. There are 151 of
them across the grid against 114 straddling steps, so a line is as likely to be
missing a step by a hair as to have one by a hair.

The `toolcall` lines want the most care, because 400 items leave an interval
nearly as wide as the gap between bars.

## What the number is not

- **Not the whole machine.** GPU only. CPU, memory, cooling and the rest of the
  server are left out, so every figure is a floor.
- **Not a trend in total energy.** Old and new models all run on today's
  hardware and software, which isolates one thing: models getting more capable
  for their size. Gains from better chips are a separate story.
- **Not the cheapest way to do the task.** A fine-tuned classifier a hundredth
  the size handles intent routing for far less. This is about general-purpose
  models, prompted.
- **Not every open model.** Size is no part of the question: if the most frugal
  model to match a reference is a large one, it belongs on the line. But one 48 GB
  card holds about 16B parameters at 16 bits a weight, and nothing over 16.3B is
  measured. The lines may start late for that reason, and understate the fall,
  since a larger model released earlier may have done the task sooner and at a
  higher cost. And size is not energy. Ling-mini-2.0 has 16B parameters, uses a
  small part of them on each token, and holds the last step on two headline lines.
  A model of that kind that needs two cards could sit on a line, and is missing. The
  11 dense models over 9.5B that October measured were left out in December,
  because without them October's matched lines are the same. On the new tasks that
  is an assumption.
- **Not every kind of model.** Only models that take a chat and generate text
  from it, and that publish the template for doing so.
- **Not hardware-neutral at the small end.** The smallest models answer faster than
  the machine around the card can feed them. The card then waits, and is still
  drawing power. December's machine was slower at this than October's: on
  `extraction` LFM2.5-230M went from 1,350 items a second to 810, the card's draw
  from 309 W to 257 W, and the energy from 0.23 J an item to 0.32 J. Whether that is
  the processor or the newer vLLM is not known. Models over 0.5B came out within 8%
  of October on the three tasks both runs share, and typically 3.6% higher.

  Long answers show it most. 20 of the 88 models drew under 300 W on `maths`, and
  as many on `code`. If the card is taken to draw 340 W when busy and its idle
  reading when not, Qwen2.5-0.5B, which ends both headline lines, is overcharged by
  about a fifth, and LFM2.5-230M on `maths` twofold. That is a rough estimate. The
  error runs one way: it makes the falls too small, most of all at the top of the
  ranges, which the smallest models set. `summary.csv` has two columns for spotting
  it: `mean_watts`, and `joules_per_billion_params_per_1000_tokens`, which is level
  across models when energy tracks the work done.
- **Not a measure of reasoning.** Thinking is measured on `maths` and `code` alone, and
  the maths is easy enough that many models get nearly all of it right without. On
  harder work it may well be worth its cost. The two models that always think have
  no scores on the other four tasks.
- **Not free of contamination.** The datasets are public and old enough to be in
  training data, more so for newer models. That goes for the coding problems
  above all. Only `maths` is new.

Release dates are the creation date of the model's Hugging Face repo unless
`models.toml` overrides it. Publishers often create a repo privately some weeks
before launch, so a date can run early.

## Layout

```
models.toml          the models to measure -- the file you edit to add one
models.lock.json     what Hugging Face says about each: date, size, gating, pinned commit
data/tasks/          the frozen items every model is measured on
src/llm_energy_per_task/
  models.py          registry and lock
  tasks/             one module per task (prompt + scorer), and prepare.py to freeze items
  energy.py          the NVML meter
  run.py             measure one model            (pod)
  run_all.py         loop over models, resumable  (pod)
  calibrate.py       what the card draws doing nothing, once per pod  (pod)
  rescore.py         score the stored answers again, after a scorer changes
  score_code.py      run the coding answers against their tests, in Docker
  label_review.py    the check on second labels for intent
  frontier.py        results -> summary.csv, matched.csv, falls.csv and frontier.csv
sandbox/             the container the coding answers run in
scripts/pod_run.sh   install and run, on the pod
scripts/pod_guard.sh has the pod terminate itself after a time limit
results/
  *.csv              what is published now
  runs/              one JSON per model: scores, energy, and the environment it ran in
  outputs/           every raw answer, so scoring can be redone without a GPU
  2026-10/           the October run, laid out the same way
    pilot/           the four-model pilot, measured on smaller item sets
```

## Running it

Locally, no GPU needed:

```sh
uv sync
uv run pytest
uv run python -m llm_energy_per_task.models      # lock any models added to models.toml
uv run python -m llm_energy_per_task.score_code  # once there are results; needs Docker
uv run python -m llm_energy_per_task.frontier    # then this
uv run python -m llm_energy_per_task.rescore     # after changing how an answer is scored
```

The last three read `results/`; `--results results/2026-10` points them at
October's. Do not rescore October's: its scores are kept as published.

`data/tasks/` is already frozen. `tasks/prepare.py` makes the items of a task that
has none, and replaces a task's items only when told to by name with `--force`,
because changing them invalidates every measurement made on them.

On a rented GPU (run three times on RunPod's secure cloud; the last, with 104
measurements of 90 models, took 11.4 hours):

1. Start a pod with one 48 GB card, a host CUDA of 13.0 or newer (what the
   pinned vLLM and torch wheels are built for), about 60 GB of volume at `/workspace`, and
   SSH on a public IP, which copying files needs:

   ```sh
   runpodctl pod create --name llm-energy --template-id runpod-torch-v280 \
     --gpu-id "NVIDIA L40S" --cloud-type COMMUNITY --public-ip \
     --min-cuda-version 13.0 --ports 22/tcp --volume-in-gb 60 --wait
   runpodctl ssh info POD_ID      # HOST and PORT for the steps below
   ```

2. Arm the guard before anything else. `runpodctl` has no terminate-after
   setting, so the pod is told to terminate itself, and a second timer runs
   locally in case the pod cannot:

   ```sh
   ssh -p PORT root@HOST 'bash -s -- 90' < scripts/pod_guard.sh
   (sleep 5400 && runpodctl pod delete POD_ID) &
   ```

   Neither is certain. At the end of the last run, the address `runpodctl` 2.12
   uses had stopped resolving, and the pod had to be deleted another way. Check that
   the pod is gone, and know a second way to delete it, such as RunPod's console.

3. Copy this repo over and start the run detached, so it outlives the SSH
   session (`apt-get install -y rsync` on the pod first if the image lacks it):

   ```sh
   rsync -az -e "ssh -p PORT" --exclude .git --exclude .venv --exclude results \
     ./ root@HOST:/workspace/llm-energy-per-task/
   ssh -p PORT root@HOST 'cd /workspace/llm-energy-per-task; \
     setsid bash scripts/pod_run.sh pilot > run.log 2>&1 < /dev/null &'
   ```

   To measure the gated models, leave a Hugging Face token on the pod before
   starting the run. Piped like this it is never shown or put in a command
   line, and `pod_run.sh` picks it up:

   ```sh
   printf '%s' "$HF_TOKEN" | ssh -p PORT root@HOST \
     'umask 077; mkdir -p /workspace/hf-cache; cat > /workspace/hf-cache/token'
   ```

4. Copy `results/` back. Then, with the measurements safe, read what the card
   draws doing nothing (about six minutes), copy that back too, and terminate
   the pod, which deletes its disk:

   ```sh
   rsync -az -e "ssh -p PORT" root@HOST:/workspace/llm-energy-per-task/results/ results/
   ssh -p PORT root@HOST 'cd /workspace/llm-energy-per-task; \
     bash scripts/pod_run.sh calibrate > calibrate.log 2>&1'
   rsync -az -e "ssh -p PORT" root@HOST:/workspace/llm-energy-per-task/results/ results/
   ssh -p PORT root@HOST 'bash -s -- now' < scripts/pod_guard.sh
   ```

`run_all.py` measures smallest models first, skips any already measured, records
a failure and moves on, and deletes each model's weights when it is done.
`--max-hours` stops it starting new models after a time budget. Gated models
(Llama, and Gemma before version 4) are skipped unless a token is on the pod,
and so is a model marked `retired` in `models.toml`. `--set references` measures
the five reference models and `--set sparse` the mixtures of experts; `--thinking` measures the models that can think, with
that on.
One whose licence that account has not accepted is recorded as failed, and
`--retry-failed` picks it up once it has.

## Adding a model

Add an `id` to `models.toml`, then run `python -m llm_energy_per_task.models`.
Everything else about it is fetched.

## Data sources

- **Banking77** — Casanueva et al., 2020, PolyAI. CC BY 4.0. Read from the
  `mteb/banking77` parquet mirror.
- **SQuAD v1.1** — Rajpurkar et al., 2016. CC BY-SA 4.0. The sample in
  `data/tasks/extraction.jsonl` is redistributed under the same licence.
- **Berkeley Function-Calling Leaderboard** — Patil et al. Apache-2.0.
- **MBPP+ and HumanEval+** — Liu et al., 2023. Apache-2.0. Built on MBPP (Austin
  et al., 2021, CC BY 4.0) and HumanEval (Chen et al., 2021, MIT).
- **The maths problems** are this repo's own.

Exact dataset commits are in `data/tasks/manifest.json`.

## Licence

The code and this repo's own measurements (`results/summary.csv`,
`results/matched.csv`, `results/falls.csv`, `results/frontier.csv`,
and the run files and `calibration.json` in `results/` and `results/2026-10/`) are
under the MIT licence in `LICENSE`. So are the maths problems.

Two things here are not this repo's to license:

- **The other task items** in `data/tasks/` keep the licences of the datasets they
  were drawn from, listed above. The SQuAD sample is CC BY-SA 4.0, which the
  MIT licence does not replace.
- **The raw answers** in the two `outputs/` folders are the models' outputs, published
  so the scoring can be checked. Each model's own licence governs what its
  outputs may be used for, and several restrict using them to train or improve
  another model. Extraction answers also quote the SQuAD passages.

The models' licences were read for anything against publishing scores or
outputs, and none has it. Four Qwen models (Qwen1.5 0.5B, 1.8B and 4B, and
Qwen2.5 3B) are licensed for research and evaluation only, which is what was
done with them here. stablelm-2-zephyr-1.6b is limited to
non-commercial research in the same way.
