# Plan for the next measuring run

Status: **done on 2026-12-30**, in 11.4 hours for about $12.50. The results are in the
README. What differed from this plan:

- Thinking on `code` was measured for 7 of the 16 models, not all, under the 11.5-hour
  rule below. The two models that always think went first and kept both tasks;
  Qwen3.5-2B and 4B went last.
- Ling-mini-2.0 and MiniChat-3B needed a setting changed and were measured again.
- The headline reference got 52.5% on `maths`, 71% on `toolchoice` and 36% on `code`, so
  all three tasks stayed, with the middle set of maths problems.

The rest is the plan as it was agreed.

What building it changed:

- `code` has 537 items, not 542. Five problems have broken tests of their own.
- `toolchoice` has 910. One more question has no published answer, and three
  prompts became too long with the functions added.
- vLLM 0.36.0 needs a host with CUDA 13.0 or newer, so the 13.2 hosts will do.
- The estimate does not allow for long answers overfilling the card's memory.
  How often that happens is now recorded. The check after the five references
  is where it would show in the time.
- Routing keeps its original labels. Steven and Claude disagreed on 26 of the
  100 labels he checked, and the limit was 10.

## In short

One pod, one L40S, about 10.5 hours, about **$11.60**, with a hard stop at 12
hours (**$13.26**). It would:

- add three tasks: maths problems, short coding problems, and choosing the right
  function to call
- add 21 models: 6 from 2023, 9 sparse ones, 3 small ones from 2024 and 2025,
  and 3 released since September 2026
- let 16 models think before answering, on maths and coding, with the thinking
  charged for
- measure the three October tasks again, so that every number on the chart comes
  from one card and one engine

## Decisions, all agreed

1. **Thinking.** Reasoning was put out of scope on 2026-10-12. This plan brings
   it back for maths and coding only. Without it the run is about $2.40 cheaper.
2. **Replacing the October numbers.** The new run would supersede them. They
   would stay in the repo as their own edition.
3. **Routing labels.** Whether to accept a second label where the message
   supports it, and who judges.
4. **Spending nearly all of the budget.** $6.26 of the $20 is spent, by
   RunPod's billing records, so $13.74 is left. A run to the hard stop would
   leave $0.48.

## Why measure the October tasks again

The October run used vLLM 0.31.0, which cannot load the newest models. LFM3
needs 0.34.0 and MiniCPM5-15B-A2.5B needs 0.35.0. Version 0.36.0 (25 December
2026) lists the architecture of every model here, old and new.

A new engine can change energy, and a different pod already read about 3%
differently, which is the size of a step. Mixing the two runs on one line would
create steps that are not real. Repeating the October tasks costs about 2.3
hours ($2.60) and removes the problem.

## Tasks

| Task | Items | Source | Scored by | Answer cap |
|---|---|---|---|---|
| `maths` (new) | 1,000 | Written for this run | the final number is right | 1,024 tokens |
| `code` (new) | 537 | MBPP+ (374) and HumanEval+ (163), Apache-2.0 | the code passes the tests | 768 tokens |
| `toolchoice` (new) | 910 | Berkeley leaderboard v3, Apache-2.0 | right function and arguments | 192 tokens |
| `intent`, `extraction`, `toolcall` | as now | as now | as now | as now |

**Maths.** 125 problem templates with 8 number draws each, generated from a
seed. Each template computes its own answer in code. Writing them fresh means no
model has trained on them. GSM8K has been public since 2021, and Apple's
GSM-Symbolic is licensed against modified copies. Three difficulty levels are
frozen in advance, and the run starts with the middle one. The prompt asks for
the last line to be `Answer: <number>`. The scorer reads that line, or the last
number in the reply if the line is missing.

**Code.** Each prompt gives the problem and, for MBPP+, one example test, which
is how a model learns the function's name. The tests run after the pod is gone,
in a Docker container on this Mac with no network and a time limit. Both sets
are old and public, so contamination is likely, and it favours newer models.

**Choosing a function.** 200 `multiple` items, 473 `live_multiple` items, and
237 `live_simple` items given two decoy functions from other items. Another 542
`live_multiple` items are too long for the 2,048-token context that some 2023
and 2024 models have. That is why this is about 910 items and not the 1,500
suggested earlier. Three items with malformed reference answers are dropped.

This task would replace `toolcall` as the chart's function-call line. The
October line ends on a tie at 353 of 400, and more items are what fixes that.

How precisely each task can compare a model with its reference, as half the
width of the paired 95% interval:

| `extraction` | `intent` | `toolcall` | `toolchoice` | `maths` | `code` |
|---|---|---|---|---|---|
| 1.4 points | 2.2 | 3.6 | about 2.4 | about 3 | about 4 |

The first three are measured. The rest assume models disagree about as often as
they do on `toolcall` (for `toolchoice`) and `intent` (for the other two).
`code` will have the most hollow steps, and is the task to drop first.

## Models

**Kept from October: 67 of 78.** The 11 dense models over 9.5B parameters are
left out. Removing them from the October data changes none of its 15 lines: by
the time each came out, a smaller model already did as well for less. (It is not
that they always cost more than the 2023 models. Qwen3.5-9B and Ministral-3-14B
cost less than Mistral-7B v0.1 on two tasks.) On the new tasks this is an
assumption, and the README should say so.

**Added: 21.** All publish a chat template and fit on the card.

- **2023 (6):** CodeLlama-7b-Instruct, OpenHermes-2.5-Mistral-7B, openchat_3.5,
  deepseek-coder-1.3b-instruct, MiniChat-3B, Yi-6B-Chat. The two smallest
  matter most, since only a more frugal model can move a line.
- **Sparse (9):** Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite, OLMoE-1B-7B (0924 and
  0125), granite-3.1-1b-a400m, granite-3.1-3b-a800m, Phi-mini-MoE,
  Ling-mini-2.0, LFM2-8B-A1B. The one sparse model in the October dataset,
  granite-4.0-h-tiny, sets a step on five of the 15 lines.
- **Small, 2024 and 2025 (3):** stablelm-2-zephyr-1.6b, h2o-danube-1.8b-chat,
  ERNIE-4.5-0.3B.
- **Since 6 September 2026 (3):** LFM3-1.7B, MiniCPM5-15B-A2.5B,
  Nanbeige4.3-3B. The rule was: an original general-purpose chat model with at
  least 10,000 downloads in the last month that the engine can load. The search
  covered 11 publishers and Hugging Face's trending list, so it is not complete.

**Looked at and left out:**

- **vLLM 0.36.0 cannot load them:** Aion-1.0, Nemotron-Labs-Dory2.0-4B,
  Spark-X2.6-4B, and Flan-T5. The README should say that only decoder chat
  models count.
- **No chat template published:** Vicuna, Orca-2, rocket-3B.
- **Too large for one card:** LFM2.5-24B-A2B, Qwen4-35B-A3B, gemma-4-26B-A4B,
  Qwen3.5-35B-A3B.
- **Seem to be built on a model already listed:** TwIL-8B (Granite) and
  Triolet-1.7B (LFM3), going by architecture. Their cards were not read.

**Thinking on: 16.** The 11 October models under 5.5B with a thinking switch,
the three recent additions, and the two LFM2.5 models that always think, which
have been excluded until now. Larger ones are left out because thinking makes a
model cost more, and they already cost too much to set a step.

## Scoring and rules

The bar rule in the README does not change: same five references, same headline
model, same 3% step. These additions are in the README, committed before the
run:

1. **A model that can think has two entries,** one for each mode. Either can set
   a step. All thinking tokens count towards energy. An answer cut off at the
   4,096-token cap is scored as it stands.
2. **Intervals on `maths` are worked out by template,** not by item, because
   eight draws of one problem are not independent.
3. **`toolchoice` is the chart's function-call line** from this run on,
   whatever it shows.
4. **The new run replaces October's** in `matched.csv` and `falls.csv`. October's
   files move to `results/2026-10/`. No line mixes the two.

**Routing labels.** On 657 of the 2,000 items, at least a third of the 48
models that score 40% or more, or three of the five references, gave the same
other label. That
makes 707 message and label pairs to judge. The proposal:

- Each pair is judged on the message alone, without showing which label is the
  original or which models chose the other. Claude judges them all.
- Steven judges a random 100. If the two disagree on more than 10, Claude's
  judgements are not used.
- Where the other label also fits, both are accepted. The original always stays
  accepted, so no score can fall.
- The old score is published beside the new one, because this will probably help
  newer models most.
- It needs no GPU, and is finished before the run starts.

**Result, 2026-12-30: not used.** They disagreed on 26 of the 100. Steven found
that 51 of the second labels fit and Claude 35, with 30 in common. `intent` is
scored as in October.

The 2022 paper on Banking77 label errors cannot be used for this, as was
suggested earlier. It covers the training messages, and these items come from
the test set.

## Order on the pod

1. **Arm both guards** at 12 hours. Then a 10-item smoke test on five models that
   load in different ways: falcon-7b, Mistral-7B v0.3, granite-4.0-h-tiny, LFM3
   and MiniCPM5-15B-A2.5B.
2. **The five references, all six tasks.** Then stop and check:
   - If Mistral-7B v0.1 scores between 30% and 80% on `maths`, carry on. If not,
     switch once to the easier or harder set and run the five again. If it is
     still outside, drop `maths`.
   - If it scores under 20% on `code` or `toolchoice`, that task is dropped, as
     the README's rule 10 says.
   - Compare the time taken with this plan. If the whole run now looks longer
     than 11.5 hours, drop thinking on `code`, then thinking on `maths`.
3. **The sparse models,** then everything else, smallest first.
4. **Thinking on,** smallest first.
5. **Copy results back** every 10 minutes throughout, and terminate at the end.

## Time and cost

An L40S is $1.09 an hour on secure cloud today, the same as in October, plus
about 1.5 cents for disk. Community cloud is $0.79. Availability is low on both
counts of one and two cards.

| Part | Hours | Cost |
|---|---|---|
| Loading the 67 October models | 1.5 | $1.69 |
| October tasks again | 2.3 | $2.57 |
| New tasks on those 67 | 2.3 | $2.52 |
| 21 new models, all six tasks | 1.9 | $2.09 |
| Setup and smoke test | 0.3 | $0.33 |
| Thinking on, 16 models | 2.2 | $2.40 |
| **Total** | **10.5** | **$11.60** |

**How sure this is.** Loading times and the October tasks come from the first
run's records. The new tasks use a fit to that run: 2.8 joules per billion
parameters per 1,000 prompt tokens, and 14.1 per 1,000 output tokens. For models
over 1B, half the results are within 17% of it. But it was fitted on short answers, so long ones are
an extrapolation.

The least certain part is how long models think. At 800 tokens an answer the
total is 9.7 hours, at the 1,500 assumed here 10.5, and at 2,500 it is 11.7.

## Work before renting anything

- [x] Move the lockfile to vLLM 0.36.0 and check its CUDA version.
- [x] Write the maths templates and the three tasks, and check every reference
  answer against its scorer.
- [x] Score `code` after the run, in Docker.
- [x] Thinking as a second entry for a model.
- [x] Raise the size limit to 16.5B and add the 21 models.
- [x] Judge the 707 routing labels.
- [x] Steven judges 100 of them. 26 disagreements, so they are not used.
- [x] Read the new models' licences.
- [x] Move October's results to their own folder.

## Not in this run

- **Sparse models that need two cards.** This is the next gap worth closing. It
  needs a meter that sums two cards, and probably about $5 more than the budget
  allows. That figure is a guess. Qwen4-35B-A3B may not fit even then: Hugging
  Face lists 56.8B parameters, or about 114 GB at 16 bits.
- **Summarisation,** which still needs a judge model.
- **The chart.** Five lines with shaded ranges would be too many for one panel.
  Two charts, one for short answers and one for long ones, would suit it better.
