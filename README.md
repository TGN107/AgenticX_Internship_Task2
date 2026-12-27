# Multi-Agent Writing Team (LangGraph)

Three agents share one LangGraph state and hand work to each other. A **planner** turns a writing task into a checklist, a **worker** writes the draft, and a **reviewer** checks it. When the reviewer rejects, the draft goes back to the worker with exact feedback. After the second rejection Python stops the loop and decides what to return.

Task used for every run: *"Explain `<topic>` to a first-year university student in N to M words, with a definition, one concrete example and one limitation."*

Everything runs locally on **Ollama `llama3.2`**. There is no API key, no internet and no cost.

> **Rule of the project:** the LLM writes and judges, Python decides. Word counts, the verdict, the rejection cap and the routing are all plain code.

---

## Assessment checklist

| Requirement | Where it is met |
|---|---|
| 3 or more nodes with a clearly drawn state schema | 5 nodes (`planner`, `worker`, `reviewer`, `human_review`, `finalize`) and the `TeamState` schema below |
| At least one conditional edge | `reviewer` has three possible next nodes, chosen by `after_review` (see the diagram) |
| Diagram of the graph | [Diagram](#diagram): a PNG image (`diagram.png`), a plain-text version, and two Mermaid versions |
| What happens when the reviewer rejects twice | [Dedicated section](#what-happens-when-the-reviewer-rejects-twice) with real log lines |
| Written note on the failure mode found | [Failure mode note](#failure-mode-note) |

## Where to find things

| What | Where |
|---|---|
| State schema (`TeamState`) | [agent.py](agent.py), class `TeamState`, also shown in [State schema](#state-schema) |
| The five nodes | [agent.py](agent.py), the functions `planner`, `worker`, `reviewer`, `human_review`, `finalize` |
| Graph construction | [agent.py](agent.py), function `build_graph()` |
| Conditional edge | [agent.py](agent.py), function `after_review` and the `add_conditional_edges` call |
| Graph diagram | [Diagram](#diagram), the image [diagram.png](diagram.png), and [diagram.mmd](diagram.mmd) |
| Rejects-twice behaviour | [What happens when the reviewer rejects twice](#what-happens-when-the-reviewer-rejects-twice) |
| How to install and run | [How to Run](#how-to-run) |
| Tests | [test_agent.py](test_agent.py) and [Testing](#testing) |
| Logs | [batch.txt](batch.txt), [run_human.txt](run_human.txt), [human.txt](human.txt) |

## The agents

| Node | Job | Who decides |
|---|---|---|
| `planner` | Writes a 3-item checklist (definition, example, limitation). If the task has an extra rule, Python appends it to the checklist so the planner cannot drop it. | LLM writes, Python guards |
| `worker` | Writes the draft. On a retry it gets its previous draft and the feedback. | LLM |
| `reviewer` | Python counts the words. The LLM marks each checklist item MET or NOT MET and quotes evidence. **Python sets the verdict**: approved only if the word count is in range and every item is MET. | Python (verdict), LLM (item judgments) |
| `human_review` | Shows a very poor best draft and the reasons, and asks a person to accept or reject. | Human |
| `finalize` | Returns the approved draft, the human-accepted draft, or the best draft marked NOT APPROVED. | Python |

### State schema

```python
class TeamState(TypedDict):
    task: str
    extra: str            # extra requirement from the user
    min_words: int
    max_words: int
    plan: list            # checklist written by the planner
    draft: str            # latest draft from the worker
    word_count: int
    review: dict          # latest review: feedback and approved flag
    rejections: int       # how many times the reviewer said no
    max_rejections: int   # hard cap, enforced by Python (default 2)
    history: list         # every attempt and its review, in order
    final: str
    status: str           # start / rejected / approved / human_approved /
                          # human_rejected / best_effort / failed
```

Each node returns only the fields it changes. `history` keeps every attempt, which is what the final report and the best-draft choice use.

## Diagram

![Graph diagram: start, planner, worker, reviewer, with dashed conditional edges from reviewer to worker, human_review and finalize](diagram.png)

Dashed blue arrows are the conditional edges. They all leave the `reviewer` node and are chosen by the function `after_review`.

Plain-text version of the same graph:

```
start -> planner -> worker -> reviewer
                                 |
  (1) rejected, fewer than 2 rejections ----------> worker           (loop back)
  (2) rejected twice, best draft very poor -------> human_review -> finalize
  (3) approved, or rejected twice but the best draft is
      not that bad, or no usable draft -----------> finalize
                                                       |
                                                      end
```

The Mermaid version below was generated from the compiled graph with `python agent.py --diagram` (saved as `diagram.mmd`). GitHub draws it as a picture. Dashed arrows are the conditional edges.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
        __start__([<p>__start__</p>]):::first
        planner(planner)
        worker(worker)
        reviewer(reviewer)
        human_review(human_review)
        finalize(finalize)
        __end__([<p>__end__</p>]):::last
        __start__ --> planner;
        human_review --> finalize;
        planner --> worker;
        reviewer -.-> finalize;
        reviewer -.-> human_review;
        reviewer -.-> worker;
        worker --> reviewer;
        finalize --> __end__;
        classDef default fill:#f2f0ff,line-height:1.2
        classDef first fill-opacity:0
        classDef last fill:#bfb6fc
```

The same graph with the decisions labelled:

```mermaid
flowchart TD
    S([start]) --> planner
    planner --> worker
    worker --> reviewer
    reviewer -- "approved" --> finalize
    reviewer -- "rejected, fewer than 2 rejections" --> worker
    reviewer -- "rejected twice, best draft very poor" --> human_review
    reviewer -- "rejected twice, best draft not that bad, or no usable draft" --> finalize
    human_review -- "human accepts or rejects" --> finalize
    finalize --> E([end])
```

The graph is built and compiled in `build_graph()` in `agent.py`. The conditional edge is the function `after_review`. It reads the status, the rejection counter and the quality of the best draft so far, and returns `"worker"`, `"human_review"` or `"finalize"`.

## What happens when the reviewer rejects twice

There is no third attempt. Python counts rejections (`max_rejections = 2`), and when the counter reaches the cap the router stops sending work back to the worker. It then looks at the **best draft so far** (the attempt with the fewest problems, later attempts win ties) and chooses one of three paths:

| Situation after the second rejection | Next node | Final status |
|---|---|---|
| Best draft is **not that bad** (still misses the checklist, but is close) | `finalize` | `best_effort`: the best draft is returned, marked NOT APPROVED, with the unresolved feedback |
| Best draft is **very poor** | `human_review` | `human_approved` or `human_rejected`, depending on the answer |
| No usable draft exists (for example Ollama was down) | `finalize` | `failed`: nothing to return, and nothing for a human to judge |

A draft counts as **very poor** if any of these is true (the three constants are at the top of `agent.py`):

| Check | Default |
|---|---|
| Fewer than half of the checklist items are met | `MIN_MET_RATIO = 0.5` |
| Far too short | under 0.5 times the minimum words (`TOO_SHORT_BELOW`) |
| Far too long | over 1.5 times the maximum words (`TOO_LONG_ABOVE`) |
| The review could not be read, so the draft was never checked | always counts as very poor |

**Why this design.** I chose not to stop early on repeated drafts or model errors. Instead the cap is simple and visible, and the human is only involved when the result is too weak to hand back on its own. A person is a poor fit for the case that is merely imperfect, because every run would stop and wait.

**Real log, best draft returned** (`batch.txt`, gradient descent, 100 to 220 words):

```
VERDICT: REJECTED (rejection 1 of 2)
[ROUTER] rejected 1 of 2 -> back to worker
VERDICT: REJECTED (rejection 2 of 2)
[ROUTER] rejection limit reached, best draft is not that bad -> finalize (best draft, not approved)
Status: NOT APPROVED, the best draft is returned
Attempts: 2 | Rejections: 2
  attempt 1: 192 words, 2/3 checklist items met, rejected
  attempt 2: 171 words, 2/3 checklist items met, rejected
```

The same path happened for the central limit theorem task (2 of 4 items met on both attempts).

**Real log, human review** (`run_human.txt`, DNS resolution, 10 to 12 words, run on 2026-12-24, lines condensed):

```
Python word count: 47 (allowed 10-12) -> OUT OF RANGE
VERDICT: REJECTED (rejection 1 of 2)
[ROUTER] rejected 1 of 2 -> back to worker
Python word count: 42 (allowed 10-12) -> OUT OF RANGE
VERDICT: REJECTED (rejection 2 of 2)
[ROUTER] rejection limit reached, best draft is too poor -> human_review
Why a human is needed:
  - far too long: 42 words, need at most 12
Accept this draft anyway? (yes/no): yes
Human ACCEPTED the draft.
Status: ACCEPTED by a human (the reviewer never approved it)
Attempts: 2 | Rejections: 2
  attempt 1: 47 words, 2/3 checklist items met, rejected
  attempt 2: 42 words, 2/3 checklist items met, rejected
```

"Accepted by a human" does not mean the checklist was met or the length rule was kept. The person overrode the verdict, and the status text says so. In all three runs recorded in `run_human.txt` I typed `yes`. The "human rejects" path is covered by pytest only (`test_very_bad_draft_rejected_by_the_human`).

The same file holds a second trigger, a range the local model cannot reach (5000 to 5200 words): drafts of 401 and then 777 words, reason `far too short: 777 words, need at least 5000`. See [Human-review runs](#human-review-runs).

> **About `human.txt`.** It is an older log, recorded before the fixes described in the failure note (the planner wrote a 5-item checklist and the reviewer replies were unreadable, so the reason for human review was "never checked"). I kept it as the "before" evidence. The routing code is the same as in `run_human.txt`.

## Example runs

All runs below use `llama3.2` through Ollama. `batch.txt` is one command, `python agent.py --file tasks.txt --no-human --log batch.txt`.

| # | Topic (range, extra rule) | Attempts | Words | Items met | Result | Time |
|---|---|---|---|---|---|---|
| 1 | binary search (100-220) | 1 | 198 | 3/3 | Approved | 117 s |
| 2 | the Pythagorean theorem (100-220) | 1 | 147 | 3/3 | Approved | 128 s |
| 3 | supply and demand (100-220) | 1 | 187 | 3/3 | Approved | 108 s |
| 4 | photosynthesis (100-220) | 1 | 145 | 3/3 | Approved | 101 s |
| 5 | gradient descent (100-220) | 2 | 192, 171 | 2/3, 2/3 | **Best draft, not approved** | 171 s |
| 6 | TCP three-way handshake (100-220) | 1 | 177 | 3/3 | Approved | 122 s |
| 7 | what causes tides (100-220, "use an analogy") | 2 | 155, 155 | 3/4, 4/4 | **Approved after one rejection** | 177 s |
| 8 | the central limit theorem (100-220, banned word "average") | 2 | 189, 164 | 2/4, 2/4 | **Best draft, not approved** | 165 s |
| 9 | DNS resolution (100-101) | 1 | 101 | 3/3 | Approved | 64 s |

Totals: 9 tasks, 6 approved first time, 1 approved after one rejection, 2 returned as best draft, 0 sent to a human. All 12 drafts were inside the word range, and all 12 reviewer replies were readable JSON. The whole batch took about 19 minutes.

### Example A: approved first time (task 1, binary search)

```
Python word count: 198 (allowed 100-220) -> OK
[MET] Binary search is an efficient algorithm for finding an item in a sorted list.
[MET] It works by repeatedly dividing the list in half until the target item is found.
[MET] It assumes the list is sorted, which can be a common source of error.
VERDICT: APPROVED
[ROUTER] approved -> finalize
```

### Example B: rejected once, then approved (task 7, tides)

The extra rule "Use an analogy from everyday life" was added to the checklist by Python (`Python added the extra requirement to the checklist.`).

```
Attempt 1: 155 words, 3/4 items met
  [NOT MET] Use an analogy from everyday life.
        evidence: "Imagine a stretchy blanket that wraps around the Earth, with the Moon sitting on one end o"
        (warning: marked NOT MET, but the evidence is a real quote from the draft, so the reviewer may be wrong)
VERDICT: REJECTED (rejection 1 of 2)
[ROUTER] rejected 1 of 2 -> back to worker

Attempt 2: 155 words, 4/4 items met
  [MET] Use an analogy from everyday life.
        evidence: "Imagine a stretchy blanket that wraps around the Earth, with the Moon sitting on one end o"
VERDICT: APPROVED
```

The loop worked, but the approval did not come from a better draft. The analogy sentence is the same in both attempts. The reviewer simply changed its mind. See the failure note.

### Example C: rejected twice, best draft returned (task 5)

See the log in the previous section.

### Example D: human review

See the log in the previous section, and the table below.

### Human-review runs

Three runs are appended in `run_human.txt`. All use the current version of the agent. In every run the router chose `human_review` because the best draft was far outside the word range, not because the review was unreadable.

| Started | Task | Words per attempt | Items met | Why a human was asked | Answer | Time |
|---|---|---|---|---|---|---|
| 2026-12-23 22:58 | DNS resolution, 10-12 words | 55, 53 | 2/3, 2/3 | far too long: 53 words, need at most 12 | yes | 238 s |
| 2026-12-23 23:02 | DNS resolution, 5000-5200 words | 401, 777 | 3/3, 3/3 | far too short: 777 words, need at least 5000 | yes | 1430 s |
| 2026-12-24 14:23 | DNS resolution, 10-12 words | 47, 42 | 2/3, 2/3 | far too long: 42 words, need at most 12 | yes | 132 s |

In the 5000-5200 run the reviewer marked all three checklist items MET on both attempts. Only Python's word count rejected the drafts, which shows why the length rule lives in code. The worker could not get past 777 words in one reply, so a range like this is likely to end in human review (one run, so I cannot say it always does). That run also took about 24 minutes.

## Failure mode note

**What I found.** The graph itself behaves correctly: the cap holds, the routes fire, and every status is printed. The weak point is that **"approved" only means "the draft matches the checklist, as judged by a small model"**, and both the checklist and the judgments proved unreliable. I saw this in four connected ways.

**1. The checklist does not always cover the task.** The task asks for a definition, an example and a limitation. By my reading of the logged checklists, only 4 of the 9 contained all three (tasks 2, 3, 8 and 9). The others replaced the example or the limitation with a different fact. For tides (task 7) the checklist was "definition, the Moon's pull, the Sun's pull, analogy", so it never asked for an example or a limitation. The reviewer can only check what is on the list, so a draft can be approved without ever being checked for those parts. The planner also broke its own rule once: the photosynthesis checklist contains "such as deep-sea vents" although the prompt says not to use "such as".

**2. The reviewer is inconsistent, and sometimes wrong.** Across 12 reviews and 40 checklist judgments, 33 were MET and 7 were NOT MET. Looking at the 7:

- 4 cited a real sentence from the draft as their evidence, and the log flags them with a warning. In tides, the same analogy sentence was NOT MET on attempt 1 and MET on attempt 2. In the central limit theorem task, the draft says "the central limit theorem assumes that the sample size is sufficiently large", which is nearly the checklist item word for word, yet the item was NOT MET on both attempts.
- 2 were the rule `Do not use the word "average"` in task 8. The reviewer marked it NOT MET with **empty evidence**, but the word "average" appears in neither draft.
- 1 cited an elided quote ending in "...", which cannot match the draft.

Also, 4 MET judgments cited evidence that is not an exact piece of the draft. Two (task 9) differ only in the final punctuation. Two (task 5, same item on both attempts) quote a sentence about machine learning that is not in the draft at all.

The three runs in `run_human.txt` show the same pattern. They hold 6 reviews and 18 judgments (14 MET, 4 NOT MET, 0 unreadable replies). All 4 NOT MET judgments were on the same item, "DNS resolution is not instantaneous, as it relies on DNS servers", and all 4 cited a sentence that is really in the draft. In the first 10-12 word run, attempt 1 contained that exact sentence word for word and the reviewer still said NOT MET, quoting it back as its own evidence. In the other three cases the draft was a near copy (attempt 1 of the second 10-12 run) or dropped half of the sentence (the other two), so those verdicts are arguable. The reviewer's notes are printed but not sent to the worker, and one of them is wrong about the draft: for the last run's attempt 2 it says the draft "incorrectly states that DNS resolution relies on DNS servers", but that draft contains no such statement. These wrong verdicts did not change any outcome in these runs, because the drafts were out of range anyway and Python rejected them.

**3. The feedback does not make the worker change much.** The feedback is built by Python from facts, but for a failed item it only repeats the checklist item ("Not satisfied: ..."). The second drafts in tasks 5, 7 and 8 are almost the same text as the first: task 5 and task 8 mostly dropped a closing sentence, and task 7's second draft has the same word count (155) and the same analogy. A rejection therefore often just re-rolls the reviewer's opinion.

**4. The checklist items are written as answer sentences, so the worker copies them.** In the two 10-12 word DNS runs (4 drafts) the first two checklist sentences appear word for word in every draft (for example "DNS resolution is the process of finding a domain's IP address."), and in the batch the first sentence of the DNS draft in task 9 is also a copy of its checklist item. The reviewer's evidence then trivially matches, which makes a MET verdict look more convincing than it is. In the 10-12 word task the worker also produced 42 to 55 words although the length target was 10, because the three checklist sentences alone are about 35 words.

**Why it happens.** `llama3.2` is a small model. It cannot reliably separate "the draft says this" from "this is true", it drifts when asked to write a checklist, and a model reading its own checklist is a weak judge of negative rules such as a banned word. Python already does this better: counting words works, banned words could be checked with a plain string search, and the definition/example/limitation items could be fixed in code.

**What I changed after the first runs.**

| Problem in the first version (logs not kept in the repo) | Change | Result in `batch.txt` |
|---|---|---|
| Every draft missed the word range: 170 and 191 words for 100-150, 224 and 227 for 100-200, 113 and 122 for 100-101 | Ask for about 65% of the maximum, and tell the worker to remove sentences when too long (`TARGET_SHARE = 0.65`) | 0 of 12 drafts out of range |
| Planner wrote 5 items with extras, and the reviewer's JSON was unreadable in both reviews of the 2000-2200 run (4 unreadable replies, kept in `human.txt`) | Exactly 3 checklist items, JSON mode for the planner and reviewer, a different temperature on the retry | 0 unreadable replies in 12 reviews (and 0 in the 6 reviews of `run_human.txt`) |
| Free-text reviewer notes sent to the worker gave bad advice | The worker only receives facts built by Python; the note is printed in the log only | Feedback is now consistent, but see point 3 above |
| Reviewer approved or rejected with no way to see why | The log prints an evidence quote per item, whether the quote is in the draft, and a warning when a NOT MET verdict cites a real quote | The 4 warnings above are how I found problem 2 |

**What I did not fix.** The checklist still depends on the model, the reviewer is still the same small model, and the banned-word rule is still judged by the LLM. If I continued, I would build the three required items in Python from the task, use the planner only for topic details, and check banned words with a string search.

**Checks I would do before trusting any approved text.** No agent here fact-checks the content. Some checklist lines state facts that a reader should verify against a textbook, for example the definition of the central limit theorem in task 8, the claim about replay attacks in the TCP checklist (task 6), and the example IP address in the DNS draft (task 9).

## Design decisions

| Decision | Why |
|---|---|
| Python sets the verdict, the LLM only judges checklist items | A weak model cannot approve a draft that is too long or has an unmet item. Pytest proves it (`test_python_rejects_wrong_length_even_if_reviewer_approves`). |
| Word count in code | The model cannot count words, and Python can. |
| Checklist items are numbered and checked in order, and a missing item counts as NOT MET | An incomplete reviewer reply cannot pass. |
| An unreadable review counts as a rejection | It cannot bypass the cap. |
| Rejection cap of 2 | Each retry takes about a minute on a local model, and a third attempt rarely changed the result in the logs. |
| Best draft chosen by fewest problems, later attempt wins a tie | A later attempt is not always better. In the 10-12 word run both attempts met 2 of 3 items, and the tie goes to the later one. |
| Human only when the best draft is very poor | Merely imperfect drafts are returned with the unresolved feedback instead of stopping every run. |
| Local `llama3.2` only | Free, private, no rate limits, and the same behaviour every time it is run. |

## How to Run

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2
```

`requirements.txt` contains `openai`, `langgraph`, `python-dotenv` and `pytest`. [Ollama](https://ollama.com) must be installed and running. No API key is needed.

### 2. Run the agent

```powershell
python agent.py "binary search" --min-words 100 --max-words 220
python agent.py "what causes tides" --min-words 100 --max-words 220 --extra "Use an analogy from everyday life."
python agent.py --file tasks.txt --no-human --log batch.txt
python agent.py "DNS resolution" --min-words 10 --max-words 12 --log run_human.txt   # very likely ends in human review
python agent.py --diagram                                                            # prints and saves the graph
```

Everything printed is also saved to a log file next to `agent.py`. A run takes one to a few minutes on a local model.

| Option | Meaning |
|---|---|
| `--min-words`, `--max-words` | Length rule checked by Python (default 100 and 150) |
| `--extra` | An extra requirement. Python adds it to the checklist. |
| `--max-rejections` | Rejection cap (default 2) |
| `--no-human` | Never wait for a person: a very poor draft is rejected automatically |
| `--file` | Text file with one task per line, written as `topic \| min \| max \| extra` (`#` starts a comment) |
| `--log` | Log file name, saved next to `agent.py` (appended to on every run) |
| `--diagram` | Print the Mermaid graph and save it as `diagram.mmd` |

If a run ends in human review, the program stops and asks `Accept this draft anyway? (yes/no)`. Use `--no-human` for unattended batches.

### 3. Run the tests

```powershell
python -m pytest -v
```

The tests use a scripted fake model, so they need no Ollama and no internet. See [Testing](#testing) for the real output.

## Testing

```powershell
python -m pytest -v
```

The tests replace the model with a scripted fake, so they need no Ollama and no internet. Real output:

```
test_agent.py::test_badness_thresholds PASSED                              [ 10%]
test_agent.py::test_approved_first_time PASSED                             [ 20%]
test_agent.py::test_python_rejects_wrong_length_even_if_reviewer_approves PASSED [ 30%]
test_agent.py::test_reviewer_cannot_approve_an_unmet_item PASSED           [ 40%]
test_agent.py::test_not_so_bad_returns_best_draft_without_asking_a_human PASSED [ 50%]
test_agent.py::test_very_bad_draft_goes_to_a_human_who_accepts PASSED      [ 60%]
test_agent.py::test_very_bad_draft_rejected_by_the_human PASSED            [ 70%]
test_agent.py::test_unreadable_reviewer_goes_to_a_human PASSED             [ 80%]
test_agent.py::test_no_usable_draft_fails_without_asking_a_human PASSED    [ 90%]
test_agent.py::test_planner_cannot_drop_the_extra_requirement PASSED       [100%]

10 passed in 7.97s
```

| Test | What it proves |
|---|---|
| `test_python_rejects_wrong_length_even_if_reviewer_approves` | The LLM cannot override the length rule, and the feedback reaches the worker |
| `test_reviewer_cannot_approve_an_unmet_item` | One unmet checklist item blocks approval |
| `test_not_so_bad_returns_best_draft_without_asking_a_human` | After two rejections, a draft that is not that bad is returned without a human, and there is no third attempt |
| `test_very_bad_draft_goes_to_a_human_who_accepts` / `..._rejected_by_the_human` | Both human outcomes |
| `test_unreadable_reviewer_goes_to_a_human` | A never-checked draft is not returned silently |
| `test_no_usable_draft_fails_without_asking_a_human` | No draft means `failed`, with no human prompt |
| `test_planner_cannot_drop_the_extra_requirement` | Python re-adds an extra rule the planner left out |

## Project files

```
agent.py            state, agents, router, build_graph(), command line
test_agent.py       tests with a scripted fake model
tasks.txt           the 9 tasks used in the batch run
requirements.txt    libraries
diagram.png         picture of the graph (shown in this README)
diagram.mmd         graph generated by --diagram
batch.txt           full log of the 9-task batch run
run_human.txt       log of three human-review runs (current version)
human.txt           older human-review log, kept as the 'before' evidence
```

## Limitations

- **Approval is weaker than it looks.** It means the draft matched a model-written checklist, not that the text is correct or complete (see the failure note).
- **Small model.** `llama3.2` is inconsistent as a reviewer, and a different run of the same task can give a different outcome.
- **Not fact-checked.** Nothing verifies the content of a draft against a source.
- **Length target is tuned on a handful of runs.** The 65% target worked on the 9 tasks in `batch.txt` and may need adjusting for other models or ranges.
- **Slow.** Each task took 64 to 177 seconds on this machine.
- **Small sample.** Nine tasks in one batch is enough to show the behaviour, not to measure how often each outcome happens.
- **The human prompt was answered `yes` every time** in the recorded runs. The reject path is tested with pytest only.
- **Very long ranges do not work.** The local model stopped at 777 words when asked for 5000 or more, and that run took about 24 minutes.
- **`human.txt` is an older log** from before the fixes, kept only as evidence.

## Future improvements

- Build the definition, example and limitation items in Python, and use the planner only for topic details.
- Check banned words and required words with a plain string search before asking the model.
- Make the feedback say what to change, not only which item failed, and detect when a retry returns the same text.
- Use a larger model for the reviewer than for the worker, and compare how often each approves.
- Make the worker use the checklist as a list of things to cover, not sentences to copy, and give it a different retry prompt when the previous draft is almost identical.
