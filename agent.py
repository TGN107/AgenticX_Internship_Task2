import argparse
import json
import re
import sys
import os
import time
from datetime import datetime
from typing import TypedDict
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

HERE = os.path.dirname(os.path.abspath(__file__))

# Local model through Ollama. No internet and no API key needed.
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "llama3.2"

# When is the best draft "too bad" and sent to a human?
MIN_MET_RATIO = 0.5      # fewer than this share of checklist items met
TOO_SHORT_BELOW = 0.5    # fewer words than this share of min_words
TOO_LONG_ABOVE = 1.5     # more words than this multiple of max_words
STRICT_EVIDENCE = False  # True = "met" counts only if its evidence quote is in the draft
HUMAN_MODE = "ask"       # "ask" = wait for you at the keyboard, "reject" = no human available
TARGET_SHARE = 0.65      # ask for this share of max_words: llama3.2 overshoots by 12-50% in the logs

DEFAULT_CHECKLIST = [
    "Gives a clear definition of the topic in plain words",
    "Includes one concrete example",
    "Mentions one limitation or common misunderstanding",
]

STATUS_TEXT = {
    "approved": "APPROVED by the reviewer",
    "human_approved": "ACCEPTED by a human (the reviewer never approved it)",
    "human_rejected": "REJECTED by a human, no text returned",
    "best_effort": "NOT APPROVED, the best draft is returned",
    "failed": "FAILED, no usable draft was written",
}


# ---------- 1. STATE (shared by all agents) ----------
class TeamState(TypedDict):
    """State shared by every agent. Each node returns only the fields it changes."""
    task: str
    extra: str
    min_words: int
    max_words: int
    plan: list            # checklist written by the planner
    draft: str            # latest draft from the worker
    word_count: int
    review: dict          # latest review: feedback and approved flag
    rejections: int       # how many times the reviewer said no
    max_rejections: int   # hard cap, enforced by Python
    history: list         # every attempt and its review, in order
    final: str
    status: str           # start / rejected / approved / human_approved /
                          # human_rejected / best_effort / failed


# ---------- helpers ----------
def ask_llm(messages, temperature=0, json_mode=False):
    last_error = None
    for attempt in range(2):
        try:
            options = {}
            if json_mode and attempt == 0:      # JSON mode, dropped on the retry
                options["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=temperature, **options)
            return (response.choices[0].message.content or "").strip()
        except Exception as error:
            last_error = error
            print(f"  (model call failed: {str(error)[:80]})")
            time.sleep(2)
    raise last_error


def clean(text):
    return " ".join(text.lower().split())


def count_words(text):
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


def parse_json(raw):
    return json.loads(raw[raw.find("{"):raw.rfind("}") + 1])


def target_words(lo, hi):
    return max(lo, round(TARGET_SHARE * hi))


def clean_draft(text):
    """Remove chatty openers like 'Here is the explanation:' and markdown bold."""
    lines = text.strip().splitlines()
    while lines and re.match(r"^(here is|here's|sure|certainly|okay)\b",
                             lines[0].strip(), re.I):
        lines.pop(0)
    return "\n".join(lines).replace("**", "").strip().strip('"').strip()


def validate_checks(data, plan):
    """Guard for the reviewer's output: exactly one result per checklist item."""
    raw = data.get("checks")
    if not isinstance(raw, list) or not raw:
        raise ValueError("reviewer returned no checks list")
    results = []
    for i, item in enumerate(plan):
        c = raw[i] if i < len(raw) and isinstance(raw[i], dict) else {}
        met = c.get("met")
        met = met is True or str(met).strip().lower() in ("true", "yes")
        results.append({"item": item, "met": met,
                        "evidence": str(c.get("evidence", "")).strip()})
    return results


def best_attempt(history):
    """The attempt with the fewest problems (later attempts win ties)."""
    usable = [h for h in history if h["draft"].strip()]
    if not usable:
        return None

    def problems(h):
        return (h["total"] - h["met"]) + (0 if h["words_ok"] else 1)

    return min(usable, key=lambda h: (problems(h), -h["attempt"]))


def badness(h, lo, hi):
    """Reasons why a draft is too poor to return without a human. Empty list = not that bad."""
    reasons = []
    if h.get("review_failed"):
        reasons.append("the review could not be read, so this draft was never checked")
    elif h["total"] and h["met"] / h["total"] < MIN_MET_RATIO:
        reasons.append(f"only {h['met']} of {h['total']} checklist items are met")
    if h["words"] < TOO_SHORT_BELOW * lo:
        reasons.append(f"far too short: {h['words']} words, need at least {lo}")
    if h["words"] > TOO_LONG_ABOVE * hi:
        reasons.append(f"far too long: {h['words']} words, need at most {hi}")
    return reasons


# ---------- 2. NODES (the agents) ----------
def planner(state):
    """Planner agent: turn the task into a 3-item checklist (definition, example,
    limitation). Uses the default checklist if the reply is unusable, and Python
    adds the extra requirement if the planner left it out."""
    print("\n=== PLANNER: turning the task into a checklist ===")
    print("Task:", state["task"])
    messages = [
        {"role": "system", "content":
            "You are a planner. You turn a writing task into a short checklist "
            "that a reviewer can check by reading the draft."},
        {"role": "user", "content":
            f"Task: {state['task']}\n\n"
            "Write EXACTLY 3 checklist items, in this order:\n"
            "1. the definition\n"
            "2. the concrete example\n"
            "3. the limitation or common misunderstanding\n"
            "Rules:\n"
            "- Each item is one short sentence (under 20 words) about this topic.\n"
            "- Do not use 'such as' and do not list options.\n"
            "- Do not add any other item. Do not mention the word count.\n"
            'Return only JSON: {"checklist": ["...", "...", "..."]}'}]
    items = []
    try:
        data = parse_json(ask_llm(messages, json_mode=True))
        items = [str(i).strip() for i in data.get("checklist", [])
                 if str(i).strip()][:3]
        if len(items) < 3:
            items = []
    except Exception as error:
        print("  Planner output unusable:", error)
    if not items:
        print("  Using the default checklist.")
        items = list(DEFAULT_CHECKLIST)

    extra = state["extra"].strip()
    if extra and not any(extra.lower() in i.lower() for i in items):
        items.append(extra)
        print("  Python added the extra requirement to the checklist.")

    print("Checklist:")
    for item in items:
        print("  -", item)
    print(f"Length rule (checked by Python): {state['min_words']} to "
          f"{state['max_words']} words")
    return {"plan": items}


def worker(state):
    """Worker agent: write the draft. On a retry it also gets the previous draft
    and the feedback that Python built from the review."""
    attempt = len(state["history"]) + 1
    print(f"\n=== WORKER: writing the draft (attempt {attempt}) ===")
    lo, hi = state["min_words"], state["max_words"]
    target = target_words(lo, hi)
    checklist = "\n".join(f"- {i}" for i in state["plan"])
    prompt = (f"Task: {state['task']}\n\nYour text must satisfy:\n{checklist}\n"
              f"Length: between {lo} and {hi} words. You tend to write too much, "
              f"so aim for about {target} words and stop there.\n\n")
    if state["draft"] and state["review"]:
        wc = state["word_count"]
        if wc > hi:
            fix = (f"It is too long ({wc} words). Shorten it to about {target} "
                   "words by removing the least important sentences. "
                   "Do not add anything new.")
        elif wc < lo:
            fix = (f"It is too short ({wc} words). Expand it to about {target} "
                   "words.")
        else:
            fix = ""
        prompt += (f"Your previous draft ({wc} words):\n{state['draft']}\n\n"
                   "A reviewer rejected it. Problems:\n"
                   f"{state['review'].get('feedback', '')}\n{fix}\n"
                   "Rewrite the whole text. Keep what was already correct.\n\n")
    prompt += ("Write only the explanation text, as one or two paragraphs. "
               "No title, no heading and no introduction line such as 'Here is'.")
    messages = [
        {"role": "system", "content":
            "You are a clear, accurate writer for first-year students."},
        {"role": "user", "content": prompt}]
    try:
        draft = clean_draft(ask_llm(messages, temperature=0.3))
    except Exception as error:
        print("  Worker failed:", error)
        draft = state["draft"]          # keep the old draft
    words = count_words(draft)
    print(f"Draft ({words} words):\n{draft}")
    return {"draft": draft, "word_count": words}


def reviewer(state):
    """Reviewer agent: Python counts the words, the LLM marks each checklist item
    MET or NOT MET with evidence, and Python sets the verdict (approved only if
    the length is in range and every item is MET)."""
    attempt = len(state["history"]) + 1
    print(f"\n=== REVIEWER: checking attempt {attempt} ===")
    draft, plan = state["draft"], state["plan"]
    lo, hi = state["min_words"], state["max_words"]

    # Python checks the length (a fact, not an opinion)
    words = count_words(draft)
    words_ok = lo <= words <= hi
    print(f"  Python word count: {words} (allowed {lo}-{hi}) -> "
          f"{'OK' if words_ok else 'OUT OF RANGE'}")

    # The LLM only judges the checklist items
    checks, llm_note, reviewer_failed = [], "", False
    if draft.strip():
        numbered = "\n".join(f"{n}. {i}" for n, i in enumerate(plan, 1))
        prompt = (
            f"Task: {state['task']}\n\nDraft:\n{draft}\n\n"
            f"Checklist:\n{numbered}\n\n"
            f"Facts counted by code (trust these): the draft has {words} words; "
            f"the allowed range is {lo} to {hi}.\n\n"
            "For EACH checklist item, in the same order, decide whether the "
            "draft satisfies it.\n"
            "Rules:\n"
            "- Judge only from the draft text above.\n"
            "- met is true if the draft clearly satisfies the item as written. "
            "Do not ask for more than the item says.\n"
            "- evidence is a short phrase copied from the draft, or the reason "
            "the item is missing.\n"
            'Return only JSON: {"checks": [{"item": "...", "met": true, '
            '"evidence": "..."}], "feedback": "one or two sentences saying '
            'exactly what to fix"}')
        messages = [
            {"role": "system", "content":
                "You are a strict but fair reviewer. You never approve work that "
                "does not clearly meet the checklist."},
            {"role": "user", "content": prompt}]
        for temp in (0, 0.4):           # the retry uses a different temperature
            try:
                data = parse_json(ask_llm(messages, temperature=temp,
                                          json_mode=True))
                checks = validate_checks(data, plan)
                llm_note = str(data.get("feedback", "")).strip()
                break
            except Exception as error:
                print("  Reviewer output unreadable:", error)
        else:
            reviewer_failed = True

    for c in checks:
        grounded = bool(c["evidence"]) and clean(c["evidence"]) in clean(draft)
        if STRICT_EVIDENCE and c["met"] and not grounded:
            c["met"] = False
            c["evidence"] += " (not found in the draft)"
        print(f"  [{'MET' if c['met'] else 'NOT MET'}] {c['item']}")
        print(f"        evidence: \"{c['evidence'][:90]}\" "
              f"(quote found in draft: {'yes' if grounded else 'no'})")
        if not c["met"] and grounded and len(c["evidence"]) > 40:
            print("        (warning: marked NOT MET, but the evidence is a real "
                  "quote from the draft, so the reviewer may be wrong)")

    # Python makes the verdict, not the LLM
    unmet = [c for c in checks if not c["met"]]
    approved = bool(draft.strip()) and words_ok and bool(checks) and not unmet

    problems = []
    if not draft.strip():
        problems.append("The draft is empty.")
    elif words < lo:
        problems.append(f"Too short: {words} words, need at least {lo}.")
    elif words > hi:
        problems.append(f"Too long: {words} words, need at most {hi}.")
    for c in unmet:
        problems.append(f"Not satisfied: {c['item']}.")
    if reviewer_failed:
        problems.append("The review could not be read, so check every "
                        "checklist item yourself.")
    feedback = " ".join(problems)    # built from facts only, sent to the worker
    if llm_note and not approved:
        print("  Reviewer note (shown here, not sent to the worker):", llm_note)

    rejections = state["rejections"] + (0 if approved else 1)
    if approved:
        print("  VERDICT: APPROVED")
    else:
        print(f"  VERDICT: REJECTED (rejection {rejections} of "
              f"{state['max_rejections']})")
        print("  Feedback for the worker:", feedback)

    entry = {"attempt": attempt, "draft": draft, "words": words,
             "words_ok": words_ok, "met": len(checks) - len(unmet),
             "total": len(plan), "feedback": feedback,
             "review_failed": reviewer_failed,
             "verdict": "approved" if approved else "rejected"}
    return {"review": {"feedback": feedback, "approved": approved},
            "rejections": rejections,
            "status": "approved" if approved else "rejected",
            "history": state["history"] + [entry]}


def ask_human(draft, reasons):
    """Return True if the human accepts the draft. Tests replace this function."""
    if HUMAN_MODE == "reject":
        print("  (no human available: rejecting automatically)")
        return False
    try:
        answer = input("\nAccept this draft anyway? (yes/no): ").strip().lower()
    except EOFError:
        print("  (no keyboard input available: rejecting)")
        return False
    return answer in ("yes", "y")


def human_review(state):
    """Show a very poor best draft and the reasons, and ask a person to accept or reject it."""
    print("\n=== HUMAN REVIEW: the best draft is still too poor to return on its own ===")
    best = best_attempt(state["history"])
    reasons = badness(best, state["min_words"], state["max_words"])
    print("Why a human is needed:")
    for reason in reasons:
        print("  -", reason)
    print("Reviewer's last feedback:", state["history"][-1]["feedback"])
    print(f"\nBest draft (attempt {best['attempt']}, {best['words']} words):\n"
          f"{best['draft']}")
    if ask_human(best["draft"], reasons):
        print("  Human ACCEPTED the draft.")
        return {"status": "human_approved", "final": best["draft"]}
    print("  Human REJECTED the draft.")
    return {"status": "human_rejected", "final": ""}


# ---------- 3. THE CONDITIONAL EDGE (three outcomes) ----------
def after_review(state):
    """Conditional edge after the reviewer. Returns "finalize" if approved, "worker"
    while rejections < max_rejections, and after the cap "human_review" if the
    best draft is very poor, otherwise "finalize"."""
    if state["status"] == "approved":
        print("\n[ROUTER] approved -> finalize")
        return "finalize"
    if state["rejections"] < state["max_rejections"]:
        print(f"\n[ROUTER] rejected {state['rejections']} of "
              f"{state['max_rejections']} -> back to worker")
        return "worker"
    best = best_attempt(state["history"])
    if best is None:
        print("\n[ROUTER] rejection limit reached and no usable draft -> finalize")
        return "finalize"
    reasons = badness(best, state["min_words"], state["max_words"])
    if reasons:
        print("\n[ROUTER] rejection limit reached, best draft is too poor "
              "-> human_review")
        return "human_review"
    print("\n[ROUTER] rejection limit reached, best draft is not that bad "
          "-> finalize (best draft, not approved)")
    return "finalize"


def finalize(state):
    """Return the approved draft, the human-accepted draft, or the best draft
    marked NOT APPROVED (status "failed" if no usable draft exists)."""
    print("\n=== FINALIZE ===")
    status = state["status"]
    if status == "approved":
        print("  Returning the approved draft.")
        return {"final": state["draft"]}
    if status == "human_approved":
        print("  Returning the draft the human accepted.")
        return {"final": state["final"]}
    if status == "human_rejected":
        print("  The human rejected the draft. No text is returned.")
        return {"final": ""}
    best = best_attempt(state["history"])
    if best is None:
        print("  No usable draft was ever written.")
        return {"final": "", "status": "failed"}
    print(f"  Returning the best draft (attempt {best['attempt']}), "
          "marked NOT APPROVED.")
    return {"final": best["draft"], "status": "best_effort"}


# ---------- 4. GRAPH ----------
def build_graph():
    """Build and compile the writing-team graph.

    Nodes: planner -> worker -> reviewer, plus human_review and finalize.
    The only conditional edge leaves the reviewer. after_review() returns
    "worker" (rejected, retries left), "human_review" (rejected twice and the
    best draft is very poor) or "finalize" (approved, best draft not that bad,
    or no usable draft). human_review always continues to finalize.
    """
    builder = StateGraph(TeamState)
    builder.add_node("planner", planner)
    builder.add_node("worker", worker)
    builder.add_node("reviewer", reviewer)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "worker")
    builder.add_edge("worker", "reviewer")
    builder.add_conditional_edges("reviewer", after_review,
                                  ["worker", "human_review", "finalize"])
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


app = build_graph()


def run_team(topic, min_words=100, max_words=150, extra="", max_rejections=2):
    """Run the whole team on one topic and return the final state."""
    task = (f"Explain '{topic}' to a first-year university student in "
            f"{min_words} to {max_words} words. Include a clear definition, "
            "one concrete example and one limitation or common misunderstanding.")
    if extra:
        task += " " + extra
    return app.invoke({
        "task": task, "extra": extra,
        "min_words": min_words, "max_words": max_words,
        "plan": [], "draft": "", "word_count": 0, "review": {},
        "rejections": 0, "max_rejections": max_rejections,
        "history": [], "final": "", "status": "start",
    }, config={"recursion_limit": 2 * max_rejections + 10})


# ---------- 5. COMMAND LINE ----------
class Tee:
    """Write everything to the terminal and to the log file at the same time."""
    def __init__(self, file):
        self.file = file

    def write(self, text):
        sys.__stdout__.write(text)
        self.file.write(text)

    def flush(self):
        sys.__stdout__.flush()
        self.file.flush()


def load_jobs(path, defaults):
    """Lines look like:  topic | min words | max words | extra requirement"""
    jobs = []
    with open(os.path.join(HERE, path), encoding="utf-8") as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            job = dict(defaults, topic=parts[0])
            if len(parts) > 1 and parts[1]:
                job["min_words"] = int(parts[1])
            if len(parts) > 2 and parts[2]:
                job["max_words"] = int(parts[2])
            if len(parts) > 3:
                job["extra"] = parts[3]
            jobs.append(job)
    return jobs


def show_result(state):
    """Print the final status, every attempt and the final text."""
    print("\n" + "=" * 70)
    print("RESULT")
    print("=" * 70)
    print("Status:", STATUS_TEXT.get(state["status"], state["status"]))
    print("Attempts:", len(state["history"]), "| Rejections:", state["rejections"])
    for h in state["history"]:
        print(f"  attempt {h['attempt']}: {h['words']} words, "
              f"{h['met']}/{h['total']} checklist items met, {h['verdict']}")
    if state["status"] != "approved" and state["history"]:
        print("Unresolved feedback:", state["history"][-1]["feedback"])
    print("\nFINAL TEXT:\n" + (state["final"] or "(none)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("topics", nargs="*", help="one or more topics in quotes")
    parser.add_argument("--file", help="file with lines: topic | min | max | extra")
    parser.add_argument("--min-words", type=int, default=100)
    parser.add_argument("--max-words", type=int, default=150)
    parser.add_argument("--extra", default="", help="extra requirement")
    parser.add_argument("--max-rejections", type=int, default=2)
    parser.add_argument("--no-human", action="store_true",
                        help="never wait for a human: a too-poor draft is rejected")
    parser.add_argument("--diagram", action="store_true", help="print the graph")
    parser.add_argument("--log", default="team_log.txt")
    cli = parser.parse_args()

    if cli.min_words > cli.max_words:
        parser.error("--min-words must not be larger than --max-words")
    if cli.no_human:
        HUMAN_MODE = "reject"
    if cli.diagram:
        mermaid = app.get_graph().draw_mermaid()
        print(mermaid)
        with open(os.path.join(HERE, "diagram.mmd"), "w", encoding="utf-8") as f:
            f.write(mermaid)
        print("\nSaved to diagram.mmd")
        sys.exit()

    defaults = {"min_words": cli.min_words, "max_words": cli.max_words,
                "extra": cli.extra}
    jobs = [dict(defaults, topic=t) for t in cli.topics]
    if cli.file:
        jobs += load_jobs(cli.file, defaults)
    if not jobs:
        jobs = [dict(defaults, topic="gradient descent")]

    log_path = os.path.join(HERE, cli.log)
    with open(log_path, "a", encoding="utf-8") as file:
        sys.stdout = Tee(file)
        try:
            print(f"Run started: {datetime.now():%Y-%m-%d %H:%M:%S}")
            print(f"Saving log to: {log_path}")
            print(f"Model: {MODEL} (local, Ollama) | human mode: {HUMAN_MODE}")
            for number, job in enumerate(jobs, 1):
                print("\n" + "#" * 70)
                print(f"TASK {number} of {len(jobs)}: {job['topic']} "
                      f"({job['min_words']}-{job['max_words']} words, "
                      f"max {cli.max_rejections} rejections)")
                print("#" * 70)
                started = time.time()
                try:
                    show_result(run_team(job["topic"], job["min_words"],
                                         job["max_words"], job["extra"],
                                         cli.max_rejections))
                except Exception as error:
                    print("\nThis task failed:", error)
                print(f"\n(task {number} took {time.time() - started:.0f}s)")
            print("\nALL TASKS DONE")
        finally:
            sys.stdout = sys.__stdout__