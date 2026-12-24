import json
import agent


def words(n):
    return " ".join(["word"] * n)


def no_human(draft, reasons):
    raise AssertionError("a human should not have been asked")


def make_fake(drafts, verdicts, checklist=None, worker_error=False):
    """Fake model. The last draft or verdict repeats when the lists run out."""
    drafts, verdicts = list(drafts), list(verdicts)
    seen = {"worker_prompts": []}

    def fake(messages, temperature=0,json_mode=False):
        prompt = messages[-1]["content"]
        if '{"checklist"' in prompt:
            return json.dumps({"checklist": checklist or
                               ["definition", "example", "limitation"]})
        if "Write only the explanation text" in prompt:
            seen["worker_prompts"].append(prompt)
            if worker_error:
                raise RuntimeError("model down")
            return drafts.pop(0) if len(drafts) > 1 else drafts[0]
        if '{"checks"' in prompt:
            v = verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]
            if v == "garbage":
                return "not json at all"
            return json.dumps({"checks": [{"item": "x", "met": m, "evidence": "e"}
                                          for m in v], "feedback": ""})
        raise AssertionError("unexpected prompt: " + prompt[:60])
    return fake, seen


def entry(**changes):
    h = {"draft": "x", "words": 120, "words_ok": True, "met": 3, "total": 3,
         "review_failed": False, "attempt": 1}
    h.update(changes)
    return h


def test_badness_thresholds():
    assert agent.badness(entry(), 100, 150) == []
    assert agent.badness(entry(words=90, words_ok=False), 100, 150) == []   # slightly short is not "bad"
    assert agent.badness(entry(met=1), 100, 150)                            # 1 of 3 items
    assert agent.badness(entry(words=10, words_ok=False), 100, 150)         # far too short
    assert agent.badness(entry(words=400, words_ok=False), 100, 150)        # far too long
    assert agent.badness(entry(review_failed=True, met=0), 100, 150)        # never checked


def test_approved_first_time(monkeypatch):
    fake, _ = make_fake([words(130)], [[True, True, True]])
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic")
    assert state["status"] == "approved"
    assert state["rejections"] == 0
    assert len(state["history"]) == 1


def test_python_rejects_wrong_length_even_if_reviewer_approves(monkeypatch):
    fake, seen = make_fake([words(10), words(130)], [[True, True, True]])
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic")
    assert state["rejections"] == 1
    assert state["status"] == "approved"
    assert "Too short" in seen["worker_prompts"][1]   # feedback reached the worker


def test_reviewer_cannot_approve_an_unmet_item(monkeypatch):
    fake, _ = make_fake([words(130)], [[True, False, True], [True, True, True]])
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic")
    assert state["rejections"] == 1
    assert state["status"] == "approved"


def test_not_so_bad_returns_best_draft_without_asking_a_human(monkeypatch):
    fake, seen = make_fake([words(130)], [[True, False, True]])   # 2 of 3 met, good length
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic", max_rejections=2)
    assert state["status"] == "best_effort"
    assert state["final"] == words(130)
    assert len(state["history"]) == 2
    assert len(seen["worker_prompts"]) == 2           # no third attempt


def test_very_bad_draft_goes_to_a_human_who_accepts(monkeypatch):
    fake, seen = make_fake([words(10)], [[True, True, True]])     # far too short
    asked = []
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human",
                        lambda draft, reasons: asked.append(reasons) or True)
    state = agent.run_team("topic", max_rejections=2)
    assert len(asked) == 1 and asked[0]               # asked once, with reasons
    assert state["status"] == "human_approved"
    assert state["final"] == words(10)
    assert len(seen["worker_prompts"]) == 2           # no third attempt


def test_very_bad_draft_rejected_by_the_human(monkeypatch):
    fake, _ = make_fake([words(10)], [[True, True, True]])
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", lambda draft, reasons: False)
    state = agent.run_team("topic", max_rejections=2)
    assert state["status"] == "human_rejected"
    assert state["final"] == ""


def test_unreadable_reviewer_goes_to_a_human(monkeypatch):
    fake, _ = make_fake([words(130)], ["garbage"])
    asked = []
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human",
                        lambda draft, reasons: asked.append(reasons) or False)
    state = agent.run_team("topic", max_rejections=2)
    assert len(asked) == 1
    assert state["status"] == "human_rejected"


def test_no_usable_draft_fails_without_asking_a_human(monkeypatch):
    fake, _ = make_fake([words(10)], [[True, True, True]], worker_error=True)
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic", max_rejections=2)
    assert state["status"] == "failed"
    assert state["final"] == ""


def test_planner_cannot_drop_the_extra_requirement(monkeypatch):
    fake, _ = make_fake([words(130)], [[True, True, True, True]])
    monkeypatch.setattr(agent, "ask_llm", fake)
    monkeypatch.setattr(agent, "ask_human", no_human)
    state = agent.run_team("topic", extra="Use a cooking analogy.")
    assert any("cooking analogy" in item for item in state["plan"])