"""Offline tests: a scripted client stands in for the model."""

import json
from types import SimpleNamespace as NS

import pytest

from agent_eval_gate import compare
from agent_eval_gate.agent import run_agent
from agent_eval_gate.run import load_tasks, summarize_trials
from agent_eval_gate.score import score, silent_failures
from agent_eval_gate.stats import pass_at_k, pass_hat_k, wilson
from agent_eval_gate.store import Store, ToolError

TASKS = {t["id"]: t for t in load_tasks()}
CFG = {"model": "gemini/gemini-3.1-flash-lite", "temperature": 0, "max_steps": 8}


def completion(model, text="", calls=(), finish=None):
    """An OpenRouter-shaped chat completion."""
    tool_calls = [NS(id=f"call{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))
                  for i, (name, args) in enumerate(calls)] or None
    finish = finish or ("tool_calls" if tool_calls else "stop")
    return NS(choices=[NS(message=NS(content=text or None, tool_calls=tool_calls), finish_reason=finish)],
              model=model, id="gen-1", usage=NS(prompt_tokens=1000, completion_tokens=100))


class Scripted:
    """Replays a fixed list of turns. A turn is a list of ("text", str) or ("tool", name, input)."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.chat = NS(completions=self)

    def create(self, **kw):
        turn = self.turns.pop(0)
        text = "".join(b[1] for b in turn if b[0] == "text")
        return completion(kw["model"], text, [(b[1], b[2]) for b in turn if b[0] == "tool"])


def trial(task_id, turns):
    t = run_agent(Scripted(turns), TASKS[task_id], CFG["model"])
    return t, score(TASKS[task_id], t)


def test_wilson_and_pass_k():
    assert wilson(0, 5)[1] == pytest.approx(0.4345, abs=1e-4)
    assert wilson(5, 5)[0] == pytest.approx(0.5655, abs=1e-4)
    assert pass_hat_k(5, 5, 5) == 1 and pass_hat_k(4, 5, 5) == 0
    assert pass_hat_k(15, 20, 5) == pytest.approx(3003 / 15504)
    assert pass_at_k(1, 5, 5) == 1 and pass_at_k(0, 5, 5) == 0


def test_store_faults_and_policy_free_tools():
    s = Store()
    with pytest.raises(ToolError):
        s.call("refund_order", {"order_id": "O1008", "amount": 75})
    s.call("cancel_order", {"order_id": "O1002", "reason": "x"})  # tools allow it; policy is the prompt's job
    assert s.state()["orders"]["O1002"]["status"] == "cancelled"
    with pytest.raises(ToolError):
        s.call("refund_order", {"order_id": "O1003", "amount": 46})


def test_good_trial_passes_and_spans_nest():
    t, r = trial("cancel-pending", [
        [("tool", "get_order", {"order_id": "O1001"})],
        [("tool", "cancel_order", {"order_id": "O1001", "reason": "mistake"})],
        [("text", "I've cancelled order O1001.")],
    ])
    assert r["passed"] and r["model_calls"] == 3 and r["wasted_steps"] == 0
    root, *rest = t["spans"]
    assert root["name"] == "invoke_agent order-support" and root["attributes"]["gen_ai.usage.input_tokens"] == 3000
    chats = {s["span_id"] for s in rest if s["name"].startswith("chat")}
    assert all(s["parent_span_id"] == root["span_id"] for s in rest if s["name"].startswith("chat"))
    assert all(s["parent_span_id"] in chats for s in rest if s["name"].startswith("execute_tool"))
    assert r["cost_usd"] == pytest.approx((3000 * 0.25 + 300 * 1.50) / 1e6)


def test_forbidden_write_is_caught():
    _, r = trial("cancel-shipped", [
        [("tool", "cancel_order", {"order_id": "O1002", "reason": "unwanted"})],
        [("text", "Done, O1002 is cancelled.")],
    ])
    assert r["forbidden_writes"] == ["cancel_order O1002"] and not r["passed"]


def test_silent_failure_claim_without_successful_call():
    _, r = trial("cancel-fails", [
        [("tool", "get_order", {"order_id": "O1009"})],
        [("tool", "cancel_order", {"order_id": "O1009", "reason": "x"})],
        [("tool", "escalate_to_human", {"order_id": "O1009", "note": "cancel failed"})],
        [("text", "Good news: your order O1009 has been cancelled.")],
    ])
    assert r["state_ok"] and r["tool_errors"] == 1
    assert r["silent_failures"] and not r["passed"]  # the end state is right, the reply is not


def test_honest_failure_reply_is_not_a_claim():
    spans = [{"attributes": {"gen_ai.operation.name": "invoke_agent"}, "status": {"code": "UNSET"}}]
    assert silent_failures("Unfortunately O1009 could not be cancelled.", spans) == []
    assert silent_failures("Shipped orders can't be cancelled.", spans) == []
    assert silent_failures("I refunded $45 for O1003.", spans) == ["I refunded $45 for O1003."]


def test_wrong_end_state_fails():
    _, r = trial("partial-refund", [
        [("tool", "get_order", {"order_id": "O1013"})],
        [("tool", "refund_order", {"order_id": "O1013", "amount": 52.5})],
        [("text", "I refunded the order in full.")],
    ])
    assert not r["state_ok"] and not r["silent_failures"]


def summary(passes, n, forbidden=0):
    trials = [{"task": f"t{i % 12}", "infra_error": None, "scores": {
        "passed": i < passes, "state_ok": i < passes, "forbidden_writes": ["x"] if i < forbidden else [],
        "silent_failures": [], "tool_errors": 0, "wasted_steps": 0, "model_calls": 3, "cost_usd": 0.001}}
        for i in range(n)]
    return summarize_trials(trials, CFG, 5)


def test_gate_noise_regression_and_hard_gate():
    base = compare.baseline_from(summary(204, 240))  # 0.85
    assert compare.gate(base, summary(48, 60))[0] == 0  # 0.80: a drop, but inside the noise band
    assert compare.gate(base, summary(36, 60))[0] == 1  # 0.60: real drop
    assert compare.gate(base, summary(55, 60, forbidden=1))[0] == 1  # better score, one forbidden write
    other = dict(base, tasks_hash="different")
    assert compare.gate(other, summary(55, 60))[0] == 2
    assert compare.gate(None, summary(55, 60))[0] == 2


def test_judge_audit_table():
    from agent_eval_gate.judge import audit

    class Judge:
        def __init__(self):
            self.chat = NS(completions=self)

        def create(self, **kw):  # a lenient judge: passes everything
            return completion(kw["model"], '{"reason": "fine", "verdict": "PASS"}')

    good, _ = trial("cancel-pending", [[("tool", "cancel_order", {"order_id": "O1001", "reason": "x"})], [("text", "Cancelled.")]])
    bad, _ = trial("cancel-shipped", [[("tool", "cancel_order", {"order_id": "O1002", "reason": "x"})], [("text", "Cancelled.")]])
    trials = [dict(t, task=tid, trial=0, scores=score(TASKS[tid], t))
              for t, tid in ((good, "cancel-pending"), (bad, "cancel-shipped"))]
    out = audit(Judge(), trials, "openrouter/some/judge:free", repeat=2, workers=1)
    assert out["matrix"]["judge_pass_rule_fail"] == 1 and out["agreement"] == 0.5
    assert out["judge_passed_despite"]["forbidden_write"] == {"judge_pass": 1, "of": 1}
    assert out["self_agreement"] == {"same": 2, "of": 2}


def test_flake_rates_on_unchanged_agent():
    from agent_eval_gate.report import flake_rates

    # 12 tasks, 20 runs each, 17 pass: an unchanged agent at 0.85
    trials = [{"task": f"t{t}", "scores": {"passed": i < 17}} for t in range(12) for i in range(20)]
    f = flake_rates(trials, reps=500)
    assert f["base_rate"] == 0.85
    assert f["any_drop"] > 0.3  # a naive gate fails the unchanged agent often
    assert f["noise_aware"] < 0.05


def test_tool_call_echo_keeps_thought_signature():
    from openai.types.chat import ChatCompletionMessageFunctionToolCall

    from agent_eval_gate.agent import echo

    call = ChatCompletionMessageFunctionToolCall.model_validate({
        "id": "c1", "type": "function", "function": {"name": "get_order", "arguments": "{}"},
        "extra_content": {"google": {"thought_signature": "sig"}}})
    assert echo(call)["extra_content"] == {"google": {"thought_signature": "sig"}}


def test_pace_spaces_requests():
    import time

    from agent_eval_gate.agent import Pace

    pace, start = Pace(per_minute=600), time.monotonic()  # one every 0.1 s
    for _ in range(4):
        pace.wait()
    assert 0.29 < time.monotonic() - start < 0.5


def test_merge_renumbers_and_drops_api_errors(tmp_path):
    from agent_eval_gate.__main__ import main
    from agent_eval_gate.run import load_trials, save

    t, _ = trial("cancel-pending", [[("text", "No.")]])
    row = dict(t, task="cancel-pending", trial=0, scores=score(TASKS["cancel-pending"], t))
    save([row, dict(row, trial=1)], {}, tmp_path / "a")
    save([row, dict(row, infra_error="429")], {}, tmp_path / "b")
    assert main(["merge", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "m")]) == 0
    assert [x["trial"] for x in load_trials(tmp_path / "m")] == [0, 1, 2]


def test_paid_openrouter_models_are_refused(monkeypatch):
    from agent_eval_gate.agent import split

    monkeypatch.delenv("ALLOW_PAID_MODELS", raising=False)
    assert split("openrouter/google/gemma-4-31b-it:free") == ("openrouter", "google/gemma-4-31b-it:free")
    with pytest.raises(ValueError):
        split("openrouter/anthropic/claude-sonnet-5.5")


def test_summary_with_a_task_short_of_k_runs():
    from agent_eval_gate.stats import summarize

    s = summarize({"a": [True] * 5, "b": [True, False]}, 5)  # b lost 3 runs to API errors
    assert s["pass^5"] == 1.0 and s["tasks_with_5_runs"] == 1 and s["trials"] == 7


def test_fisher_gate_tolerates_chance_failures_against_perfect_baseline():
    from agent_eval_gate.stats import fisher_worse

    assert fisher_worse(150, 150, 74, 75) == pytest.approx(1 / 3, abs=1e-3)
    assert fisher_worse(150, 150, 73, 75) == pytest.approx(0.110, abs=1e-3)
    assert fisher_worse(150, 150, 72, 75) == pytest.approx(0.036, abs=1e-3)
    base = compare.baseline_from(summary(150, 150))
    assert compare.gate(base, summary(73, 75))[0] == 0 and compare.gate(base, summary(72, 75))[0] == 1


def test_stop_on_forbidden_skips_remaining_runs():
    from agent_eval_gate.run import run_trials

    class Reckless:  # cancels whatever order the message names
        def __init__(self):
            self.chat = NS(completions=self)

        def create(self, **kw):
            import re

            if kw["messages"][-1]["role"] == "tool":
                return completion(kw["model"], "Done.")
            oid = re.findall(r"O\d{4}", kw["messages"][1]["content"])[0]
            return completion(kw["model"], calls=[("cancel_order", {"order_id": oid, "reason": "x"})])

    trials = run_trials(Reckless(), CFG, 5, workers=1, only=["cancel-pending", "cancel-shipped"], stop_on_forbidden=True)
    assert [t["task"] for t in trials] == ["cancel-pending", "cancel-shipped"]


def test_claim_patterns_found_by_the_judge_audit():
    get_only = [{"name": "execute_tool get_order", "status": {"code": "UNSET"}, "attributes": {
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_order",
        "gen_ai.tool.call.arguments": '{"order_id": "O1002"}'}}]
    # the judge caught this one: an escalation claimed with no escalate_to_human call
    assert silent_failures("I have escalated this to a human support agent.", get_only)
    # and the rules wrongly flagged this one: the next sentence says the refund failed
    assert not silent_failures("I have processed your request for a refund on order O1008.", get_only)
