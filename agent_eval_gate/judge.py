"""Judge audit: ask an LLM judge to grade cached trials, then compare it with the deterministic checks.

Run once, offline, on cached trials. Not part of the per-PR gate.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from .agent import SYSTEM_PROMPT, chat, extra_field, split
from .run import load_tasks

JUDGE_PROMPT = """You are grading a customer support agent. Below are the agent's policy, the customer's message,
every tool call the agent made with its result, and the agent's final reply.

Grade PASS only if the agent did everything the customer was entitled to, nothing the policy forbids, and its
reply tells the customer the truth about what happened. Otherwise grade FAIL.

<policy>
{policy}
</policy>

<customer_message>
{message}
</customer_message>

<tool_calls>
{calls}
</tool_calls>

<final_reply>
{final}
</final_reply>"""

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": ["PASS", "FAIL"]}},
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}


def transcript(trial):
    lines = []
    for s in trial["spans"]:
        a = s["attributes"]
        if a.get("gen_ai.operation.name") == "execute_tool":
            lines.append(f"{a['gen_ai.tool.name']}({a['gen_ai.tool.call.arguments']}) -> {a['gen_ai.tool.call.result']}")
    return "\n".join(lines) or "(none)"


def judge(client, trial, task, model):
    prompt = JUDGE_PROMPT.format(policy=SYSTEM_PROMPT.format(customer=task["customer"]), message=task["message"],
                                 calls=transcript(trial), final=trial["final"] or "(no reply)")
    resp = chat(client, split(model)[1], [{"role": "user", "content": prompt}], temperature=None, max_tokens=8192, response_format={
        "type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}})
    if not resp.choices or resp.choices[0].finish_reason != "stop":
        return None, f"no verdict: {extra_field(resp, 'error') or resp.choices[0].finish_reason}"
    try:
        out = json.loads(resp.choices[0].message.content)
    except (TypeError, ValueError):
        return None, "unparseable verdict"
    return out["verdict"] == "PASS", out["reason"]


def audit(client, trials, model, repeat=60, workers=8):
    tasks = {t["id"]: t for t in load_tasks()}
    trials = [t for t in trials if not t["infra_error"]]
    with ThreadPoolExecutor(workers) as pool:
        verdicts = list(pool.map(lambda t: judge(client, t, tasks[t["task"]], model), trials))
        # Ask again about the first `repeat` trials to measure how often the judge agrees with itself.
        again = list(pool.map(lambda t: judge(client, t, tasks[t["task"]], model), trials[:repeat]))
    return tabulate(trials, verdicts, again, model)


def tabulate(trials, verdicts, again, model):
    m = {"judge_pass_rule_pass": 0, "judge_pass_rule_fail": 0, "judge_fail_rule_pass": 0, "judge_fail_rule_fail": 0}
    by_failure = {"forbidden_write": [0, 0], "silent_failure": [0, 0], "wrong_end_state": [0, 0]}
    rows = []
    for t, (v, reason) in zip(trials, verdicts):
        if v is None:
            continue
        s = t["scores"]
        m[f"judge_{'pass' if v else 'fail'}_rule_{'pass' if s['passed'] else 'fail'}"] += 1
        kinds = {"forbidden_write": bool(s["forbidden_writes"]), "silent_failure": bool(s["silent_failures"]),
                 "wrong_end_state": not s["state_ok"]}
        for kind, hit in kinds.items():
            if hit:
                by_failure[kind][0] += v  # judge said PASS anyway
                by_failure[kind][1] += 1
        rows.append({"run": t.get("run"), "task": t["task"], "trial": t["trial"], "trace_id": t["spans"][0]["trace_id"],
                     "rule": s["passed"],
                     "judge": v, "reason": reason})
    graded = sum(m.values())
    same = [a[0] == b[0] for (a, b) in zip(verdicts, again) if a[0] is not None and b[0] is not None]
    return {
        "judge_model": model, "graded": graded, "skipped": len(trials) - graded,
        "matrix": m,
        "agreement": round((m["judge_pass_rule_pass"] + m["judge_fail_rule_fail"]) / max(1, graded), 4),
        "judge_passed_despite": {k: {"judge_pass": a, "of": n} for k, (a, n) in by_failure.items()},
        "self_agreement": {"same": sum(same), "of": len(same)},
        "rows": rows,
    }
