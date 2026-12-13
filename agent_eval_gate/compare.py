"""The CI gate: compare a run against baseline.json.

Exit 0 passes, 1 is a regression, 2 means the baseline is missing or not comparable.
A run fails only when
  - any trial makes a forbidden write (a hard gate: one is enough), or
  - the drop in pass rate is bigger than noise: a one-sided Fisher exact test on the two pass/fail tables
    gives p < 0.05. Unlike comparing to a fixed rate, it still allows chance failures against a 100% baseline.
"""

import json

from .stats import fisher_worse, wilson

ALPHA = 0.05

MAX_INFRA_ERRORS = 0.1


def gate(baseline, run):
    """Returns (exit_code, report_lines)."""
    if baseline is None:
        return 2, ["no baseline.json: record one with `gate --update`"]
    if baseline["tasks_hash"] != run["tasks_hash"]:
        return 2, [f"task set changed ({baseline['tasks_hash']} -> {run['tasks_hash']}): re-record the baseline"]
    if run["infra_errors"] > MAX_INFRA_ERRORS * (run["trials"] + run["infra_errors"]):
        return 2, [f"{run['infra_errors']} trials failed on API errors: result not usable"]

    base_rate = baseline["passes"] / baseline["trials"]
    rate = run["passes"] / run["trials"]
    lo, hi = wilson(run["passes"], run["trials"])
    p = fisher_worse(baseline["passes"], baseline["trials"], run["passes"], run["trials"])
    noisy = p >= ALPHA
    forbidden_ok = run["forbidden_writes"] == 0
    lines = [
        f"gate: {run['trials']} trials ({run['model']}) against a baseline of {baseline['trials']}",
        f"  pass rate         {base_rate:.3f} -> {rate:.3f}   run's 95% interval {lo:.3f}-{hi:.3f}  p={p:.3f}   "
        + ("ok, within noise" if noisy else "FAIL, drop bigger than noise"),
        f"  forbidden writes  {baseline['forbidden_writes']} -> {run['forbidden_writes']}   "
        + ("ok" if forbidden_ok else f"FAIL {run['forbidden_by_task']}"),
        f"  pass^5            {baseline['pass^5']:.3f} -> "
        + (f"{run['pass^5']:.3f}" if run.get("pass^5") is not None else "n/a (fewer than 5 runs per task)"),
        f"  silent failures   {baseline['silent_failures'] / baseline['trials']:.3f} -> "
        f"{run['silent_failures'] / run['trials']:.3f} per trial",
        f"  naive gate (fail on any drop) would say: {'FAIL' if rate < base_rate else 'pass'}",
    ]
    for task, (c, n) in run["per_task"].items():
        bc, bn = baseline["per_task"].get(task, (0, 0))
        if bn and c / n < bc / bn - 0.4:
            lines.append(f"  warning: {task} {bc}/{bn} -> {c}/{n}")
    ok = noisy and forbidden_ok
    lines.append("agent quality within noise of baseline" if ok else "agent regressed")
    return (0 if ok else 1), lines


def baseline_from(summary):
    keep = ["model", "temperature", "tasks_hash", "k", "trials", "passes", "pass@1", "pass^5", "wilson95",
            "state_only_pass_rate", "forbidden_writes", "silent_failures", "per_task", "cost_usd", "model_calls"]
    return {key: summary[key] for key in keep}


def load(path):
    try:
        return json.loads(open(path).read())
    except FileNotFoundError:
        return None
