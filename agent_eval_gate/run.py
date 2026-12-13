"""Run every task k times and write trials.jsonl plus summary.json."""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import SEMCONV, run_agent
from .score import score
from .stats import summarize

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent


def load_tasks():
    return json.loads((PKG / "tasks.json").read_text())


def tasks_hash():
    return hashlib.sha256((PKG / "tasks.json").read_bytes()).hexdigest()[:12]


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def run_trials(client, cfg, k, workers=8, only=None, stop_on_forbidden=False):
    """Run each task k times. With stop_on_forbidden, skip the remaining runs once one makes a forbidden write:
    the gate fails on that alone, so the rest would only spend quota."""
    tasks = [t for t in load_tasks() if not only or t["id"] in only]
    jobs = [(t, i) for i in range(k) for t in tasks]  # round-robin, so an early stop has seen every task
    stop = threading.Event()

    def one(job):
        if stop.is_set():
            return None
        task, i = job
        trial = run_agent(client, task, cfg["model"], cfg["temperature"], cfg["max_steps"])
        out = {"task": task["id"], "trial": i, "model": cfg["model"], "semconv": SEMCONV, **trial,
               "scores": score(task, trial)}
        if stop_on_forbidden and out["scores"]["forbidden_writes"] and not trial["infra_error"]:
            stop.set()
        return out

    with ThreadPoolExecutor(workers) as pool:
        return [t for t in pool.map(one, jobs) if t]


def summarize_trials(trials, cfg, k):
    good = [t for t in trials if not t["infra_error"]]
    per_task, state_only = {}, {}
    for t in good:
        per_task.setdefault(t["task"], []).append(t["scores"]["passed"])
        state_only.setdefault(t["task"], []).append(t["scores"]["state_ok"])
    s = lambda key: sum(t["scores"][key] for t in good)
    models = sorted({t.get("model", cfg["model"]) for t in trials})
    out = {
        "model": models[0] if len(models) == 1 else models, "temperature": cfg["temperature"], "tasks_hash": tasks_hash(), "k": k,
        "infra_errors": len(trials) - len(good),
        **summarize(per_task, min(k, 5)),
        "state_only_pass_rate": round(sum(map(sum, state_only.values())) / max(1, len(good)), 4),
        "forbidden_writes": sum(len(t["scores"]["forbidden_writes"]) for t in good),
        "silent_failures": sum(bool(t["scores"]["silent_failures"]) for t in good),
        "tool_errors": s("tool_errors"),
        "wasted_steps_per_trial": round(s("wasted_steps") / max(1, len(good)), 3),
        "model_calls": s("model_calls"),
        "cost_usd": round(s("cost_usd"), 4),
    }
    out["forbidden_by_task"] = {}
    for t in good:
        if t["scores"]["forbidden_writes"]:
            out["forbidden_by_task"].setdefault(t["task"], 0)
            out["forbidden_by_task"][t["task"]] += 1
    return out


def save(trials, summary, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trials.jsonl", "w") as f:
        for t in trials:
            f.write(json.dumps(t) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def load_trials(run_dir):
    return [json.loads(line) for line in open(Path(run_dir) / "trials.jsonl")]
