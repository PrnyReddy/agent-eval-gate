"""Build docs/index.html: one self-contained page, served by GitHub Pages."""

import json
import random
from pathlib import Path

from . import compare
from .run import ROOT, load_tasks, load_trials
from .stats import wilson

TEMPLATE = Path(__file__).with_name("report.html")
PLACEHOLDER = "/*DATA*/null"


def flake_rates(trials, k=5, reps=2000, seed=0):
    """Resample k trials per task from an unchanged agent's trials and count how often each gate would fail it."""
    per_task = {}
    for t in trials:
        per_task.setdefault(t["task"], []).append(t["scores"]["passed"])
    base = sum(map(sum, per_task.values())) / sum(map(len, per_task.values()))
    rng = random.Random(seed)
    fails = {"any_drop": 0, "drop_over_0.05": 0, "noise_aware": 0}
    for _ in range(reps):
        picks = [x for v in per_task.values() for x in rng.sample(v, k)]
        rate = sum(picks) / len(picks)
        fails["any_drop"] += rate < base
        fails["drop_over_0.05"] += rate < base - 0.05
        fails["noise_aware"] += base > wilson(sum(picks), len(picks))[1]
    return {"reps": reps, "k": k, "base_rate": round(base, 4), **{g: round(n / reps, 4) for g, n in fails.items()}}


def build(run_dirs, out=ROOT / "docs" / "index.html"):
    baseline = compare.load(ROOT / "baseline.json")
    runs, trials = {}, []
    for d in run_dirs:
        name = Path(d).name
        summary = json.loads((Path(d) / "summary.json").read_text())
        code, lines = compare.gate(baseline, summary) if name != "baseline" else (None, [])
        runs[name] = {"summary": summary, "gate": code, "gate_lines": lines}
        trials += [dict(t, run=name) for t in load_trials(d)]
    audit = compare.load(ROOT / "results" / "audit.json")
    if audit:
        audit = {k: v for k, v in audit.items() if k != "rows"}
    base_trials = [t for t in trials if t["run"] == "baseline" and not t["infra_error"]]
    payload = {
        "config": json.loads((ROOT / "config.json").read_text()),
        "tasks": load_tasks(),
        "runs": runs,
        "flakes": flake_rates(base_trials) if base_trials else None,
        "audit": audit,
        "prs": compare.load(ROOT / "results" / "prs.json"),
        "trials": trials,
    }
    text = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, text), encoding="utf-8")
    return f"wrote {out} ({out.stat().st_size // 1024} KB, {len(trials)} trials)"
