"""Command line: run, gate, audit, report."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import compare
from .run import ROOT, load_config, load_tasks, load_trials, run_trials, save, summarize_trials


def load_dotenv(path=Path(".env")):
    """Read KEY=VALUE lines from a local .env (gitignored) without overriding the real environment."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="agent_eval_gate")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every task k times")
    r.add_argument("--k", type=int)
    r.add_argument("--model", help="override config.json, e.g. gemini/gemini-3.5-flash-lite")
    r.add_argument("--out", default="runs/latest")
    r.add_argument("--tasks", nargs="*")
    r.add_argument("--workers", type=int, default=2, help="keep low on free tiers")
    r.add_argument("--stop-on-forbidden", action="store_true", help="stop early once a run makes a forbidden write")
    mg = sub.add_parser("merge", help="join runs of the same agent into one and re-score them from their spans")
    mg.add_argument("runs", nargs="+")
    mg.add_argument("--out", required=True)
    g = sub.add_parser("gate", help="compare a run with baseline.json")
    g.add_argument("--run", default="runs/latest")
    g.add_argument("--update", action="store_true", help="make this run the new baseline")
    a = sub.add_parser("audit", help="LLM judge against the state check, on cached trials")
    a.add_argument("runs", nargs="+")
    a.add_argument("--out", default="results/audit.json")
    a.add_argument("--reuse", help="re-tabulate the judge verdicts in this audit file against re-scored runs")
    m = sub.add_parser("models", help="list the models a key can call, e.g. `models gemini`")
    m.add_argument("api", choices=["gemini", "openrouter"])
    rep = sub.add_parser("report", help="write docs/index.html")
    rep.add_argument("--runs", nargs="+", default=["results/baseline"])
    args = p.parse_args(argv)
    load_dotenv()
    cfg = load_config()

    if args.cmd == "run":
        from . import agent
        from .agent import make_client

        agent.PACE = agent.Pace(cfg.get("requests_per_minute"))

        k = args.k or cfg["k"]
        cfg["model"] = args.model or cfg["model"]
        trials = run_trials(make_client(cfg["model"]), cfg, k, args.workers, args.tasks, args.stop_on_forbidden)
        save(trials, {}, args.out)  # first, so finished runs survive anything below: quota is scarce
        broken = [t["infra_error"] for t in trials if t["infra_error"]]
        summary = summarize_trials(trials, cfg, k) if len(broken) < len(trials) else {}
        save(trials, summary, args.out)
        if len(broken) > compare.MAX_INFRA_ERRORS * len(trials):
            print(f"{len(broken)} of {len(trials)} runs failed on API errors, first: {broken[0][:500]}")
            return 2
        print(json.dumps({key: v for key, v in summary.items() if key != "per_task"}, indent=1))
        for task, (c, n) in summary["per_task"].items():
            print(f"  {task:18} {c}/{n}")
        return 0

    if args.cmd == "merge":
        from .score import score

        tasks = {t["id"]: t for t in load_tasks()}
        trials, seen = [], {}
        for d in args.runs:
            for t in load_trials(d):
                if not t["infra_error"]:
                    t["trial"] = seen[t["task"]] = seen.get(t["task"], -1) + 1
                    t["scores"] = score(tasks[t["task"]], t)  # current scorers, no model calls
                    trials.append(t)
        k = min(seen.values()) + 1
        save(trials, summarize_trials(trials, cfg, k), args.out)
        print(f"{len(trials)} runs from {len(args.runs)} batches, at least {k} per task -> {args.out}")
        return 0

    if args.cmd == "gate":
        summary = json.loads(open(f"{args.run}/summary.json").read())
        if args.update:
            (ROOT / "baseline.json").write_text(json.dumps(compare.baseline_from(summary), indent=1) + "\n")
            print(f"baseline.json updated from {args.run}")
            return 0
        code, lines = compare.gate(compare.load(ROOT / "baseline.json"), summary)
        print("\n".join(lines))
        return code

    if args.cmd == "audit":
        from .agent import make_client
        from . import agent
        from .judge import audit

        agent.PACE = agent.Pace(cfg.get("judge_requests_per_minute"))

        trials = [dict(t, run=Path(d).name) for d in args.runs for t in load_trials(d)]
        if args.reuse:
            from .judge import tabulate

            old = json.loads(Path(args.reuse).read_text())
            # Match by trace id: merge renumbers trials, trace ids never change.
            seen = {r["trace_id"]: (r["judge"], r["reason"]) for r in old["rows"]}
            trials = [t for t in trials if t["spans"][0]["trace_id"] in seen]
            result = tabulate(trials, [seen[t["spans"][0]["trace_id"]] for t in trials], [], old["judge_model"])
            result["self_agreement"] = old["self_agreement"]
            result["before_rule_fixes"] = {k: old[k] for k in ("matrix", "agreement", "judge_passed_despite")}
        else:
            result = audit(make_client(cfg["judge_model"]), trials, cfg["judge_model"])
        (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / args.out).write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result["matrix"], indent=1))
        return 0

    if args.cmd == "models":
        from .agent import make_client

        for model in make_client(f"{args.api}/x").models.list():
            print(model.id)
        return 0

    if args.cmd == "report":
        from .report import build

        print(build(args.runs))
        return 0


if __name__ == "__main__":
    sys.exit(main())
