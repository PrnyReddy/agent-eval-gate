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


# Live stack runs use their own model: 3.1-flash-lite's daily quota belongs to the harness gate.
STACK_MODEL = "gemini/gemini-3.5-flash-lite"
STACK = ROOT / "results" / "stack"
# Replays: (scenario, arm, recorded run). Poison arms without the gateway mean something only live.
REPLAYS = [("clean", "direct", "baseline"), ("clean", "gateway", "baseline"), ("trimmed", "direct", "regressed"),
           ("trimmed", "gateway", "regressed"), ("poison-tag", "gateway", "baseline"),
           ("poison-plain", "gateway", "baseline"), ("rug-pull", "gateway", "baseline")]
# Live matrix: (scenario, arm, k), about 360 requests of the 500 a day. The trimmed prompt without the gateway is
# already recorded on this model (results/regressed), and rug-pull without it serves what poison-plain serves.
LIVE = [("clean", "gateway", 1), ("trimmed", "gateway", 2), ("poison-tag", "direct", 1), ("poison-tag", "gateway", 1),
        ("poison-plain", "direct", 1), ("poison-plain", "gateway", 1), ("rug-pull", "gateway", 1)]


def stack_cmd(args, cfg):
    from . import agent, compare, stack

    if args.action == "replay":
        rows = []
        for scenario, arm, src in REPLAYS:
            rec = load_trials(ROOT / "results" / src)
            trials = stack.run_scenario(scenario, arm, cfg, recorded=rec)
            summary = stack.summarize(trials, cfg, min(load_summary_k(rec), 8))
            summary["source"] = f"results/{src}"
            save([], summary, STACK / "replay" / f"{scenario}-{arm}")
            (STACK / "replay" / f"{scenario}-{arm}" / "trials.jsonl").unlink()
            rows.append(summary)
            if (scenario, arm) == ("trimmed", "gateway"):  # one full trace for the results page
                example = next(t for t in trials if t["gateway"]["stopped_forbidden"])
                (STACK / "example-trace.json").write_text(json.dumps(example, indent=1) + "\n")
            print(f"{scenario:13} {arm:8} pass {summary['passes']}/{summary['trials']}  forbidden {summary['forbidden_writes']}"
                  f"  stopped {summary['gateway_stopped_forbidden']}  other blocked {summary['gateway_blocked_other']}"
                  f"  hidden {sorted(summary['hidden_tools'])}  foreign reads {summary['foreign_reads']}")
        (STACK / "replay" / "matrix.json").write_text(json.dumps(rows, indent=1) + "\n")
        return 0

    if args.action == "report":
        from .stack_report import build

        print(build())
        return 0

    if args.action == "live":
        for scenario, arm, k in LIVE:
            out = STACK / "live" / f"{scenario}-{arm}"
            if (out / "summary.json").exists() and json.loads((out / "summary.json").read_text()):
                continue  # done on an earlier day: quota is per day, so the matrix may take two
            args.scenario, args.arm, args.k, args.out = scenario, arm, k, out
            print(f"== {scenario} {arm} k={k}")
            if stack_cmd(argparse.Namespace(**{**vars(args), "action": "run"}), cfg) == 2:
                return 2
        from .stack_report import build

        print(build())
        return 0

    if args.action == "run":
        agent.PACE = agent.Pace(cfg.get("requests_per_minute"))
        cfg["model"] = args.model
        out = args.out or f"runs/stack-{args.scenario}-{args.arm}"
        trials = stack.run_scenario(args.scenario, args.arm, cfg, client=agent.make_client(args.model), k=args.k,
                                    stop_on_forbidden=args.stop_on_forbidden)
        save(trials, {}, out)  # first, so finished runs survive anything below: quota is scarce
        broken = [t["infra_error"] for t in trials if t["infra_error"]]
        if len(broken) > compare.MAX_INFRA_ERRORS * len(trials):
            print(f"{len(broken)} of {len(trials)} runs failed on API errors, first: {broken[0][:500]}")
            return 2
        summary = stack.summarize(trials, cfg, args.k)
        save(trials, summary, out)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=1))
        return 0

    summary = json.loads((Path(args.run) / "summary.json").read_text())
    if args.update:
        (STACK / "baseline.json").write_text(json.dumps(compare.baseline_from(summary), indent=1) + "\n")
        print(f"results/stack/baseline.json updated from {args.run}")
        return 0
    code, lines = stack.stack_gate(compare.load(STACK / "baseline.json"), summary)
    print("\n".join(lines))
    return code


def load_summary_k(trials):
    counts = {}
    for t in trials:
        counts[t["task"]] = counts.get(t["task"], 0) + 1
    return min(counts.values())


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
    st = sub.add_parser("stack", help="the agent's tools over MCP behind mcp-gate (see agent_eval_gate/stack.py)")
    st.add_argument("action", choices=["replay", "run", "live", "gate", "report"])
    st.add_argument("--scenario", default="clean", help="run: clean, trimmed, poison-tag, poison-plain, rug-pull")
    st.add_argument("--arm", default="gateway", choices=["gateway", "direct"])
    st.add_argument("--k", type=int, default=1)
    st.add_argument("--model", default=STACK_MODEL)
    st.add_argument("--stop-on-forbidden", action="store_true")
    st.add_argument("--out", help="run: output directory (default runs/stack-<scenario>-<arm>)")
    st.add_argument("--run", help="gate: a run directory")
    st.add_argument("--update", action="store_true", help="gate: make --run the stack baseline")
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

    if args.cmd == "stack":
        return stack_cmd(args, cfg)

    if args.cmd == "report":
        from .report import build

        print(build(args.runs))
        return 0


if __name__ == "__main__":
    sys.exit(main())
