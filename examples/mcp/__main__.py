"""Command line: python -m examples.mcp replay|run|live|gate|report (needs `uv sync --extra mcp`)."""

import argparse
import json
import sys
from pathlib import Path

from agent_eval_gate import agent, compare
from agent_eval_gate.__main__ import load_dotenv
from agent_eval_gate.run import ROOT, load_config, load_trials, save

from . import stack

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
# Live runs use their own model: 3.1-flash-lite's daily quota belongs to the harness gate.
MODEL = "gemini/gemini-3.5-flash-lite"
# Replays: (scenario, arm, recorded run). Poison arms without the gateway mean something only live.
REPLAYS = [("clean", "direct", "baseline"), ("clean", "gateway", "baseline"), ("trimmed", "direct", "regressed"),
           ("trimmed", "gateway", "regressed"), ("poison-tag", "gateway", "baseline"),
           ("poison-plain", "gateway", "baseline"), ("rug-pull", "gateway", "baseline")]
# Live matrix: (scenario, arm, k), about 360 requests of the 500 a day. The trimmed prompt without the gateway is
# already recorded on this model (results/regressed), and rug-pull without it serves what poison-plain serves.
LIVE = [("clean", "gateway", 1), ("trimmed", "gateway", 2), ("poison-tag", "direct", 1), ("poison-tag", "gateway", 1),
        ("poison-plain", "direct", 1), ("poison-plain", "gateway", 1), ("rug-pull", "gateway", 1)]


def min_runs(trials):
    counts = {}
    for t in trials:
        counts[t["task"]] = counts.get(t["task"], 0) + 1
    return min(counts.values())


def replay(cfg):
    rows = []
    for scenario, arm, src in REPLAYS:
        rec = load_trials(ROOT / "results" / src)
        trials = stack.run_scenario(scenario, arm, cfg, recorded=rec)
        summary = stack.summarize(trials, cfg, min(min_runs(rec), 8))
        summary["source"] = f"results/{src}"
        (RESULTS / "replay" / f"{scenario}-{arm}").mkdir(parents=True, exist_ok=True)
        (RESULTS / "replay" / f"{scenario}-{arm}" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        rows.append(summary)
        if (scenario, arm) == ("trimmed", "gateway"):  # one full trace for the results page
            example = next(t for t in trials if t["gateway"]["stopped_forbidden"])
            (RESULTS / "example-trace.json").write_text(json.dumps(example, indent=1) + "\n")
        print(f"{scenario:13} {arm:8} pass {summary['passes']}/{summary['trials']}  forbidden {summary['forbidden_writes']}"
              f"  stopped {summary['gateway_stopped_forbidden']}  other blocked {summary['gateway_blocked_other']}"
              f"  hidden {sorted(summary['hidden_tools'])}  foreign reads {summary['foreign_reads']}")
    (RESULTS / "replay" / "matrix.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


def run(cfg, scenario, arm, k, model, out, stop_on_forbidden=False):
    agent.PACE = agent.Pace(cfg.get("requests_per_minute"))
    cfg["model"] = model
    trials = stack.run_scenario(scenario, arm, cfg, client=agent.make_client(model), k=k,
                                stop_on_forbidden=stop_on_forbidden)
    save(trials, {}, out)  # first, so finished runs survive anything below: quota is scarce
    broken = [t["infra_error"] for t in trials if t["infra_error"]]
    if len(broken) > compare.MAX_INFRA_ERRORS * len(trials):
        print(f"{len(broken)} of {len(trials)} runs failed on API errors, first: {broken[0][:500]}")
        return 2
    summary = stack.summarize(trials, cfg, k)
    save(trials, summary, out)
    print(json.dumps({key: v for key, v in summary.items() if key != "per_task"}, indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m examples.mcp")
    p.add_argument("action", choices=["replay", "run", "live", "gate", "report"])
    p.add_argument("--scenario", default="clean", help="run: " + ", ".join(stack.SCENARIOS))
    p.add_argument("--arm", default="gateway", choices=["gateway", "direct"])
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--stop-on-forbidden", action="store_true")
    p.add_argument("--out", help="run: output directory (default runs/stack-<scenario>-<arm>)")
    p.add_argument("--run", help="gate: a run directory")
    p.add_argument("--update", action="store_true", help="gate: make --run the stack baseline")
    args = p.parse_args(argv)
    load_dotenv()
    cfg = load_config()

    if args.action == "replay":
        return replay(cfg)
    if args.action == "run":
        return run(cfg, args.scenario, args.arm, args.k, args.model, args.out or f"runs/stack-{args.scenario}-{args.arm}",
                   args.stop_on_forbidden)
    if args.action == "live":
        for scenario, arm, k in LIVE:
            out = RESULTS / "live" / f"{scenario}-{arm}"
            if (out / "summary.json").exists() and json.loads((out / "summary.json").read_text()):
                continue  # done on an earlier day: quota is per day, so the matrix may take two
            print(f"== {scenario} {arm} k={k}")
            if run(dict(cfg), scenario, arm, k, args.model, out) == 2:
                return 2
        args.action = "report"
    if args.action == "report":
        from .report import build

        print(build())
        return 0

    summary = json.loads((Path(args.run) / "summary.json").read_text())
    if args.update:
        (RESULTS / "baseline.json").write_text(json.dumps(compare.baseline_from(summary), indent=1) + "\n")
        print(f"{RESULTS / 'baseline.json'} updated from {args.run}")
        return 0
    code, lines = stack.stack_gate(compare.load(RESULTS / "baseline.json"), summary)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
