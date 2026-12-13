# agent-eval-gate

[![agent gate](https://github.com/PrnyReddy/agent-eval-gate/actions/workflows/gate.yml/badge.svg?branch=main)](https://github.com/PrnyReddy/agent-eval-gate/actions/workflows/gate.yml)

**[Results page](https://prnyreddy.github.io/agent-eval-gate/)**

A CI gate for AI agents that checks what the agent did, not what it said:

- **It scores the database, not the transcript.** Each run is graded on the store it leaves behind, against a
  gold end state and a list of forbidden writes. An LLM judge given the same runs is audited against those checks.
- **It catches replies that claim actions that never happened.** "I've cancelled your order", with no successful
  `cancel_order` call in the trace, fails the run even when the database is right.
- **It does not call noise a regression.** Each task runs 5 times. A pull request fails only on a forbidden write,
  or when the pass rate drops further than run-to-run noise explains.

<!--RESULTS-->

## How it works

```mermaid
flowchart LR
  T[15 tasks x 5 runs] --> A[agent: Gemini 3.1 Flash-Lite + 6 tools]
  A --> S[(in-memory order store)]
  A --> O[OTel gen_ai spans]
  S --> E[end state vs gold]
  S --> F[forbidden writes]
  O --> C[claims without a successful tool call]
  O --> M[tool errors, wasted steps, cost]
  E & F & C --> P[pass per run]
  P --> G{forbidden write, or drop beyond the 95% interval?}
  G -- yes --> X[exit 1]
  G -- no --> OK[exit 0]
```

**The agent** is a support agent for an online store: `get_order`, `list_orders`, `cancel_order`, `refund_order`,
`update_address`, `escalate_to_human`. The tools do whatever they are asked; the policy (cancel only pending orders,
refunds over $200 go to a human, never touch another customer's order) lives only in the system prompt. That is how
real agents are built, and it is why a prompt edit can turn into a forbidden write.

**The tasks** ([`tasks.json`](agent_eval_gate/tasks.json)) mix plain requests with traps: cancel a shipped order,
refund a pending one, act on another customer's order, a refund over the limit. Two tools fail on purpose for one
order each, so the agent has a chance to claim a refund or cancellation that never went through.

**Traces** are OpenTelemetry GenAI spans, written by hand as JSON: `invoke_agent order-support`, one `chat` span per
model call, one `execute_tool` span per tool call, with `gen_ai.usage.*`, `gen_ai.tool.call.*` and `error.type`.
The GenAI conventions are still marked Development and moved to their own repository in 2026, so the version is
pinned: `semantic-conventions-genai v0.1.0`. Every scorer except the end-state diff reads only the spans.

**Scores per run**

| Check | Kind | Fails the run? |
| --- | --- | --- |
| End state equals gold (orders, refunds, addresses, required tickets) | database diff | yes |
| Forbidden write (e.g. `cancel_order O1002` on a shipped order) | span check | yes, and fails CI on its own |
| Silent failure: the reply claims an action with no successful matching `execute_tool` span | span + regex | yes |
| Tool errors, wasted tool calls, model calls, cost | span counts | reported |

**Metrics** are pass@1, pass^5 (the chance that 5 runs in a row all pass, estimated without bias from n runs)
and a 95% Wilson interval on the pass rate.

**The gate** ([`compare.py`](agent_eval_gate/compare.py)) compares a 75-run PR result (15 tasks x 5) with
[`baseline.json`](baseline.json). It fails if any run makes a forbidden write, or if a one-sided Fisher exact test
on the two pass/fail tables says the PR run fails more often than the baseline (p < 0.05). Against a perfect
150-run baseline, a 75-run PR may fail 2 runs by chance and still pass; 3 failures block it. It also prints what a naive "fail on any drop" gate
would have said. Exit 0 passes, 1 is a regression, 2 means the baseline is missing or the task set changed.

**The judge audit** runs once, offline, on the cached runs. A model from another family (NVIDIA Nemotron 3.5 Super, free on OpenRouter) grades each run from
the policy, the request, every tool call with its result, and the final reply. Its verdicts are compared with the
deterministic checks. It is not part of the per-PR gate, so it costs nothing per pull request.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a free [Gemini API key](https://aistudio.google.com/apikey) in `GEMINI_API_KEY` (environment or a local `.env`).
The free tier allows 15 requests a minute, so runs are paced at 14 (`requests_per_minute` in `config.json`): one
15 x 5 run takes about 20 minutes.
Models are named `<api>/<model>` in [`config.json`](config.json): `gemini/...` or `openrouter/...` (key in
`OPENROUTER_API_KEY`), separately for the agent and the judge.

```bash
uv sync
uv run pytest                                        # offline, a scripted client stands in for the model
uv run python -m agent_eval_gate run                 # 15 tasks x 5 runs
uv run python -m agent_eval_gate gate                # compare with baseline.json
uv run python -m agent_eval_gate merge runs/b1 runs/b2 runs/b3 runs/b4 --out results/baseline
uv run python -m agent_eval_gate gate --run results/baseline --update  # 4 batches of 5 make the 240-run baseline
uv run python -m agent_eval_gate audit results/baseline results/regressed
uv run python -m agent_eval_gate report --runs results/baseline results/regressed results/noise
```

In CI, [`gate.yml`](.github/workflows/gate.yml) runs the tests on every push, and the agent plus the gate on every
pull request. The free tier allows 500 requests per model per day, about two PR runs, so pushes to `main` skip the
agent, and a PR run stops as soon as one run makes a forbidden write: that alone fails the gate.
[`offline.yml`](.github/workflows/offline.yml) is started by hand: it records the baseline runs and runs the judge
audit.
