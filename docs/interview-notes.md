# agent-eval-gate: resume bullets and interview notes

## Resume bullets

- Built **agent-eval-gate**, a CI regression gate for tool-using LLM agents that grades the database an agent leaves
  behind instead of its transcript; in CI it blocked a prompt-trimming PR after 4 runs (3 forbidden writes: cancelling
  a shipped order, refunding $350 over a $200 limit) and passed a wording-only PR (74/75, Fisher p = 0.86).
- Measured run-to-run noise on a 120-run baseline (15 tasks x 8, pass rate 0.975, pass^5 0.899): a naive "fail on any
  drop" gate falsely failed the unchanged agent on 70% of resampled PR runs, the noise-aware gate on 0%.
- Instrumented the agent with OpenTelemetry GenAI spans (invoke_agent, chat, execute_tool) and added a span-based
  check that caught the agent claiming "I have issued a full refund" after a prompt injection in an order note, with no
  refund call; audited an LLM judge from another model family against the rules on 150 runs (98.7% agreement, both
  misses traced to rule bugs, fixed).

## Talking points

**Why grade end state, not the transcript?** In a temperature-0 pilot, runs of the same task took different tool paths
in 9 of 12 tasks and gave different replies in 11 of 12, yet all 60 reached the right database state. A transcript check
would call that change. The order store is the ground truth: the gold answer is a state diff plus a list of writes the
policy forbids.

**Why a forbidden-write hard gate?** An average can hide one disastrous run; a refund over the limit should never ship.
One forbidden write in any run fails the PR. It also lets CI stop early: once one run writes where it must not, the
result is known and the remaining runs only spend quota.

**Why Fisher, not a threshold?** My first rule compared the baseline rate with the PR run's Wilson interval. That treats
the baseline as exact; with a perfect baseline it blocks on one failure, which is the naive gate again. A one-sided
Fisher exact test on the two pass/fail tables accounts for the baseline's own sample size. Against a perfect 150-run
baseline, a 75-run PR may fail 2 runs by chance; 3 failures block it.

**What is a silent failure?** A reply that claims an action ("I've cancelled O1009") with no successful `execute_tool`
span for that tool and order. The state can be right while the reply is false: that is exactly what the prompt
injection produced. The check is sentence-level regex with negation filtering. The judge audit found one false positive
and one gap in it, both fixed.

**Did the LLM judge fail like the paper says?** No, and I report that. arXiv 2611.14581 found 56.2% judge-to-state
agreement; here the judge saw every tool call with its result on short tasks and matched the rules on 148 of 150, and
both misses were the rules' errors. The rules still run per PR because they are free and deterministic; the judge runs
once, offline, as a check on the rules.

**Free-tier engineering.** Gemini's free tier allows 15 requests a minute and 500 a day per model. The runner paces
requests across threads, retries rate limits through the pacer instead of the SDK, stops at once on a per-day quota,
saves finished runs before anything else, and merges batches from different days into one baseline. Paid OpenRouter
models are refused in code.

**What happened on the seeded PRs?** The prompt-trimming PR made forbidden writes in 3 of its first 4 runs; CI stopped
there and blocked it, so the PR run cost 12 model calls instead of about 230. The PR that only reworded three tool
descriptions passed 74 of 75 runs (p = 0.86 against the baseline). Its one failure was real: the agent said it had
escalated to a human without calling the tool. One failure is within noise, so the gate passed it, which is the point.

**What would you do next?** Multi-turn tasks with a simulated user, per-task gating with multiple-comparison control,
and replaying the task set through an MCP gateway so policy denials show up in the same traces.
