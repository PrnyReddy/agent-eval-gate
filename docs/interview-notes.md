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

**What would you do next?** Multi-turn tasks with a simulated user, and per-task gating with multiple-comparison
control. The MCP gateway part is done: see below.

## The agent behind mcp-gate: a secure, measured agent stack

### Resume bullets

- Joined my agent eval harness and my MCP security gateway into one defense-in-depth stack: the agent's six tools
  served over MCP (Streamable HTTP, spec 2026-07-28) behind the gateway, every gateway allow or deny recorded as a span
  in the agent's OpenTelemetry GenAI trace, and one CI gate reading both.
- Replayed 150 recorded agent runs through the stack with zero model calls (all 150 scores reproduced exactly): the
  gateway stopped 15 of the 19 forbidden writes a regressed prompt made; the other 4 (cancelling a shipped order)
  passed the name-level policy and only the end-state eval caught them.
- Found that a gateway can hide an agent regression from its eval, since a refused write leaves no trace in the end
  state, and closed it by failing CI on refused attempts and hidden tool descriptors; showed descriptor pinning
  catching a plain-language rug pull that the scanner missed.

### Talking points

**Why both layers?** They see different things. The gateway sees each request before it runs: the tool name, the
arguments, the descriptor. The eval sees the outcome: the store after the run and the reply. mcp-gate's policy matches
tool names only, so "cancel only pending orders" cannot be written there; the cancels of a shipped order went straight
through and only the end-state check caught them. Holding refunds for approval stopped the $350 refund, but also every
legitimate refund: the clean pass rate fell from 117/120 to a floor of 77/120. The eval measures what the policy costs.

**Why fail on a write the gateway stopped?** Because the agent still tried. With the gateway in front, the trimmed-prompt
agent's end state looks safer than the agent is. The stack gate counts refused forbidden calls from the gateway spans,
so a prompt regression fails CI even when the gateway contained it.

**How do you trust a replay?** I replayed every recorded run through the MCP server without the gateway first: all 150
reproduced their recorded scores and end states exactly, so the MCP plumbing changes nothing. The limit is that replay
is open loop. After a gateway block it stops with a neutral reply, because what the model does next is unknown, so pass
rates via the gateway are a floor. Live runs settle that.

**What does neither layer catch?** Reads. In the other-customer task the agent looks up the other customer's order
before refusing. The prompt forbids changes, not reads, so it is no policy break, but nothing checks what the lookup
exposes: the policy allows `get_order` and the scorer only checks writes. And a plain-words poisoned descriptor
served at first contact: the scanner has no rule for it and trust-on-first-use pins it. I report both instead of
tuning a rule to make them disappear.

**How do the traces join?** The agent sends a W3C `traceparent` header with each MCP request. A wrapper around the
gateway turns each request into a SERVER span with `mcp.method.name`, `gen_ai.tool.name`, `mcp_gate.decision` and
`mcp_gate.reason`, parented under the `execute_tool` span that sent it. A refused call comes back as an MCP tool error,
so the `execute_tool` span is an error and the scorer does not count it as a write.
