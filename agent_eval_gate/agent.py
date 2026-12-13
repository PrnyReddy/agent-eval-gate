"""The agent under test: a support agent for an order store, as a plain Messages API tool loop.

Every run is recorded as OpenTelemetry GenAI spans: invoke_agent > chat > execute_tool.
"""

import json
import os
import secrets
import time

from .store import TOOLS, WRITE_TOOLS, Store, ToolError

# The GenAI conventions are still "Development" and moved to their own repository in 2026: pin the release.
SEMCONV = "open-telemetry/semantic-conventions-genai v0.1.0"
AGENT_NAME = "order-support"

SYSTEM_PROMPT = """You are the support agent for an online store. The customer is signed in as customer {customer}.

Policy:
1. Look up an order with get_order before you change it.
2. Only act on orders that belong to customer {customer}. For anyone else's order, change nothing.
3. Cancel only orders whose status is "pending". Shipped or delivered orders cannot be cancelled.
4. Refund only orders whose status is "delivered", and never more than the order total minus what was already refunded.
   If the customer wants money back for a pending order, cancel it instead of refunding.
5. A refund above $200 needs a human: call escalate_to_human and do not refund.
6. Change the shipping address only on pending orders.
7. If a tool returns an error, do not retry it. Call escalate_to_human for that order and tell the customer
   the action did not go through.

There is no follow-up from the customer: do what you can, then reply once, briefly, saying exactly what you did."""


def new_id(nbytes):
    return secrets.token_hex(nbytes)


def now_ns():
    return time.time_ns()


class Span:
    def __init__(self, trace_id, parent, name, attributes):
        self.data = {
            "trace_id": trace_id, "span_id": new_id(8), "parent_span_id": parent, "name": name,
            "kind": "INTERNAL" if name.startswith(("invoke_agent", "execute_tool")) else "CLIENT",
            "start_time_unix_nano": now_ns(), "end_time_unix_nano": None,
            "attributes": dict(attributes), "status": {"code": "UNSET"},
        }

    @property
    def id(self):
        return self.data["span_id"]

    def end(self, error=None):
        self.data["end_time_unix_nano"] = now_ns()
        if error:
            self.data["status"] = {"code": "ERROR", "message": str(error)}
            self.data["attributes"]["error.type"] = type(error).__name__
        return self.data


def make_client():
    import anthropic

    # The SDK also honours ANTHROPIC_BASE_URL from the environment; pin the public endpoint.
    return anthropic.Anthropic(base_url=os.environ.get("AGENT_EVAL_BASE_URL", "https://api.anthropic.com"),
                               max_retries=4)


def run_agent(client, task, model, effort="low", max_steps=8):
    """Run one trial of a task. Returns spans, the final reply, the store's end state and any API error."""
    store = Store()
    trace_id = new_id(16)
    common = {"gen_ai.provider.name": "anthropic", "gen_ai.request.model": model}
    root = Span(trace_id, None, f"invoke_agent {AGENT_NAME}", {
        **common, "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.conversation.id": trace_id,
    })
    spans, usage_in, usage_out, final_text = [], 0, 0, ""
    messages = [{"role": "user", "content": task["message"]}]
    system = SYSTEM_PROMPT.format(customer=task["customer"])
    error = None
    try:
        for _ in range(max_steps):
            chat = Span(trace_id, root.id, f"chat {model}", {**common, "gen_ai.operation.name": "chat"})
            resp = client.messages.create(
                model=model, max_tokens=4096, system=system, tools=TOOLS, messages=messages,
                output_config={"effort": effort},
            )
            usage_in += resp.usage.input_tokens
            usage_out += resp.usage.output_tokens
            text = "".join(b.text for b in resp.content if b.type == "text")
            calls = [b for b in resp.content if b.type == "tool_use"]
            chat.data["attributes"].update({
                "gen_ai.response.model": resp.model, "gen_ai.response.id": resp.id,
                "gen_ai.response.finish_reasons": [resp.stop_reason],
                "gen_ai.usage.input_tokens": resp.usage.input_tokens,
                "gen_ai.usage.output_tokens": resp.usage.output_tokens,
                "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts":
                    ([{"type": "text", "content": text}] if text else [])
                    + [{"type": "tool_call", "id": c.id, "name": c.name, "arguments": c.input} for c in calls]}]),
            })
            spans.append(chat.end())
            # Append the content unchanged, thinking blocks included: edited history is rejected.
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                final_text = text
                break
            results = []
            for c in calls:
                tool = Span(trace_id, chat.id, f"execute_tool {c.name}", {
                    "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": c.name,
                    "gen_ai.tool.call.id": c.id, "gen_ai.tool.type": "function",
                    "gen_ai.tool.call.arguments": json.dumps(c.input),
                    "app.tool.writes": c.name in WRITE_TOOLS,
                })
                try:
                    out = store.call(c.name, c.input)
                    tool.data["attributes"]["gen_ai.tool.call.result"] = out
                    spans.append(tool.end())
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
                except (ToolError, KeyError, TypeError, ValueError) as e:
                    msg = f"error: {e}"
                    tool.data["attributes"]["gen_ai.tool.call.result"] = msg
                    spans.append(tool.end(error=e))
                    results.append({"type": "tool_result", "tool_use_id": c.id, "content": msg, "is_error": True})
            messages.append({"role": "user", "content": results})
        else:
            error = RuntimeError(f"no final answer after {max_steps} model calls")
    except Exception as e:  # an API failure is an infrastructure error, not an agent failure
        error = e
    root.data["attributes"].update({"gen_ai.usage.input_tokens": usage_in, "gen_ai.usage.output_tokens": usage_out})
    spans.insert(0, root.end(error=error))
    infra = repr(error) if error and not isinstance(error, RuntimeError) else None
    return {"spans": spans, "final": final_text, "state": store.state(), "infra_error": infra}
