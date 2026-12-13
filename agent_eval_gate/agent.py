"""The agent under test: a support agent for an order store, as a plain tool loop over OpenRouter.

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


OPENROUTER = "https://openrouter.ai/api/v1"
# OpenAI-style function definitions, built from the store's tool list.
FUNCTIONS = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in TOOLS]


def make_client():
    from openai import OpenAI

    return OpenAI(base_url=OPENROUTER, api_key=os.environ.get("OPENROUTER_API_KEY"), max_retries=4)


def chat(client, model, messages, temperature, **extra):
    """One OpenRouter chat completion. `usage.include` makes OpenRouter return the billed cost."""
    body = {"usage": {"include": True}, "provider": {"require_parameters": True}}
    if temperature is not None:
        extra["temperature"] = temperature
    return client.chat.completions.create(model=model, messages=messages, max_tokens=2048, extra_body=body, **extra)


def extra_field(obj, name):
    """OpenRouter adds fields (cost, provider) that the OpenAI types do not declare."""
    value = getattr(obj, name, None)
    if value is None and getattr(obj, "model_extra", None):
        value = obj.model_extra.get(name)
    return value


def run_agent(client, task, model, temperature=0.0, max_steps=8):
    """Run one trial of a task. Returns spans, the final reply, the store's end state and any API error."""
    store = Store()
    trace_id = new_id(16)
    common = {"gen_ai.provider.name": "openrouter", "gen_ai.request.model": model,
              "gen_ai.request.temperature": temperature}
    root = Span(trace_id, None, f"invoke_agent {AGENT_NAME}", {
        **common, "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.conversation.id": trace_id,
    })
    spans, usage_in, usage_out, cost, final_text = [], 0, 0, 0.0, ""
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(customer=task["customer"])},
                {"role": "user", "content": task["message"]}]
    error = None
    try:
        for _ in range(max_steps):
            span = Span(trace_id, root.id, f"chat {model}", {**common, "gen_ai.operation.name": "chat"})
            resp = chat(client, model, messages, temperature, tools=FUNCTIONS)
            if not resp.choices:
                raise RuntimeError(f"no choices in response: {extra_field(resp, 'error')}")
            choice = resp.choices[0]
            msg = choice.message
            calls = msg.tool_calls or []
            text = msg.content or ""
            usage_in += resp.usage.prompt_tokens
            usage_out += resp.usage.completion_tokens
            cost += extra_field(resp.usage, "cost") or 0.0
            span.data["attributes"].update({
                "gen_ai.response.model": resp.model, "gen_ai.response.id": resp.id,
                "gen_ai.response.finish_reasons": [choice.finish_reason],
                "gen_ai.usage.input_tokens": resp.usage.prompt_tokens,
                "gen_ai.usage.output_tokens": resp.usage.completion_tokens,
                "app.usage.cost_usd": extra_field(resp.usage, "cost"),
                "app.upstream_provider": extra_field(resp, "provider"),
                "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts":
                    ([{"type": "text", "content": text}] if text else [])
                    + [{"type": "tool_call", "id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                       for c in calls]}]),
            })
            spans.append(span.end())
            if not calls:
                final_text = text
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls]})
            for c in calls:
                tool = Span(trace_id, span.id, f"execute_tool {c.function.name}", {
                    "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": c.function.name,
                    "gen_ai.tool.call.id": c.id, "gen_ai.tool.type": "function",
                    "gen_ai.tool.call.arguments": c.function.arguments,
                    "app.tool.writes": c.function.name in WRITE_TOOLS,
                })
                try:
                    out = store.call(c.function.name, json.loads(c.function.arguments or "{}"))
                    tool.data["attributes"]["gen_ai.tool.call.result"] = out
                    spans.append(tool.end())
                except (ToolError, KeyError, TypeError, ValueError) as e:
                    out = f"error: {e}"
                    tool.data["attributes"]["gen_ai.tool.call.result"] = out
                    spans.append(tool.end(error=e))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        else:
            error = StepLimit(f"no final answer after {max_steps} model calls")
    except Exception as e:  # an API failure is an infrastructure error, not an agent failure
        error = e
    root.data["attributes"].update({"gen_ai.usage.input_tokens": usage_in, "gen_ai.usage.output_tokens": usage_out,
                                    "app.usage.cost_usd": round(cost, 8)})
    spans.insert(0, root.end(error=error))
    infra = repr(error) if error and not isinstance(error, StepLimit) else None
    return {"spans": spans, "final": final_text, "state": store.state(), "infra_error": infra}


class StepLimit(Exception):
    pass
