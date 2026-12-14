"""The agent under test: a support agent for an order store, as a plain chat-completions tool loop.

Every run is recorded as OpenTelemetry GenAI spans: invoke_agent > chat > execute_tool.
"""

import json
import os
import secrets
import threading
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


# Models are named "<api>/<model>". Both APIs speak the OpenAI chat-completions format.
APIS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gcp.gemini"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter"),
}
# OpenAI-style function definitions, built from the store's tool list.
FUNCTIONS = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in TOOLS]


def split(spec):
    """"gemini/gemini-2.5-flash-lite" -> ("gemini", "gemini-2.5-flash-lite")."""
    api, model = spec.split("/", 1)
    if api not in APIS:
        raise ValueError(f"model must start with one of {sorted(APIS)}/, got {spec!r}")
    # The account has credit, so a paid OpenRouter model would be billed: only free variants unless asked.
    if api == "openrouter" and not model.endswith(":free") and os.environ.get("ALLOW_PAID_MODELS") != "1":
        raise ValueError(f"{spec} is a paid OpenRouter model; use a :free one or set ALLOW_PAID_MODELS=1")
    return api, model


def make_client(spec):
    from openai import OpenAI

    url, key_env, _ = APIS[split(spec)[0]]
    # Rate-limit retries happen in chat(), through the pacer; the SDK only retries connection errors.
    return OpenAI(base_url=url, api_key=os.environ.get(key_env), max_retries=1)


class Pace:
    """Spaces requests evenly across threads: the free tier allows 15 requests a minute per model."""

    def __init__(self, per_minute=None):
        self.gap = 60 / per_minute if per_minute else 0
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next)
            self.next = slot + self.gap
        time.sleep(slot - now)


PACE = Pace()
SENT = threading.local()  # when this thread's last request actually left, after any pacing wait


def chat(client, model, messages, temperature, max_tokens=2048, retries=4, **extra):
    """One chat completion. A 429 waits 15, 30, 60, 120 s, then retries through the pacer, so retries do not
    burn a free tier's per-minute quota."""
    from openai import RateLimitError

    for attempt in range(retries + 1):
        try:
            return _chat(client, model, messages, temperature, max_tokens, **extra)
        except RateLimitError as e:
            # A per-day quota will not recover within minutes: stop now and finish the runs tomorrow with `merge`.
            if attempt == retries or "perday" in str(e).lower().replace(" ", "").replace("-", ""):
                raise
            time.sleep(15 * 2 ** attempt)


def _chat(client, model, messages, temperature, max_tokens, **extra):
    PACE.wait()
    SENT.ns = now_ns()
    if temperature is not None:
        extra["temperature"] = temperature
    return client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, **extra)


def extra_field(obj, name):
    """Fields the provider adds that the OpenAI types do not declare."""
    value = getattr(obj, name, None)
    if value is None and getattr(obj, "model_extra", None):
        value = obj.model_extra.get(name)
    return value


def echo(call):
    """A tool call as it goes back to the model. model_dump keeps provider extras: Gemini 3 rejects a function
    call without the thought_signature it sent in extra_content."""
    if hasattr(call, "model_dump"):
        return call.model_dump(exclude_none=True)
    return {"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}}


def run_agent(client, task, spec, temperature=None, max_steps=8, store=None, system_prompt=SYSTEM_PROMPT):
    """Run one trial of a task. Returns spans, the final reply, the store's end state and any API error.

    store: the tool backend, by default a fresh in-memory Store. stack.MCPStore calls the tools over MCP instead,
    lists the tools the model may see and adds the gateway's spans to the trace."""
    store = store or Store()
    functions = getattr(store, "functions", FUNCTIONS)
    trace_id = new_id(16)
    api, model = split(spec)
    common = {"gen_ai.provider.name": APIS[api][2], "gen_ai.request.model": model}
    if temperature is not None:
        common["gen_ai.request.temperature"] = temperature
    root = Span(trace_id, None, f"invoke_agent {AGENT_NAME}", {
        **common, "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.conversation.id": trace_id,
    })
    spans, usage_in, usage_out, final_text = [], 0, 0, ""
    messages = [{"role": "system", "content": system_prompt.format(customer=task["customer"])},
                {"role": "user", "content": task["message"]}]
    error = None
    try:
        for _ in range(max_steps):
            span = Span(trace_id, root.id, f"chat {model}", {**common, "gen_ai.operation.name": "chat"})
            resp = chat(client, model, messages, temperature, tools=functions)
            if not resp.choices:
                raise RuntimeError(f"no choices in response: {extra_field(resp, 'error')}")
            span.data["start_time_unix_nano"] = getattr(SENT, "ns", span.data["start_time_unix_nano"])
            choice = resp.choices[0]
            msg = choice.message
            calls = msg.tool_calls or []
            text = msg.content or ""
            usage_in += resp.usage.prompt_tokens
            usage_out += resp.usage.completion_tokens
            span.data["attributes"].update({
                "gen_ai.response.model": resp.model, "gen_ai.response.id": resp.id,
                "gen_ai.response.finish_reasons": [choice.finish_reason],
                "gen_ai.usage.input_tokens": resp.usage.prompt_tokens,
                "gen_ai.usage.output_tokens": resp.usage.completion_tokens,
                "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts":
                    ([{"type": "text", "content": text}] if text else [])
                    + [{"type": "tool_call", "id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                       for c in calls]}]),
            })
            spans.append(span.end())
            if not calls:
                final_text = text
                break
            messages.append({"role": "assistant", "content": text, "tool_calls": [echo(c) for c in calls]})
            for c in calls:
                tool = Span(trace_id, span.id, f"execute_tool {c.function.name}", {
                    "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": c.function.name,
                    "gen_ai.tool.call.id": c.id, "gen_ai.tool.type": "function",
                    "gen_ai.tool.call.arguments": c.function.arguments,
                    "app.tool.writes": c.function.name in WRITE_TOOLS,
                })
                try:
                    out = store.call(c.function.name, json.loads(c.function.arguments or "{}"), span=tool)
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
    root.data["attributes"].update({"gen_ai.usage.input_tokens": usage_in, "gen_ai.usage.output_tokens": usage_out})
    spans.insert(0, root.end(error=error))
    spans += getattr(store, "spans", lambda trace_id, parent: [])(trace_id, root.id)
    infra = f"{error!r} {getattr(error, 'body', '') or ''}" if error and not isinstance(error, StepLimit) else None
    return {"spans": spans, "final": final_text, "state": store.state(), "infra_error": infra}


class StepLimit(Exception):
    pass
