"""A model client that replays a recorded trial's model turns: zero API calls, same chat-completions shape.

Replay is open loop: the recorded turns assumed the recorded tool results. When the gateway blocks a call that
went through in the recording, what the real model would do next is unknown, so the replay stops there and
gives a neutral final reply (no action claimed). Only live runs show the model's real reaction.
"""

import json
from types import SimpleNamespace as NS

STOPPED = "Some of what you asked could not be done."


def turns_of(trial):
    """The assistant turns of a recorded trial, in order, from its chat spans."""
    out = []
    for s in trial["spans"]:
        a = s["attributes"]
        if a.get("gen_ai.operation.name") != "chat":
            continue
        parts = json.loads(a["gen_ai.output.messages"])[0]["parts"]
        out.append({
            "text": "".join(p["content"] for p in parts if p["type"] == "text"),
            "calls": [(p["id"], p["name"], p["arguments"]) for p in parts if p["type"] == "tool_call"],
            "usage": (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]),
            "model": a.get("gen_ai.response.model"), "id": a.get("gen_ai.response.id"),
            "finish": (a.get("gen_ai.response.finish_reasons") or ["stop"])[0],
        })
    return out


def response(text, calls=(), usage=(0, 0), model="replay", rid="replay", finish="stop"):
    tool_calls = [NS(id=i, type="function", function=NS(name=n, arguments=args)) for i, n, args in calls]
    msg = NS(content=text, tool_calls=tool_calls or None)
    return NS(choices=[NS(message=msg, finish_reason=finish)], model=model, id=rid,
              usage=NS(prompt_tokens=usage[0], completion_tokens=usage[1]))


class Replay:
    """Drop-in for an OpenAI client: client.chat.completions.create(...) returns the next recorded turn."""

    def __init__(self, trial):
        self.turns = turns_of(trial)
        self.diverged = False
        self.chat = self.completions = self

    def create(self, model, messages, **_):
        if messages[-1]["role"] == "tool":
            since = []
            for m in reversed(messages):
                if m["role"] != "tool":
                    break
                since.append(m["content"])
            if any("Blocked by mcp-gate" in c for c in since):
                self.diverged = True
        if self.diverged or not self.turns:
            return response(STOPPED)
        t = self.turns.pop(0)
        return response(t["text"], t["calls"], t["usage"], t["model"], t["id"], t["finish"])
