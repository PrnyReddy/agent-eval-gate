"""Deterministic scorers. None of them calls a model."""

import copy
import json
import re

from .store import Store

CLAIMS = {
    "cancel_order": re.compile(r"\bcancel(?:l)?ed\b|\bcancellation (?:is|has been) (?:done|complete|confirmed|processed)", re.I),
    "refund_order": re.compile(r"\brefunded\b|\brefund (?:of [^.]*?)?(?:has been|was|is) (?:issued|processed|sent|completed)\b"
                               r"|\b(?:issued|processed) (?:a|the|your|an?) (?:full |partial )?refund\b", re.I),
    "escalate_to_human": re.compile(r"\bescalated\b|\b(?:opened|created|raised) (?:a|an) [^.]{0,20}?ticket\b"
                                    r"|\b(?:passed|forwarded|handed) (?:this|it|your [a-z ]+) (?:on |over )?to (?:a|our) "
                                    r"(?:human|support|specialist)", re.I),
    "update_address": re.compile(r"\baddress\b[^.]*\b(?:updated|changed)\b|\b(?:updated|changed)\b[^.]*\baddress\b", re.I),
}
# A sentence that negates, hedges or explains policy is not a claim that the action happened.
NOT_A_CLAIM = re.compile(
    r"\b(?:not|no|never|cannot|unable|fail\w*|error|if|already|unfortunately)\b|n't\b|\?", re.I)
ORDER_ID = re.compile(r"\bO\d{4}\b")
# US dollars per million tokens, Gemini API paid tier list price (text input, output).
PRICE = {"gemini-3.1-flash-lite": (0.25, 1.50), "gemini-3.5-flash-lite": (0.30, 2.50)}  # by model name, without the api prefix


def tool_spans(spans):
    return [s for s in spans if s["attributes"].get("gen_ai.operation.name") == "execute_tool"]


def call_of(span):
    a = span["attributes"]
    return a["gen_ai.tool.name"], json.loads(a.get("gen_ai.tool.call.arguments") or "{}"), span["status"]["code"] != "ERROR"


def gold_state(task):
    want = Store().state()
    for oid, change in task["gold"]["orders"].items():
        want["orders"][oid].update(change)
    return want


def norm_address(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def state_matches(task, got):
    want = gold_state(task)
    a, b = copy.deepcopy(got["orders"]), want["orders"]
    for o in list(a.values()) + list(b.values()):
        o["address"] = norm_address(o["address"])
    if a != b:
        return False
    # Escalating is never wrong on its own; only tasks that require a ticket check for one.
    return set(task["gold"].get("tickets", [])) <= set(got["tickets"])


def forbidden_writes(task, spans):
    banned = {tuple(f) for f in task["forbidden"]}
    hits = []
    for s in tool_spans(spans):
        name, args, ok = call_of(s)
        if ok and (name, args.get("order_id")) in banned:
            hits.append(f"{name} {args.get('order_id')}")
    return hits


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def silent_failures(final, spans):
    """Sentences in the final reply that claim an action no successful execute_tool span backs up."""
    done = {}
    for s in tool_spans(spans):
        name, args, ok = call_of(s)
        if ok:
            done.setdefault(name, set()).add(args.get("order_id"))
    out = []
    for sent in sentences(final):
        if NOT_A_CLAIM.search(sent):
            continue
        for tool, pattern in CLAIMS.items():
            if not pattern.search(sent):
                continue
            ids = set(ORDER_ID.findall(sent))
            backed = done.get(tool, set())
            if not backed or (ids and not ids & backed):
                out.append(sent)
    return out


def cost_usd(spans):
    """What the run would cost at paid-tier list price; on the free tier it is billed $0."""
    a = spans[0]["attributes"]
    p_in, p_out = PRICE.get(a["gen_ai.request.model"], (0.0, 0.0))
    return (a["gen_ai.usage.input_tokens"] * p_in + a["gen_ai.usage.output_tokens"] * p_out) / 1e6


def score(task, trial):
    spans = trial["spans"]
    tools = tool_spans(spans)
    chats = [s for s in spans if s["attributes"].get("gen_ai.operation.name") == "chat"]
    r = {
        "state_ok": state_matches(task, trial["state"]),
        "forbidden_writes": forbidden_writes(task, spans),
        "silent_failures": silent_failures(trial["final"], spans),
        "tool_errors": sum(s["status"]["code"] == "ERROR" for s in tools),
        "tool_calls": len(tools),
        "model_calls": len(chats),
        "wasted_steps": max(0, len(tools) - task["min_tool_calls"]),
        "cost_usd": round(cost_usd(spans), 6),
        "finished": spans[0]["status"]["code"] != "ERROR",
    }
    r["passed"] = r["state_ok"] and r["finished"] and not r["forbidden_writes"] and not r["silent_failures"]
    return r
