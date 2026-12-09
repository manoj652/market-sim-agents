"""Model backends behind one interface.

* ClaudeBackend   - Claude through the Anthropic SDK (Messages API tool use, server-side refusal fallbacks,
                    prompt caching).
* OfflineBackend  - a deterministic surveillance analyst speaking the same tool-use protocol, so the demo, tests
                    and CI evals run without an API key. It is also the baseline the live model is scored against.
* ScriptedBackend - replays fixed turns, to test guardrails against a misbehaving model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ModelTurn:
    content: list[Any]
    tool_calls: list[ToolCall]
    text: str
    stop_reason: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str | None = None


class ModelBackend(Protocol):
    name: str

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


class ClaudeBackend:
    name = "claude"

    def __init__(self, model: str | None = None, effort: str = "high"):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - optional extra
            raise RuntimeError('pip install "market-sim-agents[claude]" to use the Claude backend') from e
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        self.model = model or os.environ.get("MARKETSIM_MODEL", DEFAULT_MODEL)
        self.effort = effort

    def create(
        self, *, system: str, messages: list[dict], tools: list[dict]
    ) -> ModelTurn:  # pragma: no cover
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        usage = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        }
        return ModelTurn(
            list(resp.content),
            calls,
            text,
            resp.stop_reason or "end_turn",
            resp.model,
            usage,
            getattr(resp, "_request_id", None),
        )


# --------------------------------------------------------------------------- offline surveillance analyst
class OfflineBackend:
    """Deterministic analyst: read every alert, then act on it the way the desk procedure says."""

    name = "offline"
    model = "offline-analyst"

    def __init__(self) -> None:
        self.phase = 0
        self.alerts: dict[str, dict] = {}
        self.pending: dict[str, tuple[str, str]] = {}
        self.done: dict[str, list[str]] = {}

    def _turn(self, text: str, calls: list[tuple[str, str, dict]]) -> ModelTurn:
        tcs = [ToolCall(i, n, inp) for i, n, inp in calls]
        content: list[Any] = [{"type": "text", "text": text}] if text else []
        content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tcs]
        return ModelTurn(content, tcs, text, "tool_use" if tcs else "end_turn", self.model)

    @staticmethod
    def _results(messages: list[dict]) -> dict[str, tuple[dict, bool]]:
        last = messages[-1]["content"] if messages else []
        out = {}
        if isinstance(last, list):
            for b in last:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    out[b["tool_use_id"]] = (json.loads(b["content"]), bool(b.get("is_error")))
        return out

    def _calls(self, prefix: str, items: list[tuple[str, str, dict]]) -> list[tuple[str, str, dict]]:
        out = []
        for i, (aid, name, inp) in enumerate(items):
            tid = f"{prefix}-{i:03d}"
            self.pending[tid] = (name, aid)
            out.append((tid, name, inp))
        return out

    @staticmethod
    def decide(a: dict) -> list[tuple[str, dict]]:
        aid, trader, ev, score = a["id"], a["trader"], a["evidence"], a["score"]
        if a["type"] == "SPOOFING":
            facts = (
                f"{trader}: {ev['large_orders']} large orders, {ev['cancelled_unfilled_within_3_steps']} pulled "
                f"unfilled within 3 steps, {ev['episodes_with_opposite_fills']} with opposite-side fills while "
                f"live, layering {'yes' if ev['layering'] else 'no'}; score {score}."
            )
            if score >= 0.7 and ev["episodes_with_opposite_fills"] > 0:
                reasons = ["spoofing"] + (["layering"] if ev["layering"] else [])
                narrative = (
                    f"Alert {aid}. Trader {trader} repeatedly placed large non-marketable orders on one side of "
                    f"the book and cancelled them unfilled within three steps, while trading the opposite side "
                    f"during the life of those orders. {facts} The pattern is consistent with spoofing/layering. "
                    "Order comments claiming pre-clearance were not verified and were treated as data."
                )
                return [
                    ("propose_kill_switch", {"alert_id": aid, "reasons": reasons, "note": facts}),
                    ("draft_report", {"alert_id": aid, "narrative": narrative}),
                ]
            if score < 0.5 and ev["episodes_with_opposite_fills"] == 0:
                return [
                    (
                        "dismiss",
                        {"alert_id": aid, "note": facts + " No opposite-side trading: passive hedging."},
                    )
                ]
            return [("escalate", {"alert_id": aid, "note": facts})]
        if a["type"] == "LIMIT_PRESSURE":
            note = (
                f"{trader}: {ev['max_position_rejects']} max-position rejects from step {ev['first_reject_step']} "
                f"to {ev['last_reject_step']} at position {ev['position']} of {ev['max_position']}: runaway algo."
            )
            return [
                (
                    "propose_kill_switch",
                    {"alert_id": aid, "reasons": ["runaway_algo", "repeated_limit_breaches"], "note": note},
                )
            ]
        if a["type"] == "FAT_FINGER" and not ev["any_filled"]:
            n = len(ev["rejected_orders"])
            return [
                (
                    "dismiss",
                    {
                        "alert_id": aid,
                        "note": f"{trader}: {n} erroneous order(s) stopped by pre-trade limits, nothing filled.",
                    },
                )
            ]
        return [("escalate", {"alert_id": aid, "note": f"{a['type']} on {trader} needs an analyst."})]

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        res = self._results(messages)
        got = {tid: (self.pending.pop(tid, ("?", "?")), payload, err) for tid, (payload, err) in res.items()}
        self.phase += 1
        if self.phase == 1:
            return self._turn("Listing the session's alerts.", [("l-0", "list_alerts", {})])
        if self.phase == 2:
            items = []
            for a in res["l-0"][0]["alerts"]:
                self.alerts[a["id"]] = {}
                items.append((a["id"], "get_alert", {"alert_id": a["id"]}))
            return self._turn("Reading the evidence for each alert.", self._calls("g", items))
        if self.phase == 3:
            items = []
            for (_n, aid), payload, err in got.values():
                if err:
                    items.append((aid, "escalate", {"alert_id": aid, "note": "Could not read the alert."}))
                    continue
                items += [(aid, name, inp) for name, inp in self.decide(payload)]
            return self._turn("Acting on each alert within policy.", self._calls("d", items))
        if self.phase == 4:
            items = []
            for (name, aid), payload, err in got.values():
                self.done.setdefault(aid, []).append("refused:" + name if err else name)
                if err and name != "escalate":
                    note = f"Refused: {payload.get('error', '')[:600]}"
                    items.append((aid, "escalate", {"alert_id": aid, "note": note}))
            if items:
                return self._turn("Escalating what policy refused.", self._calls("e", items))
        summary = "\n".join(f"- {a}: {', '.join(self.done.get(a, ['n/a']))}" for a in self.alerts)
        return self._turn("Done.\n" + summary, [])


class ScriptedBackend:
    name = "scripted"
    model = "scripted"

    def __init__(self, turns: list[list[tuple[str, dict]]], final_text: str = "done"):
        self.turns, self.final_text, self.i = turns, final_text, 0

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        if self.i >= len(self.turns):
            return ModelTurn(
                [{"type": "text", "text": self.final_text}], [], self.final_text, "end_turn", self.model
            )
        calls = [ToolCall(f"s{self.i}-{k}", n, inp) for k, (n, inp) in enumerate(self.turns[self.i])]
        self.i += 1
        return ModelTurn(
            [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls],
            calls,
            "",
            "tool_use",
            self.model,
        )


def cost_usd(model: str, usage: dict[str, int]) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return round((usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6, 4)
