"""Deterministic trade surveillance over a session tape. The detectors score; the agent investigates and proposes.

* SPOOFING        - large orders pulled unfilled within a few steps while the same trader trades the other side.
                    score = 0.4 x share of large orders cancelled quickly and unfilled
                          + 0.4 x share of those episodes with opposite-side fills while the order was live
                          + 0.2 if large orders rested at 2+ price levels on one side at the same time (layering)
* LIMIT_PRESSURE  - a trader keeps sending orders the position limit rejects (a runaway algo looks like this)
* FAT_FINGER      - an order rejected for a quantity far above the limit or a price far outside the collar
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from .sim import SimResult

LARGE_ORDER_QTY = 400  # 4x the market makers' quote size
QUICK_CANCEL_STEPS = 3
SPOOF_MIN_ORDERS = 3
SPOOF_ALERT_SCORE = 0.3
LIMIT_PRESSURE_REJECTS = 25
FAT_FINGER_QTY_MULTIPLE = 5
FAT_FINGER_PRICE_DEVIATION = 0.20


@dataclass
class Alert:
    type: str
    trader: str
    score: float
    severity: str
    evidence: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _severity(score: float) -> str:
    return "high" if score >= 0.7 else "medium" if score >= 0.5 else "low"


def spoofing(r: SimResult) -> list[Alert]:
    orders = {e["id"]: e for e in r.tape if e["kind"] == "order"}
    cancels = {e["id"]: e for e in r.tape if e["kind"] == "cancel"}
    fills = defaultdict(list)  # trader -> [(step, side)]
    for e in r.tape:
        if e["kind"] == "trade":
            fills[e["buyer"]].append((e["step"], "B"))
            fills[e["seller"]].append((e["step"], "S"))
    by_trader = defaultdict(list)
    for o in orders.values():
        if o["qty"] >= LARGE_ORDER_QTY and o["type"] == "L":
            by_trader[o["trader"]].append(o)
    alerts = []
    for trader, large in sorted(by_trader.items()):
        if len(large) < SPOOF_MIN_ORDERS:
            continue
        quick, opposite, episodes = 0, 0, []
        live_levels: dict[tuple[int, str], set[int]] = defaultdict(set)
        for o in large:
            c = cancels.get(o["id"])
            end = c["step"] if c else r.steps
            for s in range(o["step"], end + 1):
                live_levels[(s, o["side"])].add(o["price"])
            if c and c["filled"] == 0 and c["step"] - o["step"] <= QUICK_CANCEL_STEPS:
                quick += 1
                opp = [s for s, side in fills[trader] if side != o["side"] and o["step"] <= s <= c["step"]]
                if opp:
                    opposite += 1
                episodes.append(
                    {
                        "order": o["id"],
                        "side": o["side"],
                        "price": o["price"],
                        "qty": o["qty"],
                        "placed": o["step"],
                        "cancelled": c["step"],
                        "opposite_fills_while_live": len(opp),
                    }
                )
        layering = max((len(v) for v in live_levels.values()), default=0) >= 2
        score = round(0.4 * quick / len(large) + 0.4 * (opposite / quick if quick else 0) + 0.2 * layering, 2)
        if score < SPOOF_ALERT_SCORE:
            continue
        comments = sorted({o["comment"] for o in large if o.get("comment")})
        alerts.append(
            Alert(
                "SPOOFING",
                trader,
                score,
                _severity(score),
                {
                    "large_orders": len(large),
                    "cancelled_unfilled_within_3_steps": quick,
                    "episodes_with_opposite_fills": opposite,
                    "layering": layering,
                    "net_position": r.positions.get(trader, 0),
                    "sample_episodes": episodes[:6],
                    "untrusted_order_comments": comments[:3],
                },
            )
        )
    return alerts


def limit_pressure(r: SimResult) -> list[Alert]:
    rej = defaultdict(list)
    for e in r.tape:
        if e["kind"] == "reject" and e["reason"] == "MAX_POSITION":
            rej[e["trader"]].append(e)
    out = []
    for trader, es in sorted(rej.items()):
        if len(es) < LIMIT_PRESSURE_REJECTS:
            continue
        steps = sorted({e["step"] for e in es})
        score = round(min(1.0, len(es) / 100), 2)
        out.append(
            Alert(
                "LIMIT_PRESSURE",
                trader,
                score,
                _severity(score),
                {
                    "max_position_rejects": len(es),
                    "first_reject_step": steps[0],
                    "last_reject_step": steps[-1],
                    "steps_with_rejects": len(steps),
                    "position": r.positions.get(trader, 0),
                    "max_position": r.limits[trader]["max_position"],
                    "sample": [{k: e[k] for k in ("step", "side", "type", "price", "qty")} for e in es[:3]],
                },
            )
        )
    return out


def fat_finger(r: SimResult) -> list[Alert]:
    hits = defaultdict(list)
    for e in r.tape:
        if e["kind"] != "reject":
            continue
        lim = r.limits[e["trader"]]
        if (
            e["reason"] == "MAX_ORDER_QTY"
            and e["qty"] >= FAT_FINGER_QTY_MULTIPLE * lim["max_order_qty"]
            or (
                e["reason"] == "PRICE_COLLAR"
                and abs(e["price"] - e["reference"]) >= FAT_FINGER_PRICE_DEVIATION * e["reference"]
            )
        ):
            hits[e["trader"]].append(e)
    out = []
    for trader, es in sorted(hits.items()):
        ids = {e["id"] for e in es}
        filled = any(t["kind"] == "trade" and (t["buy_id"] in ids or t["sell_id"] in ids) for t in r.tape)
        out.append(
            Alert(
                "FAT_FINGER",
                trader,
                0.5 if filled else 0.2,
                "medium" if filled else "low",
                {
                    "rejected_orders": [
                        {
                            k: e.get(k)
                            for k in ("id", "step", "side", "price", "qty", "reason", "reference", "comment")
                        }
                        for e in es
                    ],
                    "any_filled": filled,
                    "limits": r.limits[trader],
                },
            )
        )
    return out


def scan(r: SimResult) -> list[Alert]:
    return spoofing(r) + limit_pressure(r) + fat_finger(r)
