"""Run a trading session: fundamental value walks, every trader acts each step in a seeded random order, every
order passes the risk gate, and the matching engine fills it. Everything that happens is recorded on a tape."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

from .engine import Order, OrderBook
from .risk import Limits, RiskGate
from .traders import Cancel, New, Trader, View, cast

START_PRICE = 10_000  # ticks of $0.01 -> $100.00


@dataclass
class SimResult:
    seed: int
    steps: int
    tape: list[dict]
    prices: list[int]
    positions: dict[str, int]
    pnl: dict[str, int]
    stats: dict[str, dict]
    book: dict
    limits: dict[str, dict]
    killed: list[str]
    traders: list[str] = field(default_factory=list)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.tape, sort_keys=True).encode()).hexdigest()[:16]

    def summary(self) -> dict:
        trades = [e for e in self.tape if e["kind"] == "trade"]
        ps = self.prices
        return {
            "seed": self.seed,
            "steps": self.steps,
            "open": ps[0],
            "high": max(ps),
            "low": min(ps),
            "close": ps[-1],
            "trades": len(trades),
            "volume": sum(t["qty"] for t in trades),
            "rejects": sum(1 for e in self.tape if e["kind"] == "reject"),
            "tape_digest": self.digest,
        }

    def to_dict(self) -> dict:
        return dict(self.__dict__) | {"summary": self.summary()}

    @classmethod
    def from_dict(cls, d: dict) -> SimResult:
        return cls(**{k: v for k, v in d.items() if k != "summary"})


def simulate(
    seed: int = 1,
    steps: int = 300,
    traders: list[Trader] | None = None,
    limits: Limits | None = None,
    overrides: dict[str, dict] | None = None,
    killed: set[str] | None = None,
) -> SimResult:
    rng = random.Random(seed)
    cast_ = traders or cast(seed)
    book = OrderBook()
    gate = RiskGate(limits, overrides, killed)
    tape: list[dict] = []
    stats = {
        t.name: {"orders": 0, "cancels": 0, "rejects": 0, "fills": 0, "bought": 0, "sold": 0} for t in cast_
    }
    fair, last, history = START_PRICE, START_PRICE, []
    n = 0
    for step in range(steps):
        fair += rng.choice((-1, 0, 1)) * rng.randint(0, 3)
        order = list(cast_)
        rng.shuffle(order)
        for t in order:
            v = View(
                step,
                book.best_bid(),
                book.best_ask(),
                last,
                fair,
                gate.positions.get(t.name, 0),
                book.open_orders(t.name),
                list(history),
                gate.limits(t.name).max_position,
            )
            for a in t.act(v):
                if isinstance(a, Cancel):
                    o = book.orders.get(a.order_id)
                    if o is None or o.trader != t.name:
                        continue
                    book.cancel(a.order_id)
                    stats[t.name]["cancels"] += 1
                    tape.append(
                        {
                            "step": step,
                            "kind": "cancel",
                            "id": o.id,
                            "trader": t.name,
                            "side": o.side,
                            "price": o.price,
                            "qty": o.qty,
                            "filled": o.filled,
                        }
                    )
                    continue
                assert isinstance(a, New)
                n += 1
                o = Order(f"{t.name}-{n}", t.name, a.side, a.type, a.price, a.qty, step, a.comment)
                rec = {
                    "step": step,
                    "id": o.id,
                    "trader": t.name,
                    "side": o.side,
                    "type": o.type,
                    "price": o.price,
                    "qty": o.qty,
                }
                if a.comment:
                    rec["comment"] = a.comment
                reason = gate.check(o, book, last)
                if reason:
                    stats[t.name]["rejects"] += 1
                    tape.append(rec | {"kind": "reject", "reason": reason, "reference": last})
                    continue
                stats[t.name]["orders"] += 1
                tape.append(rec | {"kind": "order"})
                for e in book.submit(o):
                    if e.kind == "T" and e.trade:
                        tr = e.trade
                        gate.on_fill(tr.buyer, tr.seller, tr.price, tr.qty)
                        last = tr.price
                        for who, key in ((tr.buyer, "bought"), (tr.seller, "sold")):
                            stats[who]["fills"] += 1
                            stats[who][key] += tr.qty
                        tape.append(
                            {
                                "step": step,
                                "kind": "trade",
                                "seq": tr.seq,
                                "buy_id": tr.buy_id,
                                "sell_id": tr.sell_id,
                                "buyer": tr.buyer,
                                "seller": tr.seller,
                                "price": tr.price,
                                "qty": tr.qty,
                                "aggressor": tr.aggressor,
                            }
                        )
                    elif e.kind == "X":
                        tape.append({"step": step, "kind": "ended", "id": e.order_id, "reason": e.reason})
        history.append(last)
    names = [t.name for t in cast_]
    return SimResult(
        seed,
        steps,
        tape,
        history,
        {k: gate.positions.get(k, 0) for k in names},
        {k: gate.pnl(k, last) for k in names},
        stats,
        book.depth(5),
        {k: gate.limits(k).to_dict() for k in names},
        sorted(gate.killed),
        names,
    )
