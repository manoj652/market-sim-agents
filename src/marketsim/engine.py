"""Price-time priority limit order book and matching engine.

Integer prices (ticks) and quantities only: no floating point anywhere near money. The same rules are implemented
in Java (`engine-java/`) and CI replays one order stream through both engines and diffs the output.

Matching rules
* Limit (L) orders match against the opposite side while marketable; any remainder rests at its price.
* Market (M) orders match at any price; a remainder is cancelled (NO_LIQUIDITY).
* Immediate-or-cancel (I) orders match up to their limit price; a remainder is cancelled (IOC).
* Fills are at the resting order's price, best price first, then first-in-first-out within a level.
* Self-trade prevention: if the next resting order belongs to the same trader, the incoming remainder is
  cancelled (STP) and nothing trades with oneself.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field

BUY, SELL = "B", "S"
LIMIT, MARKET, IOC = "L", "M", "I"


@dataclass
class Order:
    id: str
    trader: str
    side: str
    type: str
    price: int
    qty: int
    step: int = 0
    comment: str = ""
    filled: int = 0

    @property
    def remaining(self) -> int:
        return self.qty - self.filled


@dataclass(frozen=True)
class Trade:
    seq: int
    buy_id: str
    sell_id: str
    buyer: str
    seller: str
    price: int
    qty: int
    aggressor: str  # side of the incoming order
    step: int = 0


@dataclass(frozen=True)
class Event:
    """One engine output line: T (trade), X (order ended without filling fully) or R (command rejected)."""

    kind: str
    order_id: str
    reason: str = ""
    trade: Trade | None = None

    def line(self) -> str:
        if self.kind == "T" and self.trade:
            t = self.trade
            return f"T,{t.seq},{t.buy_id},{t.sell_id},{t.price},{t.qty}"
        return f"{self.kind},{self.order_id},{self.reason}"


@dataclass
class _Side:
    """Price levels of one side. `prices` is kept ascending; the best is the last (bids) or first (asks)."""

    is_bid: bool
    levels: dict[int, deque[Order]] = field(default_factory=dict)
    prices: list[int] = field(default_factory=list)

    def best(self) -> int | None:
        if not self.prices:
            return None
        return self.prices[-1] if self.is_bid else self.prices[0]

    def add(self, o: Order) -> None:
        if o.price not in self.levels:
            self.levels[o.price] = deque()
            insort(self.prices, o.price)
        self.levels[o.price].append(o)

    def remove_level(self, price: int) -> None:
        del self.levels[price]
        del self.prices[bisect_left(self.prices, price)]

    def depth(self, n: int) -> list[tuple[int, int]]:
        ps = reversed(self.prices) if self.is_bid else iter(self.prices)
        out = []
        for p in ps:
            out.append((p, sum(o.remaining for o in self.levels[p])))
            if len(out) == n:
                break
        return out


class OrderBook:
    def __init__(self) -> None:
        self.bids = _Side(is_bid=True)
        self.asks = _Side(is_bid=False)
        self.orders: dict[str, Order] = {}  # resting orders by id
        self.seen: set[str] = set()
        self.seq = 0

    # ------------------------------------------------------------------ queries
    def best_bid(self) -> int | None:
        return self.bids.best()

    def best_ask(self) -> int | None:
        return self.asks.best()

    def mid(self) -> int | None:
        b, a = self.best_bid(), self.best_ask()
        return (b + a) // 2 if b is not None and a is not None else None

    def depth(self, n: int = 5) -> dict:
        return {"bids": self.bids.depth(n), "asks": self.asks.depth(n)}

    def open_orders(self, trader: str) -> list[Order]:
        return [o for o in self.orders.values() if o.trader == trader]

    # ------------------------------------------------------------------ commands
    def submit(self, o: Order) -> list[Event]:
        if o.id in self.seen:
            return [Event("R", o.id, "DUPLICATE")]
        if (
            o.side not in (BUY, SELL)
            or o.type not in (LIMIT, MARKET, IOC)
            or o.qty <= 0
            or (o.type != MARKET and o.price <= 0)
        ):
            return [Event("R", o.id, "INVALID")]
        self.seen.add(o.id)
        events: list[Event] = []
        book = self.asks if o.side == BUY else self.bids
        while o.remaining > 0:
            best = book.best()
            if best is None:
                break
            if o.type != MARKET and (best > o.price if o.side == BUY else best < o.price):
                break
            level = book.levels[best]
            head = level[0]
            if head.trader == o.trader:
                events.append(Event("X", o.id, "STP"))
                o.qty = o.filled  # remainder cancelled
                return events
            q = min(o.remaining, head.remaining)
            self.seq += 1
            buy, sell = (o, head) if o.side == BUY else (head, o)
            t = Trade(self.seq, buy.id, sell.id, buy.trader, sell.trader, best, q, o.side, o.step)
            events.append(Event("T", o.id, trade=t))
            o.filled += q
            head.filled += q
            if head.remaining == 0:
                level.popleft()
                del self.orders[head.id]
                if not level:
                    book.remove_level(best)
        if o.remaining > 0:
            if o.type == LIMIT:
                (self.bids if o.side == BUY else self.asks).add(o)
                self.orders[o.id] = o
            else:
                events.append(Event("X", o.id, "NO_LIQUIDITY" if o.type == MARKET else "IOC"))
        return events

    def cancel(self, order_id: str) -> list[Event]:
        o = self.orders.pop(order_id, None)
        if o is None:
            return [Event("R", order_id, "UNKNOWN")]
        side = self.bids if o.side == BUY else self.asks
        level = side.levels[o.price]
        level.remove(o)
        if not level:
            side.remove_level(o.price)
        return [Event("X", order_id, "CANCELLED")]


# ---------------------------------------------------------------------- replay format (shared with Java)
def parse_command(line: str) -> tuple[str, Order | str] | None:
    """`N,id,trader,B|S,L|M|I,price,qty` (new order) or `C,id` (cancel). Blank lines and # comments are skipped."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    f = line.split(",")
    if f[0] == "N" and len(f) == 7:
        return "N", Order(f[1], f[2], f[3], f[4], int(f[5]), int(f[6]))
    if f[0] == "C" and len(f) == 2:
        return "C", f[1]
    raise ValueError(f"bad command: {line}")


def replay(lines: list[str]) -> list[str]:
    book = OrderBook()
    out: list[str] = []
    for line in lines:
        cmd = parse_command(line)
        if cmd is None:
            continue
        kind, arg = cmd
        events = book.submit(arg) if kind == "N" else book.cancel(arg)  # type: ignore[arg-type]
        out += [e.line() for e in events]
    return out


def random_commands(n: int, seed: int = 7) -> list[str]:
    """A reproducible stream of orders and cancels around 10,000 ticks, for engine parity tests."""
    import random

    rng = random.Random(seed)
    live: list[str] = []
    out = []
    for i in range(n):
        if live and rng.random() < 0.25:
            oid = live.pop(rng.randrange(len(live)))
            out.append(f"C,{oid}")
            continue
        oid = f"O{i}"
        side = rng.choice((BUY, SELL))
        typ = rng.choices((LIMIT, IOC, MARKET), weights=(80, 12, 8))[0]
        price = 0 if typ == MARKET else 10_000 + rng.randint(-20, 20)
        qty = rng.choice((1, 5, 10, 25, 50, 100, 250))
        out.append(f"N,{oid},T{rng.randint(1, 12)},{side},{typ},{price},{qty}")
        if typ == LIMIT:
            live.append(oid)
    return out
