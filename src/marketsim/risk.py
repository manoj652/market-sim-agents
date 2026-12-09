"""Hard pre-trade risk limits. Every order from every simulated trader passes this gate before it reaches the book;
no agent, human or model can place an order around it.

Checks, in order: kill switch, maximum order quantity, price collar around the reference price, maximum
position (current position plus everything already resting on that side plus this order).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .engine import BUY, MARKET, Order, OrderBook

FIELDS = ("max_order_qty", "max_position", "price_collar_bps")


@dataclass
class Limits:
    max_order_qty: int = 1_000
    max_position: int = 2_000
    price_collar_bps: int = 500  # 5% either side of the reference price

    def to_dict(self) -> dict:
        return asdict(self)


class RiskGate:
    def __init__(
        self,
        default: Limits | None = None,
        overrides: dict[str, dict] | None = None,
        killed: set[str] | None = None,
    ):
        self.default = default or Limits()
        self.overrides = overrides or {}
        self.killed = set(killed or ())
        self.positions: dict[str, int] = {}
        self.cash: dict[str, int] = {}

    def limits(self, trader: str) -> Limits:
        return Limits(**(self.default.to_dict() | self.overrides.get(trader, {})))

    def check(self, o: Order, book: OrderBook, reference: int) -> str | None:
        """Return a reject reason, or None if the order may go to the book."""
        if o.trader in self.killed:
            return "KILL_SWITCH"
        lim = self.limits(o.trader)
        if o.qty > lim.max_order_qty:
            return "MAX_ORDER_QTY"
        if o.type != MARKET and abs(o.price - reference) * 10_000 > lim.price_collar_bps * reference:
            return "PRICE_COLLAR"
        pos = self.positions.get(o.trader, 0)
        resting = sum(x.remaining for x in book.open_orders(o.trader) if x.side == o.side)
        exposure = pos + resting + o.qty if o.side == BUY else -pos + resting + o.qty
        if exposure > lim.max_position:
            return "MAX_POSITION"
        return None

    def on_fill(self, buyer: str, seller: str, price: int, qty: int) -> None:
        self.positions[buyer] = self.positions.get(buyer, 0) + qty
        self.positions[seller] = self.positions.get(seller, 0) - qty
        self.cash[buyer] = self.cash.get(buyer, 0) - price * qty
        self.cash[seller] = self.cash.get(seller, 0) + price * qty

    def pnl(self, trader: str, mark: int) -> int:
        """Mark-to-market P&L in ticks x quantity."""
        return self.cash.get(trader, 0) + self.positions.get(trader, 0) * mark
