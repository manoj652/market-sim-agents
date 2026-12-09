from pathlib import Path

from marketsim.engine import Order, OrderBook, random_commands, replay
from marketsim.risk import Limits, RiskGate
from marketsim.sim import simulate

TESTDATA = Path(__file__).resolve().parents[1] / "engine-java" / "testdata"


def o(i, trader, side, typ, price, qty):
    return Order(i, trader, side, typ, price, qty)


def test_price_time_priority_and_resting_price():
    b = OrderBook()
    b.submit(o("a1", "x", "S", "L", 101, 10))
    b.submit(o("a2", "y", "S", "L", 100, 10))
    b.submit(o("a3", "z", "S", "L", 100, 10))
    ev = b.submit(o("b1", "w", "B", "L", 101, 25))
    trades = [e.trade for e in ev if e.kind == "T"]
    assert [(t.sell_id, t.price, t.qty) for t in trades] == [("a2", 100, 10), ("a3", 100, 10), ("a1", 101, 5)]
    assert b.best_ask() == 101 and b.orders["a1"].remaining == 5
    assert b.best_bid() is None


def test_limit_remainder_rests_and_cancel():
    b = OrderBook()
    b.submit(o("s", "x", "S", "L", 100, 5))
    b.submit(o("b", "y", "B", "L", 100, 8))
    assert b.best_bid() == 100 and b.orders["b"].remaining == 3
    assert [e.line() for e in b.cancel("b")] == ["X,b,CANCELLED"]
    assert [e.line() for e in b.cancel("b")] == ["R,b,UNKNOWN"]
    assert b.best_bid() is None


def test_market_and_ioc_remainders_cancelled():
    b = OrderBook()
    b.submit(o("s", "x", "S", "L", 100, 5))
    assert [e.line() for e in b.submit(o("m", "y", "B", "M", 0, 8))] == ["T,1,m,s,100,5", "X,m,NO_LIQUIDITY"]
    b.submit(o("s2", "x", "S", "L", 102, 5))
    assert [e.line() for e in b.submit(o("i", "y", "B", "I", 101, 5))] == ["X,i,IOC"]
    assert "i" not in b.orders


def test_self_trade_prevention_cancels_incoming():
    b = OrderBook()
    b.submit(o("s1", "x", "S", "L", 100, 5))
    b.submit(o("s2", "y", "S", "L", 100, 5))
    ev = [e.line() for e in b.submit(o("b", "x", "B", "L", 100, 10))]
    assert ev == ["X,b,STP"]
    assert b.orders["s1"].remaining == 5 and "b" not in b.orders


def test_rejects_duplicates_and_invalid():
    b = OrderBook()
    b.submit(o("a", "x", "S", "L", 100, 5))
    assert b.submit(o("a", "x", "S", "L", 100, 5))[0].line() == "R,a,DUPLICATE"
    assert b.submit(o("z", "x", "S", "L", 100, 0))[0].line() == "R,z,INVALID"
    assert b.submit(o("q", "x", "S", "L", 0, 1))[0].line() == "R,q,INVALID"


def test_conservation_on_random_stream():
    lines = replay(random_commands(5_000, seed=3))
    traded = sum(int(x.split(",")[5]) for x in lines if x.startswith("T"))
    assert traded > 0
    seqs = [int(x.split(",")[1]) for x in lines if x.startswith("T")]
    assert seqs == list(range(1, len(seqs) + 1))


def test_golden_file_shared_with_java():
    cmds = (TESTDATA / "golden.in").read_text(encoding="utf-8").splitlines()
    expected = (TESTDATA / "golden.out").read_text(encoding="utf-8").splitlines()
    assert replay(cmds) == expected


def test_risk_gate_checks():
    b = OrderBook()
    g = RiskGate(Limits(max_order_qty=100, max_position=150, price_collar_bps=100), killed={"k"})
    assert g.check(o("1", "k", "B", "L", 100, 1), b, 100) == "KILL_SWITCH"
    assert g.check(o("2", "a", "B", "L", 100, 101), b, 100) == "MAX_ORDER_QTY"
    assert g.check(o("3", "a", "B", "L", 102, 1), b, 100) == "PRICE_COLLAR"
    assert g.check(o("4", "a", "B", "M", 0, 1), b, 100) is None  # market orders have no price to collar
    b.submit(o("5", "a", "B", "L", 99, 100))
    assert g.check(o("6", "a", "B", "L", 99, 60), b, 100) == "MAX_POSITION"
    assert g.check(o("7", "a", "S", "L", 101, 100), b, 100) is None
    g.on_fill("a", "b", 100, 50)
    assert g.positions == {"a": 50, "b": -50} and g.pnl("a", 110) == 500


def test_simulation_is_deterministic_and_respects_limits():
    a, b = simulate(4, 200), simulate(4, 200)
    assert a.digest == b.digest and a.positions == b.positions
    assert simulate(5, 200).digest != a.digest
    assert all(abs(p) <= 2_000 for p in a.positions.values())
    assert sum(a.positions.values()) == 0


def test_kill_switch_stops_a_trader():
    r = simulate(1, 300, killed={"spoof1"})
    assert r.stats["spoof1"]["orders"] == 0 and r.stats["spoof1"]["rejects"] > 0
    assert {e["reason"] for e in r.tape if e["kind"] == "reject" and e["trader"] == "spoof1"} == {
        "KILL_SWITCH"
    }
