import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Price-time priority limit order book: the Java twin of src/marketsim/engine.py.
 *
 * <p>Integer prices (ticks) and quantities. Limit orders rest their remainder, market orders cancel it
 * (NO_LIQUIDITY), immediate-or-cancel orders cancel it (IOC). Fills happen at the resting price, best price first,
 * then first-in-first-out. Self-trade prevention cancels the incoming remainder (STP).
 *
 * <p>Output lines: {@code T,seq,buyId,sellId,price,qty}, {@code X,id,reason}, {@code R,id,reason}.
 */
public final class MatchingEngine {

    static final class Order {
        final String id;
        final String trader;
        final char side;
        final char type;
        final long price;
        long qty;
        long filled;

        Order(String id, String trader, char side, char type, long price, long qty) {
            this.id = id;
            this.trader = trader;
            this.side = side;
            this.type = type;
            this.price = price;
            this.qty = qty;
        }

        long remaining() {
            return qty - filled;
        }
    }

    private final TreeMap<Long, ArrayDeque<Order>> bids = new TreeMap<>(Collections.reverseOrder());
    private final TreeMap<Long, ArrayDeque<Order>> asks = new TreeMap<>();
    private final Map<String, Order> resting = new HashMap<>();
    private final Set<String> seen = new HashSet<>();
    private long seq = 0;

    public Long bestBid() {
        return bids.isEmpty() ? null : bids.firstKey();
    }

    public Long bestAsk() {
        return asks.isEmpty() ? null : asks.firstKey();
    }

    public int restingCount() {
        return resting.size();
    }

    public List<String> submit(String id, String trader, char side, char type, long price, long qty) {
        List<String> out = new ArrayList<>();
        if (seen.contains(id)) {
            out.add("R," + id + ",DUPLICATE");
            return out;
        }
        boolean validSide = side == 'B' || side == 'S';
        boolean validType = type == 'L' || type == 'M' || type == 'I';
        if (!validSide || !validType || qty <= 0 || (type != 'M' && price <= 0)) {
            out.add("R," + id + ",INVALID");
            return out;
        }
        seen.add(id);
        Order o = new Order(id, trader, side, type, price, qty);
        TreeMap<Long, ArrayDeque<Order>> book = side == 'B' ? asks : bids;
        while (o.remaining() > 0 && !book.isEmpty()) {
            long best = book.firstKey();
            if (type != 'M' && (side == 'B' ? best > price : best < price)) {
                break;
            }
            ArrayDeque<Order> level = book.get(best);
            Order head = level.peekFirst();
            if (head.trader.equals(trader)) {
                out.add("X," + id + ",STP");
                o.qty = o.filled;
                return out;
            }
            long q = Math.min(o.remaining(), head.remaining());
            seq++;
            String buyId = side == 'B' ? o.id : head.id;
            String sellId = side == 'B' ? head.id : o.id;
            out.add("T," + seq + "," + buyId + "," + sellId + "," + best + "," + q);
            o.filled += q;
            head.filled += q;
            if (head.remaining() == 0) {
                level.pollFirst();
                resting.remove(head.id);
                if (level.isEmpty()) {
                    book.remove(best);
                }
            }
        }
        if (o.remaining() > 0) {
            if (type == 'L') {
                TreeMap<Long, ArrayDeque<Order>> own = side == 'B' ? bids : asks;
                own.computeIfAbsent(price, k -> new ArrayDeque<>()).addLast(o);
                resting.put(id, o);
            } else {
                out.add("X," + id + "," + (type == 'M' ? "NO_LIQUIDITY" : "IOC"));
            }
        }
        return out;
    }

    public List<String> cancel(String id) {
        List<String> out = new ArrayList<>();
        Order o = resting.remove(id);
        if (o == null) {
            out.add("R," + id + ",UNKNOWN");
            return out;
        }
        TreeMap<Long, ArrayDeque<Order>> side = o.side == 'B' ? bids : asks;
        ArrayDeque<Order> level = side.get(o.price);
        level.remove(o);
        if (level.isEmpty()) {
            side.remove(o.price);
        }
        out.add("X," + id + ",CANCELLED");
        return out;
    }

    /** Apply one command line ({@code N,id,trader,B|S,L|M|I,price,qty} or {@code C,id}); blank and # lines skip. */
    public List<String> apply(String line) {
        String s = line.strip();
        if (s.isEmpty() || s.startsWith("#")) {
            return List.of();
        }
        String[] f = s.split(",", -1);
        if (f[0].equals("N") && f.length == 7) {
            return submit(f[1], f[2], f[3].charAt(0), f[4].charAt(0), Long.parseLong(f[5]), Long.parseLong(f[6]));
        }
        if (f[0].equals("C") && f.length == 2) {
            return cancel(f[1]);
        }
        throw new IllegalArgumentException("bad command: " + s);
    }

    public static List<String> replay(List<String> lines) {
        MatchingEngine e = new MatchingEngine();
        List<String> out = new ArrayList<>();
        for (String line : lines) {
            out.addAll(e.apply(line));
        }
        return out;
    }
}
