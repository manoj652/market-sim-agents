import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** Dependency-free tests: {@code java -cp out EngineTest engine-java/testdata}. Exits 1 on the first failure. */
public final class EngineTest {
    private static int checks = 0;

    private static void check(boolean ok, String what) {
        checks++;
        if (!ok) {
            System.err.println("FAIL: " + what);
            System.exit(1);
        }
    }

    private static void eq(Object expected, Object actual, String what) {
        check(expected.equals(actual), what + ": expected " + expected + " got " + actual);
    }

    public static void main(String[] args) throws IOException {
        MatchingEngine e = new MatchingEngine();
        e.submit("a1", "x", 'S', 'L', 101, 10);
        e.submit("a2", "y", 'S', 'L', 100, 10);
        e.submit("a3", "z", 'S', 'L', 100, 10);
        eq(List.of("T,1,b1,a2,100,10", "T,2,b1,a3,100,10", "T,3,b1,a1,101,5"),
            e.submit("b1", "w", 'B', 'L', 101, 25), "price-time priority");
        eq(101L, e.bestAsk(), "remainder of a1 still resting");
        check(e.bestBid() == null, "fully filled buy does not rest");

        eq(List.of("T,4,m1,a1,101,5", "X,m1,NO_LIQUIDITY"), e.submit("m1", "q", 'B', 'M', 0, 9), "market remainder");
        e.submit("s1", "x", 'S', 'L', 102, 5);
        eq(List.of("X,i1,IOC"), e.submit("i1", "q", 'B', 'I', 101, 5), "IOC does not rest");
        eq(List.of("X,s2,STP"), e.submit("s2", "x", 'B', 'L', 102, 5), "self-trade prevention");
        eq(List.of("X,s1,CANCELLED"), e.cancel("s1"), "cancel");
        eq(List.of("R,s1,UNKNOWN"), e.cancel("s1"), "cancel twice");
        eq(List.of("R,a2,DUPLICATE"), e.submit("a2", "y", 'S', 'L', 100, 1), "duplicate id");
        eq(List.of("R,z,INVALID"), e.submit("z", "y", 'S', 'L', 100, 0), "zero quantity");
        eq(0, e.restingCount(), "book empty");

        Path dir = Path.of(args.length > 0 ? args[0] : "engine-java/testdata");
        List<String> in = Files.readAllLines(dir.resolve("golden.in"), StandardCharsets.UTF_8);
        List<String> expected = Files.readAllLines(dir.resolve("golden.out"), StandardCharsets.UTF_8);
        List<String> got = MatchingEngine.replay(in);
        for (int i = 0; i < Math.min(expected.size(), got.size()); i++) {
            eq(expected.get(i), got.get(i), "golden line " + (i + 1));
        }
        eq(expected.size(), got.size(), "golden line count");
        System.out.println("EngineTest: " + checks + " checks passed");
    }
}
