import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** {@code java -cp out Replay orders.csv > events.csv}: same output as {@code marketsim replay}. */
public final class Replay {
    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            System.err.println("usage: Replay <orders.csv>");
            System.exit(2);
        }
        List<String> lines = Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8);
        long t0 = System.nanoTime();
        List<String> out = MatchingEngine.replay(lines);
        long micros = (System.nanoTime() - t0) / 1_000;
        try (BufferedWriter w = new BufferedWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8))) {
            for (String s : out) {
                w.write(s);
                w.write('\n');
            }
        }
        System.err.println(lines.size() + " commands, " + out.size() + " events in " + micros + " us");
    }
}
