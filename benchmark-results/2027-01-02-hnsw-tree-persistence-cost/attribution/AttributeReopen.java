import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedFrame;
import jdk.jfr.consumer.RecordingFile;

/**
 * Attributes the jdk.ExecutionSample events of one AppendCostProbe JVM that fall inside opening an
 * HNSW generation (#294 PROTOCOL.md attribution step for the material reopen cell).
 *
 * <p>A sample is "in open" if its stack holds {@code VectorCollectionImpl.openHnswAdapter}. Within
 * that, a sample whose stack holds {@code VectorCollectionImpl.restoreReachabilityTree} (B only) is
 * attributed to the first of these frames found walking from the leaf: HnswReachabilityTree.restore
 * (structural check), HnswTreeCodec.decode (header, self-CRC, parents), Files.readAllBytes (reading
 * graph-tree.bin), or "restore, other". Samples in open outside it are "graph.bin decode and
 * adapter" (both arms). Sample counts approximate CPU time; they are not converted to milliseconds.
 *
 * <p>Usage: {@code java AttributeReopen.java <recording.jfr>}.
 */
public class AttributeReopen {
  public static void main(String[] args) throws Exception {
    Map<String, Integer> counts = new TreeMap<>();
    Map<String, Integer> leaves = new TreeMap<>();
    int total = 0;
    try (var recording = new RecordingFile(Path.of(args[0]))) {
      while (recording.hasMoreEvents()) {
        RecordedEvent event = recording.readEvent();
        if (event.getEventType().getName().equals("jdk.InitialSystemProperty")
            && "java.class.path".equals(event.getString("key"))) {
          String cp = event.getString("value");
          System.out.println("arm: " + (cp.contains("/arm01/") ? "A (arm01)" : cp.contains("/arm02/") ? "B (arm02)" : "unknown"));
        }
        if (!event.getEventType().getName().equals("jdk.ExecutionSample")) continue;
        total++;
        var stack = event.getStackTrace();
        if (stack == null) continue;
        List<RecordedFrame> frames = stack.getFrames();
        boolean inOpen = false;
        boolean inRestore = false;
        for (RecordedFrame f : frames) {
          String m = name(f);
          if (m.endsWith("VectorCollectionImpl.openHnswAdapter")) inOpen = true;
          if (m.endsWith("VectorCollectionImpl.restoreReachabilityTree")) inRestore = true;
        }
        if (!inOpen) continue;
        String bucket;
        if (!inRestore) {
          bucket = "open: graph.bin decode and adapter";
        } else {
          bucket = "open: restore, other";
          for (RecordedFrame f : frames) { // leaf first
            String m = name(f);
            if (m.endsWith("HnswReachabilityTree.restore")) { bucket = "open: restore, structural check"; break; }
            if (m.endsWith("HnswTreeCodec.decode")) { bucket = "open: restore, decode (header, CRC, parents)"; break; }
            if (m.endsWith("Files.readAllBytes")) { bucket = "open: restore, read graph-tree.bin"; break; }
          }
          String leaf = frames.isEmpty() ? "?" : name(frames.get(0));
          leaves.merge(leaf, 1, Integer::sum);
        }
        counts.merge(bucket, 1, Integer::sum);
      }
    }
    System.out.println("execution samples in recording: " + total);
    counts.forEach((k, v) -> System.out.println(k + "\t" + v));
    System.out.println("leaf methods of restore samples:");
    leaves.entrySet().stream()
        .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
        .limit(12)
        .forEach(e -> System.out.println("  " + e.getValue() + "\t" + e.getKey()));
  }

  static String name(RecordedFrame f) {
    return f.getMethod().getType().getName() + "." + f.getMethod().getName();
  }
}
