import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedFrame;
import jdk.jfr.consumer.RecordingFile;

/**
 * Attributes jdk.ExecutionSample events of one BuildCostProbe JVM to its cells (#282).
 *
 * <p>The probe runs, per dataset in order: the merge input (a lock-based build), then sequential,
 * lockBased, deterministic and merge, each 1 warm-up and 3 measured builds. A sample is classified
 * by its stack (HnswGraphMerger.merge, ConcurrentHnswGraphBuilder.insertBatched, other
 * ConcurrentHnswGraphBuilder, HnswGraphBuilder); samples with none of these (diagnostics, hashing,
 * data generation) are "other" and not attributed. Samples are walked in time order and each
 * classified sample advances to the next phase with that builder.
 *
 * <p>Usage: {@code java Attribute.java <recording.jfr> [topN]}. Prints, per cell, the builder
 * samples, the share with any HnswReachabilityTree frame, and the top inclusive reachability
 * methods and top self (leaf) methods.
 */
public class Attribute {
  static final String[] DATASETS = {"tied-4096", "clustered-20000", "fashion-20000", "glove-60000"};
  static final String[] PHASES = {"mergeInput", "sequential", "lockBased", "deterministic", "merge"};
  static final int CONFIRM = 3;
  static String callersOf;
  static final String TREE = "com.integrallis.vectors.hnsw.HnswReachabilityTree";

  record Sample(long time, String builder, List<String> frames, boolean main) {}

  static final class Cell {
    int samples;
    int withTree;
    int mainThread;
    final Map<String, Integer> treeOnMain = new TreeMap<>();
    final Map<String, Integer> treeInclusive = new TreeMap<>();
    final Map<String, Integer> self = new TreeMap<>();
    // Leaf samples charged to the first caller outside NeighborArray, NodeQueue and vectors-core.
    final Map<String, Integer> callers = new TreeMap<>();
  }

  public static void main(String[] args) throws Exception {
    int top = args.length > 1 ? Integer.parseInt(args[1]) : 8;
    callersOf = args.length > 2 ? args[2] : null;
    List<Sample> samples = new ArrayList<>();
    int truncated = 0;
    try (var rf = new RecordingFile(Path.of(args[0]))) {
      while (rf.hasMoreEvents()) {
        RecordedEvent e = rf.readEvent();
        if (!e.getEventType().getName().equals("jdk.ExecutionSample")) continue;
        if (e.getStackTrace() == null) continue;
        if (e.getStackTrace().isTruncated()) truncated++;
        List<String> frames = new ArrayList<>();
        for (RecordedFrame f : e.getStackTrace().getFrames()) {
          if (f.getMethod() == null) continue;
          frames.add(f.getMethod().getType().getName() + "." + f.getMethod().getName());
        }
        String b = classify(frames);
        if (b != null) {
          var t = e.getStartTime();
          // ExecutionSample records the sampled thread in its own field, not as the event thread.
          var sampled = e.getThread("sampledThread");
          boolean main = sampled != null && "main".equals(sampled.getJavaName());
          samples.add(new Sample(t.getEpochSecond() * 1_000_000_000L + t.getNano(), b, frames, main));
        }
      }
    }
    samples.sort(Comparator.comparingLong(Sample::time));
    Map<String, Cell> cells = new LinkedHashMap<>();
    int phase = 0; // index into DATASETS x PHASES
    int total = DATASETS.length * PHASES.length;
    int strays = 0;
    for (int idx = 0; idx < samples.size(); idx++) {
      Sample s = samples.get(idx);
      int p = phase;
      while (p < total && !builderOf(PHASES[p % PHASES.length]).equals(s.builder())) p++;
      if (p == total) {
        strays++;
        continue;
      }
      if (p != phase && !confirmed(samples, idx, s.builder())) {
        // A lone sample of another builder (a straggling thread) must not skip the schedule ahead.
        strays++;
        continue;
      }
      phase = p;
      String key = DATASETS[p / PHASES.length] + "\t" + PHASES[p % PHASES.length];
      Cell c = cells.computeIfAbsent(key, k -> new Cell());
      c.samples++;
      c.self.merge(s.frames().get(0), 1, Integer::sum);
      if (callersOf != null && s.frames().get(0).contains(callersOf)) {
        for (String f : s.frames()) {
          if (f.contains(".NeighborArray.") || f.contains(".NodeQueue.") || f.contains(".core.")) {
            continue;
          }
          c.callers.merge(f, 1, Integer::sum);
          break;
        }
      }
      Set<String> seen = new HashSet<>();
      for (String f : s.frames()) {
        if (f.startsWith(TREE + ".") && seen.add(f)) {
          c.treeInclusive.merge(f, 1, Integer::sum);
          if (s.main()) c.treeOnMain.merge(f, 1, Integer::sum);
        }
      }
      if (s.main()) c.mainThread++;
      if (!seen.isEmpty()) c.withTree++;
    }
    System.out.println("recording: " + Path.of(args[0]).getFileName());
    System.out.println("stray samples (not attributed): " + strays);
    System.out.println("attributed builder samples: " + samples.size()
        + "; truncated stacks (all samples): " + truncated);
    for (var entry : cells.entrySet()) {
      Cell c = entry.getValue();
      System.out.printf("%n## %s  samples=%d  withReachabilityTree=%d (%.1f%%)%n",
          entry.getKey().replace('\t', ' '), c.samples, c.withTree, 100.0 * c.withTree / c.samples);
      System.out.println("  inclusive HnswReachabilityTree methods:");
      print(c.treeInclusive, c.samples, top);
      System.out.printf("  on the main thread (serial between parallel phases): %d samples%n",
          c.mainThread);
      print(c.treeOnMain, c.samples, top);
      System.out.println("  self (leaf) methods:");
      print(c.self, c.samples, top);
      if (callersOf != null) {
        System.out.println("  callers of leaf methods matching '" + callersOf + "':");
        print(c.callers, c.samples, top);
      }
    }
  }

  /** The next CONFIRM samples from {@code idx} all belong to {@code builder}. */
  static boolean confirmed(List<Sample> samples, int idx, String builder) {
    if (idx + CONFIRM > samples.size()) return false;
    for (int j = idx; j < idx + CONFIRM; j++) {
      if (!samples.get(j).builder().equals(builder)) return false;
    }
    return true;
  }

  static void print(Map<String, Integer> m, int samples, int top) {
    m.entrySet().stream()
        .sorted(Map.Entry.<String, Integer>comparingByValue().reversed()
            .thenComparing(Map.Entry.comparingByKey()))
        .limit(top)
        .forEach(x -> System.out.printf("    %6d  %5.1f%%  %s%n", x.getValue(),
            100.0 * x.getValue() / samples, x.getKey().replace("com.integrallis.vectors.", "")));
  }

  static String builderOf(String phase) {
    return phase.equals("mergeInput") ? "lockBased" : phase;
  }

  /** The builder a stack belongs to, or null. */
  static String classify(List<String> frames) {
    boolean concurrent = false;
    boolean batched = false;
    boolean sequential = false;
    for (String f : frames) {
      if (f.equals("com.integrallis.vectors.hnsw.HnswGraphMerger.merge")) return "merge";
      // The batched path runs on pool threads through forEachIndex (the lock-based path submits
      // its own tasks), so its worker stacks hold lambda$forEachIndex, not insertBatched.
      if (f.equals("com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder.insertBatched")
          || f.startsWith("com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder.lambda$forEachIndex")) {
        batched = true;
      }
      if (f.startsWith("com.integrallis.vectors.hnsw.ConcurrentHnswGraphBuilder.")) {
        concurrent = true;
      }
      if (f.startsWith("com.integrallis.vectors.hnsw.HnswGraphBuilder.")) sequential = true;
    }
    if (batched) return "deterministic";
    if (concurrent) return "lockBased";
    if (sequential) return "sequential";
    return null;
  }
}
