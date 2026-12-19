import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.GenerationCommitEvent;
import com.integrallis.vectors.db.GenerationShippingSubscriber;
import com.integrallis.vectors.db.GenerationSync;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.SearchRequest;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.storage.backend.HeapStorageBackend;
import io.jhdf.HdfFile;
import io.jhdf.api.Dataset;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;

/** Exact transport reconstruction on pinned published vectors; no latency/quality claim. */
public class PublishedParity {
  private static final int RECORDS = 4096;
  private static final int QUERIES = 64;

  public static void main(String[] args) throws Exception {
    if (args.length != 2) throw new IllegalArgumentException("dataset-directory fresh-output-directory");
    Path data = Path.of(args[0]);
    Path output = Path.of(args[1]);
    Files.createDirectory(output); // Never overwrite a prior observation.
    try (var rankings = Files.newBufferedWriter(output.resolve("rankings.tsv"));
        var observations = Files.newBufferedWriter(output.resolve("observations.tsv"))) {
      rankings.write("dataset\tstate\tquery\tarm\trank\tid\tscoreBits\n");
      observations.write("dataset\tstate\tgeneration\tdocuments\tqueries\tparity\n");
      run(data, output, "glove-100-angular",
          "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4",
          SimilarityFunction.COSINE, rankings, observations);
      run(data, output, "fashion-mnist-784-euclidean",
          "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
          SimilarityFunction.EUCLIDEAN, rankings, observations);
    }
    Files.writeString(output.resolve("SUCCESS"), "Both pinned fixtures passed all four states.\n");
  }

  private static void run(Path data, Path output, String name, String expectedHash,
      SimilarityFunction metric, BufferedWriter rankings, BufferedWriter observations) throws Exception {
    Path input = data.resolve(name + ".hdf5");
    var digest = MessageDigest.getInstance("SHA-256");
    try (var stream = Files.newInputStream(input)) {
      byte[] bytes = new byte[128 * 1024];
      int count;
      while ((count = stream.read(bytes)) != -1) digest.update(bytes, 0, count);
    }
    String actualHash = HexFormat.of().formatHex(digest.digest());
    if (!actualHash.equals(expectedHash)) throw new IllegalStateException("input hash mismatch: " + name);
    Files.writeString(output.resolve(name + ".sha256"), actualHash + "  " + input.getFileName() + "\n");
    float[][] train;
    float[][] queries;
    try (var hdf = new HdfFile(input)) {
      train = rows(hdf.getDatasetByPath("/train"), RECORDS + 2);
      queries = rows(hdf.getDatasetByPath("/test"), QUERIES);
    }
    int dimension = train[0].length;
    Path root = output.resolve(name + "-producer");
    var legacy = new HeapStorageBackend();
    var chunked = new HeapStorageBackend();
    try (var producer = open(root, dimension, metric)) {
      for (int i = 0; i < RECORDS; i++) producer.add(document(i, i, train[i]));
      for (String state : List.of("initial", "append", "replace", "delete")) {
        switch (state) {
          case "append" -> producer.add(document(RECORDS, RECORDS, train[RECORDS]));
          case "replace" -> producer.upsert(document(2048, RECORDS + 1, train[RECORDS + 1]));
          case "delete" -> {
            if (!producer.delete("doc-1365")) throw new AssertionError("delete did not apply");
          }
          default -> { }
        }
        producer.commit();
        long generation = producer.generationNumber();
        var event = new GenerationCommitEvent(generation,
            root.resolve(FileFormat.generationDirName(generation)), root);
        // The producer stays open and unchanged until both ordered upload queues have drained.
        var full = new GenerationShippingSubscriber(legacy, "replica");
        var incremental = GenerationShippingSubscriber.incremental(chunked, "replica", 2);
        try (full; incremental) {
          full.onGenerationCommitted(event);
          incremental.onGenerationCommitted(event);
        }
        if (full.shipFailureCount() != 0 || incremental.shipFailureCount() != 0)
          throw new AssertionError("shipping failed");
        var fullRoot = output.resolve(name + "-" + state + "-legacy");
        var chunkRoot = output.resolve(name + "-" + state + "-chunked");
        if (GenerationSync.pull(legacy, "replica", fullRoot) != generation
            || GenerationSync.pull(chunked, "replica", chunkRoot) != generation)
          throw new AssertionError("generation mismatch");
        try (var follower = open(fullRoot, dimension, metric);
            var other = open(chunkRoot, dimension, metric)) {
          equalDocuments(producer, follower);
          equalDocuments(producer, other);
          equalFiles(event.generationDir(), fullRoot.resolve(FileFormat.generationDirName(generation)));
          equalFiles(event.generationDir(), chunkRoot.resolve(FileFormat.generationDirName(generation)));
          for (int q = 0; q < queries.length; q++) {
            var request = SearchRequest.builder(queries[q], 10).build();
            List<String> expected = record(rankings, name, state, q, "producer", producer, request);
            List<String> fullRanking = record(rankings, name, state, q, "legacy", follower, request);
            List<String> chunkRanking = record(rankings, name, state, q, "chunked", other, request);
            for (var actual : List.of(fullRanking, chunkRanking)) {
              if (!ids(actual).equals(ids(expected)))
                throw new AssertionError("ranked-ID mismatch: " + name + "/" + state + "/" + q);
              if (!actual.equals(expected)) {
                if (!Boolean.getBoolean("shipping.recordScoreDrift"))
                  throw new AssertionError("score-bit mismatch: " + name + "/" + state + "/" + q);
                System.out.println("SCORE_DRIFT " + name + "/" + state + "/" + q);
              }
            }
          }
          observations.write(name + "\t" + state + "\t" + generation + "\t" + producer.size()
              + "\t" + queries.length + "\ttrue\n");
          observations.flush();
          rankings.flush();
          System.out.println(name + " " + state + ": exact files, documents and 64 top-10 ID rankings match"
              + (Boolean.getBoolean("shipping.recordScoreDrift") ? "; score bits recorded separately" : "; exact score bits"));
        }
      }
    }
  }

  private static List<String> ids(List<String> ranking) {
    return ranking.stream().map(value -> value.substring(0, value.indexOf(':'))).toList();
  }

  private static void equalFiles(Path source, Path copy) throws Exception {
    try (var files = Files.list(source)) {
      for (var path : files.toList()) {
        if (Files.mismatch(path, copy.resolve(path.getFileName())) != -1)
          throw new AssertionError("generation bytes differ: " + path.getFileName());
      }
    }
  }

  private static float[][] rows(Dataset dataset, int count) {
    int dimension = dataset.getDimensions()[1];
    Object raw = dataset.getData(new long[] {0, 0}, new int[] {count, dimension});
    if (raw instanceof float[][] matrix) return matrix;
    if (raw instanceof float[] flat) {
      var matrix = new float[count][];
      for (int i = 0; i < count; i++) matrix[i] = Arrays.copyOfRange(flat, i * dimension, (i + 1) * dimension);
      return matrix;
    }
    throw new IllegalArgumentException("unexpected published vector type: " + raw.getClass());
  }

  private static VectorCollection open(Path path, int dimension, SimilarityFunction metric) {
    return VectorCollection.builder().dimension(dimension).metric(metric).indexType(IndexType.FLAT)
        .storagePath(path.toAbsolutePath()).build();
  }

  private static Document document(int id, int row, float[] vector) {
    return new Document("doc-" + id, vector, "published row " + row, Map.of());
  }

  private static void equalDocuments(VectorCollection producer, VectorCollection follower) {
    var expected = new HashMap<String, Document>();
    for (var document : producer.documents()) expected.put(document.id(), document);
    for (var document : follower.documents()) {
      var original = expected.remove(document.id());
      if (original == null || !Arrays.equals(original.vector(), document.vector())
          || !java.util.Objects.equals(original.text(), document.text())
          || !java.util.Objects.equals(original.contentHash(), document.contentHash())
          || !original.metadata().equals(document.metadata()))
        throw new AssertionError("document mismatch: " + document.id());
    }
    if (!expected.isEmpty()) throw new AssertionError("follower omitted documents");
  }

  private static List<String> record(BufferedWriter output, String dataset, String state, int query,
      String arm, VectorCollection collection, SearchRequest request) throws Exception {
    var hits = collection.search(request).hits();
    if (hits.size() != 10 || hits.stream().map(hit -> hit.id()).distinct().count() != 10)
      throw new AssertionError("incomplete/duplicate ranking");
    for (int rank = 0; rank < hits.size(); rank++) {
      var hit = hits.get(rank);
      output.write(dataset + "\t" + state + "\t" + query + "\t" + arm + "\t" + rank
          + "\t" + hit.id() + "\t" + Float.floatToIntBits(hit.score()) + "\n");
    }
    return hits.stream().map(hit -> hit.id() + ":" + Float.floatToIntBits(hit.score())).toList();
  }
}
