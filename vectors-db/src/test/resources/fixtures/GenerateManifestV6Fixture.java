/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.SearchRequest;
import com.integrallis.vectors.db.SearchResult;
import com.integrallis.vectors.db.VectorCollection;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Writes the manifest-v6 fixture with the RELEASED vectors 0.1.52 jars from Maven Central, not with
 * this build, so the upgrade test reads bytes a shipped writer produced. Run from the repository
 * root with the 0.1.52 jars of vectors-core, -storage, -quantization, -hnsw, -vamana, -ivf, -db and
 * slf4j-api on the classpath:
 *
 * <pre>
 * java --add-modules jdk.incubator.vector -cp "$CP" \
 *   vectors-db/src/test/resources/fixtures/GenerateManifestV6Fixture.java \
 *   vectors-db/src/test/resources/fixtures/manifest-v6-hnsw-0.1.52
 * </pre>
 *
 * <p>Two commits, so the fixture holds two generations. {@code expected-answers.txt} records the
 * ids 0.1.52 returned for ten queries.
 */
public final class GenerateManifestV6Fixture {
  public static void main(String[] args) throws Exception {
    Path root = Path.of(args[0]).toAbsolutePath();
    Random random = new Random(20261230L);
    float[][] rows = new float[300][8];
    for (float[] row : rows) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();
    List<String> answers = new ArrayList<>();
    try (VectorCollection c =
        VectorCollection.builder()
            .dimension(8)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.HNSW)
            .hnswM(8)
            .hnswEfConstruction(40)
            .hnswBuildThreads(1)
            .storagePath(root)
            .build()) {
      for (int i = 0; i < 200; i++) c.add(Document.of("v" + i, rows[i], "text-" + i));
      c.commit();
      for (int i = 200; i < 300; i++) c.add(Document.of("v" + i, rows[i], "text-" + i));
      c.commit();
      for (int q = 0; q < 10; q++) {
        StringBuilder line = new StringBuilder();
        for (SearchResult.Hit h :
            c.search(SearchRequest.builder(rows[q * 29], 5).build()).hits()) {
          if (line.length() > 0) line.append(',');
          line.append(h.id());
        }
        answers.add(line.toString());
      }
    }
    Files.write(root.resolve("expected-answers.txt"), answers);
  }
}
