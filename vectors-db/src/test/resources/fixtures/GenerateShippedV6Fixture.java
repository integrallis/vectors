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
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.storage.backend.LocalFileStorageBackend;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

/**
 * Writes the object-storage fixture with the RELEASED vectors 0.1.52 jars: a leader ships two
 * commits to a {@link LocalFileStorageBackend}, which is what a follower of a not-yet-upgraded
 * leader finds in object storage. Same data as {@code GenerateManifestV6Fixture}. Usage:
 *
 * <pre>
 * java --add-modules jdk.incubator.vector -cp "$CP" GenerateShippedV6Fixture.java REMOTE_DIR LEADER_DIR
 * </pre>
 *
 * <p>Only REMOTE_DIR is committed.
 */
public final class GenerateShippedV6Fixture {
  public static void main(String[] args) throws Exception {
    Path remote = Path.of(args[0]).toAbsolutePath();
    Path leader = Path.of(args[1]).toAbsolutePath();
    Files.createDirectories(remote);
    Random random = new Random(20261230L);
    float[][] rows = new float[300][8];
    for (float[] row : rows) for (int d = 0; d < 8; d++) row[d] = (float) random.nextGaussian();
    try (VectorCollection c =
        VectorCollection.builder()
            .dimension(8)
            .metric(SimilarityFunction.EUCLIDEAN)
            .indexType(IndexType.HNSW)
            .hnswM(8)
            .hnswEfConstruction(40)
            .hnswBuildThreads(1)
            .storagePath(leader)
            .objectStore(new LocalFileStorageBackend(remote), "")
            .build()) {
      for (int i = 0; i < 200; i++) c.add(Document.of("v" + i, rows[i], "text-" + i));
      c.commit();
      for (int i = 200; i < 300; i++) c.add(Document.of("v" + i, rows[i], "text-" + i));
      c.commit();
    }
  }
}
