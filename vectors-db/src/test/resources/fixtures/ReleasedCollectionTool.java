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
import com.integrallis.vectors.db.GenerationShippingSubscriber;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.storage.backend.LocalFileStorageBackend;
import java.nio.file.Path;
import java.util.Random;

/**
 * Drives a RELEASED vectors build (0.1.52) in a forked JVM for {@code
 * ReleasedVersionCompatibilityTest}. Prints {@code size=N} on success, or {@code ERROR} followed
 * by the exception chain. Modes: {@code write ROOT}, {@code open ROOT}, {@code shipChunked REMOTE
 * LEADER}, {@code shipLegacy REMOTE LEADER}, {@code follow REMOTE ROOT}. The data is {@link #rows()} in both JVMs.
 */
public final class ReleasedCollectionTool {
  public static void main(String[] a) {
    try {
      run(a);
    } catch (Throwable e) {
      StringBuilder sb = new StringBuilder("ERROR");
      for (Throwable t = e; t != null; t = t.getCause()) {
        sb.append(" | ").append(t.getClass().getName()).append(": ").append(t.getMessage());
      }
      System.out.println(sb);
    }
  }

  static float[][] rows() {
    Random random = new Random(424242L);
    float[][] rows = new float[1_000][12];
    for (float[] row : rows) for (int d = 0; d < 12; d++) row[d] = (float) random.nextGaussian();
    return rows;
  }

  static VectorCollectionBuilder builder(Path root) {
    return VectorCollection.builder()
        .dimension(12)
        .metric(SimilarityFunction.COSINE)
        .indexType(IndexType.HNSW)
        .hnswM(8)
        .hnswEfConstruction(40)
        .hnswBuildThreads(1)
        .storagePath(root.toAbsolutePath());
  }

  private static void run(String[] a) throws Exception {
    float[][] rows = rows();
    switch (a[0]) {
      case "write" -> {
        try (VectorCollection c = builder(Path.of(a[1])).build()) {
          for (int i = 0; i < 300; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          for (int i = 300; i < 600; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          for (int i = 0; i < 20; i++) c.delete("v" + (i * 7));
          for (int i = 600; i < 800; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          System.out.println("size=" + c.size());
        }
      }
      case "open" -> {
        try (VectorCollection c = builder(Path.of(a[1])).build()) {
          System.out.println("size=" + c.size());
        }
      }
      case "shipChunked" -> {
        var shipper =
            GenerationShippingSubscriber.incremental(
                new LocalFileStorageBackend(Path.of(a[1]).toAbsolutePath()), "", 2);
        try (VectorCollection c = builder(Path.of(a[2])).replicateTo(shipper).build()) {
          for (int i = 0; i < 300; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          for (int i = 300; i < 500; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          System.out.println("size=" + c.size());
        } finally {
          shipper.close();
        }
      }
      case "shipLegacy" -> {
        var shipper =
            new GenerationShippingSubscriber(
                new LocalFileStorageBackend(Path.of(a[1]).toAbsolutePath()), "");
        try (VectorCollection c = builder(Path.of(a[2])).replicateTo(shipper).build()) {
          for (int i = 0; i < 300; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          for (int i = 300; i < 600; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          for (int i = 0; i < 20; i++) c.delete("v" + (i * 7));
          for (int i = 600; i < 800; i++) c.add(Document.of("v" + i, rows[i], "t" + i));
          c.commit();
          System.out.println("size=" + c.size());
        } finally {
          shipper.close();
        }
      }
      case "follow" -> {
        try (VectorCollection c =
            builder(Path.of(a[2]))
                .objectStore(new LocalFileStorageBackend(Path.of(a[1]).toAbsolutePath()), "")
                .build()) {
          System.out.println("size=" + c.size());
        }
      }
      default -> throw new IllegalArgumentException(a[0]);
    }
  }
}
