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
package com.integrallis.vectors.studio.core.connection;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.integrallis.vectors.core.Document;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionConfig;
import com.integrallis.vectors.db.storage.FileFormat;
import com.integrallis.vectors.server.ServerConfig;
import com.integrallis.vectors.server.VectorsServer;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Studio opens a server's collection with the request it was created with (#292), so an append made
 * through Studio builds the same graph as the same append on a server that never restarted.
 *
 * <p>Runs in {@code scalarDeterminismTest} (forced scalar provider), because under the default SIMD
 * provider a score can differ by one ULP between JIT tiers (#237).
 */
@Tag("scalar-determinism")
class StudioReopenParityTest {

  private static final ObjectMapper JSON = new ObjectMapper();
  private static final HttpClient CLIENT =
      HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
  private static final int DIM = 24;

  @ParameterizedTest(name = "{0} n={1}+{2}")
  @CsvSource(
      delimiter = '|',
      value = {
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1 | 1500 | 300",
        "\"hnswM\":16,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1 | 2000 | 1",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":7,\"hnswDeterministicParallelBuild\":true,"
            + "\"hnswBuildThreads\":4 | 1500 | 300",
      })
  void aStudioAppendMatchesOneOnAServerThatNeverRestarted(
      String knobs, int first, int second, @TempDir Path studioDir, @TempDir Path twinDir)
      throws Exception {
    String create =
        "{\"name\":\"c\",\"dimension\":"
            + DIM
            + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
            + knobs
            + "}";
    VectorCollectionConfig created;
    try (var h = VectorsServer.start(persistent(studioDir))) {
      assertStatus(post(h.port(), "/v1/collections", create), 201);
      upsert(h.port(), vectors(1, first), 0);
      created = h.registry().get("c").orElseThrow().config();
    }
    try (var studio = EmbeddedStudioBackend.open(studioDir)) {
      VectorCollection c = studio.collection("c");
      assertThat(c.config()).isEqualTo(created);
      float[][] more = vectors(2, second);
      for (int i = 0; i < more.length; i++) {
        c.add(Document.of("d" + (first + i), more[i]));
      }
      c.commit();
    }
    try (var h = VectorsServer.start(persistent(twinDir))) {
      assertStatus(post(h.port(), "/v1/collections", create), 201);
      upsert(h.port(), vectors(1, first), 0);
      upsert(h.port(), vectors(2, second), first);
    }
    assertThat(Files.readAllBytes(newestGraph(studioDir.resolve("c"))))
        .as("graph.bin after the same append through Studio and on a never-restarted server")
        .isEqualTo(Files.readAllBytes(newestGraph(twinDir.resolve("c"))));
  }

  /** A recorded request that disagrees with the manifest keeps the collection closed in Studio. */
  @Test
  void aRecordedRequestThatDisagreesWithTheManifestKeepsTheCollectionClosed(@TempDir Path dir)
      throws Exception {
    try (var h = VectorsServer.start(persistent(dir))) {
      assertStatus(
          post(
              h.port(),
              "/v1/collections",
              "{\"name\":\"c\",\"dimension\":"
                  + DIM
                  + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\"}"),
          201);
      upsert(h.port(), vectors(1, 50), 0);
    }
    Path file = dir.resolve("c").resolve("create-request.json");
    Files.writeString(
        file, Files.readString(file).replace("\"dimension\":" + DIM, "\"dimension\":" + (DIM + 1)));
    try (var studio = EmbeddedStudioBackend.open(dir)) {
      assertThat(studio.listCollections()).noneMatch(s -> s.name().equals("c") && s.size() > 0);
    }
  }

  private static ServerConfig persistent(Path dataDir) {
    return new ServerConfig(0, dataDir.toAbsolutePath(), 64, 5);
  }

  private static void assertStatus(HttpResponse<String> response, int status) {
    assertThat(response.statusCode()).as(response.body()).isEqualTo(status);
  }

  private static float[][] vectors(long seed, int n) {
    Random random = new Random(seed);
    float[][] out = new float[n][DIM];
    for (float[] v : out) {
      for (int i = 0; i < DIM; i++) {
        v[i] = (float) random.nextGaussian();
      }
    }
    return out;
  }

  private static void upsert(int port, float[][] vectors, int firstId) throws Exception {
    ObjectNode body = JSON.createObjectNode();
    ArrayNode docs = body.putArray("documents");
    for (int i = 0; i < vectors.length; i++) {
      ObjectNode doc = docs.addObject();
      doc.put("id", "d" + (firstId + i));
      ArrayNode vector = doc.putArray("vector");
      for (float x : vectors[i]) {
        vector.add(x);
      }
    }
    assertStatus(post(port, "/v1/collections/c/documents", JSON.writeValueAsString(body)), 200);
  }

  private static HttpResponse<String> post(int port, String path, String body) throws Exception {
    return CLIENT.send(
        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
            .timeout(Duration.ofSeconds(120))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build(),
        HttpResponse.BodyHandlers.ofString());
  }

  private static Path newestGraph(Path root) throws Exception {
    try (Stream<Path> files = Files.walk(root)) {
      return files
          .filter(p -> p.getFileName().toString().equals(FileFormat.GRAPH_FILE))
          .filter(p -> p.getParent().getFileName().toString().startsWith("gen-"))
          .sorted()
          .reduce((x, y) -> y)
          .orElseThrow();
    }
  }
}
