/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Functional Source License, Version 1.1, Apache 2.0 Future License
 * (the "License"); you may not use this file except in compliance with the License.
 *
 *     https://fsl.software/FSL-1.1-ALv2.txt
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
 * ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 *
 * Change Date: April 25, 2028
 * Change License: Apache License, Version 2.0
 */
package com.integrallis.vectors.server;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * A restarted server's append builds the same graph as the same append on a server that never
 * restarted, across graph degree, seed, thread count and batch sizes (#292, #294).
 *
 * <p>Runs in {@code scalarDeterminismTest} (forced scalar provider), because under the default SIMD
 * provider a score can differ by one ULP between JIT tiers (#237).
 */
@Tag("scalar-determinism")
class RestartAppendParityTest {

  private static final ObjectMapper JSON = ObjectMapperHolder.shared();
  private static final HttpClient CLIENT =
      HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
  private static final int DIM = 24;

  @ParameterizedTest(name = "{0} n={1}+{2}")
  @CsvSource(
      delimiter = '|',
      value = {
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1 | 3000 | 500",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1 | 1500 | 300",
        "\"hnswM\":4,\"hnswEfConstruction\":20,\"hnswBuildThreads\":1 | 800 | 200",
        "\"hnswM\":12,\"hnswEfConstruction\":60,\"hnswBuildThreads\":1 | 2000 | 2000",
        "\"hnswBuildThreads\":1 | 3000 | 500",
        "\"hnswBuildThreads\":1 | 1000 | 3000",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswBuildThreads\":1,\"quantizer\":\"SQ8\" | 1500 | 300",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":42,\"hnswBuildThreads\":1 | 3000 | 500",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true,"
            + "\"hnswBuildThreads\":4 | 3000 | 500",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true,"
            + "\"hnswBuildThreads\":4 | 1500 | 300",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":7,\"hnswDeterministicParallelBuild\":true,"
            + "\"hnswBuildThreads\":4 | 3000 | 500",
        "\"hnswM\":8,\"hnswEfConstruction\":40,\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true,"
            + "\"hnswBuildThreads\":1 | 3000 | 500",
        "\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true,\"hnswBuildThreads\":4 | 3000 | 500",
        "\"hnswSeed\":7,\"hnswDeterministicParallelBuild\":true,\"hnswBuildThreads\":2 | 2000 | 2000",
      })
  void restartedAppendMatchesOneThatNeverRestarted(
      String knobs, int first, int second, @TempDir Path restartedDir, @TempDir Path twinDir)
      throws Exception {
    String create =
        "{\"name\":\"c\",\"dimension\":"
            + DIM
            + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
            + knobs
            + "}";
    String restarted;
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      assertCreated(post(h.port(), "/v1/collections", create));
      upsert(h.port(), vectors(1, first), 0);
    }
    try (var h = VectorsServer.start(persistent(restartedDir))) {
      upsert(h.port(), vectors(2, second), first);
      restarted = results(h.port());
    }
    String twin;
    try (var h = VectorsServer.start(persistent(twinDir))) {
      assertCreated(post(h.port(), "/v1/collections", create));
      upsert(h.port(), vectors(1, first), 0);
      upsert(h.port(), vectors(2, second), first);
      twin = results(h.port());
    }
    assertThat(restarted).isEqualTo(twin);
  }

  private static ServerConfig persistent(Path dataDir) {
    return new ServerConfig(0, dataDir.toAbsolutePath(), 64, 5);
  }

  private static void assertCreated(HttpResponse<String> response) {
    assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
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
    var response = post(port, "/v1/collections/c/documents", JSON.writeValueAsString(body));
    assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
  }

  /** Top-10 ids and scores for 200 fixed queries, one line per query. */
  private static String results(int port) throws Exception {
    List<String> lines = new ArrayList<>();
    for (float[] query : vectors(999, 200)) {
      ObjectNode body = JSON.createObjectNode();
      ArrayNode vector = body.putArray("queryVector");
      for (float x : query) {
        vector.add(x);
      }
      body.put("k", 10);
      body.put("efSearch", 10);
      var response = post(port, "/v1/collections/c/search", JSON.writeValueAsString(body));
      assertThat(response.statusCode()).as(response.body()).isEqualTo(200);
      StringBuilder line = new StringBuilder();
      for (JsonNode hit : JSON.readTree(response.body()).get("hits")) {
        line.append(hit.get("id").asText()).append(':').append(hit.get("score").asDouble());
        line.append(',');
      }
      lines.add(line.toString());
    }
    return String.join("\n", lines);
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
}
