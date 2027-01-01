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

import com.integrallis.vectors.db.VectorCollectionBuilder;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import org.junit.jupiter.api.Test;

/**
 * {@code hnswSeed} and {@code hnswDeterministicParallelBuild} reach the collection over HTTP
 * (#278).
 */
class HnswSeedAndDeterministicBuildTest {

  @Test
  void seedAndDeterministicBuildAreAppliedWhenSet() throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"seeded\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\","
                  + "\"hnswSeed\":42,\"hnswDeterministicParallelBuild\":true}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
      var hnsw = handle.registry().get("seeded").orElseThrow().config().hnswParams();
      assertThat(hnsw.seed()).isEqualTo(42L);
      assertThat(hnsw.seedExplicit()).isTrue();
      assertThat(hnsw.deterministicParallel()).isTrue();
    }
  }

  @Test
  void seedAndDeterministicBuildAreOffWhenOmitted() throws Exception {
    try (VectorsServer.ServerHandle handle = VectorsServer.start(ServerConfig.forTesting())) {
      var response =
          post(
              handle.port(),
              "{\"name\":\"plain\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"HNSW\"}");
      assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
      var hnsw = handle.registry().get("plain").orElseThrow().config().hnswParams();
      assertThat(hnsw.seedExplicit()).isFalse();
      assertThat(hnsw.seed()).isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
      assertThat(hnsw.deterministicParallel()).isFalse();
    }
  }

  private static HttpResponse<String> post(int port, String body) throws Exception {
    HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    return client.send(
        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + "/v1/collections"))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build(),
        HttpResponse.BodyHandlers.ofString());
  }
}
