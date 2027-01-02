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

import com.integrallis.vectors.collection.config.CreateRequestFile;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * {@code POST /v1/collections} takes every number and boolean only as its JSON literal, and takes
 * an index-family field only for an index type that uses it.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class CreateRequestStrictnessTest {

  private static final HttpClient CLIENT =
      HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();

  /** Integer fields, each with the index type it applies to and a valid value. */
  private static final Map<String, String> INTEGER_FIELDS =
      Map.ofEntries(
          Map.entry("dimension", "FLAT"),
          Map.entry("autoCommitThreshold", "FLAT"),
          Map.entry("hnswM", "HNSW"),
          Map.entry("hnswEfConstruction", "HNSW"),
          Map.entry("hnswBuildThreads", "HNSW"),
          Map.entry("vamanaMaxDegree", "VAMANA"),
          Map.entry("vamanaSearchListSize", "VAMANA"),
          Map.entry("vamanaBuildThreads", "VAMANA"),
          Map.entry("ivfK", "IVF_FLAT"),
          Map.entry("ivfNprobe", "IVF_FLAT"),
          Map.entry("ivfMaxIter", "IVF_FLAT"),
          Map.entry("ivfPqSubspaces", "IVF_PQ"),
          Map.entry("ivfPqClusters", "IVF_PQ"),
          Map.entry("ivfRescoreFactor", "IVF_PQ"));

  /** Which index types each family field applies to. */
  private static final Map<String, List<String>> FAMILY =
      Map.ofEntries(
          Map.entry("hnswM", List.of("HNSW")),
          Map.entry("hnswEfConstruction", List.of("HNSW")),
          Map.entry("hnswBuildThreads", List.of("HNSW")),
          Map.entry("hnswSeed", List.of("HNSW")),
          Map.entry("hnswDeterministicParallelBuild", List.of("HNSW")),
          Map.entry("vamanaMaxDegree", List.of("VAMANA")),
          Map.entry("vamanaSearchListSize", List.of("VAMANA")),
          Map.entry("vamanaAlpha", List.of("VAMANA")),
          Map.entry("vamanaBuildThreads", List.of("VAMANA")),
          Map.entry("ivfK", List.of("IVF_FLAT", "IVF_PQ")),
          Map.entry("ivfNprobe", List.of("IVF_FLAT", "IVF_PQ")),
          Map.entry("ivfMaxIter", List.of("IVF_FLAT", "IVF_PQ")),
          Map.entry("ivfPqSubspaces", List.of("IVF_PQ")),
          Map.entry("ivfPqClusters", List.of("IVF_PQ")),
          Map.entry("ivfRescoreFactor", List.of("IVF_PQ")));

  /** A value each field accepts on its own index type with every other field at its default. */
  private static String valid(String field) {
    return switch (field) {
      case "hnswEfConstruction" -> "64";
      case "vamanaSearchListSize" -> "128";
      case "vamanaAlpha" -> "1.2";
      case "hnswDeterministicParallelBuild" -> "true";
      default -> "4";
    };
  }

  private static final List<String> INDEX_TYPES =
      List.of("FLAT", "HNSW", "VAMANA", "IVF_FLAT", "IVF_PQ");

  private VectorsServer.ServerHandle server;
  private int created;

  @BeforeAll
  void start() {
    server = VectorsServer.start(ServerConfig.forTesting());
  }

  @AfterAll
  void stop() {
    server.close();
  }

  static Stream<Arguments> coercedIntegers() {
    List<Arguments> out = new ArrayList<>();
    for (var field : INTEGER_FIELDS.entrySet()) {
      String v = valid(field.getKey());
      for (String bad :
          List.of(
              v + ".5", v + ".0", v + "e0", "\"" + v + "\"", "true", "2147483648", "[" + v + "]")) {
        out.add(Arguments.of(field.getKey(), field.getValue(), bad));
      }
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0}:{2}")
  @MethodSource("coercedIntegers")
  void integerFieldsTakeOnlyAJsonInteger(String field, String indexType, String value)
      throws Exception {
    HttpResponse<String> response = create(indexType, field, value);
    assertRefused(response);
    if (!value.equals("2147483648")) {
      assertThat(response.body()).contains("expected a JSON integer");
    }
  }

  static Stream<Arguments> validIntegers() {
    List<Arguments> out = new ArrayList<>();
    for (var field : INTEGER_FIELDS.entrySet()) {
      out.add(Arguments.of(field.getKey(), field.getValue(), valid(field.getKey())));
      if (!field.getKey().equals("dimension")) {
        out.add(Arguments.of(field.getKey(), field.getValue(), "null"));
      }
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0}:{2}")
  @MethodSource("validIntegers")
  void integerFieldsTakeAJsonIntegerOrNull(String field, String indexType, String value)
      throws Exception {
    assertCreated(create(indexType, field, value));
  }

  @ParameterizedTest(name = "vamanaAlpha:{0}")
  @ValueSource(strings = {"\"1.2\"", "true", "[1.2]"})
  void alphaTakesOnlyAJsonNumber(String value) throws Exception {
    HttpResponse<String> response = create("VAMANA", "vamanaAlpha", value);
    assertRefused(response);
    assertThat(response.body()).contains("expected a JSON number");
  }

  @ParameterizedTest(name = "vamanaAlpha:{0}")
  @ValueSource(strings = {"1.2", "2", "null"})
  void alphaTakesAJsonNumberOrNull(String value) throws Exception {
    assertCreated(create("VAMANA", "vamanaAlpha", value));
  }

  static Stream<Arguments> familyPlacements() {
    List<Arguments> out = new ArrayList<>();
    for (var field : FAMILY.entrySet()) {
      for (String indexType : INDEX_TYPES) {
        out.add(Arguments.of(field.getKey(), indexType, field.getValue().contains(indexType)));
      }
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0} on {1}: accepted={2}")
  @MethodSource("familyPlacements")
  void familyFieldsAreTakenOnlyByTheirIndexTypes(String field, String indexType, boolean applies)
      throws Exception {
    HttpResponse<String> response = create(indexType, field, valid(field));
    if (applies) {
      assertCreated(response);
    } else {
      assertRefused(response);
      assertThat(response.body()).contains(field);
    }
  }

  /**
   * A request recorded before the index-type rule, holding a field its index type ignores, still
   * reopens: the rule governs new requests, not collections that already exist.
   */
  @Test
  void aRecordedRequestWithAnInapplicableFieldStillReopens(@TempDir Path dataDir) throws Exception {
    ServerConfig config = new ServerConfig(0, dataDir.toAbsolutePath(), 64, 5);
    try (var h = VectorsServer.start(config)) {
      assertCreated(
          post(
              h.port(),
              "{\"name\":\"old\",\"dimension\":8,\"metric\":\"EUCLIDEAN\",\"indexType\":\"FLAT\"}"));
    }
    Path file = dataDir.resolve("old").resolve(CreateRequestFile.FILE_NAME);
    String json = Files.readString(file);
    assertThat(json).contains("\"indexType\":\"FLAT\"");
    Files.writeString(
        file, json.replace("\"indexType\":\"FLAT\"", "\"indexType\":\"FLAT\",\"hnswM\":8"));
    try (var h = VectorsServer.start(config)) {
      assertThat(h.registry().get("old")).isPresent();
    }
  }

  private HttpResponse<String> create(String indexType, String field, String value)
      throws Exception {
    String name = "c" + created++;
    String dimension = field.equals("dimension") ? value : "16";
    String body =
        "{\"name\":\""
            + name
            + "\",\"dimension\":"
            + dimension
            + ",\"metric\":\"EUCLIDEAN\",\"indexType\":\""
            + indexType
            + "\""
            + (field.equals("dimension") ? "" : ",\"" + field + "\":" + value)
            + "}";
    return post(server.port(), body);
  }

  private static void assertCreated(HttpResponse<String> response) {
    assertThat(response.statusCode()).as(response.body()).isEqualTo(201);
  }

  private static void assertRefused(HttpResponse<String> response) {
    assertThat(response.statusCode()).as(response.body()).isEqualTo(400);
  }

  private static HttpResponse<String> post(int port, String body) throws Exception {
    return CLIENT.send(
        HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + "/v1/collections"))
            .timeout(Duration.ofSeconds(30))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build(),
        HttpResponse.BodyHandlers.ofString());
  }
}
