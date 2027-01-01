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
package com.integrallis.vectors.spring.boot;

import static org.assertj.core.api.Assertions.assertThat;

import com.integrallis.vectors.core.SimilarityFunction;
import com.integrallis.vectors.db.IndexType;
import com.integrallis.vectors.db.QuantizerKind;
import com.integrallis.vectors.db.VectorCollection;
import com.integrallis.vectors.db.VectorCollectionBuilder;
import com.integrallis.vectors.spring.ai.JavaVectorsVectorStore;
import io.micrometer.core.instrument.observation.DefaultMeterObservationHandler;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import io.micrometer.observation.ObservationRegistry;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.autoconfigure.AutoConfigureAfter;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * Gate tests for {@link JavaVectorsAutoConfiguration} (DP6).
 *
 * <p>Uses {@link ApplicationContextRunner} — no Spring Boot application context, no HTTP server,
 * fast unit-test startup.
 */
class JavaVectorsAutoConfigurationTest {

  /** Minimal stub EmbeddingModel that returns 4-dimensional embeddings. */
  static final class StubEmbeddingModel implements EmbeddingModel {

    private static final float[] STUB = {1f, 0f, 0f, 0f};

    @Override
    public float[] embed(org.springframework.ai.document.Document document) {
      return STUB;
    }

    @Override
    public java.util.List<float[]> embed(
        java.util.List<org.springframework.ai.document.Document> documents,
        org.springframework.ai.embedding.EmbeddingOptions options,
        org.springframework.ai.embedding.BatchingStrategy batchingStrategy) {
      return documents.stream().map(d -> STUB).toList();
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
      java.util.List<org.springframework.ai.embedding.Embedding> embeddings =
          request.getInstructions().stream()
              .map(
                  t ->
                      new org.springframework.ai.embedding.Embedding(
                          STUB, request.getInstructions().indexOf(t)))
              .toList();
      return new EmbeddingResponse(embeddings);
    }

    @Override
    public int dimensions() {
      return 4;
    }
  }

  @Configuration
  static class StubEmbeddingModelConfig {
    @Bean
    EmbeddingModel embeddingModel() {
      return new StubEmbeddingModel();
    }
  }

  @Configuration
  static class ObservationConfig {
    @Bean
    SimpleMeterRegistry meterRegistry() {
      return new SimpleMeterRegistry();
    }

    @Bean
    ObservationRegistry observationRegistry(SimpleMeterRegistry meterRegistry) {
      ObservationRegistry registry = ObservationRegistry.create();
      registry
          .observationConfig()
          .observationHandler(new DefaultMeterObservationHandler(meterRegistry));
      return registry;
    }
  }

  /**
   * Contributes the {@link EmbeddingModel} from a separate auto-configuration ordered AFTER {@link
   * JavaVectorsAutoConfiguration}, mirroring how Spring AI's provider starters register the model.
   * This is the ordering that broke the real app when our beans used bean-presence conditions.
   */
  @AutoConfiguration
  @AutoConfigureAfter(JavaVectorsAutoConfiguration.class)
  static class LateEmbeddingModelAutoConfiguration {
    @Bean
    EmbeddingModel embeddingModel() {
      return new StubEmbeddingModel();
    }
  }

  /** Writes a persistent collection with this build, then downgrades its manifests to version 4. */
  private static void writeOlderFormatCollection(Path root) throws IOException {
    Files.createDirectories(root);
    try (VectorCollection collection =
        VectorCollection.builder()
            .dimension(3)
            .metric(com.integrallis.vectors.core.SimilarityFunction.COSINE)
            .indexType(com.integrallis.vectors.db.IndexType.FLAT)
            .storagePath(root.toAbsolutePath())
            .build()) {
      collection.add(
          com.integrallis.vectors.core.Document.of("a", new float[] {1.0f, 0.0f, 0.0f}, "first"));
      collection.commit();
    }
    try (var stream = Files.list(root)) {
      for (Path generation : stream.filter(Files::isDirectory).toList()) {
        Path manifest = generation.resolve("manifest.bin");
        if (!Files.isRegularFile(manifest)) {
          continue;
        }
        byte[] current = Files.readAllBytes(manifest);
        byte[] old = new byte[164];
        System.arraycopy(current, 0, old, 0, 160);
        java.nio.ByteBuffer buffer =
            java.nio.ByteBuffer.wrap(old).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buffer.putInt(4, 4);
        buffer.putInt(8, 164);
        java.util.zip.CRC32 self = new java.util.zip.CRC32();
        self.update(old, 0, 160);
        buffer.putInt(160, (int) self.getValue());
        Files.write(manifest, old);
      }
    }
  }

  /** Size of the newest generation's manifest, which is how the format version shows on disk. */
  private static long manifestSize(Path root) throws IOException {
    try (var stream = Files.list(root)) {
      return Files.size(
          stream
              .filter(Files::isDirectory)
              .filter(p -> p.getFileName().toString().startsWith("gen-"))
              .sorted()
              .reduce((a, b) -> b)
              .orElseThrow(() -> new IOException("no generation under " + root))
              .resolve("manifest.bin"));
    }
  }

  private final ApplicationContextRunner runner =
      new ApplicationContextRunner()
          .withConfiguration(AutoConfigurations.of(JavaVectorsAutoConfiguration.class));

  // =========================================================================
  // Tests
  // =========================================================================

  @Nested
  @Tag("unit")
  class AutoConfigurationTests {

    @Test
    void vectorCollection_isCreated_withMinimalProperties() {
      runner
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.metric=COSINE")
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                VectorCollection col = ctx.getBean(VectorCollection.class);
                assertThat(col.config().dimension()).isEqualTo(4);
                assertThat(col.config().metric()).isEqualTo(SimilarityFunction.COSINE);
                assertThat(col.config().indexType()).isEqualTo(IndexType.FLAT); // default
                assertThat(col.config().quantizerKind()).isEqualTo(QuantizerKind.NONE); // default
              });
    }

    @Test
    void vectorCollection_indexType_isWired_fromProperties() {
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=EUCLIDEAN",
              "java-vectors.index-type=HNSW",
              "java-vectors.hnsw.m=8",
              "java-vectors.hnsw.ef-construction=100")
          .run(
              ctx -> {
                VectorCollection col = ctx.getBean(VectorCollection.class);
                assertThat(col.config().indexType()).isEqualTo(IndexType.HNSW);
                assertThat(col.config().hnswParams().m()).isEqualTo(8);
              });
    }

    @Test
    void hnswSeedAndDeterministicBuild_areWired_fromProperties() {
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=EUCLIDEAN",
              "java-vectors.index-type=HNSW",
              "java-vectors.hnsw.seed=42",
              "java-vectors.hnsw.deterministic-parallel-build=true")
          .run(
              ctx -> {
                var hnsw = ctx.getBean(VectorCollection.class).config().hnswParams();
                assertThat(hnsw.seed()).isEqualTo(42L);
                assertThat(hnsw.seedExplicit()).isTrue();
                assertThat(hnsw.deterministicParallel()).isTrue();
              });
    }

    @Test
    void hnswSeedAndDeterministicBuild_areOffByDefault() {
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=EUCLIDEAN",
              "java-vectors.index-type=HNSW")
          .run(
              ctx -> {
                var hnsw = ctx.getBean(VectorCollection.class).config().hnswParams();
                assertThat(hnsw.seedExplicit()).isFalse();
                assertThat(hnsw.seed()).isEqualTo(VectorCollectionBuilder.DEFAULT_HNSW_SEED);
                assertThat(hnsw.deterministicParallel()).isFalse();
              });
    }

    @Test
    void vectorCollection_quantizer_isWired_fromProperties() {
      runner
          .withPropertyValues(
              "java-vectors.dimension=8",
              "java-vectors.metric=DOT_PRODUCT",
              "java-vectors.index-type=HNSW",
              "java-vectors.quantizer=SQ8")
          .run(
              ctx -> {
                VectorCollection col = ctx.getBean(VectorCollection.class);
                assertThat(col.config().quantizerKind()).isEqualTo(QuantizerKind.SQ8);
              });
    }

    @Test
    void vectorCollection_storagePath_wiresPersistentCollection(@TempDir Path tmp)
        throws IOException {
      Path colDir = tmp.resolve("test-collection");
      Files.createDirectories(colDir);
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=COSINE",
              "java-vectors.storage-path=" + colDir.toAbsolutePath())
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                VectorCollection col = ctx.getBean(VectorCollection.class);
                assertThat(col.config().storageRoot()).isEqualTo(colDir);
              });
    }

    @Test
    void migrateOnStartup_isOffByDefault_soAnOlderCollectionFailsLoudly(@TempDir Path tmp)
        throws IOException {
      Path colDir = tmp.resolve("older-collection");
      writeOlderFormatCollection(colDir);

      runner
          .withPropertyValues(
              "java-vectors.dimension=3",
              "java-vectors.metric=COSINE",
              "java-vectors.storage-path=" + colDir.toAbsolutePath())
          .run(
              ctx -> {
                // Writing to somebody's data directory because an application booted has to be
                // asked for. Without the property the context must fail, not silently upgrade.
                assertThat(ctx).hasFailed();
                assertThat(ctx.getStartupFailure()).hasRootCauseInstanceOf(IOException.class);
              });
      assertThat(manifestSize(colDir)).isEqualTo(164);
    }

    @Test
    void migrateOnStartup_upgradesAnOlderCollectionWhenEnabled(@TempDir Path tmp)
        throws IOException {
      Path colDir = tmp.resolve("older-collection");
      writeOlderFormatCollection(colDir);

      runner
          .withPropertyValues(
              "java-vectors.dimension=3",
              "java-vectors.metric=COSINE",
              "java-vectors.migrate-on-startup=true",
              "java-vectors.storage-path=" + colDir.toAbsolutePath())
          .run(
              ctx -> {
                assertThat(ctx).hasNotFailed();
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                assertThat(ctx.getBean(VectorCollection.class).size()).isEqualTo(1);
              });
      assertThat(manifestSize(colDir))
          .describedAs("the manifest must have been rewritten to the current header size")
          .isEqualTo(com.integrallis.vectors.db.storage.Manifest.HEADER_SIZE);
    }

    @Test
    void springAiVectorStore_isCreated_whenEmbeddingModelPresent() {
      runner
          .withUserConfiguration(StubEmbeddingModelConfig.class)
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.metric=COSINE")
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(JavaVectorsVectorStore.class);
              });
    }

    @Test
    void springAiVectorStore_usesApplicationObservationRegistry() {
      runner
          .withUserConfiguration(StubEmbeddingModelConfig.class, ObservationConfig.class)
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.metric=COSINE")
          .run(
              ctx -> {
                JavaVectorsVectorStore store = ctx.getBean(JavaVectorsVectorStore.class);
                store.similaritySearch(SearchRequest.builder().query("transit").topK(1).build());

                SimpleMeterRegistry meters = ctx.getBean(SimpleMeterRegistry.class);
                assertThat(
                        meters
                            .find("db.vector.client.operation")
                            .tag("db.operation.name", "query")
                            .timer())
                    .isNotNull()
                    .satisfies(timer -> assertThat(timer.count()).isEqualTo(1));
              });
    }

    @Test
    void vectorCollection_cacheSize_bindsFromProperties_contextLoads() {
      // Verifies that java-vectors.cache-size=256 reaches VectorCollectionBuilder.cacheSize()
      // without throwing. The property cannot be inspected across package boundaries, so a clean
      // context startup is the gate.
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=COSINE",
              "java-vectors.cache-size=256")
          .run(ctx -> assertThat(ctx).hasSingleBean(VectorCollection.class));
    }

    @Test
    void vectorCollection_cacheSize_defaultZero_contextLoads() {
      // cacheSize=0 (the default) disables the cache — must also produce a healthy context.
      runner
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.metric=COSINE")
          .run(ctx -> assertThat(ctx).hasSingleBean(VectorCollection.class));
    }

    @Test
    void vectorCollection_cacheSize_negative_failsContextLoad() {
      // VectorCollectionBuilder.cacheSize(-1) throws IllegalArgumentException, so the context
      // should fail to start when cache-size is negative.
      runner
          .withPropertyValues(
              "java-vectors.dimension=4",
              "java-vectors.metric=COSINE",
              "java-vectors.cache-size=-1")
          .run(ctx -> assertThat(ctx).hasFailed());
    }

    @Test
    void userProvidedVectorCollection_suppressesAutoConfiguration() {
      runner
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.metric=COSINE")
          .withUserConfiguration(UserVectorCollectionConfig.class)
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                // The user-defined bean should be the one present, not the auto-configured one
                assertThat(ctx.getBean(VectorCollection.class))
                    .isSameAs(ctx.getBean("userCollection"));
              });
    }

    @Test
    void metric_defaultsToCosine_whenUnset() {
      // Only dimension is set; metric must default to COSINE (no metric property).
      runner
          .withPropertyValues("java-vectors.dimension=4")
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                assertThat(ctx.getBean(VectorCollection.class).config().metric())
                    .isEqualTo(SimilarityFunction.COSINE);
              });
    }

    @Test
    void dimension_isInferred_fromEmbeddingModel_whenUnset() {
      // No java-vectors.dimension and no metric: the stub EmbeddingModel reports dimensions()==4,
      // so the collection (and a wired VectorStore) come up with zero java-vectors.* config.
      runner
          .withUserConfiguration(StubEmbeddingModelConfig.class)
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                assertThat(ctx).hasSingleBean(JavaVectorsVectorStore.class);
                VectorCollection col = ctx.getBean(VectorCollection.class);
                assertThat(col.config().dimension()).isEqualTo(4);
                assertThat(col.config().metric()).isEqualTo(SimilarityFunction.COSINE);
              });
    }

    @Test
    void embeddingModelFromLaterAutoConfiguration_stillWiresStoreAndInfersDimension() {
      // Reproduces the real Spring AI app failure: the EmbeddingModel is contributed by ANOTHER
      // auto-configuration (as Spring AI's provider starters do), ordered AFTER ours. Bean-presence
      // conditions on the EmbeddingModel (@ConditionalOnBean / @ConditionalOnMissingBean type=...)
      // misfire here because the model bean is not yet registered when our conditions are
      // evaluated,
      // so the store is never created and the collection bean wrongly reports "no EmbeddingModel".
      // No java-vectors.dimension is set, so this also exercises dimension inference.
      new ApplicationContextRunner()
          .withConfiguration(
              AutoConfigurations.of(
                  JavaVectorsAutoConfiguration.class, LateEmbeddingModelAutoConfiguration.class))
          .run(
              ctx -> {
                assertThat(ctx).hasNotFailed();
                assertThat(ctx).hasSingleBean(VectorCollection.class);
                assertThat(ctx).hasSingleBean(JavaVectorsVectorStore.class);
                assertThat(ctx.getBean(VectorCollection.class).config().dimension()).isEqualTo(4);
              });
    }

    @Test
    void commitAfterAdd_bindsFromProperties_andStoreComesUp() {
      // java-vectors.commit-after-add reaches the JavaVectorsVectorStore builder; a healthy context
      // with the store bean present is the gate (the flag is not observable across the boundary).
      runner
          .withUserConfiguration(StubEmbeddingModelConfig.class)
          .withPropertyValues("java-vectors.dimension=4", "java-vectors.commit-after-add=false")
          .run(
              ctx -> {
                assertThat(ctx).hasSingleBean(JavaVectorsVectorStore.class);
                assertThat(ctx.getBean(JavaVectorsProperties.class).isCommitAfterAdd()).isFalse();
              });
    }

    @Test
    void missingDimension_withoutEmbeddingModel_failsWithClearMessage() {
      // No dimension property and no EmbeddingModel to infer from: the context must fail with a
      // message that tells the user how to fix it.
      runner.run(
          ctx -> {
            assertThat(ctx).hasFailed();
            assertThat(ctx).getFailure().hasStackTraceContaining("java-vectors.dimension");
          });
    }
  }

  @Configuration
  static class UserVectorCollectionConfig {
    @Bean(name = "userCollection")
    VectorCollection userCollection() {
      return VectorCollection.builder()
          .dimension(4)
          .metric(SimilarityFunction.EUCLIDEAN)
          .indexType(IndexType.FLAT)
          .build();
    }
  }
}
