description = "Embedded vector collection with persistence, metadata filtering, and ANN indexes"

// Apache Arrow's unsafe memory allocator requires access to internal JDK APIs on JDK 17+.
tasks.withType<Test> {
    jvmArgs(
        "--add-opens", "java.base/java.nio=ALL-UNNAMED",
        "--add-opens", "java.base/sun.nio.ch=ALL-UNNAMED"
    )
}

dependencies {
    api(project(":vectors-core"))
    api(project(":vectors-storage"))
    api(project(":vectors-quantization"))
    implementation(project(":vectors-hnsw"))
    implementation(project(":vectors-vamana"))
    implementation(project(":vectors-ivf"))
    // Optional GPU backend. Keep it off the CPU database's published/runtime dependency graph:
    // consumers that select a CUVS_* index add vectors-gpu explicitly.
    compileOnly(project(":vectors-gpu"))
    testImplementation(project(":vectors-gpu"))

    // Arrow IPC is an opt-in capability. vectors-db-arrow supplies these at runtime without
    // imposing Arrow, Jackson, and FlatBuffers on every embedded database consumer.
    compileOnly("org.apache.arrow:arrow-vector:19.0.0")
    compileOnly("org.apache.arrow:arrow-memory-unsafe:19.0.0")
    testImplementation("org.apache.arrow:arrow-vector:19.0.0")
    testImplementation("org.apache.arrow:arrow-memory-unsafe:19.0.0")
}

// Transport identity and score determinism are separate contracts (#237). Default-SIMD tests
// verify exact generation bytes, document values and ranked IDs. Keep exact score-bit assertions
// mandatory in a separate JVM pinned to the deterministic scalar provider.
val shippingScalarTest by tasks.registering(Test::class) {
    description = "Verify generation shipping with exact scalar score-bit parity"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform()
    filter {
        includeTestsMatching("*IncrementalShippingContractTest")
        includeTestsMatching("*ChunkedGenerationTransportTest")
        includeTestsMatching("*DeletionGenerationReuseTest")
        includeTestsMatching("*MutationGenerationReuseTest")
        includeTestsMatching("*SegmentedGenerationRecoveryTest")
        includeTestsMatching("*GenerationPublicationInvariantsTest")
        includeTestsMatching("*DeterministicParallelCollectionTest")
        includeTestsMatching("*ReopenedAppendParityTest")
        includeTestsMatching("*ShippedTreeParityTest")
    }
    systemProperty("vectors.forceScalar", "true")
    maxParallelForks = 1
    shouldRunAfter(tasks.test)
}

tasks.named("check") { dependsOn(shippingScalarTest) }

// The released 0.1.52 artifacts, run in a forked JVM by the cross-version tests (#231): a
// collection this build commits to must be refused by 0.1.52, never rolled back. A detached
// configuration, because a dependency on this module's own coordinates (this build's version is
// also 0.1.52) would otherwise resolve to this project instead of the published jar.
val released0152 =
    configurations.detachedConfiguration(dependencies.create("com.integrallis:vectors-db:0.1.52")).apply {
        attributes {
            attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
            attribute(Category.CATEGORY_ATTRIBUTE, objects.named(Category.LIBRARY))
        }
    }

tasks.withType<Test>().configureEach {
    inputs.files(released0152).withPropertyName("released0152").withNormalizer(ClasspathNormalizer::class)
    jvmArgumentProviders.add(
        CommandLineArgumentProvider { listOf("-Dvectors.released0152.classpath=" + released0152.asPath) })
}

tasks.register("printReleased0152") {
    val cp = released0152
    doLast { cp.files.forEach { println(it) } }
}

// Thread-count-independent graphs (#274) are asserted only under the scalar provider (#237).
tasks.named<Test>("test") { useJUnitPlatform { excludeTags("scalar-determinism") } }
