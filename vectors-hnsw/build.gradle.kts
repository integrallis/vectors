description = "Hierarchical Navigable Small World (HNSW) graph index"

dependencies {
    api(project(":vectors-core"))
    api(project(":vectors-storage"))
    api(project(":vectors-quantization"))
}

// Bit-identical graphs across thread counts (#274) are asserted in a JVM pinned to the scalar
// provider: the default SIMD kernels can return a score one ULP apart for the same pair within one
// JVM (#237), which changes the graph whatever the builder does. Structural properties of the
// deterministic build are tested under the default provider by the ordinary test task.
val deterministicScalarTest by tasks.registering(Test::class) {
    description = "Verify thread-count-independent HNSW builds under the scalar provider"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("scalar-determinism") }
    systemProperty("vectors.forceScalar", "true")
    maxParallelForks = 1
    shouldRunAfter(tasks.test)
}

tasks.named<Test>("test") { useJUnitPlatform { excludeTags("scalar-determinism") } }

tasks.named("check") { dependsOn(deterministicScalarTest) }
