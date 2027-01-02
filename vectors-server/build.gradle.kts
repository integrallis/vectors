plugins {
    application
}

description = "HTTP server for java-vectors (Helidon SE 4 / Nima, JSON-over-HTTP, port 8287)"

val helidonVersion = "4.3.4"
val jacksonVersion = rootProject.extra["jacksonVersion"] as String

dependencies {
    api(project(":vectors-db"))
    api(project(":vectors-collection-config"))
    api(project(":vectors-core"))
    api(project(":vectors-hybrid"))
    implementation(project(":vectors-storage-s3"))
    implementation(project(":vectors-storage-azure"))
    runtimeOnly(project(":vectors-text-h2"))

    implementation(platform("io.helidon:helidon-dependencies:$helidonVersion"))
    implementation("io.helidon.webserver:helidon-webserver")
    implementation("io.helidon.webserver:helidon-webserver-sse")
    implementation("io.helidon.http.media:helidon-http-media-jackson")

    implementation(platform("com.fasterxml.jackson:jackson-bom:$jacksonVersion"))
    implementation("com.fasterxml.jackson.core:jackson-databind")
    implementation("com.fasterxml.jackson.datatype:jackson-datatype-jsr310")

    implementation("info.picocli:picocli:4.7.6")

    runtimeOnly("ch.qos.logback:logback-classic:1.5.15")

    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testImplementation("org.assertj:assertj-core:3.27.2")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

application {
    mainClass.set("com.integrallis.vectors.server.VectorsServer")
    applicationDefaultJvmArgs = listOf("--add-modules", "jdk.incubator.vector")
}

tasks.named<Test>("test") {
    maxParallelForks = 1
    useJUnitPlatform { excludeTags("scalar-determinism") }
}

// Restart-versus-never-restarted graph parity needs score bits that do not depend on the JIT tier,
// which only the scalar provider guarantees (#237).
val scalarDeterminismTest by tasks.registering(Test::class) {
    description = "Restart append parity under the forced scalar provider"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("scalar-determinism") }
    systemProperty("vectors.forceScalar", "true")
    maxParallelForks = 1
    shouldRunAfter(tasks.test)
}

tasks.named("check") { dependsOn(scalarDeterminismTest) }
