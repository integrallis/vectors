description = "Vectors Studio — UI-agnostic domain core (backends, projection SPI, recommender)"

val smileVersion = "6.0.0"
val langchain4jVersion = "1.13.1"

dependencies {
    api(project(":vectors-core"))
    api(project(":vectors-db"))
    implementation(project(":vectors-collection-config"))
    api(project(":vectors-server-client"))

    implementation("com.github.haifengl:smile-core:$smileVersion")

    compileOnly("dev.langchain4j:langchain4j-core:$langchain4jVersion")
    testImplementation("dev.langchain4j:langchain4j-core:$langchain4jVersion")

    testImplementation(project(":vectors-server"))

    testImplementation("org.assertj:assertj-core:3.27.2")
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.named<Test>("test") { useJUnitPlatform { excludeTags("scalar-determinism") } }

// Studio-versus-server graph parity needs score bits that do not depend on the JIT tier, which only
// the scalar provider guarantees (#237).
val scalarDeterminismTest by tasks.registering(Test::class) {
    description = "Studio reopen parity under the forced scalar provider"
    group = "verification"
    testClassesDirs = sourceSets["test"].output.classesDirs
    classpath = sourceSets["test"].runtimeClasspath
    useJUnitPlatform { includeTags("scalar-determinism") }
    systemProperty("vectors.forceScalar", "true")
    maxParallelForks = 1
    shouldRunAfter(tasks.test)
}

tasks.named("check") { dependsOn(scalarDeterminismTest) }
