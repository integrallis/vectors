// Prints the runtime classpath of :vectors-hnsw (its own classes plus dependencies) for the harness.
// Usage: ./gradlew -q --init-script <this file> :vectors-hnsw:printRuntimeClasspath
allprojects {
    if (path == ":vectors-hnsw") {
        afterEvaluate {
            tasks.register("printRuntimeClasspath") {
                val sourceSets = project.extensions.getByType(org.gradle.api.tasks.SourceSetContainer::class.java)
                val cp = sourceSets.getByName("main").runtimeClasspath
                dependsOn(cp)
                doLast { println(cp.files.joinToString(java.io.File.pathSeparator)) }
            }
        }
    }
}
