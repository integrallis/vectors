description = "LangChain4j RAG demo using JavaVectorsEmbeddingStore (drop-in for InMemoryEmbeddingStore)"

dependencies {
    implementation(project(":vectors-langchain4j"))
    implementation(project(":vectors-db"))
    implementation("dev.langchain4j:langchain4j-core:1.13.1")
}

application {
    mainClass.set("com.integrallis.vectors.demo.langchain4j.LangChain4jRagApp")
    applicationDefaultJvmArgs = listOf("--add-modules", "jdk.incubator.vector")
}

// A demo's Javadoc jar is not published, so the normal build otherwise misses broken links.
tasks.named("check") { dependsOn(tasks.named("javadoc")) }
