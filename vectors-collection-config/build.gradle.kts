description =
    "The create request a persistent collection records (create-request.json) and its strict JSON reader, shared by vectors-server and Vectors Studio"

dependencies {
    api(project(":vectors-core"))
    api(project(":vectors-db"))
    api(project(":vectors-storage"))
    // Jackson annotations are part of CreateCollectionRequest's public shape.
    api(platform("com.fasterxml.jackson:jackson-bom:${rootProject.extra["jacksonVersion"]}"))
    api("com.fasterxml.jackson.core:jackson-databind")

    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testImplementation("org.assertj:assertj-core:3.27.2")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}
