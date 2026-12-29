import groovy.json.JsonSlurper
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.security.MessageDigest
import java.time.Duration

plugins {
    alias(libs.plugins.skainet.multiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)
    alias(libs.plugins.kover)
    alias(libs.plugins.binary.compatibility.validator)
}

// Targets: gradle.properties has skainet.targets=jvm,js,wasmJs,wasmWasi,apple,linux (the
// default, NOT androidNative) because this module wants androidNativeArm32 only, not the
// androidNativeArm64 the plugin's androidNative group would also add -- androidNativeArm32() is
// declared manually below instead, alongside this module's own already-manual source-set
// hierarchy (kotlin.mpp.applyDefaultHierarchyTemplate=false, also in gradle.properties).
skainet {
    // sk.ainet.multiplatform 1.1.0 defaults the JVM target to 17; the engine artifacts and the rest of
    // this build are JVM 21, and inlining across the two fails to compile.
    jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21
    namespace = "sk.ainet.apps.llm"
    // sk.ainet.multiplatform defaults explicitApi to true; this module has a handful of
    // declarations (DecoderGgufWeightLoader.kt's GGUF key-naming helpers) missing visibility
    // modifiers -- pre-existing, harmless, but never checked before since explicit API mode was
    // never on here. Opting out rather than editing unrelated source as a side effect of this
    // build-tooling migration; worth turning back on as its own small follow-up.
    explicitApi = false
}

kotlin {
    androidNativeArm32()

    sourceSets {
        commonMain.dependencies {
            // BOM-only: every skainet-* alias is versionless; this platform
            // constraint (re-exporting sk.ainet:skainet-bom) supplies the
            // versions. Bumping the engine is then a one-line change at the
            // top of `gradle/libs.versions.toml`.
            implementation(project.dependencies.platform(project(":llm-bom")))
            api(project(":transformer-core"))
            implementation(libs.skainet.lang.core)
            implementation(libs.skainet.compile.dag)
            implementation(libs.skainet.compile.opt)
            implementation(libs.skainet.io.core)
            implementation(libs.skainet.io.gguf)
            implementation(libs.skainet.io.safetensors)
            // SKEEP-006: sk.ainet.apps.llm.Tokenizer extends the engine contract and
            // GGUFModelInfo exposes ModelIdentity, so both are part of this module's API.
            api(libs.skainet.model.identity)
            api(libs.skainet.frontend.core)
            implementation(libs.skainet.frontend.text)
            // KernelRegistry/KernelProvider capability queries for the
            // packed-quant kernel gate (`hasPackedMatmulKernel`, #170).
            // implementation-scoped: no backend types leak into the API.
            implementation(libs.skainet.backend.api)
            implementation(libs.kotlinx.io.core)
            implementation(libs.kotlinx.serialization.json)
        }

        val jvmMain by getting {
            dependencies {
                // DecodeStepExport: trace -> ComputeGraph -> StableHLO (compile-hlo publishes no JS variant).
                implementation(libs.skainet.compile.hlo)
            }
        }

        val jvmTest by getting {
            dependencies {
                implementation(project.dependencies.platform(project(":llm-bom")))
                implementation(libs.kotlinx.coroutines)
                implementation(libs.junit)
                implementation(libs.skainet.io.gguf)
                implementation(libs.skainet.io.core)
                // CPU backend so jvmTest can actually run forward passes
                // against a real ExecutionContext (otherwise tensor ops are
                // VoidOps stubs). Mirrors the wiring in `llm-inference/*`.
                implementation(libs.skainet.backend.cpu)
                // Native kernels: ChunkMatmulKernel runs only with the dense FP32 kernel they bring.
                implementation(libs.skainet.backend.nativeCpu)
            }
        }

        // Shared source set for all non-JVM targets (manual BackendRegistry)
        val registryBasedMain by creating {
            dependsOn(commonMain.get())
        }

        val nativeMain by creating { dependsOn(registryBasedMain) }
        val iosArm64Main by getting { dependsOn(nativeMain) }
        val iosSimulatorArm64Main by getting { dependsOn(nativeMain) }
        val linuxX64Main by getting { dependsOn(nativeMain) }
        val linuxArm64Main by getting { dependsOn(nativeMain) }
        val macosArm64Main by getting { dependsOn(nativeMain) }
        val androidNativeArm32Main by getting { dependsOn(nativeMain) }

        if (!project.hasProperty("buildFatJar")) {
            val androidMain by getting { dependsOn(registryBasedMain) }
        }
        val jsMain by getting { dependsOn(registryBasedMain) }
        val wasmJsMain by getting { dependsOn(registryBasedMain) }
        val wasmWasiMain by getting { dependsOn(registryBasedMain) }
    }
}

val tokenizerGoldens = rootProject.file("tests/tokenizer-goldens")
val tokenizerFixtures = layout.buildDirectory.dir("test-fixtures/tokenizer-goldens")

val downloadTokenizerGoldenFixtures by tasks.registering {
    group = "verification"
    description = "Fetch and verify only the pinned Hugging Face tokenizer JSON files"
    val output = tokenizerFixtures.get().asFile
    val goldens = tokenizerGoldens
    inputs.dir(goldens)
    outputs.dir(output)
    outputs.upToDateWhen { false } // Recheck local hashes even when timestamps have not changed.
    doLast {
        fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256")
            .digest(bytes).joinToString("") { "%02x".format(it) }
        val client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(30)).build()
        goldens.listFiles().orEmpty().filter { it.extension == "json" }.sorted().forEach { file ->
            val meta = JsonSlurper().parse(file) as Map<*, *>
            val target = output.resolve("${file.nameWithoutExtension}/tokenizer.json")
            if (target.isFile && sha(target.readBytes()) == meta["sha256"]) return@forEach
            val url = "https://huggingface.co/${meta["repo"]}/resolve/${meta["revision"]}/${meta["path"]}"
            val request = HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofMinutes(2))
            System.getenv("HF_TOKEN")?.takeIf { it.isNotBlank() }?.let {
                request.header("Authorization", "Bearer $it")
            }
            val response = client.send(request.build(), HttpResponse.BodyHandlers.ofByteArray())
            check(response.statusCode() == 200) { "$url returned HTTP ${response.statusCode()}" }
            val bytes = response.body()
            check(sha(bytes) == meta["sha256"]) { "SHA-256 mismatch for $url" }
            target.parentFile.mkdirs()
            target.writeBytes(bytes)
        }
    }
}

tasks.withType<Test>().matching { it.name == "jvmTest" }.configureEach {
    mustRunAfter(downloadTokenizerGoldenFixtures)
    val fixtures = providers.environmentVariable("TOKENIZER_GOLDEN_FIXTURES_DIR")
        .orNull?.let { file(it) } ?: tokenizerFixtures.get().asFile
    inputs.files(fileTree(tokenizerGoldens) { include("*.json") })
    inputs.files(fileTree(fixtures) { include("*/tokenizer.json") })
    systemProperty("tokenizer.goldens", tokenizerGoldens.absolutePath)
    systemProperty("tokenizer.fixtures", fixtures.absolutePath)
}
