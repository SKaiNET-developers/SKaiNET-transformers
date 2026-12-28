plugins {
    alias(libs.plugins.skainet.multiplatform)
    alias(libs.plugins.androidMultiplatformLibrary)
    alias(libs.plugins.vanniktech.mavenPublish)
    // Track the public API of the NN primitives here (they live in this module since the 0.31.1
    // extraction). Before this, they were only listed in the stale llm-core.api re-export.
    alias(libs.plugins.binary.compatibility.validator)
}

// Framework NN primitives (attention, KV-cache family, embedding, norms, RoPE, FFNs) extracted from
// llm-core so they build on the FULL target matrix — including androidNative (the 32-bit box + phones).
// Depends ONLY on skainet-lang-core (which has androidNative); no io/compile/backend deps. llm-core
// re-exports this module, so existing consumers are unaffected; ARM-native consumers depend on it directly.
//
// Targets: gradle.properties (skainet.targets=jvm,js,wasmJs,wasmWasi,apple,linux,androidNative --
// the full default plus androidNative, since this module needs both androidNativeArm32/64).
skainet {
    // sk.ainet.multiplatform 1.1.0 defaults the JVM target to 17; the engine artifacts and the rest of
    // this build are JVM 21, and inlining across the two fails to compile.
    jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21
    namespace = "sk.ainet.lang.nn"
}

kotlin {
    sourceSets {
        commonMain.dependencies {
            // `api`, not `implementation`: the platform has to travel with the dependency it
            // versions. `skainet-lang-core` is api-exported and its alias is versionless, so a
            // consumer that only sees it transitively (kllama-cli -> kllama -> llm-core ->
            // transformer-core) would otherwise resolve it with no version at all.
            api(project.dependencies.platform(project(":llm-bom")))
            api(libs.skainet.lang.core)   // public API is lang-core-typed (Tensor/Module/ExecutionContext)
        }

        val jvmTest by getting {
            dependencies {
                implementation(project.dependencies.platform(project(":llm-bom")))
                // Test-only: a real CPU backend (CpuExecutionContext +
                // ServiceLoader-discovered kernel providers) so the
                // PreTransposedWeight `linearProject` path is proven against
                // the actual packed-quant matmul dispatch. Production code in
                // this module stays lang-core-only.
                implementation(libs.skainet.backend.cpu)
                // Test-only: reads the reference cases in resources/ts-201.
                implementation(libs.skainet.io.core)
                implementation(libs.skainet.io.gguf)
                // Test-only: a recording context, to run the layers the way an export traces them.
                implementation(libs.skainet.compile.dag)
            }
        }
    }
}

// jvmTest runs real packed-quant matmuls (LinearProjectionPreTransposedTest):
// same convention as llm-inference/* — the Vector API module makes the JVM
// backend pick DefaultCpuOpsJvm, which auto-installs the ServiceLoader kernel
// providers the packed dispatch resolves against.
tasks.withType<Test>().configureEach {
    jvmArgs("--enable-preview", "--add-modules", "jdk.incubator.vector")
}
