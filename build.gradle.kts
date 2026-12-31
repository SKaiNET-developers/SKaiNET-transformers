plugins {
    alias(libs.plugins.kotlinMultiplatform) apply false
    alias(libs.plugins.androidMultiplatformLibrary) apply false
    // Plain com.android.library (not the KMP multiplatform-library target) — used by
    // :llm-runtime:iree-android, which bundles prebuilt JNI .so's via jniLibs, matching
    // the engine repo's skainet-backend-jni-cpu precedent.
    alias(libs.plugins.androidLibrary) apply false
    // com.android.application: :llm-apps:skainet-decode-android, the on-device decode/metrics
    // sample (SKaiNET#1244) — first application module in the repo.
    alias(libs.plugins.androidApplication) apply false
    alias(libs.plugins.jetbrainsKotlinJvm) apply false
    alias(libs.plugins.vanniktech.mavenPublish) apply false
    alias(libs.plugins.kover)
    alias(libs.plugins.binary.compatibility.validator) apply false
    alias(libs.plugins.ksp) apply false
    alias(libs.plugins.kotlinSerialization) apply false
    alias(libs.plugins.shadow) apply false
    // Applied for real (not apply false) -- sk.ainet.npm-pins is root-project-scoped by design
    // (Yarn root extensions assert they belong to rootProject). Several modules here build js
    // and/or wasmJs targets, and sk.ainet.multiplatform refuses to configure a web target unless
    // this is applied at the root -- see SkainetMultiplatformPlugin.requireNpmPins(). No pins
    // declared yet (nothing to pin currently); this just puts the mechanism in force.
    alias(libs.plugins.skainet.npmPins)
}

// Core (from 1.0.0-beta01 on) marks the API its own modules share (storage, memory planning, tracing) as
// internal, and TensorEncoding and the tracing/tracker types as experimental. The loaders and
// runtimes here are built on both, so the modules that use them opt in as a whole. A module that
// is not listed gets the compiler warning, which is the signal to decide whether it should be.
val internalSkainetApiUsers = setOf(
    ":llm-apps:skainet-cli",
    ":llm-apps:skainet-decode",
    ":llm-apps:skainet-decode-core",
    ":llm-core",
    ":llm-inference:apertus",
    ":llm-inference:bert",
    ":llm-inference:bitnet",
    ":llm-inference:functiongemma",
    ":llm-inference:gemma",
    ":llm-inference:gemma3n",
    ":llm-inference:laya",
    ":llm-inference:lfm2",
    ":llm-inference:llama",
    ":llm-inference:qwen",
    ":llm-inference:smollm2",
    ":llm-inference:t5",
    ":llm-inference:vec2text",
    ":llm-inference:voxtral",
    ":llm-performance",
    ":llm-providers",
    ":llm-runtime:kgemma",
    ":llm-runtime:kgemma3n",
    ":llm-runtime:kllama",
    ":transformer-core",
)
val experimentalSkainetApiUsers = setOf(
    ":llm-apps:skainet-decode-core",
    ":llm-inference:bitnet",
    ":llm-inference:laya",
    ":llm-inference:lfm2",
    ":transformer-core",
)

// Require JDK 21+ for bytecode target; JDK 25 recommended (set via jenv local 25.0).
// Produces Java 21 bytecode via --release / jvmTarget for backward compatibility.
subprojects {
    require(JavaVersion.current() >= JavaVersion.VERSION_21) {
        "This project requires JDK 21+, but found ${JavaVersion.current()}"
    }

    val skainetOptIns = buildList {
        if (path in internalSkainetApiUsers) add("sk.ainet.InternalSkainetApi")
        if (path in experimentalSkainetApiUsers) add("sk.ainet.ExperimentalSkainetApi")
    }

    // Kotlin Multiplatform projects – set jvmTarget on every JVM-like target
    plugins.withId("org.jetbrains.kotlin.multiplatform") {
        extensions.findByType(org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension::class.java)?.apply {
            compilerOptions { optIn.addAll(skainetOptIns) }
            targets.withType(org.jetbrains.kotlin.gradle.targets.jvm.KotlinJvmTarget::class.java) {
                compilerOptions {
                    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
                }
            }
        }
    }
    // Kotlin/JVM projects
    plugins.withId("org.jetbrains.kotlin.jvm") {
        extensions.findByType(org.jetbrains.kotlin.gradle.dsl.KotlinJvmProjectExtension::class.java)?.apply {
            compilerOptions {
                optIn.addAll(skainetOptIns)
                jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
            }
        }
    }

    // Java sources – produce Java 21 bytecode regardless of the JDK used to compile.
    afterEvaluate {
        if (!plugins.hasPlugin("com.android.library") && !plugins.hasPlugin("com.android.application") && !plugins.hasPlugin("com.android.kotlin.multiplatform.library")) {
            tasks.withType<JavaCompile>().configureEach {
                options.release.set(21)
            }
        }
    }

    tasks.withType<Test>().configureEach {
        maxHeapSize = "8192m"
        useJUnitPlatform {
            // -PsmokeReference: narrow to the 3 reference smoke tests
            // (Qwen3 / Gemma-4 / BERT+LEAF). Implies @Tag("smoke-reference").
            // Pair with -PincludeIntegration when the models are present.
            if (project.hasProperty("smokeReference")) {
                includeTags("smoke-reference")
            } else if (!project.hasProperty("includeIntegration")) {
                excludeTags("integration")
            }
        }
    }

    // Kotlin/JS + Kotlin/WASM browser test runners have two problems repo-wide:
    //   1. They don't discover backtick-named commonTest methods reliably, so
    //      `allTests` fails with "did not discover any tests" under Gradle's
    //      failOnNoDiscoveredTests — disable that check.
    //   2. They need ChromeHeadless at runtime, absent on headless Linux CI
    //      agents. The same tests already run on jvmTest, so skipping the
    //      browser variants loses no coverage in practice.
    // `-PincludeBrowserTests` re-enables them when a browser is available.
    // Use the lazy withType().configureEach (NOT tasks.matching{byName}, which
    // eagerly realizes the js/wasm test tasks during configuration — that
    // cascades into KGP's KotlinPackageJsonTask resolving *NpmAggregated at
    // config time, which AGP's DependencyResolutionChecks then rejects).
    val includeBrowserTests = project.hasProperty("includeBrowserTests")
    tasks.withType(org.jetbrains.kotlin.gradle.targets.js.testing.KotlinJsTest::class.java)
        .configureEach {
            if (name == "jsBrowserTest" || name == "wasmJsBrowserTest") {
                failOnNoDiscoveredTests = false
                enabled = includeBrowserTests
                // Generous Mocha timeout (default is 2s): browser engines — wasmJs
                // especially — run slower under CI/parallel load, so a heavier test
                // can exceed the default before it finishes computing. Mirrors the
                // engine repo's per-module bump. Harmless for the fast tests here.
                useMocha { timeout = "60s" }
            }
        }
}
