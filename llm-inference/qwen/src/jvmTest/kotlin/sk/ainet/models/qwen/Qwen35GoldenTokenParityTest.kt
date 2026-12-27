package sk.ainet.models.qwen

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.apps.llm.sampleFromTensor
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.transformer.DeltaNetHeadOrder
import sk.ainet.lang.types.FP32

/**
 * Greedy tokens of Qwen3.5-0.8B against llama.cpp (`qwen35-08b/greedy.tsv`), for both ways GGUF files
 * store the DeltaNet projections and for the Hugging Face checkpoint. A test without its model is
 * reported as skipped:
 * - `QWEN35_08B_GGUF`: Q8_0 with separate projections (unsloth)
 * - `QWEN35_08B_MERGED_GGUF`: Q8_0 with merged projections (ggml-org)
 * - `QWEN35_08B_HF`: folder of the Hugging Face checkpoint
 */
@Tag("smoke-reference")
@Tag("integration")
class Qwen35GoldenTokenParityTest {

    private class Case(val prompt: String, val promptTokens: List<Int>, val expected: List<Int>)

    private val cases = checkNotNull(javaClass.getResourceAsStream("/qwen35-08b/greedy.tsv"))
        .bufferedReader().readLines().filter { it.isNotBlank() && !it.startsWith("#") }
        .map { line ->
            val (prompt, ids, tokens) = line.split('\t')
            Case(prompt, ids.split(',').map(String::toInt), tokens.split(',').map(String::toInt))
        }

    private val ctx = ParityEnv.context()

    private fun model(variable: String): String {
        val path = System.getenv(variable)
        assumeTrue(path != null && File(path).exists(), "$variable not set or missing")
        return path!!
    }

    private fun assertGreedy(module: Module<FP32, Float>, cases: List<Case>) {
        val runtime = OptimizedLLMRuntime(module, ctx, OptimizedLLMMode.DIRECT, FP32::class)
        for (case in cases) {
            runtime.reset()
            for (t in case.promptTokens.dropLast(1)) runtime.forward(t)
            var token = case.promptTokens.last()
            val actual = List(case.expected.size) { sampleFromTensor(runtime.forward(token), 0f).also { token = it } }
            assertEquals(case.expected, actual, "'${case.prompt}'")
        }
    }

    private fun assertGgufParity(path: String, merged: Boolean) {
        val tokenizer = TokenizerFactory.fromGgufSource(JvmRandomAccessSource.open(path))
        for (case in cases) assertEquals(case.promptTokens, tokenizer.encode(case.prompt).toList(), "'${case.prompt}'")
        val weights = runBlocking { Qwen35WeightLoader.loadGguf<FP32, Float>(ctx, FP32::class, { JvmRandomAccessSource.open(path) }) }
        assertEquals(merged, weights.metadata.mergedProjections)
        assertEquals(24, weights.metadata.blockCount)
        assertEquals(weights.metadata.expectedTensors().keys, weights.tensors.keys)
        assertGreedy(Qwen35NetworkLoader.fromWeights(weights, kvCacheKind = ParityEnv.kvCacheKind), cases)
    }

    @Test
    fun separateProjectionsMatchLlamaCpp() = assertGgufParity(model("QWEN35_08B_GGUF"), merged = false)

    @Test
    fun mergedProjectionsMatchLlamaCpp() = assertGgufParity(model("QWEN35_08B_MERGED_GGUF"), merged = true)

    @Test
    fun huggingFaceCheckpointGivesTheSameTokens() {
        val folder = File(model("QWEN35_08B_HF"))
        val weights = runBlocking {
            Qwen35WeightLoader.loadSafeTensors<FP32, Float>(
                ctx, FP32::class, File(folder, "config.json").readText(), File(folder, "model.safetensors.index.json").readText(),
            ) { JvmRandomAccessSource.open(File(folder, it).path) }
        }
        assertEquals(DeltaNetHeadOrder.GROUPED, weights.metadata.deltaHeadOrder)
        assertEquals(weights.metadata.expectedTensors().keys, weights.tensors.keys)
        // Full precision instead of Q8_0, so only the prompt with the widest margin has to agree.
        assertGreedy(Qwen35NetworkLoader.fromWeights(weights), cases.take(1))
    }
}
