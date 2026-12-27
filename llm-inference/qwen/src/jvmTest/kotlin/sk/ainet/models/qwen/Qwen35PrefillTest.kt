package sk.ainet.models.qwen

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.time.Duration
import kotlin.time.DurationUnit
import kotlin.time.measureTime
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.apps.llm.sampleFromTensor
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.lang.nn.transformer.PhaseProfile
import sk.ainet.lang.types.FP32

/**
 * A prompt read in chunks continues with the same greedy tokens as one read token by token
 * (`QWEN35_08B_GGUF`), with the time of both printed. `QWEN35_PREFILL_TOKENS` sets the prompt length.
 */
@Tag("smoke-reference")
@Tag("integration")
class Qwen35PrefillTest {

    @Test
    fun chunksGiveTheSameTokensAsSingleSteps() {
        val path = System.getenv("QWEN35_08B_GGUF")
        assumeTrue(path != null && File(path).exists(), "QWEN35_08B_GGUF not set or missing")
        val size = System.getenv("QWEN35_PREFILL_TOKENS")?.toInt() ?: 256
        val ctx = ParityEnv.context()
        val module = runBlocking { Qwen35NetworkLoader.fromGguf<FP32, Float>(ctx, { JvmRandomAccessSource.open(path!!) }) }
        val runtime = OptimizedLLMRuntime(module, ctx, OptimizedLLMMode.DIRECT, FP32::class)
        val tokenizer = TokenizerFactory.fromGgufSource(JvmRandomAccessSource.open(path!!))
        val log = (1..size / 8).joinToString("\n") { "- commit ${it * 7919 % 9973}: fix the loader of module $it and add a test for it" }
        val question = tokenizer.encode(QUESTION)
        val prompt = tokenizer.encode("Commits of this week:\n$log").copyOf(size - question.size) + question

        fun run(chunk: Int): Pair<List<Int>, Duration> {
            runtime.reset()
            PhaseProfile.reset()
            var logits = runtime.forward(prompt[0])
            val time = measureTime {
                for (at in 1 until size step chunk) {
                    val part = prompt.copyOfRange(at, minOf(at + chunk, size))
                    logits = if (chunk == 1) runtime.forward(part[0]) else runtime.forwardBatched(part)
                }
            }
            println("PREFILL chunk=$chunk tokens=$size ${(size / time.toDouble(DurationUnit.SECONDS)).toInt()} tok/s in $time")
            println(PhaseProfile.report())
            return List(24) { sampleFromTensor(logits, 0f).also { logits = runtime.forward(it) } } to time
        }

        run(64) // warm up
        val chunked = listOf(64, 61).associateWith { run(it) }
        val single = run(1)
        println("PREFILL speedup ${single.second / chunked.getValue(64).second}; text: ${tokenizer.decode(single.first.toIntArray())}")
        for ((chunk, result) in chunked) assertEquals(single.first, result.first, "chunk=$chunk")
    }

    private companion object {
        const val QUESTION = "\n\nThe first ten prime numbers are 2, 3, 5, 7, 11,"
    }
}
