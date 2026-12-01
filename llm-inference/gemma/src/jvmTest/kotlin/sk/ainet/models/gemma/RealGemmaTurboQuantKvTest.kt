package sk.ainet.models.gemma

import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.transformer.MultiHeadAttention
import sk.ainet.lang.nn.transformer.PositionalKVCache
import sk.ainet.lang.nn.transformer.TurboQuantKVCache
import sk.ainet.lang.nn.transformer.TurboQuantKvPreset
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * Measures [TurboQuantKVCache] on the real FunctionGemma-270M checkpoint: KV memory and how far
 * the logits move, per preset, against the same network with uncompressed caches.
 *
 * The reference run decodes greedily; every compressed run is fed the reference's tokens, so each
 * step compares logits for the same context. Two placements: only the global (full-history)
 * layers compressed, which is the intended use, and every layer compressed.
 *
 * Needs `GEMMA_GGUF`; run with `-PincludeIntegration`. Prints one `TQKV` line per run.
 */
@Tag("integration")
class RealGemmaTurboQuantKvTest {
    private val steps = 48

    @Test
    fun logitsAndMemoryPerPreset() = runBlocking {
        val path = FunctionGemmaFixture.gguf
        assumeTrue(File(path).exists(), "no checkpoint at $path")
        val ctx = DirectCpuExecutionContext.create()
        val weights = GemmaWeightLoader(
            randomAccessProvider = { JvmRandomAccessSource.open(path) },
            weightForm = GEMMA_DEQUANTIZE_ALL,
        ).loadToMapStreaming<FP32, Float>(ctx, FP32::class)
        val bos = weights.metadata.bosTokenId

        fun attention(m: Module<FP32, Float>, out: MutableList<MultiHeadAttention<FP32, Float>> = ArrayList()): List<MultiHeadAttention<FP32, Float>> {
            if (m is MultiHeadAttention<FP32, Float>) out += m else m.modules.forEach { attention(it, out) }
            return out
        }

        // Reference: uncompressed caches, greedy decode from BOS.
        val reference = OptimizedLLMRuntime(GemmaNetworkLoader.fromWeights(ctx, weights, FP32::class), ctx, OptimizedLLMMode.DIRECT, FP32::class)
        val tokens = IntArray(steps)
        val refLogits = ArrayList<FloatArray>()
        var token = bos
        for (i in 0 until steps) {
            tokens[i] = token
            val logits = reference.forward(token).data.copyToFloatArray()
            refLogits += logits
            token = logits.indices.maxBy { logits[it] }
        }

        for (allLayers in listOf(false, true)) {
            for (preset in TurboQuantKvPreset.entries) {
                val model = GemmaNetworkLoader.fromWeights(ctx, weights, FP32::class)
                val compressed = ArrayList<TurboQuantKVCache<FP32, Float>>()
                attention(model).forEachIndexed { layer, mha ->
                    val c = mha.kvCache
                    if (c is PositionalKVCache<FP32, Float> && (allLayers || c.window == null)) {
                        // Every layer compressed drops the ring of the sliding layers; the run is
                        // shorter than their window, so they read the same positions either way.
                        val tq = TurboQuantKVCache<FP32, Float>(c.maxSeqLen, c.nKVHeads, c.headDim, preset, c.name, seed = layer)
                        compressed += tq
                        mha.kvCache = tq
                    }
                }
                val runtime = OptimizedLLMRuntime(model, ctx, OptimizedLLMMode.DIRECT, FP32::class)
                var sameTop1 = 0
                var err = 0.0
                var ref = 0.0
                var maxDiff = 0f
                for (i in 0 until steps) {
                    val logits = runtime.forward(tokens[i]).data.copyToFloatArray()
                    val expected = refLogits[i]
                    if (logits.indices.maxBy { logits[it] } == expected.indices.maxBy { expected[it] }) sameTop1++
                    for (j in logits.indices) {
                        val d = logits[j] - expected[j]
                        err += d.toDouble() * d
                        ref += expected[j].toDouble() * expected[j]
                        maxDiff = maxOf(maxDiff, abs(d))
                    }
                }
                val stored = compressed.sumOf { it.storedBytes }
                val dense = compressed.sumOf { it.denseBytes }
                println(
                    "TQKV placement=${if (allLayers) "all" else "global"} preset=${preset.id} caches=${compressed.size} " +
                        "storedBytes=$stored denseBytes=$dense ratio=${"%.2f".format(dense.toDouble() / stored)} " +
                        "top1=$sameTop1/$steps relLogitError=${"%.4f".format(sqrt(err / ref))} maxLogitDiff=${"%.3f".format(maxDiff)}"
                )
                assertTrue(compressed.isNotEmpty() && stored < dense, "compressed caches must take less than dense")
            }
        }
    }
}
