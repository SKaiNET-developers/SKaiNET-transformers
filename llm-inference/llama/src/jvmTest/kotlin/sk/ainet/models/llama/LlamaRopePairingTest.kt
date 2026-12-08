package sk.ainet.models.llama

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.dsl.decoder.DecoderGgufWeights
import sk.ainet.lang.nn.dsl.decoder.DecoderTensorNames
import sk.ainet.lang.nn.dsl.decoder.GgufDecoderMetadata
import sk.ainet.lang.nn.transformer.RoPEMode
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * The RoPE pairing follows the weight layout (transformers#483), on a tiny random model.
 *
 * A Hugging Face Llama checkpoint pairs RoPE dimensions as `(i, i + headDim/2)`. llama.cpp's
 * converter reorders the Q and K rows of every head so that the pairs become `(2i, 2i+1)`.
 * Both describe the same model: HF rows with split-half RoPE must give the logits of
 * reordered rows with interleaved RoPE, and HF rows with interleaved RoPE must not.
 */
class LlamaRopePairingTest {

    private val dim = 16
    private val ffDim = 32
    private val vocabSize = 24
    private val nHeads = 2
    private val kvHeads = 1
    private val headDim = dim / nHeads

    private val ctx = DirectCpuExecutionContext()

    private val ggufMetadata = GgufDecoderMetadata(
        architecture = "llama",
        embeddingLength = dim,
        contextLength = 32,
        blockCount = 1,
        headCount = nHeads,
        kvHeadCount = kvHeads,
        feedForwardLength = ffDim,
        ropeDimensionCount = headDim,
        vocabSize = vocabSize,
    )

    private fun randn(rows: Int, cols: Int, seed: Int): FloatArray {
        val rng = kotlin.random.Random(seed)
        return FloatArray(rows * cols) { rng.nextFloat() - 0.5f }
    }

    private fun tensor(rows: Int, cols: Int, values: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(rows, cols), FP32::class, values)

    private fun ones(n: Int): Tensor<FP32, Float> = ctx.fromFloatArray(Shape(n), FP32::class, FloatArray(n) { 1f })

    /** llama.cpp `LlamaModel.permute`: per head, row `i` goes to `2i` and row `i + headDim/2` to `2i + 1`. */
    private fun toInterleavedRows(w: FloatArray, heads: Int, cols: Int): FloatArray {
        val out = FloatArray(w.size)
        val half = headDim / 2
        for (h in 0 until heads) for (i in 0 until half) {
            val base = h * headDim
            w.copyInto(out, (base + 2 * i) * cols, (base + i) * cols, (base + i + 1) * cols)
            w.copyInto(out, (base + 2 * i + 1) * cols, (base + half + i) * cols, (base + half + i + 1) * cols)
        }
        return out
    }

    private fun weights(metadata: GgufDecoderMetadata, q: FloatArray, k: FloatArray) = DecoderGgufWeights<FP32, Float>(
        metadata,
        linkedMapOf(
            DecoderTensorNames.TOKEN_EMBEDDINGS to tensor(vocabSize, dim, randn(vocabSize, dim, 10)),
            DecoderTensorNames.OUTPUT_NORM to ones(dim),
            DecoderTensorNames.OUTPUT_WEIGHT to tensor(vocabSize, dim, randn(vocabSize, dim, 11)),
            DecoderTensorNames.attnNorm(0) to ones(dim),
            DecoderTensorNames.attnQ(0) to tensor(dim, dim, q),
            DecoderTensorNames.attnK(0) to tensor(kvHeads * headDim, dim, k),
            DecoderTensorNames.attnV(0) to tensor(kvHeads * headDim, dim, randn(kvHeads * headDim, dim, 3)),
            DecoderTensorNames.attnOut(0) to tensor(dim, dim, randn(dim, dim, 4)),
            DecoderTensorNames.ffnNorm(0) to ones(dim),
            DecoderTensorNames.ffnGate(0) to tensor(ffDim, dim, randn(ffDim, dim, 5)),
            DecoderTensorNames.ffnDown(0) to tensor(dim, ffDim, randn(dim, ffDim, 6)),
            DecoderTensorNames.ffnUp(0) to tensor(ffDim, dim, randn(ffDim, dim, 7)),
        ),
    )

    /** Logits after the last of a few tokens, so the attention spans several positions. */
    private fun lastLogits(weights: DecoderGgufWeights<FP32, Float>): FloatArray {
        val runtime = OptimizedLLMRuntime(
            model = LlamaNetworkLoader.fromWeights(weights), ctx = ctx,
            mode = OptimizedLLMMode.DIRECT, dtype = FP32::class,
        )
        var last = FloatArray(0)
        for (token in intArrayOf(1, 5, 3, 9, 7, 2)) last = runtime.forward(token).data.copyToFloatArray()
        return last.copyOfRange(last.size - vocabSize, last.size)
    }

    private fun maxAbsDiff(a: FloatArray, b: FloatArray): Float = a.indices.maxOf { abs(a[it] - b[it]) }

    @Test
    fun `HF rows with split-half RoPE equal reordered rows with interleaved RoPE`() {
        val q = randn(dim, dim, 1)
        val k = randn(kvHeads * headDim, dim, 2)

        val hf = lastLogits(weights(ggufMetadata.copy(ropeMode = RoPEMode.SPLIT_HALF), q, k))
        val gguf = lastLogits(
            weights(ggufMetadata, toInterleavedRows(q, nHeads, dim), toInterleavedRows(k, kvHeads, dim)),
        )
        val hfReadAsGguf = lastLogits(weights(ggufMetadata, q, k))

        assertTrue(maxAbsDiff(hf, gguf) < 1e-4f, "same model in both layouts, diff=${maxAbsDiff(hf, gguf)}")
        assertTrue(
            maxAbsDiff(hf, hfReadAsGguf) > 1e-2f,
            "HF rows under interleaved RoPE are a different model, diff=${maxAbsDiff(hf, hfReadAsGguf)}",
        )
    }

    @Test
    fun `config json metadata selects split-half and reads the RoPE base`() {
        val metadata = LlamaConfigParser.parse(
            """{"model_type": "llama", "hidden_size": 576, "num_hidden_layers": 30, "num_attention_heads": 9,
               "num_key_value_heads": 3, "intermediate_size": 1536, "vocab_size": 49152,
               "max_position_embeddings": 8192, "rope_theta": 100000, "rms_norm_eps": 1e-06,
               "bos_token_id": 1, "eos_token_id": 2}""",
        )
        assertEquals(RoPEMode.SPLIT_HALF, metadata.ropeMode)
        assertEquals(100_000f, metadata.ropeFreqBase)
        assertEquals(1e-6f, metadata.rmsNormEps)
        assertEquals(null, ggufMetadata.ropeMode, "a GGUF keeps the family default")
    }
}
