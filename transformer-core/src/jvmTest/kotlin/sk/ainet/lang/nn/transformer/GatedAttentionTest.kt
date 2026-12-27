package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertFailsWith

/** Attention with an output gate, Q/K norm and contiguous partial RoPE against TS-201. */
class GatedAttentionTest {
    private val ctx = CpuExecutionContext()
    private val case = Ts201Case.load("gated_attention")
    private val dim = case.int("hidden_size")
    private val tokens = case.int("tokens")
    private val kvHeads = case.int("kv_heads")
    private val headDim = case.int("head_dim")

    private fun attention(cache: KVCache<FP32, Float>?, fused: Boolean = true): MultiHeadAttention<FP32, Float> {
        val attention = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = case.int("heads"), nKVHeads = kvHeads, qkNorm = true, qkNormEps = case.number("eps"),
            rope = RoPE(
                headDim, 64, base = case.number("rope_base").toFloat(), mode = RoPEMode.SPLIT_HALF_CONTIGUOUS,
                partialRotaryFactor = case.int("rotary_dim").toFloat() / headDim,
            ),
            kvCache = cache, explicitHeadDim = headDim, outputGate = true,
        )
        for (i in 0 until 4) attention.params[i].value = case.tensor(1 + i, ctx)
        // The reference centres these weights on zero.
        for ((norm, input) in listOf(attention.qNorm!! to 5, attention.kNorm!! to 6)) {
            norm.params[0].value = ctx.fromFloatArray(Shape(headDim), FP32::class, FloatArray(headDim) { 1f + case.values(input)[it] })
        }
        attention.useFusedPaths = fused
        return attention
    }

    /** Feed the sequence in calls of the given sizes. */
    private fun run(attention: MultiHeadAttention<FP32, Float>, calls: List<Int>): FloatArray {
        var from = 0
        return calls.flatMap { n ->
            val rows = case.values(0).copyOfRange(from * dim, (from + n) * dim)
            from += n
            attention.forward(ctx.fromFloatArray(Shape(n, dim), FP32::class, rows), ctx).data.copyToFloatArray().toList()
        }.toFloatArray()
    }

    @Test
    fun matchesTheReferenceInOneCall() {
        for (fused in listOf(true, false)) {
            case.assertResult(run(attention(null, fused), listOf(tokens)), 1e-5, "fused=$fused")
        }
    }

    @Test
    fun matchesTheReferenceWithACache() {
        val splits = listOf(List(tokens) { 1 }, listOf(tokens - 3, 1, 1, 1), listOf(5, tokens - 5))
        for (fused in listOf(true, false)) for (calls in splits) {
            case.assertResult(run(attention(AppendKVCache(64, kvHeads, headDim), fused), calls), 1e-5, "append $calls fused=$fused")
            case.assertResult(run(attention(PositionalKVCache(64, kvHeads, headDim), fused), calls), 1e-5, "positional $calls fused=$fused")
        }
    }

    @Test
    fun everySequenceOfAPaddedBatchMatchesTheReference() {
        val attention = attention(null)
        val batch = PaddedBatch.of(ctx, tokens, intArrayOf(tokens, tokens))
        val twice = case.values(0) + case.values(0)
        val out = withPaddedBatch(attention, batch) {
            attention.forward(ctx.fromFloatArray(Shape(2 * tokens, dim), FP32::class, twice), ctx).data.copyToFloatArray()
        }
        case.assertResult(out.copyOfRange(0, tokens * dim), 1e-5, "first")
        case.assertResult(out.copyOfRange(tokens * dim, out.size), 1e-5, "second")
    }

    @Test
    fun aGateCannotBeCombinedWithASubNorm() {
        assertFailsWith<IllegalArgumentException> {
            MultiHeadAttention<FP32, Float>(dim = 8, nHeads = 2, attnSubNorm = true, outputGate = true)
        }
    }
}
