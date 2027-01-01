package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/** [RoPE] hands the rotation to ops that implement [FusedRopeOps], and keeps its own path otherwise. */
class FusedRoPETest {
    private val ctx = CpuExecutionContext()

    private class WithOps(base: ExecutionContext, override val ops: TensorOps) : ExecutionContext by base

    /** The rotation as the interface defines it, on the heap. */
    private class ReferenceOps(
        base: TensorOps,
        private val on: ExecutionContext,
        private val decline: Boolean = false,
    ) : TensorOps by base, FusedRopeOps {
        var calls = 0

        override fun <T : DType, V> fusedRope(
            input: Tensor<T, V>,
            cos: FloatArray,
            sin: FloatArray,
            pairs: Int,
            pairStride: Int,
            pairOffset: Int,
        ): Tensor<T, V>? {
            calls++
            if (decline) return null
            val dim = input.shape[input.rank - 1]
            val seqLen = input.shape[input.rank - 2]
            assertEquals(seqLen * pairs, cos.size, "one cosine a row and pair")
            assertEquals(seqLen * pairs, sin.size, "one sine a row and pair")
            val x = input.data.copyToFloatArray()
            val out = x.copyOf()
            for (row in 0 until x.size / dim) {
                val s = row % seqLen
                for (i in 0 until pairs) {
                    val a = row * dim + i * pairStride
                    val b = a + pairOffset
                    val c = cos[s * pairs + i]
                    val sn = sin[s * pairs + i]
                    out[a] = x[a] * c - x[b] * sn
                    out[b] = x[b] * c + x[a] * sn
                }
            }
            return on.fromFloatArray(input.shape, input.dtype, out)
        }
    }

    private val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 5, 16), FP32::class, FloatArray(160) { sin(it * 0.7f) })

    private fun rope(mode: RoPEMode, partial: Float) =
        RoPE<FP32, Float>(headDim = 16, maxSeqLen = 32, mode = mode, partialRotaryFactor = partial)

    @Test
    fun theFusedRotationEqualsTheComposedOne() {
        for (mode in RoPEMode.entries) {
            for (partial in listOf(1.0f, 0.5f)) {
                val ops = ReferenceOps(ctx.ops, ctx)
                val fused = rope(mode, partial).forward(x, 3, WithOps(ctx, ops)).data.copyToFloatArray()
                val composed = rope(mode, partial).forward(x, 3, ctx).data.copyToFloatArray()
                assertEquals(1, ops.calls, "$mode, $partial: one fused call")
                assertContentEquals(composed, fused, "$mode, partial $partial")
            }
        }
    }

    @Test
    fun opsThatDeclineLeaveTheComposedRotation() {
        for (mode in RoPEMode.entries) {
            val ops = ReferenceOps(ctx.ops, ctx, decline = true)
            val declined = rope(mode, 0.5f).forward(x, 3, WithOps(ctx, ops)).data.copyToFloatArray()
            assertEquals(1, ops.calls, "$mode: asked once")
            assertContentEquals(rope(mode, 0.5f).forward(x, 3, ctx).data.copyToFloatArray(), declined, "$mode")
        }
    }

    @Test
    fun aMatrixOfRowsIsRotatedByItsRowIndex() {
        val rows = ctx.fromFloatArray<FP32, Float>(Shape(5, 16), FP32::class, FloatArray(80) { sin(it * 0.3f) })
        val ops = ReferenceOps(ctx.ops, ctx)
        val fused = rope(RoPEMode.INTERLEAVED, 1.0f).forward(rows, 7, WithOps(ctx, ops)).data.copyToFloatArray()
        assertContentEquals(rope(RoPEMode.INTERLEAVED, 1.0f).forward(rows, 7, ctx).data.copyToFloatArray(), fused)
    }
}
