package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/** [RoPEMode.SPLIT_HALF_CONTIGUOUS]: rotate the first part of a head, pass the rest through. */
class ContiguousRoPETest {
    private val ctx = CpuExecutionContext()

    @Test
    fun matchesTheReference() {
        for (name in listOf("rope", "rope_later_position")) {
            val case = Ts201Case.load(name)
            val rope = RoPE<FP32, Float>(
                headDim = case.int("head_dim"), maxSeqLen = case.int("start") + case.int("tokens"),
                base = case.number("rope_base").toFloat(), mode = RoPEMode.SPLIT_HALF_CONTIGUOUS,
                partialRotaryFactor = case.int("rotary_dim").toFloat() / case.int("head_dim"),
            )
            val rotated = rope.forward(case.tensor(0, ctx), case.int("start"), ctx)
            case.assertResult(rotated.data.copyToFloatArray(), 1e-5, name)
        }
    }

    @Test
    fun aFullyRotatedHeadEqualsSplitHalf() {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 5, 16), FP32::class, FloatArray(160) { sin(it * 0.7f) })
        fun run(mode: RoPEMode) = RoPE<FP32, Float>(16, 32, mode = mode).forward(x, 3, ctx).data.copyToFloatArray()
        assertContentEquals(run(RoPEMode.SPLIT_HALF), run(RoPEMode.SPLIT_HALF_CONTIGUOUS))
    }

    /**
     * Qwen 3.5 defines its rotation as interleaved MRoPE: frequency `i` takes its position from
     * the time, height or width id in turn, inside sections of [11, 11, 10]. For text the three
     * ids are equal, which has to leave the plain contiguous rotation.
     */
    @Test
    fun equalsInterleavedMRoPEForText() {
        val headDim = 256
        val rotary = 64
        val tokens = 7
        val start = 40
        val base = 1e7
        val x = FloatArray(tokens * headDim) { sin(it * 0.31f) }
        val sections = intArrayOf(11, 11, 10)
        val expected = x.copyOf()
        for (t in 0 until tokens) {
            val ids = IntArray(3) { start + t }
            for (i in 0 until rotary / 2) {
                val axis = if (i < sections[i % 3] * 3) i % 3 else 0
                val angle = ids[axis] * base.pow(-2.0 * i / rotary)
                val a = x[t * headDim + i]
                val b = x[t * headDim + i + rotary / 2]
                expected[t * headDim + i] = (a * cos(angle) - b * sin(angle)).toFloat()
                expected[t * headDim + i + rotary / 2] = (b * cos(angle) + a * sin(angle)).toFloat()
            }
        }
        val rope = RoPE<FP32, Float>(headDim, 64, base = 1e7f, mode = RoPEMode.SPLIT_HALF_CONTIGUOUS, partialRotaryFactor = 0.25f)
        val actual = rope.forward(ctx.fromFloatArray(Shape(1, tokens, headDim), FP32::class, x), start, ctx).data.copyToFloatArray()
        for (i in expected.indices) assertEquals(expected[i], actual[i], 2e-5f, "index $i")
    }
}
