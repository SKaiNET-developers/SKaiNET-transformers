package sk.ainet.lang.nn.transformer

import kotlin.math.exp
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * [ScalarHeadAttentionKernel] interleaves its sums for speed. The references here are the plain
 * loops it replaced: every output must have the same bits, or greedy text can change.
 */
class HeadAttentionKernelTest {

    private val heads = 2
    private val gap = 3

    private fun floats(n: Int, rng: Random) = FloatArray(n) { (rng.nextFloat() - 0.5f) * 4f }

    private fun view(rows: Int, length: Int, headDim: Int, ringStart: Int, ringCapacity: Int, rng: Random): KVBufferView {
        val rowStride = headDim + gap
        val size = heads * rows * rowStride
        return KVBufferView(floats(size, rng), floats(size, rng), length, rows * rowStride, rowStride, headDim, ringStart, ringCapacity)
    }

    private fun assertSameBits(expected: FloatArray, actual: FloatArray, what: String) {
        for (i in expected.indices) assertEquals(expected[i].toRawBits(), actual[i].toRawBits(), "$what [$i]: ${actual[i]} vs ${expected[i]}")
    }

    @Test
    fun decodeHasTheBitsOfThePlainLoops() {
        val rng = Random(31)
        for (headDim in listOf(1, 7, 64, 128)) for (length in listOf(1, 3, 4, 5, 63, 200)) for (g in 0 until heads) {
            val kv = view(length + 2, length, headDim, 0, 0, rng)
            val q = floats(headDim + 5, rng)
            val scale = 0.37f
            val scores = FloatArray(length)
            val expected = FloatArray(headDim + 4) { 9f }
            for (ki in 0 until length) {
                var dot = 0f
                for (d in 0 until headDim) dot += q[5 + d] * kv.keys[kv.rowOffset(g, ki) + d]
                scores[ki] = dot * scale
            }
            val max = scores.max()
            var sum = 0f
            for (ki in 0 until length) { scores[ki] = exp(scores[ki] - max); sum += scores[ki] }
            val inv = 1f / sum
            for (d in 0 until headDim) {
                var acc = 0f
                for (ki in 0 until length) acc += scores[ki] * kv.values[kv.rowOffset(g, ki) + d]
                expected[2 + d] = acc * inv
            }
            // 9f: the output starts dirty, and nothing outside the slice may change.
            val out = FloatArray(headDim + 4) { 9f }
            ScalarHeadAttentionKernel.decodeHead(q, 5, kv, g, scale, FloatArray(length), out, 2)
            assertSameBits(expected, out, "headDim=$headDim length=$length g=$g")
        }
    }

    @Test
    fun prefillHasTheBitsOfThePlainLoopsWithWindowsAndRings() {
        val rng = Random(32)
        val headDim = 16
        val seqQ = 6
        // length, ring start, ring capacity: contiguous, unwrapped ring, wrapped rings.
        for ((length, start, capacity) in listOf(Triple(21, 0, 0), Triple(9, 1, 12), Triple(12, 5, 12), Triple(11, 10, 12))) {
            for ((window, right) in listOf(null to 0, 5 to 0, 4 to 2, 40 to 0)) for (causal in listOf(true, false)) for (g in 0 until heads) {
                val kv = view(if (capacity == 0) length else capacity, length, headDim, start, capacity, rng)
                val q = floats(seqQ * headDim, rng)
                val stride = headDim + 3
                val expected = FloatArray(seqQ * stride) { 9f }
                for (qi in 0 until seqQ) {
                    val abs = length - seqQ + qi
                    val lo = if (window != null) maxOf(0, abs - window + 1) else 0
                    val hi = if (window != null) minOf(length, abs + right + 1) else if (causal) minOf(length, abs + 1) else length
                    val scores = FloatArray(length)
                    var max = Float.NEGATIVE_INFINITY
                    for (ki in lo until hi) {
                        var dot = 0f
                        for (d in 0 until headDim) dot += q[qi * headDim + d] * kv.keys[kv.rowOffset(g, ki) + d]
                        scores[ki] = dot * 0.25f
                        max = maxOf(max, scores[ki])
                    }
                    var sum = 0f
                    for (ki in lo until hi) { scores[ki] = exp(scores[ki] - max); sum += scores[ki] }
                    for (ki in lo until hi) scores[ki] /= sum
                    for (d in 0 until headDim) {
                        var acc = 0f
                        for (ki in lo until hi) acc += scores[ki] * kv.values[kv.rowOffset(g, ki) + d]
                        expected[qi * stride + 1 + d] = acc
                    }
                }
                val out = FloatArray(seqQ * stride) { 9f }
                ScalarHeadAttentionKernel.prefillRows(
                    q, 0, headDim, 0, seqQ, kv, g, 0.25f, causal, length - seqQ, window, right,
                    FloatArray(length), out, 1, stride,
                )
                assertSameBits(expected, out, "length=$length ring=$start/$capacity window=$window causal=$causal g=$g")
            }
        }
    }
}
