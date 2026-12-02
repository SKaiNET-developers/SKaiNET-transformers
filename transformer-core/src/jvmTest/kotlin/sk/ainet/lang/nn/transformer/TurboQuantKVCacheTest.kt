package sk.ainet.lang.nn.transformer

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.nn.transformer.schedule.AttentionSchedulePolicy
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantConfig
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * [TurboQuantKVCache]: rows are stored encoded and read back within the codec's error; attention
 * over it stays close to attention over an uncompressed cache.
 */
class TurboQuantKVCacheTest {
    private val ctx = DirectCpuExecutionContext(schedule = Schedule.Sequential)
    private val nKV = 2
    private val headDim = 64

    /** `[nKV, len, headDim]` rows of roughly unit-variance values. */
    private fun kv(len: Int, seed: Int): Tensor<FP32, Float> {
        val rng = Random(seed)
        return ctx.fromFloatArray(Shape(nKV, len, headDim), FP32::class, FloatArray(nKV * len * headDim) { gaussian(rng) })
    }

    private fun gaussian(rng: Random): Float {
        var s = 0f
        repeat(12) { s += rng.nextFloat() }
        return s - 6f
    }

    /** RMS of `a - b` over RMS of `b`. */
    private fun relativeError(a: FloatArray, b: FloatArray): Float {
        assertEquals(b.size, a.size)
        var err = 0.0
        var ref = 0.0
        for (i in a.indices) {
            err += (a[i] - b[i]).toDouble() * (a[i] - b[i])
            ref += b[i].toDouble() * b[i]
        }
        return sqrt(err / ref).toFloat()
    }

    // Relative RMS error measured on these inputs, keys / values: safe-lowbit 0.5% / 9.4%,
    // balanced 9.4% / 9.4%, experimental-max 22% / 22%. The bounds leave about half as much again.
    private val keyBound = mapOf(
        TurboQuantKvPreset.SAFE_LOWBIT to 0.012f, TurboQuantKvPreset.BALANCED to 0.16f, TurboQuantKvPreset.EXPERIMENTAL_MAX to 0.34f,
    )
    private val valueBound = mapOf(
        TurboQuantKvPreset.SAFE_LOWBIT to 0.16f, TurboQuantKvPreset.BALANCED to 0.16f, TurboQuantKvPreset.EXPERIMENTAL_MAX to 0.34f,
    )

    @Test
    fun rowsRoundTripWithinTheBoundOfEachPreset() {
        for (preset in TurboQuantKvPreset.entries) {
            val cache = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, preset)
            val dense = PositionalKVCache<FP32, Float>(32, nKV, headDim)
            var k: Tensor<FP32, Float>? = null
            var v: Tensor<FP32, Float>? = null
            var dk: Tensor<FP32, Float>? = null
            var dv: Tensor<FP32, Float>? = null
            for ((step, len) in listOf(5, 1, 1, 3, 1).withIndex()) {
                cache.update(kv(len, step), kv(len, step + 100), ctx).let { k = it.first; v = it.second }
                dense.update(kv(len, step), kv(len, step + 100), ctx).let { dk = it.first; dv = it.second }
            }
            assertEquals(11, cache.position)
            assertEquals(Shape(nKV, 11, headDim), k!!.shape)
            val keyError = relativeError(k!!.data.copyToFloatArray(), dk!!.data.copyToFloatArray())
            val valueError = relativeError(v!!.data.copyToFloatArray(), dv!!.data.copyToFloatArray())
            assertTrue(keyError > 0f && keyError < keyBound.getValue(preset), "${preset.id}: key error $keyError")
            assertTrue(valueError > 0f && valueError < valueBound.getValue(preset), "${preset.id}: value error $valueError")
        }
    }

    @Test
    fun storedBytesFollowTheBitBudget() {
        val stored = TurboQuantKvPreset.entries.associateWith { preset ->
            val cache = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, preset)
            cache.update(kv(16, 1), kv(16, 2), ctx)
            assertEquals(2L * 16 * nKV * headDim * 4, cache.denseBytes)
            cache.storedBytes
        }
        val dense = 2L * 16 * nKV * headDim * 4
        // Per row of 64 floats (256 bytes): codes at `bits` per element, two group scales, a seed.
        assertEquals(16L * nKV * ((64 + 8 + 4) + (32 + 8 + 4)), stored.getValue(TurboQuantKvPreset.SAFE_LOWBIT))
        assertEquals(16L * nKV * 2 * (32 + 8 + 4), stored.getValue(TurboQuantKvPreset.BALANCED))
        assertEquals(16L * nKV * 2 * (24 + 8 + 4), stored.getValue(TurboQuantKvPreset.EXPERIMENTAL_MAX))
        assertTrue(stored.values.all { it < dense / 2 })
    }

    @Test
    fun aSideWithoutAConfigIsStoredExactly() {
        val cache = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, keyConfig = null, valueConfig = TurboQuantConfig.polarOnly(bits = 4))
        val (k, v) = cache.update(kv(4, 1), kv(4, 2), ctx)
        assertContentEquals(kv(4, 1).data.copyToFloatArray(), k.data.copyToFloatArray())
        assertTrue(relativeError(v.data.copyToFloatArray(), kv(4, 2).data.copyToFloatArray()) > 0f)
    }

    @Test
    fun aPositionDecodesTheSameAloneOrInAChunkAndOnEitherReadPath() {
        val chunked = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, TurboQuantKvPreset.BALANCED)
        val stepped = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, TurboQuantKvPreset.BALANCED)
        val inPlace = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, TurboQuantKvPreset.BALANCED)
        val all = kv(6, 7).data.copyToFloatArray()
        val allV = kv(6, 8).data.copyToFloatArray()
        fun rowsOf(src: FloatArray, s: Int): Tensor<FP32, Float> =
            ctx.fromFloatArray(Shape(nKV, 1, headDim), FP32::class, FloatArray(nKV * headDim) { src[(it / headDim * 6 + s) * headDim + it % headDim] })

        val (ck, cv) = chunked.update(kv(6, 7), kv(6, 8), ctx)
        var last: Pair<Tensor<FP32, Float>, Tensor<FP32, Float>>? = null
        for (s in 0 until 6) last = stepped.update(rowsOf(all, s), rowsOf(allV, s), ctx)
        assertContentEquals(ck.data.copyToFloatArray(), last!!.first.data.copyToFloatArray())
        assertContentEquals(cv.data.copyToFloatArray(), last!!.second.data.copyToFloatArray())

        val view = assertNotNull(inPlace.updateInPlace(kv(6, 7), kv(6, 8), ctx))
        assertEquals(6, view.length)
        assertContentEquals(ck.data.copyToFloatArray(), view.keys)
        assertContentEquals(cv.data.copyToFloatArray(), view.values)
    }

    @Test
    fun resetEmptiesTheCacheAndOverflowIsRejected() {
        val cache = TurboQuantKVCache<FP32, Float>(4, nKV, headDim, TurboQuantKvPreset.BALANCED)
        cache.update(kv(4, 1), kv(4, 2), ctx)
        assertFailsWith<IllegalArgumentException> { cache.update(kv(1, 3), kv(1, 4), ctx) }
        cache.reset()
        assertEquals(0, cache.position)
        assertEquals(0L, cache.storedBytes)
        assertEquals(Shape(nKV, 1, headDim), cache.update(kv(1, 3), kv(1, 4), ctx).first.shape)
    }

    @Test
    fun presetsAreFoundById() {
        assertEquals(TurboQuantKvPreset.BALANCED, TurboQuantKvPreset.byId("balanced"))
        assertFailsWith<IllegalArgumentException> { TurboQuantKvPreset.byId("nope") }
    }

    // ── attention over the compressed cache ────────────────────────────────────────────────────

    private val dim = 256
    private val nHeads = 4
    private val attnKV = 2
    private val attnHeadDim = dim / nHeads

    private fun weights(out: Int, inDim: Int, seed: Int): Tensor<FP32, Float> {
        val rng = Random(seed)
        return ctx.fromFloatArray(Shape(out, inDim), FP32::class, FloatArray(out * inDim) { gaussian(rng) / sqrt(inDim.toFloat()) })
    }

    private fun mha(cache: KVCache<FP32, Float>, fused: Boolean): MultiHeadAttention<FP32, Float> {
        val m = MultiHeadAttention<FP32, Float>(dim = dim, nHeads = nHeads, nKVHeads = attnKV, causal = true, kvCache = cache, name = "attn")
        m.params[0].value = weights(nHeads * attnHeadDim, dim, 1)
        m.params[1].value = weights(attnKV * attnHeadDim, dim, 2)
        m.params[2].value = weights(attnKV * attnHeadDim, dim, 3)
        m.params[3].value = weights(dim, nHeads * attnHeadDim, 4)
        m.schedulePolicy = AttentionSchedulePolicy.Sequential
        m.useFusedPaths = fused
        return m
    }

    private fun input(seq: Int, seed: Int): Tensor<FP32, Float> {
        val rng = Random(seed)
        return ctx.fromFloatArray(Shape(seq, dim), FP32::class, FloatArray(seq * dim) { gaussian(rng) })
    }

    /** A prefill of 6, then 18 decode steps: 24 positions. */
    private fun run(cache: KVCache<FP32, Float>, fused: Boolean): FloatArray {
        val m = mha(cache, fused)
        val out = ArrayList<Float>()
        (listOf(6) + List(18) { 1 }).forEachIndexed { i, len -> out += m.forward(input(len, i), ctx).data.copyToFloatArray().toList() }
        return out.toFloatArray()
    }

    private fun dense() = PositionalKVCache<FP32, Float>(64, attnKV, attnHeadDim)
    private fun compressed(preset: TurboQuantKvPreset) = TurboQuantKVCache<FP32, Float>(64, attnKV, attnHeadDim, preset)

    // Relative RMS error of the attention output measured here: safe-lowbit 9.4% (its 4-bit
    // values dominate), balanced 12%, experimental-max 27%. The bounds leave about half as much again.
    private val attentionBound = mapOf(
        TurboQuantKvPreset.SAFE_LOWBIT to 0.14f, TurboQuantKvPreset.BALANCED to 0.18f, TurboQuantKvPreset.EXPERIMENTAL_MAX to 0.38f,
    )

    @Test
    fun attentionStaysWithinTheBoundOfEachPreset() {
        val expected = run(dense(), fused = true)
        var previous = 0f
        for (preset in TurboQuantKvPreset.entries) {
            val error = relativeError(run(compressed(preset), fused = true), expected)
            assertTrue(error > 0f && error < attentionBound.getValue(preset), "${preset.id}: attention error $error")
            assertTrue(error > previous, "${preset.id}: a smaller bit budget must not be more accurate")
            previous = error
        }
    }

    @Test
    fun fusedAndGeneralPathsReadTheSameDecodedRows() {
        val fused = run(compressed(TurboQuantKvPreset.BALANCED), fused = true)
        val general = run(compressed(TurboQuantKvPreset.BALANCED), fused = false)
        assertEquals(fused.size, general.size)
        for (i in fused.indices) assertTrue(abs(fused[i] - general[i]) <= 1e-4f, "element $i: ${fused[i]} vs ${general[i]}")
    }
}
