package sk.ainet.lang.nn.transformer

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.nn.transformer.schedule.AttentionSchedulePolicy
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Ring mode of [PositionalKVCache]: a sliding-window layer's cache holds `window` rows per head
 * instead of `maxSeqLen`, and attention over it reads the same keys, in the same order, as over
 * the full history.
 */
class RingKVCacheTest {
    private val ctx = DirectCpuExecutionContext(schedule = Schedule.Sequential)
    private val nKV = 2
    private val headDim = 4
    private val window = 5

    /** `[nKV, len, headDim]` rows whose values identify (seed, head, row, element). */
    private fun kv(len: Int, seed: Int): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(nKV, len, headDim), FP32::class, FloatArray(nKV * len * headDim) { seed * 1000f + it })

    /** The view's rows, oldest first, as `[nKV, length, headDim]`. */
    private fun rows(view: KVBufferView, values: Boolean = false): List<Float> {
        val src = if (values) view.values else view.keys
        val out = ArrayList<Float>()
        for (g in 0 until nKV) for (s in 0 until view.length) {
            val off = view.rowOffset(g, s)
            for (d in 0 until view.headDim) out += src[off + d]
        }
        return out
    }

    /** The newest [keep] positions of a `[nKV, seq, headDim]` tensor. */
    private fun newest(t: Tensor<FP32, Float>, keep: Int): List<Float> {
        val seq = t.shape[1]
        val data = t.data.copyToFloatArray()
        val out = ArrayList<Float>()
        for (g in 0 until nKV) for (s in seq - keep until seq) for (d in 0 until headDim) out += data[(g * seq + s) * headDim + d]
        return out
    }

    // Single steps before and across the wrap, a chunk that fits, a chunk that evicts keys its own
    // rows need, a chunk longer than the ring, and single steps after each.
    private val writes = listOf(3, 1, 1, 1, 1, 4, 1, 9, 1, 1, 2)

    @Test
    fun ringBuffersAreSizedToTheWindow() {
        val ring = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        assertEquals(window * nKV * headDim, ring.keyBuf.size)
        assertEquals(window * nKV * headDim, ring.valueBuf.size)
        assertEquals(window, ring.heldWindow)

        val full = PositionalKVCache<FP32, Float>(64, nKV, headDim)
        assertEquals(64 * nKV * headDim, full.keyBuf.size)
        assertNull(full.heldWindow)
    }

    @Test
    fun aWindowThatCoversTheWholeSequenceChangesNothing() {
        val cache = PositionalKVCache<FP32, Float>(8, nKV, headDim, window = 8)
        assertFalse(cache.ring)
        assertNull(cache.heldWindow)
        assertEquals(8 * nKV * headDim, cache.keyBuf.size)
        assertFailsWith<IllegalArgumentException> { PositionalKVCache<FP32, Float>(8, nKV, headDim, window = 0) }
    }

    @Test
    fun ringReadsTheSuffixOfTheFullHistoryAfterEveryWrite() {
        val full = PositionalKVCache<FP32, Float>(64, nKV, headDim)
        val ringInPlace = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        val ringCopied = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        var sawWrap = false
        writes.forEachIndexed { step, len ->
            val heldBefore = minOf(full.position, window)
            val (fullK, fullV) = full.update(kv(len, step), kv(len, step + 100), ctx)
            // A single new position reads the window ending at it; a chunk also needs the window
            // of its first row, so it reads "held before + chunk" unless that still fits the ring.
            val expectRows = if (len == 1) minOf(full.position, window) else minOf(heldBefore + len, full.position)

            val view = assertNotNull(ringInPlace.updateInPlace(kv(len, step), kv(len, step + 100), ctx))
            assertEquals(full.position, ringInPlace.position, "step $step: position stays absolute")
            assertEquals(expectRows, view.length, "step $step (len=$len)")
            assertEquals(newest(fullK, expectRows), rows(view), "step $step keys")
            assertEquals(newest(fullV, expectRows), rows(view, values = true), "step $step values")
            sawWrap = sawWrap || view.wraps

            val (k, v) = ringCopied.update(kv(len, step), kv(len, step + 100), ctx)
            assertEquals(Shape(nKV, expectRows, headDim), k.shape, "step $step")
            assertEquals(newest(fullK, expectRows), k.data.copyToFloatArray().toList(), "step $step copied keys")
            assertEquals(newest(fullV, expectRows), v.data.copyToFloatArray().toList(), "step $step copied values")
        }
        assertTrue(sawWrap, "the sequence must reach a view that sits in two physical runs")
    }

    @Test
    fun ringRunsPastMaxSeqLenWhereTheFullCacheOverflows() {
        val ring = PositionalKVCache<FP32, Float>(8, nKV, headDim, window = 4)
        repeat(20) { step -> assertEquals(minOf(step + 1, 4), assertNotNull(ring.updateInPlace(kv(1, step), kv(1, step), ctx)).length) }
        assertEquals(20, ring.position)

        val full = PositionalKVCache<FP32, Float>(8, nKV, headDim)
        repeat(8) { full.update(kv(1, it), kv(1, it), ctx) }
        assertFailsWith<IllegalArgumentException> { full.update(kv(1, 8), kv(1, 8), ctx) }
    }

    @Test
    fun resetEmptiesTheRing() {
        val ring = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        ring.updateInPlace(kv(9, 1), kv(9, 2), ctx)
        ring.reset()
        assertEquals(0, ring.position)
        val view = assertNotNull(ring.updateInPlace(kv(1, 3), kv(1, 4), ctx))
        assertEquals(1, view.length)
        assertEquals(kv(1, 3).data.copyToFloatArray().toList(), rows(view))
    }

    @Test
    fun readOnlyFollowerSeesWhatItsRingOwnerSees() {
        val owner = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        val follower = OwnerReadOnlyKVCache(owner)
        assertEquals(window, follower.heldWindow)
        for ((step, len) in writes.withIndex()) {
            val ownerView = assertNotNull(owner.updateInPlace(kv(len, step), kv(len, step + 100), ctx))
            val followerView = assertNotNull(follower.updateInPlace(kv(len, 900), kv(len, 901), ctx))
            assertEquals(rows(ownerView), rows(followerView), "step $step in place")
            val (k, _) = follower.update(kv(len, 900), kv(len, 901), ctx)
            assertEquals(rows(ownerView), k.data.copyToFloatArray().toList(), "step $step copied")
        }
    }

    @Test
    fun writeThroughSharingRejectsARingDelegate() {
        val ring = PositionalKVCache<FP32, Float>(64, nKV, headDim, window = window)
        assertFailsWith<IllegalArgumentException> { SharedPositionalKVCache(ring) }
        assertFailsWith<IllegalArgumentException> { PaddedSharedPositionalKVCache(ring, layerHeadDim = headDim) }
    }

    // ── attention over the ring ────────────────────────────────────────────────────────────────

    private val dim = 32
    private val nHeads = 4
    private val nKVHeads = 2
    private val attnWindow = 6

    private fun weights(out: Int, inDim: Int, seed: Int): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(out, inDim), FP32::class, FloatArray(out * inDim) { i -> kotlin.math.sin((seed * 1000 + i).toFloat()) * 0.3f })

    private fun mha(cache: KVCache<FP32, Float>, slidingWindow: Int?, fused: Boolean, policy: AttentionSchedulePolicy): MultiHeadAttention<FP32, Float> {
        val hd = dim / nHeads
        val m = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = nHeads, nKVHeads = nKVHeads, causal = true, kvCache = cache, slidingWindow = slidingWindow, name = "attn",
        )
        m.params[0].value = weights(nHeads * hd, dim, 1)
        m.params[1].value = weights(nKVHeads * hd, dim, 2)
        m.params[2].value = weights(nKVHeads * hd, dim, 3)
        m.params[3].value = weights(dim, nHeads * hd, 4)
        m.schedulePolicy = policy
        m.useFusedPaths = fused
        return m
    }

    private fun input(seq: Int, seed: Int): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(seq, dim), FP32::class, FloatArray(seq * dim) { i -> ((i * 7 + seed * 13) % 17 - 8) / 8f })

    /** A short prefill, decode steps across the wrap, two evicting chunks (one longer than the ring), more decode steps. */
    private val steps = listOf(4, 1, 1, 1, 1, 1, 3, 1, 1, 11, 1, 1, 1)

    private fun run(cache: KVCache<FP32, Float>, fused: Boolean, policy: AttentionSchedulePolicy = AttentionSchedulePolicy.Sequential): FloatArray {
        val m = mha(cache, attnWindow, fused, policy)
        val out = ArrayList<Float>()
        steps.forEachIndexed { i, len -> out += m.forward(input(len, i), ctx).data.copyToFloatArray().toList() }
        return out.toFloatArray()
    }

    private fun full() = PositionalKVCache<FP32, Float>(64, nKVHeads, dim / nHeads)
    private fun ring() = PositionalKVCache<FP32, Float>(64, nKVHeads, dim / nHeads, window = attnWindow)

    @Test
    fun fusedAttentionOverTheRingIsBitIdenticalToTheFullHistory() {
        val expected = run(full(), fused = true)
        assertContentEquals(expected, run(ring(), fused = true))
        assertContentEquals(expected, run(ring(), fused = true, policy = AttentionSchedulePolicy.PerHead(minSeqKV = 1)), "per-head schedule")
    }

    @Test
    fun generalSdpaPathOverTheRingMatchesTheFullHistory() {
        val expected = run(full(), fused = false)
        val actual = run(ring(), fused = false)
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) assertTrue(abs(expected[i] - actual[i]) <= 1e-5f, "element $i: ${expected[i]} vs ${actual[i]}")
    }

    @Test
    fun aLayerNeedsAWindowThatFitsTheRing() {
        val noWindow = mha(ring(), slidingWindow = null, fused = true, policy = AttentionSchedulePolicy.Sequential)
        assertFailsWith<IllegalArgumentException> { noWindow.forward(input(1, 0), ctx) }
        val tooWide = mha(ring(), slidingWindow = attnWindow + 1, fused = true, policy = AttentionSchedulePolicy.Sequential)
        assertFailsWith<IllegalArgumentException> { tooWide.forward(input(1, 0), ctx) }
        val narrower = mha(ring(), slidingWindow = attnWindow - 2, fused = true, policy = AttentionSchedulePolicy.Sequential)
        narrower.forward(input(1, 0), ctx)
    }
}
