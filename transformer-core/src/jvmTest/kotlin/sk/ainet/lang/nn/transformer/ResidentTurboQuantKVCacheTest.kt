package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.turboquant.RandomRotation
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantBlock
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantCodec
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantConfig
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.random.Random
import kotlin.reflect.KClass
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * [ResidentTurboQuantKVCache]: the history sits in the backend as TurboQuant codes, and attention
 * reads from it what it reads from a [TurboQuantKVCache], which keeps the codes on the host.
 */
class ResidentTurboQuantKVCacheTest {
    private val base = CpuExecutionContext(schedule = Schedule.Sequential)
    private val nKV = 2
    private val headDim = 64

    /** A backend that keeps the rows as blocks of the engine's codec. */
    private class HeapRows(
        override val groups: Int,
        override val capacity: Int,
        override val dim: Int,
        override val bits: Int,
    ) : TurboQuantRows {
        val blocks = arrayOfNulls<TurboQuantBlock>(groups * capacity)
        var released = false
        override val sizeInBytes: Long get() = groups.toLong() * capacity * ((dim * bits + 7) / 8 + 4 * ((dim + 31) / 32))
    }

    private class CodecOps(private val on: ExecutionContext) : TensorOps by on.ops, ResidentTurboQuantOps {
        val allocated = ArrayList<HeapRows>()
        var released = 0
        val evaluated = ArrayList<Int>()

        override fun allocateTurboQuantRows(groups: Int, capacity: Int, dim: Int, bits: Int): TurboQuantRows =
            HeapRows(groups, capacity, dim, bits).also { allocated += it }

        private fun live(rows: TurboQuantRows): HeapRows = (rows as HeapRows).also { check(!it.released) { "the rows were released" } }

        override fun <T : DType, V> encodeRows(target: TurboQuantRows, rows: Tensor<T, V>, start: Int, seeds: IntArray) {
            val t = live(target)
            val n = rows.shape[1]
            assertEquals(t.groups * n, seeds.size, "a seed for every row")
            val data = rows.data.copyToFloatArray()
            for (g in 0 until t.groups) for (i in 0 until n) {
                val row = data.copyOfRange((g * n + i) * t.dim, (g * n + i + 1) * t.dim)
                t.blocks[g * t.capacity + start + i] = TurboQuantCodec.encode(row, TurboQuantConfig.polarOnly(t.bits, seeds[g * n + i]))
            }
        }

        override fun <T : DType, V> decodeRows(source: TurboQuantRows, start: Int, count: Int, dtype: KClass<T>): Tensor<T, V> {
            val s = live(source)
            val out = FloatArray(s.groups * count * s.dim)
            for (g in 0 until s.groups) for (i in 0 until count) {
                TurboQuantCodec.decode(s.blocks[g * s.capacity + start + i]!!).copyInto(out, (g * count + i) * s.dim)
            }
            return on.fromFloatArray(Shape(s.groups, count, s.dim), dtype, out)
        }

        override fun copyRows(source: TurboQuantRows, target: TurboQuantRows, count: Int) {
            val s = live(source)
            val t = live(target)
            for (g in 0 until s.groups) for (i in 0 until count) t.blocks[g * t.capacity + i] = s.blocks[g * s.capacity + i]
        }

        override fun evaluateRows(rows: List<TurboQuantRows>) {
            evaluated += rows.size
        }

        override fun releaseRows(rows: TurboQuantRows) {
            live(rows).released = true
            released++
        }
    }

    private class WithOps(base: ExecutionContext, override val ops: TensorOps) : ExecutionContext by base

    private fun codec(): Pair<ExecutionContext, CodecOps> {
        val ops = CodecOps(base)
        return WithOps(base, ops) to ops
    }

    private fun rows(len: Int, seed: Int, dim: Int = headDim): FloatArray {
        val random = Random(seed)
        return FloatArray(nKV * len * dim) { random.nextFloat() * 2f - 1f }
    }

    private fun tensor(data: FloatArray, len: Int, dim: Int = headDim): Tensor<FP32, Float> =
        base.fromFloatArray(Shape(nKV, len, dim), FP32::class, data)

    /** What the engine's codec makes of `[nKV, len, dim]` rows written from position [start] on. */
    private fun throughTheCodec(data: FloatArray, start: Int, len: Int, bits: Int, seed: Int, values: Boolean, dim: Int = headDim): FloatArray {
        val out = FloatArray(data.size)
        for (h in 0 until nKV) for (i in 0 until len) {
            val rowSeed = RandomRotation.seedFor(seed, h, start + i) xor (if (values) 0x5A5A5A5A else 0)
            val row = data.copyOfRange((h * len + i) * dim, (h * len + i + 1) * dim)
            TurboQuantCodec.decode(TurboQuantCodec.encode(row, TurboQuantConfig.polarOnly(bits, rowSeed))).copyInto(out, (h * len + i) * dim)
        }
        return out
    }

    /** `[nKV, a, dim]` followed by `[nKV, b, dim]` along the positions. */
    private fun append(a: FloatArray, aLen: Int, b: FloatArray, bLen: Int, dim: Int = headDim): FloatArray {
        val out = FloatArray(a.size + b.size)
        for (h in 0 until nKV) {
            a.copyInto(out, h * (aLen + bLen) * dim, h * aLen * dim, (h + 1) * aLen * dim)
            b.copyInto(out, (h * (aLen + bLen) + aLen) * dim, h * bLen * dim, (h + 1) * bLen * dim)
        }
        return out
    }

    /** The newest [keep] positions of `[nKV, len, dim]`. */
    private fun newest(data: FloatArray, len: Int, keep: Int, dim: Int = headDim): FloatArray {
        val out = FloatArray(nKV * keep * dim)
        for (h in 0 until nKV) data.copyInto(out, h * keep * dim, (h * len + len - keep) * dim, (h + 1) * len * dim)
        return out
    }

    // Single steps, chunks, and enough positions to grow the buffers three times from 2.
    private val writes = listOf(1, 1, 3, 1, 4, 1, 1, 2)

    @Test
    fun returnsTheHistoryTheHostCacheReturns() {
        val (on, _) = codec()
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, keyBits = 8, valueBits = 4, seed = 7, initialCapacity = 2)
        val host = TurboQuantKVCache<FP32, Float>(32, nKV, headDim, TurboQuantKvPreset.SAFE_LOWBIT, seed = 7)
        var keys = FloatArray(0)
        var values = FloatArray(0)
        var held = 0
        writes.forEachIndexed { step, n ->
            val k = rows(n, seed = step)
            val v = rows(n, seed = 100 + step)
            val (fullK, fullV) = cache.update(tensor(k, n), tensor(v, n), on)
            val (hostK, hostV) = host.update(tensor(k, n), tensor(v, n), base)
            keys = append(keys, held, throughTheCodec(k, held, n, bits = 8, seed = 7, values = false), n)
            values = append(values, held, throughTheCodec(v, held, n, bits = 4, seed = 7, values = true), n)
            held += n
            assertEquals(Shape(nKV, held, headDim), fullK.shape)
            assertContentEquals(keys, fullK.data.copyToFloatArray(), "keys after step $step")
            assertContentEquals(values, fullV.data.copyToFloatArray(), "values after step $step")
            assertContentEquals(hostK.data.copyToFloatArray(), fullK.data.copyToFloatArray(), "keys of the host cache after step $step")
            assertContentEquals(hostV.data.copyToFloatArray(), fullV.data.copyToFloatArray(), "values of the host cache after step $step")
        }
        assertEquals(held, cache.position)
        assertEquals(2L * held * nKV * headDim * 4, cache.denseBytes)
    }

    @Test
    fun theDecodedRowsAreCloseToTheWrittenOnes() {
        val (on, _) = codec()
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, TurboQuantKvPreset.SAFE_LOWBIT)
        assertEquals(8 to 4, cache.keyBits to cache.valueBits)
        val k = rows(5, seed = 1)
        val (fullK, _) = cache.update(tensor(k, 5), tensor(rows(5, seed = 2), 5), on)
        val decoded = fullK.data.copyToFloatArray()
        val worst = k.indices.maxOf { abs(k[it] - decoded[it]) }
        assertTrue(worst < 0.05f, "8-bit keys differ by at most $worst")
    }

    @Test
    fun withAWindowDecodesOnlyWhatTheStepCanReach() {
        val (on, _) = codec()
        val window = 3
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 4, 4, window = window, initialCapacity = 2)
        var keys = FloatArray(0)
        var held = 0
        writes.forEachIndexed { step, n ->
            val k = rows(n, seed = step)
            val (fullK, fullV) = cache.update(tensor(k, n), tensor(k, n), on)
            keys = append(keys, held, throughTheCodec(k, held, n, bits = 4, seed = 0, values = false), n)
            held += n
            val kept = minOf(held, window - 1 + n)
            assertEquals(Shape(nKV, kept, headDim), fullK.shape, "step $step")
            assertEquals(fullK.shape, fullV.shape)
            assertContentEquals(newest(keys, held, kept), fullK.data.copyToFloatArray(), "step $step")
        }
    }

    @Test
    fun theBuffersGrowByDoublingUpToMaxSeqLen() {
        val (on, ops) = codec()
        val cache = ResidentTurboQuantKVCache<FP32, Float>(13, nKV, headDim, 4, 4, initialCapacity = 2)
        assertEquals(0, cache.capacity)
        assertEquals(0L, cache.reservedBytes)
        val capacities = ArrayList<Int>()
        repeat(13) {
            val k = rows(1, seed = it)
            cache.update(tensor(k, 1), tensor(k, 1), on)
            if (capacities.lastOrNull() != cache.capacity) capacities += cache.capacity
        }
        assertEquals(listOf(2, 4, 8, 13), capacities)
        assertEquals(8, ops.allocated.size, "keys and values, four sizes")
        assertEquals(6, ops.released, "the rows a bigger one replaced")
        assertEquals(ops.allocated.takeLast(2).sumOf { it.sizeInBytes }, cache.reservedBytes)
        assertTrue(cache.reservedBytes * 4 < 2L * 13 * nKV * headDim * 4, "4-bit rows take less than a quarter of the floats")
        val k = rows(1, seed = 99)
        assertFailsWith<IllegalArgumentException> { cache.update(tensor(k, 1), tensor(k, 1), on) }
    }

    @Test
    fun resetKeepsTheBuffersAndCloseGivesThemBack() {
        val (on, ops) = codec()
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 4, 4)
        val k = rows(3, seed = 1)
        cache.update(tensor(k, 3), tensor(k, 3), on)
        cache.reset()
        assertEquals(0, cache.position)
        val (again, _) = cache.update(tensor(k, 3), tensor(k, 3), on)
        assertEquals(Shape(nKV, 3, headDim), again.shape)
        assertEquals(2, ops.allocated.size, "reset allocates nothing")
        cache.close()
        assertEquals(2, ops.released)
        assertEquals(0, cache.capacity)
        cache.update(tensor(k, 3), tensor(k, 3), on)
        assertEquals(4, ops.allocated.size, "a closed cache allocates anew")
    }

    @Test
    fun aBackendWithoutTurboQuantRowsIsRefusedWithAMessage() {
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 4, 4)
        val k = rows(1, seed = 1)
        val failure = assertFailsWith<IllegalStateException> { cache.update(tensor(k, 1), tensor(k, 1), base) }
        assertTrue("ResidentTurboQuantOps" in failure.message!!, failure.message)
        assertFailsWith<IllegalArgumentException> { ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 5, 4) }
    }

    @Test
    fun aSnapshotIsIndependentAndRestoresAnyNumberOfTimes() {
        val (on, ops) = codec()
        val cache = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 8, 4, initialCapacity = 2)
        fun step(seed: Int): FloatArray {
            val k = rows(1, seed)
            return cache.update(tensor(k, 1), tensor(rows(1, seed + 50), 1), on).first.data.copyToFloatArray()
        }
        repeat(3) { step(it) }
        val saved = cache.snapshot()
        val first = (10 until 16).map { step(it) }  // grows the buffers past the snapshot
        repeat(2) {
            cache.restore(saved)
            assertEquals(3, cache.position)
            val again = (10 until 16).map { step(it) }
            for (i in first.indices) assertContentEquals(first[i], again[i], "step $i after restore")
        }

        val other = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 8, 4)
        other.restore(saved)
        assertEquals(3, other.position)
        val k = rows(1, seed = 10)
        assertContentEquals(first[0], other.update(tensor(k, 1), tensor(rows(1, 60), 1), on).first.data.copyToFloatArray())

        assertFailsWith<IllegalArgumentException> { ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 4, 4).restore(saved) }
        assertFailsWith<IllegalArgumentException> { ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 8, 4, seed = 1).restore(saved) }
        assertFailsWith<IllegalArgumentException> { cache.restore(AppendKVCache<FP32, Float>(32, nKV, headDim).snapshot()) }

        val released = ops.released
        (saved as AutoCloseable).close()
        saved.close()
        assertEquals(released + 2, ops.released, "close gives the two row sets of the snapshot back, once")
        assertFailsWith<IllegalStateException> { cache.restore(saved) }

        val empty = ResidentTurboQuantKVCache<FP32, Float>(32, nKV, headDim, 8, 4).snapshot()
        cache.restore(empty)
        assertEquals(0, cache.position)
    }

    // ---- In an attention layer ----

    private val dim = 128
    private val heads = 4

    private fun attention(seed: Int, slidingWindow: Int? = null, cache: KVCache<FP32, Float> = AppendKVCache(32, nKV, dim / heads)): MultiHeadAttention<FP32, Float> {
        val attention = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = heads, nKVHeads = nKV, kvCache = cache, slidingWindow = slidingWindow,
        )
        val random = Random(seed)
        for (p in attention.params) {
            p.value = base.fromFloatArray(p.value.shape, FP32::class, FloatArray(p.value.shape.volume) { (random.nextFloat() - 0.5f) * 0.2f })
        }
        return attention
    }

    private fun pair(a: MultiHeadAttention<FP32, Float>, b: MultiHeadAttention<FP32, Float>) = object : Module<FP32, Float>() {
        override val name = "pair"
        override val modules = listOf<Module<FP32, Float>>(a, b)
        override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext) = b.forward(a.forward(input, ctx), ctx)
    }

    private fun decode(model: Module<FP32, Float>, on: ExecutionContext, steps: Int = 9): FloatArray {
        val random = Random(11)
        return (0 until steps).flatMap {
            val row = FloatArray(dim) { random.nextFloat() - 0.5f }
            model.forward(on.fromFloatArray(Shape(1, dim), FP32::class, row), on).data.copyToFloatArray().toList()
                .also { model.evaluateResidentState(on) }
        }.toFloatArray()
    }

    @Test
    fun attentionOverCodesStaysCloseToAttentionOverFloats() {
        for (path in listOf(AttentionPath.HOST_KERNEL, AttentionPath.BACKEND_OP)) {
            val (on, ops) = codec()
            val expected = decode(pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }, base)
            val model = pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }
            assertEquals(2, model.useResidentTurboQuantKVCaches(TurboQuantKvPreset.SAFE_LOWBIT))
            val caches = model.modules.map { assertIs<ResidentTurboQuantKVCache<FP32, Float>>((it as MultiHeadAttention<FP32, Float>).kvCache) }
            assertEquals(listOf(null, 3), caches.map { it.window }, "each cache takes the window of its layer")
            assertEquals(listOf(8 to 4, 8 to 4), caches.map { it.keyBits to it.valueBits })
            val scale = expected.maxOf { abs(it) }
            fun worst(actual: FloatArray) = expected.indices.maxOf { abs(expected[it] - actual[it]) }
            // Values at 4 bits carry a quantization step of a seventh of the largest element of a group.
            val lowBit = worst(decode(model, on))
            assertTrue(lowBit < 0.3f * scale, "$path: off by $lowBit of $scale")
            assertTrue(lowBit > 0f, "$path: the codes are lossy, an exact match means they were not used")
            assertEquals(listOf(9, 9), caches.map { it.position })
            assertEquals(List(9) { 4 }, ops.evaluated, "$path: keys and values of both layers, one call per step")

            val eightBit = pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }
            eightBit.replaceKVCaches { layer, old ->
                ResidentTurboQuantKVCache(old.maxSeqLen, old.nKVHeads, old.headDim, keyBits = 8, valueBits = 8, window = layer.slidingWindow)
            }
            val fine = worst(decode(eightBit, on))
            assertTrue(fine < 0.02f * scale, "$path: off by $fine of $scale with 8 bits")

            // The host cache with the seeds the helper gives the layers reads the same rows.
            val onHost = pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }
            var layer = 0
            onHost.replaceKVCaches { old -> TurboQuantKVCache(old.maxSeqLen, old.nKVHeads, old.headDim, TurboQuantKvPreset.SAFE_LOWBIT, seed = layer++) }
            val hostOut = decode(onHost, base)
            val again = pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }
            again.useResidentTurboQuantKVCaches(TurboQuantKvPreset.SAFE_LOWBIT)
            val residentOut = decode(again, on)
            for (i in hostOut.indices) assertEquals(hostOut[i], residentOut[i], 1e-5f, "$path: element $i, host cache against resident cache")
        }
    }

    @Test
    fun aCacheThatAnotherLayerReadsIsLeftAlone() {
        val owner = PositionalKVCache<FP32, Float>(32, nKV, dim / heads)
        val follower = OwnerReadOnlyKVCache(owner)
        val model = pair(attention(1, cache = owner), attention(2, cache = follower))
        assertEquals(0, model.useResidentTurboQuantKVCaches())
        assertSame(owner, (model.modules[0] as MultiHeadAttention<FP32, Float>).kvCache)
        assertSame(follower, (model.modules[1] as MultiHeadAttention<FP32, Float>).kvCache)
    }
}
