package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.forwardScope
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.ResidentTensorOps
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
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
 * [ResidentKVCache]: the history sits in tensors the backend keeps between steps, and attention
 * reads from it what it reads from a cache that keeps the history on the host.
 */
class ResidentKVCacheTest {
    private val ctx = CpuExecutionContext(schedule = Schedule.Sequential)
    private val nKV = 2
    private val headDim = 4

    /** `[nKV, len, headDim]` rows whose values identify (seed, head, row, element). */
    private fun kv(len: Int, seed: Int, on: ExecutionContext = ctx): Tensor<FP32, Float> =
        on.fromFloatArray(Shape(nKV, len, headDim), FP32::class, FloatArray(nKV * len * headDim) { seed * 1000f + it })

    /** The newest [keep] positions of a `[nKV, seq, headDim]` tensor. */
    private fun newest(t: Tensor<FP32, Float>, keep: Int): FloatArray {
        val seq = t.shape[1]
        val data = t.data.copyToFloatArray()
        val out = ArrayList<Float>()
        for (g in 0 until nKV) for (s in seq - keep until seq) for (d in 0 until headDim) out += data[(g * seq + s) * headDim + d]
        return out.toFloatArray()
    }

    /** Ops that count what a cache asks of the resident tensors. */
    private class CountingOps(base: TensorOps, private val resident: ResidentTensorOps) : TensorOps by base, ResidentTensorOps by resident {
        var allocated = 0
        var released = 0
        val evaluated = ArrayList<Int>()

        override fun <T : DType, V> allocateResident(shape: Shape, dtype: KClass<T>): Tensor<T, V> {
            allocated++
            return resident.allocateResident(shape, dtype)
        }

        override fun release(tensor: Tensor<*, *>) {
            released++
            resident.release(tensor)
        }

        override fun evaluate(tensors: List<Tensor<*, *>>) {
            evaluated += tensors.size
            resident.evaluate(tensors)
        }
    }

    private class WithOps(base: ExecutionContext, override val ops: TensorOps) : ExecutionContext by base

    private fun counting(): Pair<ExecutionContext, CountingOps> {
        val ops = CountingOps(ctx.ops, assertIs<ResidentTensorOps>(ctx.ops))
        return WithOps(ctx, ops) to ops
    }

    // Single steps, chunks, and enough positions to grow the buffers three times from 2.
    private val writes = listOf(1, 1, 3, 1, 4, 1, 1, 2)

    @Test
    fun returnsTheHistoryAnAppendCacheReturns() {
        val reference = AppendKVCache<FP32, Float>(32, nKV, headDim)
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        writes.forEachIndexed { step, len ->
            val (expectK, expectV) = reference.update(kv(len, step), kv(len, step + 100), ctx)
            val (k, v) = cache.update(kv(len, step), kv(len, step + 100), ctx)
            assertEquals(reference.position, cache.position, "step $step")
            assertEquals(expectK.shape, k.shape, "step $step")
            assertContentEquals(expectK.data.copyToFloatArray(), k.data.copyToFloatArray(), "step $step keys")
            assertContentEquals(expectV.data.copyToFloatArray(), v.data.copyToFloatArray(), "step $step values")
        }
        assertEquals(16, cache.capacity)
    }

    @Test
    fun withAWindowReturnsOnlyWhatTheStepCanReach() {
        val window = 4
        val reference = AppendKVCache<FP32, Float>(32, nKV, headDim)
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, window = window, initialCapacity = 2)
        writes.forEachIndexed { step, len ->
            val (fullK, fullV) = reference.update(kv(len, step), kv(len, step + 100), ctx)
            val (k, v) = cache.update(kv(len, step), kv(len, step + 100), ctx)
            val expectRows = minOf(reference.position, window - 1 + len)
            assertEquals(Shape(nKV, expectRows, headDim), k.shape, "step $step (len=$len)")
            assertContentEquals(newest(fullK, expectRows), k.data.copyToFloatArray(), "step $step keys")
            assertContentEquals(newest(fullV, expectRows), v.data.copyToFloatArray(), "step $step values")
            assertEquals(reference.position, cache.position, "step $step: position stays absolute")
        }
    }

    @Test
    fun theBuffersGrowByDoublingUpToMaxSeqLen() {
        val (on, ops) = counting()
        val cache = ResidentKVCache<FP32, Float>(10, nKV, headDim, initialCapacity = 4)
        assertEquals(0, cache.capacity)
        repeat(4) { cache.update(kv(1, it, on), kv(1, it, on), on) }
        assertEquals(4, cache.capacity)
        assertEquals(2, ops.allocated)
        cache.update(kv(1, 4, on), kv(1, 4, on), on)
        assertEquals(8, cache.capacity)
        assertEquals(4, ops.allocated)
        assertEquals(2, ops.released, "the buffers it grew out of go back to the backend")
        repeat(5) { cache.update(kv(1, 5 + it, on), kv(1, 5 + it, on), on) }
        assertEquals(10, cache.capacity)
        assertFailsWith<IllegalArgumentException> { cache.update(kv(1, 99, on), kv(1, 99, on), on) }
    }

    @Test
    fun resetKeepsTheBuffersAndCloseGivesThemBack() {
        val (on, ops) = counting()
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 8)
        cache.update(kv(5, 1, on), kv(5, 2, on), on)
        cache.reset()
        assertEquals(0, cache.position)
        val (k, v) = cache.update(kv(1, 3, on), kv(1, 4, on), on)
        assertContentEquals(kv(1, 3).data.copyToFloatArray(), k.data.copyToFloatArray())
        assertContentEquals(kv(1, 4).data.copyToFloatArray(), v.data.copyToFloatArray())
        assertEquals(2, ops.allocated, "a new sequence uses the buffers of the last one")
        assertEquals(0, ops.released)

        cache.close()
        assertEquals(2, ops.released)
        assertEquals(0, cache.capacity)
        cache.update(kv(1, 5, on), kv(1, 6, on), on)
        assertEquals(4, ops.allocated)
        assertEquals(1, cache.position)
    }

    @Test
    fun theHistorySurvivesTheEndOfAStep() {
        val reference = AppendKVCache<FP32, Float>(32, nKV, headDim)
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        ctx.forwardScope(slabFloats = 4096) { scoped, scope ->
            repeat(6) { step ->
                val (expectK, _) = reference.update(kv(1, step), kv(1, step + 100), ctx)
                val (k, _) = cache.update(kv(1, step, scoped), kv(1, step + 100, scoped), scoped)
                assertContentEquals(expectK.data.copyToFloatArray(), k.data.copyToFloatArray(), "step $step")
                scope.reset()
            }
        }
    }

    @Test
    fun aBackendWithoutResidentTensorsIsRefusedWithAMessage() {
        val plain = WithOps(ctx, object : TensorOps by ctx.ops {})
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim)
        val failure = assertFailsWith<IllegalStateException> { cache.update(kv(1, 1), kv(1, 1), plain) }
        assertTrue("ResidentTensorOps" in failure.message.orEmpty(), failure.message)
        assertFailsWith<IllegalArgumentException> { ResidentKVCache<FP32, Float>(32, nKV, headDim, window = 0) }
        assertFailsWith<IllegalArgumentException> { cache.update(kv(1, 1), ctx.fromFloatArray(Shape(nKV, 2, headDim), FP32::class, FloatArray(nKV * 2 * headDim)), ctx) }
    }

    // ---- Snapshot and restore ----

    @Test
    fun aSnapshotIsIndependentAndRestoresAnyNumberOfTimes() {
        val (on, ops) = counting()
        val reference = AppendKVCache<FP32, Float>(32, nKV, headDim)
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        fun step(seed: Int, len: Int = 1): Pair<FloatArray, FloatArray> {
            val (expectK, expectV) = reference.update(kv(len, seed), kv(len, seed + 100), ctx)
            val (k, v) = cache.update(kv(len, seed, on), kv(len, seed + 100, on), on)
            assertContentEquals(expectK.data.copyToFloatArray(), k.data.copyToFloatArray(), "seed $seed keys")
            assertContentEquals(expectV.data.copyToFloatArray(), v.data.copyToFloatArray(), "seed $seed values")
            return k.data.copyToFloatArray() to v.data.copyToFloatArray()
        }
        step(1, 3)
        val saved = cache.snapshot()
        val savedReference = reference.snapshot()
        val first = (10 until 16).map { step(it) }  // grows the buffers past the snapshot
        val allocatedBeforeRestore = ops.allocated

        repeat(2) { round ->
            cache.restore(saved)
            reference.restore(savedReference)
            assertEquals(3, cache.position, "round $round")
            val again = (10 until 16).map { step(it) }
            first.zip(again).forEachIndexed { i, (a, b) ->
                assertContentEquals(a.first, b.first, "round $round step $i keys")
                assertContentEquals(a.second, b.second, "round $round step $i values")
            }
        }
        assertEquals(allocatedBeforeRestore, ops.allocated, "a restore into buffers that are large enough allocates nothing")

        val released = ops.released
        (saved as AutoCloseable).close()
        saved.close()
        assertEquals(released + 2, ops.released, "close gives the two tensors of the snapshot back, once")
        assertFailsWith<IllegalStateException> { cache.restore(saved) }
    }

    @Test
    fun aSnapshotRestoresIntoAnotherCacheOfTheSameShape() {
        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        cache.update(kv(5, 1), kv(5, 2), ctx)
        val saved = cache.snapshot()

        val other = ResidentKVCache<FP32, Float>(32, nKV, headDim, window = 4, initialCapacity = 2)
        other.restore(saved)
        assertEquals(5, other.position)
        val (expectK, expectV) = cache.update(kv(1, 3), kv(1, 4), ctx)
        val (k, v) = other.update(kv(1, 3), kv(1, 4), ctx)
        assertContentEquals(newest(expectK, 4), k.data.copyToFloatArray(), "the window of the restoring cache applies")
        assertContentEquals(newest(expectV, 4), v.data.copyToFloatArray())

        val empty = ResidentKVCache<FP32, Float>(32, nKV, headDim).snapshot()
        other.restore(empty)
        assertEquals(0, other.position)

        assertFailsWith<IllegalArgumentException> { ResidentKVCache<FP32, Float>(32, nKV, headDim + 1).restore(saved) }
        assertFailsWith<IllegalArgumentException> { ResidentKVCache<FP32, Float>(4, nKV, headDim).restore(saved) }
        assertFailsWith<IllegalArgumentException> { cache.restore(AppendKVCache<FP32, Float>(32, nKV, headDim).snapshot()) }
        assertFailsWith<IllegalArgumentException> { AppendKVCache<FP32, Float>(32, nKV, headDim).restore(saved) }
    }

    /** A backend of its own: another class of ops over the same storage. */
    private class ForeignOps(base: TensorOps, resident: ResidentTensorOps) : TensorOps by base, ResidentTensorOps by resident

    // Every runtime computes through its own ops object: its step scope rebuilds the context.
    @Test
    fun aSnapshotContinuesThroughAnotherOpsObjectOfTheSameBackend() {
        val second = CpuExecutionContext(schedule = Schedule.Sequential)
        assertTrue(second.ops !== ctx.ops)

        val cache = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        cache.update(kv(5, 1), kv(5, 2), ctx)
        val saved = cache.snapshot()
        val (expectK, expectV) = cache.update(kv(1, 3), kv(1, 4), ctx)

        // A cache that was never used, and one that already ran a sequence through the other object.
        val fresh = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        val used = ResidentKVCache<FP32, Float>(32, nKV, headDim, initialCapacity = 2)
        used.update(kv(3, 7, second), kv(3, 8, second), second)
        for ((what, other) in listOf("fresh" to fresh, "used" to used)) {
            other.restore(saved)
            assertEquals(5, other.position, what)
            val (k, v) = other.update(kv(1, 3, second), kv(1, 4, second), second)
            assertContentEquals(expectK.data.copyToFloatArray(), k.data.copyToFloatArray(), "$what: keys")
            assertContentEquals(expectV.data.copyToFloatArray(), v.data.copyToFloatArray(), "$what: values")
        }
        // The cache that took the snapshot goes on through the second object as well.
        cache.update(kv(1, 5, second), kv(1, 6, second), second)
        assertEquals(7, cache.position)

        // Ops of another class are another backend, as before.
        val foreign = WithOps(ctx, ForeignOps(ctx.ops, assertIs<ResidentTensorOps>(ctx.ops)))
        assertFailsWith<IllegalStateException> { fresh.update(kv(1, 9), kv(1, 9), foreign) }
        val elsewhere = ResidentKVCache<FP32, Float>(32, nKV, headDim)
        elsewhere.update(kv(2, 9), kv(2, 9), foreign)
        assertFailsWith<IllegalArgumentException> { elsewhere.restore(saved) }
        (saved as AutoCloseable).close()
    }

    // ---- In an attention layer ----

    private val dim = 16
    private val heads = 4

    private fun attention(seed: Int, slidingWindow: Int? = null, cache: KVCache<FP32, Float> = AppendKVCache(32, nKV, dim / heads)): MultiHeadAttention<FP32, Float> {
        val attention = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = heads, nKVHeads = nKV, kvCache = cache, slidingWindow = slidingWindow,
        )
        val random = Random(seed)
        for (p in attention.params) {
            p.value = ctx.fromFloatArray(p.value.shape, FP32::class, FloatArray(p.value.shape.volume) { random.nextFloat() - 0.5f })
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

    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String) {
        assertEquals(expected.size, actual.size, what)
        for (i in expected.indices) assertEquals(expected[i], actual[i], 1e-5f, "$what, element $i")
    }

    @Test
    fun attentionOverResidentCachesMatchesAttentionOverHostCaches() {
        for (path in listOf(AttentionPath.HOST_KERNEL, AttentionPath.BACKEND_OP)) {
            val expected = decode(pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }, ctx)
            val model = pair(attention(1), attention(2, slidingWindow = 3)).also { it.setAttentionPath(path) }
            assertEquals(2, model.useResidentKVCaches())
            val caches = model.modules.map { assertIs<ResidentKVCache<FP32, Float>>((it as MultiHeadAttention<FP32, Float>).kvCache) }
            assertEquals(listOf(null, 3), caches.map { it.window }, "each cache takes the window of its layer")
            assertClose(expected, decode(model, ctx), "$path")
            assertEquals(listOf(9, 9), caches.map { it.position })
        }
    }

    @Test
    fun aCacheThatAnotherLayerReadsIsLeftAlone() {
        val owner = PositionalKVCache<FP32, Float>(32, nKV, dim / heads)
        val follower = OwnerReadOnlyKVCache(owner)
        val model = pair(attention(1, cache = owner), attention(2, cache = follower))
        assertEquals(0, model.useResidentKVCaches())
        assertSame(owner, (model.modules[0] as MultiHeadAttention<FP32, Float>).kvCache)
        assertSame(follower, (model.modules[1] as MultiHeadAttention<FP32, Float>).kvCache)
    }

    @Test
    fun aStepIsEvaluatedOnceForAllLayers() {
        val (on, ops) = counting()
        val model = pair(attention(1), attention(2))
        model.evaluateResidentState(on)
        assertEquals(emptyList(), ops.evaluated, "host caches have nothing to evaluate")

        model.useResidentKVCaches()
        model.evaluateResidentState(on)
        assertEquals(emptyList(), ops.evaluated, "nothing before the first step")
        decode(model, on, steps = 3)
        assertEquals(listOf(4, 4, 4), ops.evaluated, "keys and values of both layers, one call per step")
    }
}
