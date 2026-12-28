package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** The choice between the host kernels and the backend's attention op, and the helpers around it (#597). */
class AttentionPathTest {
    private val dim = 16
    private val heads = 4
    private val kvHeads = 2
    private val headDim = dim / heads
    private val cpu = CpuExecutionContext()

    /** Ops that count the attention calls they get; with [backend] they ask for them. */
    private open class CountingOps(base: TensorOps) : TensorOps by base {
        var attentionCalls = 0
        private val delegate = base
        override fun <T : DType, V> scaledDotProductAttention(
            query: Tensor<T, V>, key: Tensor<T, V>, value: Tensor<T, V>, mask: Tensor<T, V>?,
            scale: Float, causal: Boolean, keyLengths: Tensor<DType, *>?, window: Int, rightContext: Int,
        ): Tensor<T, V> {
            attentionCalls++
            return delegate.scaledDotProductAttention(query, key, value, mask, scale, causal, keyLengths, window, rightContext)
        }
    }

    private class BackendOps(base: TensorOps) : CountingOps(base), BackendAttentionOps

    private class WithOps(base: ExecutionContext, override val ops: TensorOps) : ExecutionContext by base

    private fun attention(seed: Int = 7): MultiHeadAttention<FP32, Float> {
        val attention = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = heads, nKVHeads = kvHeads, kvCache = AppendKVCache(32, kvHeads, headDim),
        )
        val random = Random(seed)
        for (p in attention.params) {
            p.value = cpu.fromFloatArray(p.value.shape, FP32::class, FloatArray(p.value.shape.volume) { random.nextFloat() - 0.5f })
        }
        return attention
    }

    private fun decode(attention: MultiHeadAttention<FP32, Float>, ctx: ExecutionContext, steps: Int = 5): FloatArray {
        val random = Random(11)
        return (0 until steps).flatMap {
            val row = FloatArray(dim) { random.nextFloat() - 0.5f }
            attention.forward(ctx.fromFloatArray(Shape(1, dim), FP32::class, row), ctx).data.copyToFloatArray().toList()
        }.toFloatArray()
    }

    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String) {
        assertEquals(expected.size, actual.size, what)
        for (i in expected.indices) assertEquals(expected[i], actual[i], 1e-5f, "$what, element $i")
    }

    @Test
    fun byDefaultPlainOpsGetTheHostKernels() {
        val ops = CountingOps(cpu.ops)
        val attention = attention()
        assertEquals(AttentionPath.AUTO, attention.attentionPath)
        decode(attention, WithOps(cpu, ops))
        assertEquals(0, ops.attentionCalls)
    }

    @Test
    fun byDefaultBackendAttentionOpsGetTheirOwnOp() {
        val ops = BackendOps(cpu.ops)
        val out = decode(attention(), WithOps(cpu, ops))
        assertEquals(5, ops.attentionCalls)
        assertClose(decode(attention(), cpu), out, "backend op against host kernels")
    }

    @Test
    fun theLayerSettingWinsOverTheOps() {
        val plain = CountingOps(cpu.ops)
        decode(attention().also { it.attentionPath = AttentionPath.BACKEND_OP }, WithOps(cpu, plain))
        assertEquals(5, plain.attentionCalls)

        val backend = BackendOps(cpu.ops)
        decode(attention().also { it.attentionPath = AttentionPath.HOST_KERNEL }, WithOps(cpu, backend))
        assertEquals(0, backend.attentionCalls)
    }

    @Test
    fun thePathAndTheCachesAreSetOnAWholeTree() {
        val a = attention(1)
        val b = attention(2)
        val block = object : sk.ainet.lang.nn.Module<FP32, Float>() {
            override val name = "pair"
            override val modules = listOf<sk.ainet.lang.nn.Module<FP32, Float>>(a, b)
            override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext) = b.forward(a.forward(input, ctx), ctx)
        }
        assertEquals(2, block.setAttentionPath(AttentionPath.BACKEND_OP))
        assertEquals(AttentionPath.BACKEND_OP, a.attentionPath)
        assertEquals(AttentionPath.BACKEND_OP, b.attentionPath)

        val made = ArrayList<KVCache<FP32, Float>>()
        val replaced = block.replaceKVCaches { old ->
            PositionalKVCache<FP32, Float>(old.maxSeqLen, old.nKVHeads, old.headDim).also { made += it }
        }
        assertEquals(2, replaced)
        assertSame(made[0], a.kvCache)
        assertSame(made[1], b.kvCache)
        assertEquals(32, made[0].maxSeqLen)
        // The new caches are in use.
        decode(a, cpu, steps = 3)
        assertEquals(3, made[0].position)
    }

    @Test
    fun aCacheCanBeMadeFromItsLayer() {
        val windowed = MultiHeadAttention<FP32, Float>(
            dim = dim, nHeads = heads, nKVHeads = kvHeads, slidingWindow = 4, kvCache = AppendKVCache(32, kvHeads, headDim),
        )
        val plain = attention()
        val block = object : sk.ainet.lang.nn.Module<FP32, Float>() {
            override val name = "pair"
            override val modules = listOf<sk.ainet.lang.nn.Module<FP32, Float>>(windowed, plain)
            override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext) = input
        }
        val replaced = block.replaceKVCaches { layer, old ->
            PositionalKVCache(old.maxSeqLen, old.nKVHeads, old.headDim, window = layer.slidingWindow)
        }
        assertEquals(2, replaced)
        assertEquals(4, (windowed.kvCache as PositionalKVCache).window)
        assertEquals(null, (plain.kvCache as PositionalKVCache).window)
    }

    /** Data that is not a heap float array, as a backend with its own storage hands over. */
    private class Foreign(val inner: TensorData<FP32, Float>) : TensorData<FP32, Float> by inner

    @Test
    fun anAppendCacheAppendsAStepOnceWhenItsTensorsAreNotHeapArrays() {
        val cache = AppendKVCache<FP32, Float>(8, kvHeads, headDim)
        fun step(): Tensor<FP32, Float> {
            val heap = cpu.fromFloatArray<FP32, Float>(Shape(kvHeads, 1, headDim), FP32::class, FloatArray(kvHeads * headDim) { it.toFloat() })
            return cpu.fromData(Foreign(heap.data), FP32::class)
        }
        // No forward scope: the cache keeps the tensors as they are.
        val view = cache.updateInPlace(step(), step(), cpu)
        assertNotNull(view, "a view over the appended step")
        assertEquals(1, cache.position)
        assertEquals(1, view.length)
        assertTrue(cache.updateInPlace(step(), step(), cpu) != null)
        assertEquals(2, cache.position)
    }
}

/** Interleaved RoPE under [BackendAttentionOps]: tensor ops, and the values of the array rotation. */
class InterleavedRoPEBackendOpsTest {
    private val cpu = CpuExecutionContext()

    /** Ops that are marked as a backend's and count what the op-based rotation needs. */
    private class MarkedOps(private val base: TensorOps) : TensorOps by base, BackendAttentionOps {
        var concats = 0
        override fun <T : DType, V> concat(tensors: List<Tensor<T, V>>, dim: Int): Tensor<T, V> {
            concats++
            return base.concat(tensors, dim)
        }
    }

    private class WithOps(base: ExecutionContext, override val ops: TensorOps) : ExecutionContext by base

    @Test
    fun theOpRotationEqualsTheArrayRotation() {
        for (partial in listOf(1.0f, 0.5f)) for (position in listOf(0, 7)) {
            val rope = RoPE<FP32, Float>(headDim = 16, maxSeqLen = 32, mode = RoPEMode.INTERLEAVED, partialRotaryFactor = partial)
            val x = FloatArray(4 * 3 * 16) { kotlin.math.sin(it * 0.37f) }
            val onArrays = rope.forward(cpu.fromFloatArray(Shape(4, 3, 16), FP32::class, x), position, cpu).data.copyToFloatArray()

            val ops = MarkedOps(cpu.ops)
            val ctx = WithOps(cpu, ops)
            val withOps = rope.forward(ctx.fromFloatArray(Shape(4, 3, 16), FP32::class, x), position, ctx).data.copyToFloatArray()
            assertTrue(ops.concats > 0, "the op-based rotation ran")
            assertEquals(onArrays.size, withOps.size)
            for (i in onArrays.indices) assertEquals(onArrays[i], withOps[i], 1e-6f, "partial=$partial position=$position element $i")
        }
    }
}
