package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class LayerStateTest {
    private val ctx = CpuExecutionContext()
    private val heads = 2
    private val headDim = 3

    private fun rows(n: Int, seed: Int): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(heads, n, headDim), FP32::class, FloatArray(heads * n * headDim) { seed * 1000f + it })

    private fun KVCache<FP32, Float>.add(n: Int, seed: Int): List<Float> {
        val (k, v) = update(rows(n, seed), rows(n, seed + 500), ctx)
        return k.data.copyToFloatArray().toList() + v.data.copyToFloatArray().toList()
    }

    private val caches: Map<String, () -> KVCache<FP32, Float>> = mapOf(
        "append" to { AppendKVCache(16, heads, headDim) },
        "positional" to { PositionalKVCache(16, heads, headDim) },
        "ring" to { PositionalKVCache(16, heads, headDim, "ring", window = 4) },
    )

    @Test
    fun aRestoredKVCacheContinuesAsBefore() {
        for ((name, create) in caches) for (prefix in listOf(0, 3, 4, 6)) {
            val cache = create()
            if (prefix > 0) cache.add(prefix, 1)
            val saved = cache.snapshot()
            val expected = listOf(cache.add(1, 2), cache.add(2, 3))
            // Restored twice, over the history written since, and into another cache.
            for (target in listOf(cache, cache, create())) {
                target.restore(saved)
                assertEquals(prefix, target.position, "$name prefix=$prefix")
                assertEquals(expected, listOf(target.add(1, 2), target.add(2, 3)), "$name prefix=$prefix")
            }
        }
    }

    @Test
    fun aSnapshotOfAnotherShapeIsRefused() {
        val ring = caches.getValue("ring")().also { it.add(6, 1) }.snapshot()
        val append = caches.getValue("append")().also { it.add(6, 1) }.snapshot()
        assertFailsWith<IllegalArgumentException> { PositionalKVCache<FP32, Float>(16, heads, headDim).restore(ring) }
        assertFailsWith<IllegalArgumentException> { PositionalKVCache<FP32, Float>(16, heads, headDim).restore(append) }
        assertFailsWith<IllegalArgumentException> { AppendKVCache<FP32, Float>(16, heads, headDim + 1).restore(append) }
        assertFailsWith<IllegalArgumentException> { AppendKVCache<FP32, Float>(5, heads, headDim).restore(append) }
    }

    @Test
    fun otherKVCachesSayThatTheyCannot() {
        val error = assertFailsWith<UnsupportedOperationException> {
            SlidingWindowKVCache<FP32, Float>(16, heads, headDim, window = 4, name = "blk.3.kv").snapshot()
        }
        assertTrue("blk.3.kv" in error.message!!, error.message)
    }

    @Test
    fun recurrentStateIsCopied() {
        val state = RecurrentState<FP32, Float>(convSteps = 3, convChannels = 4, heads = 2, keyDim = 5, valueDim = 5)
        state.convHistory.fill(1f)
        state.memory.fill(2f)
        val saved = state.snapshot()
        state.reset()
        assertTrue(state.convHistory.all { it == 0f } && state.memory.all { it == 0f })
        state.restore(saved)
        assertContentEquals(FloatArray(12) { 1f }, state.convHistory)
        assertContentEquals(FloatArray(50) { 2f }, state.memory)
        state.memory.fill(9f)
        state.restore(saved)
        assertEquals(2f, state.memory[0], "a snapshot must not follow the state")
        assertFailsWith<IllegalArgumentException> { RecurrentState<FP32, Float>(3, 4, 2, 5, 6).restore(saved) }
    }
}
