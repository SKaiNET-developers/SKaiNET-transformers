package sk.ainet.lang.nn.dsl.decoder

import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.nn.transformer.MultiHeadAttention
import sk.ainet.lang.nn.transformer.RecurrentState
import sk.ainet.lang.nn.transformer.RoPEMode
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** A decoder with two kinds of layers, and the runtime carrying both kinds of state. */
class HybridDecoderTest {
    private val ctx = CpuExecutionContext()

    private data class Meta(
        override val embeddingLength: Int = 16,
        override val contextLength: Int = 64,
        override val blockCount: Int = 4,
        override val headCount: Int = 2,
        override val kvHeadCount: Int = 1,
        override val feedForwardLength: Int = 24,
        /** The rotated part, as in a Qwen 3.5 file; not the head size. */
        override val ropeDimensionCount: Int? = 4,
        override val vocabSize: Int = 32,
        override val ropeFreqBase: Float = 10_000f,
        override val rmsNormEps: Float = 1e-6f,
        override val bosTokenId: Int = 1,
        override val eosTokenId: Int = 2,
    ) : DecoderModelMetadata

    /** The smallest recurrent layer: a running sum with decay, one token at a time. */
    private class RunningSum(private val dim: Int) : Module<FP32, Float>() {
        override val name: String = "sum"
        private val state = RecurrentState<FP32, Float>(convSteps = 1, convChannels = dim, heads = 1, keyDim = 1, valueDim = dim)
        override val modules: List<Module<FP32, Float>> = listOf(state)

        override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
            val x = input.data.copyToFloatArray()
            val out = FloatArray(x.size)
            for (row in 0 until x.size / dim) for (d in 0 until dim) {
                val i = row * dim + d
                state.memory[d] = 0.8f * state.memory[d] + x[i] + 0.5f * state.convHistory[d]
                state.convHistory[d] = x[i]
                out[i] = state.memory[d]
            }
            return ctx.fromFloatArray(input.shape, input.dtype, out)
        }
    }

    private val kinds = List(4) { if (it % 4 == 3) DecoderLayerKind.ATTENTION else DecoderLayerKind.LINEAR_ATTENTION }

    private fun model(cache: DecoderKVCacheKind = DecoderKVCacheKind.APPEND): Module<FP32, Float> {
        val model = decoderTransformerNetwork<FP32, Float>(
            Meta(), headDim = 16, qkNorm = true, ropeMode = RoPEMode.SPLIT_HALF_CONTIGUOUS, partialRotaryFactor = 0.25f,
            attnOutputGate = true, layerKinds = kinds, linearAttention = { modules += RunningSum(16) }, kvCacheKind = cache,
        )
        val random = Random(7)
        fun fill(module: Module<FP32, Float>) {
            @Suppress("UNCHECKED_CAST")
            (module as? ModuleParameters<FP32, Float>)?.params?.forEach { p ->
                val shape = p.value.shape
                p.value = ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { (random.nextFloat() - 0.5f) * 0.4f })
            }
            module.modules.forEach(::fill)
        }
        fill(model)
        return model
    }

    private fun runtime(model: Module<FP32, Float>, mode: OptimizedLLMMode = OptimizedLLMMode.DIRECT) =
        OptimizedLLMRuntime(model, ctx, mode, FP32::class)

    private fun OptimizedLLMRuntime<FP32>.logits(vararg tokens: Int): List<List<Float>> =
        tokens.map { forward(it).data.copyToFloatArray().toList() }

    @Test
    fun layersFollowTheirKind() {
        val blocks = model().modules.filter { it.name.startsWith("blk.") }
        assertEquals(4, blocks.size)
        blocks.forEachIndexed { i, block ->
            assertEquals(kinds[i] == DecoderLayerKind.ATTENTION, block.modules.any { it is MultiHeadAttention<*, *> }, block.name)
        }
        val attention = blocks[3].modules.filterIsInstance<MultiHeadAttention<FP32, Float>>().single()
        assertEquals(16, attention.headDim)
        assertEquals(4, attention.rope!!.rotaryDim)
        assertEquals(Shape(64, 16), attention.params[0].value.shape)
    }

    @Test
    fun aResetRuntimeStartsOver() {
        for (cache in DecoderKVCacheKind.entries) {
            val runtime = runtime(model(cache))
            val first = runtime.logits(3, 7, 1, 5)
            assertFalse(first[0] == runtime.logits(3)[0], "the state must matter, or this test shows nothing")
            runtime.reset()
            assertEquals(first, runtime.logits(3, 7, 1, 5), "$cache")
        }
    }

    @Test
    fun aRestoredRuntimeContinuesAsBefore() {
        for (cache in DecoderKVCacheKind.entries) for (mode in listOf(OptimizedLLMMode.DIRECT, OptimizedLLMMode.HYBRID)) {
            val runtime = runtime(model(cache), mode)
            if (mode == OptimizedLLMMode.HYBRID) runtime.compile()
            runtime.logits(3, 7, 1)
            val saved = runtime.snapshot()
            val expected = runtime.logits(5, 9, 2)
            runtime.logits(8, 8)
            runtime.restore(saved)
            assertEquals(3, runtime.position)
            assertEquals(expected, runtime.logits(5, 9, 2), "$cache $mode, same runtime")
            val other = runtime(model(cache))
            other.restore(saved)
            assertEquals(expected, other.logits(5, 9, 2), "$cache $mode, another runtime")
        }
    }

    @Test
    fun aBatchedCallLeavesTheSameStateAsSingleSteps() {
        val runtime = runtime(model())
        val steps = runtime.logits(3, 7, 1, 5, 9).takeLast(2)
        runtime.reset()
        val last = runtime.forwardBatched(intArrayOf(3, 7, 1, 5)).data.copyToFloatArray()
        val next = runtime.logits(9).single()
        for (i in last.indices) {
            assertEquals(steps[0][i], last[i], 1e-5f)
            assertEquals(steps[1][i], next[i], 1e-5f)
        }
    }

    @Test
    fun compiledModeRefusesRecurrentLayers() {
        val error = assertFailsWith<IllegalArgumentException> { runtime(model(), OptimizedLLMMode.OPTIMIZED) }
        assertTrue("recurrent" in error.message!!)
        assertFailsWith<IllegalArgumentException> { runtime(model()).compile() }
    }

    @Test
    fun theOverloadWithAHeadSizeBuildsTheSameModelAsTheOneWithout() {
        val meta = Meta(ropeDimensionCount = 8)
        fun parameters(module: Module<*, *>): List<String> =
            (module as? ModuleParameters<*, *>)?.params.orEmpty().map { "${it.name} ${it.value.shape}" } + module.modules.flatMap(::parameters)
        assertContentEquals(
            parameters(decoderTransformerNetwork<FP32, Float>(meta, qkNorm = true)),
            parameters(decoderTransformerNetwork<FP32, Float>(meta, headDim = 8, qkNorm = true)),
        )
    }

    @Test
    fun aRecurrentLayerNeedsItsBuilder() {
        assertFailsWith<IllegalArgumentException> { decoderTransformerNetwork<FP32, Float>(Meta(), headDim = 16, layerKinds = kinds) }
        assertFailsWith<IllegalArgumentException> {
            decoderTransformerNetwork<FP32, Float>(Meta(), headDim = 16, layerKinds = kinds.take(2), linearAttention = {})
        }
    }
}
