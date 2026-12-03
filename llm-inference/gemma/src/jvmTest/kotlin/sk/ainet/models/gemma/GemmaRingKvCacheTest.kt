package sk.ainet.models.gemma

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.transformer.KVCache
import sk.ainet.lang.nn.transformer.KvCacheLayout
import sk.ainet.lang.nn.transformer.MultiHeadAttention
import sk.ainet.lang.nn.transformer.OwnerReadOnlyKVCache
import sk.ainet.lang.nn.transformer.PositionalKVCache
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * Sliding layers of a Gemma network keep their K/V in a ring of `slidingWindow` rows. Decoding
 * past the window must give the same logits, bit for bit, as the same network with full-history
 * caches.
 *
 * Layers: sliding (own cache), global (own), sliding (own, owner of the shared group),
 * sliding (shared follower of layer 2).
 */
class GemmaRingKvCacheTest {

    private val dim = 8
    private val ffDim = 16
    private val vocabSize = 16
    private val nHeads = 2
    private val headDim = dim / nHeads
    private val seqLen = 32
    private val window = 4
    private val layerTypes = listOf("sliding_attention", "full_attention", "sliding_attention", "sliding_attention")

    private val ctx = DirectCpuExecutionContext()

    private fun randn(shape: Shape, seed: Int): Tensor<FP32, Float> {
        val rng = kotlin.random.Random(seed)
        return ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { (rng.nextFloat() - 0.5f) * 0.6f })
    }

    private fun ones(shape: Shape): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { 1.0f })

    private val metadata = GemmaModelMetadata(
        architecture = "gemma4",
        embeddingLength = dim,
        contextLength = seqLen,
        blockCount = layerTypes.size,
        headCount = nHeads,
        kvHeadCount = nHeads,
        intermediateSize = ffDim,
        headDim = headDim,
        globalHeadDim = headDim,
        vocabSize = vocabSize,
        slidingWindow = window,
        kvSharedLayers = 1,
        layerTypes = layerTypes,
        ropeParametersFull = GemmaRopeConfig(base = 10000f),
        ropeParametersSliding = GemmaRopeConfig(base = 10000f),
        maxPositionEmbeddings = seqLen,
    )

    private fun buildModel(): Module<FP32, Float> {
        val tensors = linkedMapOf<String, Tensor<FP32, Float>>(
            GemmaTensorNames.TOKEN_EMBEDDINGS to randn(Shape(vocabSize, dim), seed = 10),
            GemmaTensorNames.OUTPUT_NORM to ones(Shape(dim)),
            GemmaTensorNames.OUTPUT_WEIGHT to randn(Shape(vocabSize, dim), seed = 11),
        )
        for (l in layerTypes.indices) {
            val s = 100 * (l + 1)
            tensors[GemmaTensorNames.inputLayernorm(l)] = ones(Shape(dim))
            tensors[GemmaTensorNames.attnQ(l)] = randn(Shape(dim, dim), s + 1)
            tensors[GemmaTensorNames.attnK(l)] = randn(Shape(dim, dim), s + 2)
            tensors[GemmaTensorNames.attnV(l)] = randn(Shape(dim, dim), s + 3)
            tensors[GemmaTensorNames.attnOut(l)] = randn(Shape(dim, dim), s + 4)
            tensors[GemmaTensorNames.postAttentionLayernorm(l)] = ones(Shape(dim))
            tensors[GemmaTensorNames.ffnGate(l)] = randn(Shape(ffDim, dim), s + 5)
            tensors[GemmaTensorNames.ffnDown(l)] = randn(Shape(dim, ffDim), s + 6)
            tensors[GemmaTensorNames.ffnUp(l)] = randn(Shape(ffDim, dim), s + 7)
        }
        return GemmaNetworkLoader.fromWeights(ctx, GemmaWeights(metadata = metadata, tensors = tensors))
    }

    private fun attentionLayers(module: Module<FP32, Float>): List<MultiHeadAttention<FP32, Float>> {
        val out = ArrayList<MultiHeadAttention<FP32, Float>>()
        fun walk(m: Module<FP32, Float>) {
            if (m is MultiHeadAttention<FP32, Float>) out += m else m.modules.forEach { walk(it) }
        }
        walk(module)
        return out
    }

    /** Replaces every ring by a full-history cache of the same shape, keeping the sharing. */
    private fun useFullHistory(model: Module<FP32, Float>) {
        val replaced = HashMap<KVCache<FP32, Float>, PositionalKVCache<FP32, Float>>()
        val layers = attentionLayers(model)
        for (mha in layers) {
            val c = mha.kvCache
            if (c is PositionalKVCache<FP32, Float> && c.window != null) {
                val full = PositionalKVCache<FP32, Float>(c.maxSeqLen, c.nKVHeads, c.headDim, c.name)
                replaced[c] = full
                mha.kvCache = full
            }
        }
        for (mha in layers) {
            val c = mha.kvCache
            if (c is OwnerReadOnlyKVCache<FP32, Float>) replaced[c.delegate]?.let { mha.kvCache = OwnerReadOnlyKVCache(it, c.name) }
        }
    }

    @Test
    fun `sliding layers own a ring of the window and global layers keep the full history`() {
        val layers = attentionLayers(buildModel())
        assertEquals(layerTypes.size, layers.size)
        val caches = layers.map { it.kvCache }
        assertEquals(window, (caches[0] as PositionalKVCache<FP32, Float>).window)
        assertNull((caches[1] as PositionalKVCache<FP32, Float>).window)
        assertEquals(window, (caches[2] as PositionalKVCache<FP32, Float>).window)
        assertSame(caches[2], (caches[3] as OwnerReadOnlyKVCache<FP32, Float>).delegate)
    }

    @Test
    fun `the planned cache layouts are the caches the network builds`() {
        val owned = attentionLayers(buildModel()).mapNotNull { it.kvCache as? PositionalKVCache<FP32, Float> }

        val built = owned.map { KvCacheLayout(it.nKVHeads, it.headDim, it.window) }
        assertEquals(built, metadata.kvCacheLayouts())
        // Two rings of 4 rows and one full cache of 32, each 2 heads of 4, keys and values, as floats.
        assertEquals((4 + 32 + 4) * 2L * headDim * 2 * 4, metadata.memoryCost().kvBytes(seqLen))
    }

    @Test
    fun `gemma-4-E2B plans 60 MiB of caches at 4096 positions`() {
        // Header of gemma-4-E2B-it: 35 layers of which the last 20 share, four sliding layers
        // (head dim 256, window 512) to one global (head dim 512), one KV head.
        val e2b = metadata.copy(
            blockCount = 35,
            kvHeadCount = 1,
            headDim = 256,
            globalHeadDim = 512,
            slidingWindow = 512,
            kvSharedLayers = 20,
            layerTypes = List(35) { if (it % 5 == 4) "full_attention" else "sliding_attention" },
        )

        val layouts = e2b.kvCacheLayouts()
        assertEquals(15, layouts.size)
        assertEquals(12, layouts.count { it.window == 512 })
        // 12 rings of 1 MiB and 3 full caches of 16 MiB; full-length caches would take 144 MiB.
        assertEquals(60L * 1024 * 1024, e2b.memoryCost().kvBytes(4096))
    }

    @Test
    fun `decoding past the window gives the same logits as full-history caches`() {
        val ring = buildModel()
        val full = buildModel().also { useFullHistory(it) }
        assertTrue(attentionLayers(full).none { (it.kvCache as? PositionalKVCache<FP32, Float>)?.window != null })

        val ringRt = OptimizedLLMRuntime(ring, ctx, OptimizedLLMMode.DIRECT, FP32::class)
        val fullRt = OptimizedLLMRuntime(full, ctx, OptimizedLLMMode.DIRECT, FP32::class)

        // A prefill longer than the window, single steps across several wraps, a chunk onto a
        // full ring, more single steps: 6 + 12 + 3 + 6 = 27 positions against a window of 4.
        val chunks = listOf(6) + List(12) { 1 } + listOf(3) + List(6) { 1 }
        var token = 0
        chunks.forEachIndexed { step, len ->
            val ids = IntArray(len) { (token++ * 5 + 3) % vocabSize }
            val a = if (len == 1) ringRt.forward(ids[0]) else ringRt.forwardBatched(ids)
            val b = if (len == 1) fullRt.forward(ids[0]) else fullRt.forwardBatched(ids)
            assertContentEquals(b.data.copyToFloatArray(), a.data.copyToFloatArray(), "step $step (len=$len)")
        }
    }
}
