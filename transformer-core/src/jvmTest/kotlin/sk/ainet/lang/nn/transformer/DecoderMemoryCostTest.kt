package sk.ainet.lang.nn.transformer

import sk.ainet.lang.memory.plan.CostScope
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** [DecoderMemoryCost] prices the KV caches as they are allocated. */
class DecoderMemoryCostTest {
    private val mb = 1024L * 1024L

    private fun allocatedBytes(cache: PositionalKVCache<FP32, Float>): Long =
        (cache.keyBuf.size.toLong() + cache.valueBuf.size) * Float.SIZE_BYTES

    @Test
    fun aFullLengthLayoutIsTheSizeOfThePositionalCachesBuffers() {
        val cache = PositionalKVCache<FP32, Float>(maxSeqLen = 96, nKVHeads = 2, headDim = 8)

        assertEquals(allocatedBytes(cache), KvCacheLayout(nKVHeads = 2, headDim = 8).bytes(96))
    }

    @Test
    fun aWindowedLayoutIsTheSizeOfTheRingsBuffers() {
        val ring = PositionalKVCache<FP32, Float>(maxSeqLen = 96, nKVHeads = 2, headDim = 8, name = "ring", window = 16)

        assertEquals(allocatedBytes(ring), KvCacheLayout(nKVHeads = 2, headDim = 8, window = 16).bytes(96))
    }

    @Test
    fun aWindowThatCoversTheContextChangesNothing() {
        val layout = KvCacheLayout(nKVHeads = 2, headDim = 8, window = 128)

        assertEquals(96, layout.rows(96))
        assertEquals(KvCacheLayout(nKVHeads = 2, headDim = 8).bytes(96), layout.bytes(96))
    }

    @Test
    fun aUniformDecoderHoldsFourBytesPerCachedElement() {
        // Llama-3.2-1B: 16 layers, 8 KV heads of 64, keys and values, at 4096 positions.
        val cost = DecoderMemoryCost.uniform(
            layers = 16, heads = 32, kvHeads = 8, headDim = 64,
            embeddingLength = 2048, feedForwardLength = 8192, vocabSize = 128_256,
        )

        assertEquals(16L * 4096 * 8 * (64 + 64) * 4, cost.kvBytes(4096))
        assertEquals(256 * mb, cost.kvBytes(4096))
    }

    @Test
    fun theForwardCostIsOnePrefillChunkOfActivationsAndOneRowOfLogits() {
        val cost = DecoderMemoryCost.uniform(
            layers = 16, heads = 32, kvHeads = 8, headDim = 64,
            embeddingLength = 2048, feedForwardLength = 8192, vocabSize = 128_256, prefillChunk = 256,
        )

        val perToken = 4L * 2048 + 3L * 8192 + 32L * 4096
        assertEquals(256 * perToken * 4 + 128_256L * 4, cost.forwardBytes(4096))
        // A context shorter than the chunk is fed in one piece.
        assertEquals(100 * (4L * 2048 + 3L * 8192 + 32L * 100) * 4 + 128_256L * 4, cost.forwardBytes(100))
    }

    @Test
    fun theCostsAreOneModelScopeLineAndOneStepScopeLine() {
        val cost = DecoderMemoryCost.uniform(
            layers = 2, heads = 4, kvHeads = 2, headDim = 8, embeddingLength = 32, feedForwardLength = 64, vocabSize = 100,
        )

        val (kv, forward) = cost.costs(512)

        assertEquals("kv cache", kv.section)
        assertEquals("fp32 @ ctx 512", kv.detail)
        assertEquals(CostScope.MODEL, kv.scope)
        assertEquals(cost.kvBytes(512), kv.bytes)
        assertEquals("forward", forward.section)
        assertEquals(CostScope.STEP, forward.scope)
        assertEquals(cost.forwardBytes(512), forward.bytes)
    }

    @Test
    fun windowedLayersCostLessThanFullLengthOnesAndStopGrowingWithTheContext() {
        val full = KvCacheLayout(nKVHeads = 1, headDim = 256)
        val windowed = KvCacheLayout(nKVHeads = 1, headDim = 256, window = 512)
        fun cost(vararg caches: KvCacheLayout) = DecoderMemoryCost(
            caches.toList(), heads = 8, embeddingLength = 1536, feedForwardLength = 6144, vocabSize = 262_144,
        )

        assertTrue(cost(windowed, full).kvBytes(4096) < cost(full, full).kvBytes(4096))
        assertEquals(cost(windowed).kvBytes(2048), cost(windowed).kvBytes(4096))
        assertEquals("fp32 @ ctx 4096, 1 windowed", cost(windowed, full).costs(4096).first().detail)
    }

    @Test
    fun aDecoderOfSharedLayersOnlyHasNoCacheCost() {
        val cost = DecoderMemoryCost(emptyList(), heads = 8, embeddingLength = 64, feedForwardLength = 256, vocabSize = 10)

        assertEquals(0L, cost.kvBytes(4096))
    }
}
