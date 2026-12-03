package sk.ainet.lang.nn.transformer

import sk.ainet.lang.memory.plan.CostScope
import sk.ainet.lang.memory.plan.RuntimeCost
import sk.ainet.lang.memory.plan.RuntimeCostModel

/**
 * One KV cache that owns storage, as the memory planner prices it.
 *
 * A layer that reads another layer's cache ([SharedKVCache], [OwnerReadOnlyKVCache] and the
 * write-through variants) allocates nothing and has no layout.
 *
 * @property nKVHeads key/value heads of the layer
 * @property headDim width of one key row and of one value row
 * @property window rows a sliding-window layer keeps ([PositionalKVCache] in ring mode), or `null`
 *   for a cache that keeps every position
 */
public data class KvCacheLayout(
    val nKVHeads: Int,
    val headDim: Int,
    val window: Int? = null,
) {
    init {
        require(nKVHeads > 0) { "nKVHeads must be > 0, got $nKVHeads" }
        require(headDim > 0) { "headDim must be > 0, got $headDim" }
        require(window == null || window > 0) { "window must be > 0 when set, got $window" }
    }

    /** Positions the cache holds when it is built for [maxSeqLen] positions. */
    public fun rows(maxSeqLen: Int): Int = if (window != null && window < maxSeqLen) window else maxSeqLen

    /** Bytes of the key and the value buffer together: both are float arrays. */
    public fun bytes(maxSeqLen: Int): Long = 2L * Float.SIZE_BYTES * rows(maxSeqLen) * nKVHeads * headDim
}

/**
 * What a decoder-only transformer allocates besides its weights: the KV caches and the
 * activations of one prefill chunk.
 *
 * Pass it as `runtime` to the engine's `planInput`. The context length given to the plan must be
 * the length the caches are built with (`maxInferenceLen` of the network), which is not always
 * the trained context of the checkpoint.
 *
 * The KV cost is exact for the dense caches of this library ([AppendKVCache] at full length,
 * [PositionalKVCache]). The forward cost is an estimate.
 *
 * @property caches one entry per layer that owns a cache
 * @property heads attention heads, for the attention scores of one chunk
 * @property feedForwardLength the widest feed-forward layer
 * @property prefillChunk tokens the prompt is fed in at once
 */
public class DecoderMemoryCost(
    public val caches: List<KvCacheLayout>,
    public val heads: Int,
    public val embeddingLength: Int,
    public val feedForwardLength: Int,
    public val vocabSize: Int,
    public val prefillChunk: Int = DEFAULT_PREFILL_CHUNK,
) : RuntimeCostModel {

    init {
        require(prefillChunk > 0) { "prefillChunk must be > 0, got $prefillChunk" }
    }

    /** Bytes of all KV caches built for [ctx] positions. */
    public fun kvBytes(ctx: Int): Long = caches.sumOf { it.bytes(ctx) }

    /**
     * Estimated bytes of one prefill chunk at context [ctx]: per token four residual-width
     * activations, three feed-forward-width activations and one row of attention scores per
     * head, as floats, plus one row of logits.
     */
    public fun forwardBytes(ctx: Int): Long {
        val tokens = minOf(prefillChunk, ctx).toLong()
        val perToken = 4L * embeddingLength + 3L * feedForwardLength + heads.toLong() * ctx
        return tokens * perToken * Float.SIZE_BYTES + vocabSize.toLong() * Float.SIZE_BYTES
    }

    override fun costs(ctx: Int): List<RuntimeCost> {
        val windowed = caches.count { it.window != null && it.window < ctx }
        val detail = if (windowed == 0) "fp32 @ ctx $ctx" else "fp32 @ ctx $ctx, $windowed windowed"
        return listOf(
            RuntimeCost("kv cache", detail, kvBytes(ctx), CostScope.MODEL),
            RuntimeCost("forward", "prefill chunk $prefillChunk", forwardBytes(ctx), CostScope.STEP),
        )
    }

    public companion object {
        /** Tokens per prefill chunk when the caller does not say. */
        public const val DEFAULT_PREFILL_CHUNK: Int = 256

        /** A decoder whose [layers] all own a full-length cache of the same shape. */
        public fun uniform(
            layers: Int,
            heads: Int,
            kvHeads: Int,
            headDim: Int,
            embeddingLength: Int,
            feedForwardLength: Int,
            vocabSize: Int,
            prefillChunk: Int = DEFAULT_PREFILL_CHUNK,
        ): DecoderMemoryCost = DecoderMemoryCost(
            caches = List(layers) { KvCacheLayout(kvHeads, headDim) },
            heads = heads,
            embeddingLength = embeddingLength,
            feedForwardLength = feedForwardLength,
            vocabSize = vocabSize,
            prefillChunk = prefillChunk,
        )
    }
}
