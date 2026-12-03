package sk.ainet.lang.nn.transformer

import sk.ainet.lang.memory.Format
import sk.ainet.lang.memory.plan.CostScope
import sk.ainet.lang.memory.plan.RuntimeCost
import sk.ainet.lang.memory.plan.RuntimeCostModel
import sk.ainet.lang.types.FP32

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
 * @property format how one cached element is stored. This is the cache's storage, not the model's
 *   dtype: the dense caches of this library hold 4-byte floats for every `T`, which is the
 *   default. A cache that stores narrower floats or packed codes states its own format here.
 */
public data class KvCacheLayout(
    val nKVHeads: Int,
    val headDim: Int,
    val window: Int? = null,
    val format: Format = DENSE_FLOAT,
) {
    init {
        require(nKVHeads > 0) { "nKVHeads must be > 0, got $nKVHeads" }
        require(headDim > 0) { "headDim must be > 0, got $headDim" }
        require(window == null || window > 0) { "window must be > 0 when set, got $window" }
    }

    /** Positions the cache holds when it is built for [maxSeqLen] positions. */
    public fun rows(maxSeqLen: Int): Int = if (window != null && window < maxSeqLen) window else maxSeqLen

    /** Elements of the key and the value buffer together. */
    public fun elements(maxSeqLen: Int): Long = 2L * rows(maxSeqLen) * nKVHeads * headDim

    /** Bytes of the key and the value buffer together, as [format] stores them. */
    public fun bytes(maxSeqLen: Int): Long {
        val elements = elements(maxSeqLen)
        return format.physicalBytes(elements) ?: (format.dtype.sizeInBytes.toLong() * elements)
    }

    public companion object {
        /** Four-byte floats: what [PositionalKVCache] and [AppendKVCache] hold. */
        public val DENSE_FLOAT: Format = Format.dense(FP32)
    }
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
 * [PositionalKVCache]); each layout prices its elements through its [KvCacheLayout.format]. The
 * forward cost is an estimate that assumes 4-byte float activations.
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
        val stored = formatLabel()
        val detail = when {
            caches.isEmpty() -> "no cache owned"
            windowed == 0 -> "$stored @ ctx $ctx"
            else -> "$stored @ ctx $ctx, $windowed windowed"
        }
        return listOf(
            RuntimeCost("kv cache", detail, kvBytes(ctx), CostScope.MODEL),
            RuntimeCost("forward", "prefill chunk $prefillChunk", forwardBytes(ctx), CostScope.STEP),
        )
    }

    /** What the caches store: the dtype of a dense format, the full format otherwise, `mixed` if they differ. */
    private fun formatLabel(): String {
        val formats = caches.map { it.format }.distinct()
        val format = formats.singleOrNull() ?: return "mixed"
        return if (format.isDense) format.dtype.name else format.toString()
    }

    public companion object {
        /** Tokens per prefill chunk when the caller does not say. */
        public const val DEFAULT_PREFILL_CHUNK: Int = 256

        /** A decoder whose [layers] all own a full-length cache of the same shape and [format]. */
        public fun uniform(
            layers: Int,
            heads: Int,
            kvHeads: Int,
            headDim: Int,
            embeddingLength: Int,
            feedForwardLength: Int,
            vocabSize: Int,
            prefillChunk: Int = DEFAULT_PREFILL_CHUNK,
            format: Format = KvCacheLayout.DENSE_FLOAT,
        ): DecoderMemoryCost = DecoderMemoryCost(
            caches = List(layers) { KvCacheLayout(kvHeads, headDim, format = format) },
            heads = heads,
            embeddingLength = embeddingLength,
            feedForwardLength = feedForwardLength,
            vocabSize = vocabSize,
            prefillChunk = prefillChunk,
        )
    }
}
