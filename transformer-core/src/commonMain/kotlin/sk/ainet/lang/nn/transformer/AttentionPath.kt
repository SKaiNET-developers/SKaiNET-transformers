package sk.ainet.lang.nn.transformer

import sk.ainet.lang.nn.Module
import sk.ainet.lang.types.DType

/**
 * Where eager self-attention of a [MultiHeadAttention] is computed.
 *
 * While a graph is recorded, for cross-attention and with an explicit cross mask the layer
 * always calls `ops.scaledDotProductAttention`; this choice does not apply there.
 */
public enum class AttentionPath {
    /** [HOST_KERNEL], unless the context's ops are [BackendAttentionOps]: then [BACKEND_OP]. */
    AUTO,

    /**
     * The scalar per-head kernels over float arrays: Q, K and V are read as heap arrays and the
     * KV cache is read in place where it can be. The fastest path for tensors that live on the heap.
     */
    HOST_KERNEL,

    /**
     * `ops.scaledDotProductAttention` on the tensors as they are, with the history that
     * `KVCache.update` returns. For ops whose tensors are not heap arrays: nothing is read back.
     */
    BACKEND_OP,
}

/**
 * Marker for [sk.ainet.lang.tensor.ops.TensorOps] whose tensors are not heap float arrays and
 * that implement `scaledDotProductAttention` themselves. With such ops a [MultiHeadAttention]
 * left on [AttentionPath.AUTO] calls that op instead of reading Q, K and V back for the host
 * kernels — in the way `RMSNormalization` asks for `FusedRmsNormOps`. For the same reason an
 * interleaved [RoPE] rotates with tensor ops under such ops instead of on a float array.
 */
public interface BackendAttentionOps

/**
 * Sets [path] on every [MultiHeadAttention] below this module, itself included.
 * @return the number of layers set
 */
public fun Module<*, *>.setAttentionPath(path: AttentionPath): Int {
    var count = 0
    if (this is MultiHeadAttention<*, *>) {
        attentionPath = path
        count++
    }
    for (child in modules) count += child.setAttentionPath(path)
    return count
}

/**
 * Replaces the KV cache of every [MultiHeadAttention] below this module that has one, itself
 * included, with what [factory] makes from the old cache — its `maxSeqLen`, `nKVHeads` and
 * `headDim` say what the layer needs. For a cache that keeps the history in the storage of the
 * context's ops, where the default caches would copy it to the heap after every step.
 *
 * Call it before the first forward pass: the history of the old cache is not carried over.
 * @return the number of caches replaced
 */
public fun <T : DType, V> Module<T, V>.replaceKVCaches(factory: (KVCache<T, V>) -> KVCache<T, V>): Int =
    replaceKVCaches { _, old -> factory(old) }

/**
 * [replaceKVCaches] with the layer the cache belongs to, for a cache that depends on more than
 * the old cache tells: the layer's `slidingWindow`, for one that keeps or returns only the
 * positions inside it.
 * @return the number of caches replaced
 */
public fun <T : DType, V> Module<T, V>.replaceKVCaches(
    factory: (layer: MultiHeadAttention<T, V>, old: KVCache<T, V>) -> KVCache<T, V>,
): Int {
    var count = 0
    if (this is MultiHeadAttention<T, V>) {
        val old = kvCache
        if (old != null) {
            kvCache = factory(this, old)
            count++
        }
    }
    for (child in modules) {
        // A cache is a module of its layer; it has no attention layers below it.
        if (child !is KVCache<T, V>) count += child.replaceKVCaches(factory)
    }
    return count
}
