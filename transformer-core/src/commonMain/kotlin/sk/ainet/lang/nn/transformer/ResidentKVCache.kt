package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.ResidentTensorOps
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * A KV cache whose history stays in the backend's own storage.
 *
 * The other caches of this library keep the history in host arrays: a step's keys and values
 * are copied out of the backend, and the history is handed back to it for attention. For a
 * backend whose tensors live elsewhere (device memory, a deferred graph) that is one read-back
 * and one upload per layer and step. This cache asks the backend, through [ResidentTensorOps],
 * for two tensors that belong to no step, writes each step into them, and hands attention a
 * part of them. Nothing leaves the backend.
 *
 * The buffers hold `capacity` positions and double when they are full, up to `maxSeqLen`, so a
 * short sequence does not pay for the longest one.
 *
 * For a layer with a sliding window, pass its [window]: [update] then returns only the newest
 * positions the queries of the step can reach (`window - 1` before the step, and the step), so
 * attention costs the same at any length. The layer's own mask still applies. The buffers keep
 * the whole history.
 *
 * The backend must implement [ResidentTensorOps]; [update] fails with a message when it does
 * not. While recording, the history is wired with tensor operations instead, as the other
 * caches do, so an export carries the real projections.
 *
 * A backend that defers work has to run the writes of a step even when nobody read a result of
 * that step: call [evaluateResidentState] on the model once per step. `OptimizedLLMRuntime`
 * does.
 *
 * [snapshot] copies the history into tensors of its own in the backend; nothing is read back.
 * Those tensors live until the snapshot is closed (it is an [AutoCloseable]), so close a
 * snapshot that is no longer needed.
 *
 * The tensors [update] returns are for the step that asked: do not keep them past the next
 * [update], [reset] or [close]. One sequence at a time, on one thread.
 *
 * @param window the sliding window of the layer this cache serves, or `null` for a layer that
 *   reads the whole history
 * @param initialCapacity positions the buffers hold at first
 */
public class ResidentKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    name: String = "ResidentKVCache",
    public val window: Int? = null,
    private val initialCapacity: Int = minOf(DEFAULT_INITIAL_CAPACITY, maxSeqLen),
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    init {
        require(window == null || window > 0) { "$name: window must be > 0 when set, got $window" }
        require(initialCapacity in 1..maxSeqLen) { "$name: initialCapacity must be in 1..$maxSeqLen, got $initialCapacity" }
    }

    private var keys: Tensor<T, V>? = null
    private var values: Tensor<T, V>? = null
    private var owner: ResidentTensorOps? = null
    private var ownerOps: TensorOps? = null
    private var held = 0

    /** Positions the buffers can hold before they grow; 0 before the first [update]. */
    public var capacity: Int = 0
        private set

    // Functional history kept only while recording (see update()).
    private var tracedKeys: Tensor<T, V>? = null
    private var tracedValues: Tensor<T, V>? = null

    override val position: Int get() = held

    /**
     * [newKey] and [newValue] are `[nKVHeads, newLen, headDim]`; so are the returned histories,
     * with all positions held, or with a [window] the newest `window - 1 + newLen` of them.
     */
    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext,
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        require(newKey.rank == 3 && newKey.shape[0] == nKVHeads && newKey.shape[2] == headDim) {
            "$name: expected keys [$nKVHeads, n, $headDim], got ${newKey.shape}"
        }
        require(newValue.shape == newKey.shape) { "$name: keys ${newKey.shape} and values ${newValue.shape} differ" }
        val n = newKey.shape[1]
        val ops = ctx.ops

        if (ctx.isRecording) {
            val prevK = tracedKeys
            val prevV = tracedValues
            val fullK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = 1) else newKey
            val fullV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = 1) else newValue
            tracedKeys = fullK
            tracedValues = fullV
            held += n
            return fullK to fullV
        }

        val resident = ops as? ResidentTensorOps
            ?: error("$name: needs a backend with resident tensors (ResidentTensorOps), got ${ops::class.simpleName}")
        require(held + n <= maxSeqLen) { "$name: $held + $n positions exceed maxSeqLen=$maxSeqLen" }
        val current = owner
        check(current == null || sameBackend(current, resident)) { "$name: the buffers belong to another backend; call close() before changing it" }
        owner = resident
        ownerOps = ops

        ensureCapacity(held + n, ops, resident, newKey.dtype)
        val k = resident.writeSlice(keys!!, newKey, dim = 1, start = held).also { keys = it }
        val v = resident.writeSlice(values!!, newValue, dim = 1, start = held).also { values = it }
        held += n

        // The oldest query of the step is `n - 1` positions back and reaches `window - 1` further.
        val kept = if (window == null) held else minOf(held, window - 1 + n)
        if (kept == capacity) return k to v
        return ops.narrow(k, 1, held - kept, kept) to ops.narrow(v, 1, held - kept, kept)
    }

    /**
     * One backend can hand out several ops objects: a context rebuilt around a step scope has
     * its own, so every runtime computes through a different one. They share the storage when
     * they are of the same class and keep resident tensors in the same domain.
     */
    private fun sameBackend(a: ResidentTensorOps, b: ResidentTensorOps): Boolean =
        a === b || (a::class == b::class && a.residentDomain == b.residentDomain)

    private fun ensureCapacity(needed: Int, ops: TensorOps, resident: ResidentTensorOps, dtype: KClass<T>) {
        if (needed <= capacity) return
        var grown = if (capacity == 0) initialCapacity else capacity
        while (grown < needed) grown = minOf(grown.toLong() * 2, maxSeqLen.toLong()).toInt()
        val shape = Shape(nKVHeads, grown, headDim)
        keys = grow(keys, shape, ops, resident, dtype)
        values = grow(values, shape, ops, resident, dtype)
        capacity = grown
    }

    private fun grow(old: Tensor<T, V>?, shape: Shape, ops: TensorOps, resident: ResidentTensorOps, dtype: KClass<T>): Tensor<T, V> {
        val fresh = resident.allocateResident<T, V>(shape, dtype)
        if (old == null) return fresh
        val moved = if (held == 0) fresh else resident.writeSlice(fresh, ops.narrow(old, 1, 0, held), dim = 1, start = 0)
        resident.release(old)
        return moved
    }

    /** The key and value buffers, for [evaluateResidentState]; empty before the first [update]. */
    internal fun residentTensors(): List<Tensor<*, *>> = listOfNotNull(keys, values)

    /** Forgets the history and keeps the buffers for the next sequence. [close] gives them back. */
    override fun reset() {
        held = 0
        tracedKeys = null
        tracedValues = null
    }

    /**
     * Copies the history into two tensors of its own in the backend, `[nKVHeads, position,
     * headDim]`; nothing is read back. They live until the snapshot is closed: the snapshot is an
     * [AutoCloseable], and `RuntimeSnapshot.close()` closes it with the others.
     *
     * @throws UnsupportedOperationException while recording
     */
    override fun snapshot(): LayerStateSnapshot {
        if (tracedKeys != null) throw UnsupportedOperationException("$name: snapshot is not supported while recording")
        val k = keys
        val v = values
        val resident = owner
        val ops = ownerOps
        if (held == 0 || k == null || v == null || resident == null || ops == null) {
            return Snapshot<T, V>(null, null, 0, nKVHeads, headDim, null, null)
        }
        val shape = Shape(nKVHeads, held, headDim)
        val savedK = resident.writeSlice(resident.allocateResident<T, V>(shape, k.dtype), ops.narrow(k, 1, 0, held), dim = 1, start = 0)
        val savedV = resident.writeSlice(resident.allocateResident<T, V>(shape, v.dtype), ops.narrow(v, 1, 0, held), dim = 1, start = 0)
        // A backend that defers work would otherwise keep the copy hanging on the live buffers.
        resident.evaluate(listOf(savedK, savedV))
        return Snapshot(savedK, savedV, held, nKVHeads, headDim, resident, ops)
    }

    /**
     * Continues from [snapshot], taken from this cache or from a [ResidentKVCache] with the same
     * heads on the same backend, in this runtime or in another one. The snapshot stays valid and
     * can be restored again.
     */
    override fun restore(snapshot: LayerStateSnapshot) {
        require(snapshot is Snapshot<*, *> && snapshot.nKVHeads == nKVHeads && snapshot.headDim == headDim) {
            "$name: the snapshot is not from a ResidentKVCache with $nKVHeads heads of $headDim"
        }
        require(snapshot.position <= maxSeqLen) { "$name: the snapshot holds ${snapshot.position} positions, more than maxSeqLen=$maxSeqLen" }
        @Suppress("UNCHECKED_CAST")
        val saved = snapshot as Snapshot<T, V>
        reset()
        val savedK = saved.keys ?: return
        val savedV = saved.values ?: return
        val current = owner
        require(current == null || sameBackend(current, saved.resident!!)) { "$name: the snapshot was taken on another backend" }
        // A cache that was used keeps computing through its own ops object.
        val resident = current ?: saved.resident!!
        val ops = ownerOps ?: saved.ops!!
        owner = resident
        ownerOps = ops
        ensureCapacity(saved.position, ops, resident, savedK.dtype)
        keys = resident.writeSlice(keys!!, savedK, dim = 1, start = 0)
        values = resident.writeSlice(values!!, savedV, dim = 1, start = 0)
        held = saved.position
        resident.evaluate(listOf(keys!!, values!!))
    }

    private class Snapshot<T : DType, V>(
        keys: Tensor<T, V>?,
        values: Tensor<T, V>?,
        val position: Int,
        val nKVHeads: Int,
        val headDim: Int,
        val resident: ResidentTensorOps?,
        val ops: TensorOps?,
    ) : LayerStateSnapshot, AutoCloseable {
        private var closed = false
        private val savedKeys = keys
        private val savedValues = values

        val keys: Tensor<T, V>? get() = savedKeys.also { check(!closed) { "the snapshot is closed" } }
        val values: Tensor<T, V>? get() = savedValues.also { check(!closed) { "the snapshot is closed" } }

        override fun close() {
            if (closed) return
            closed = true
            savedKeys?.let { resident?.release(it) }
            savedValues?.let { resident?.release(it) }
        }
    }

    /** Gives the buffers back to the backend. The cache can be used again; it then allocates anew. */
    public fun close() {
        val resident = owner
        if (resident != null) {
            keys?.let(resident::release)
            values?.let(resident::release)
        }
        keys = null
        values = null
        owner = null
        ownerOps = null
        capacity = 0
        reset()
    }

    public companion object {
        /** Positions the buffers of a cache hold at first, unless `maxSeqLen` is smaller. */
        public const val DEFAULT_INITIAL_CAPACITY: Int = 256
    }
}

/** The caches of this model that other layers read through a sharing cache. */
internal fun Module<*, *>.sharedKVCaches(): Set<KVCache<*, *>> {
    val shared = HashSet<KVCache<*, *>>()
    fun visit(module: Module<*, *>) {
        when (module) {
            is SharedKVCache<*, *> -> shared += module.delegate
            is SharedPositionalKVCache<*, *> -> shared += module.delegate
            is PaddedSharedPositionalKVCache<*, *> -> shared += module.delegate
            is OwnerReadOnlyKVCache<*, *> -> shared += module.delegate
            else -> module.modules.forEach(::visit)
        }
    }
    visit(this)
    return shared
}

/**
 * Replaces the caches of this model that own their history ([AppendKVCache],
 * [SlidingWindowKVCache], [PositionalKVCache]) by [ResidentKVCache]s of the same size, each
 * with the sliding window of its layer. For a backend that implements [ResidentTensorOps].
 *
 * A cache that other layers read ([SharedKVCache], [OwnerReadOnlyKVCache] and the write-through
 * variants hold it as their delegate) stays as it is, and so do those layers' caches.
 *
 * Call it before the first forward step: the history of a replaced cache is not carried over.
 *
 * @return the number of caches replaced
 */
public fun <T : DType, V> Module<T, V>.useResidentKVCaches(): Int {
    val shared = sharedKVCaches()
    var replaced = 0
    replaceKVCaches { layer, old ->
        val owns = old is AppendKVCache || old is SlidingWindowKVCache || old is PositionalKVCache
        if (!owns || old in shared) {
            old
        } else {
            replaced++
            ResidentKVCache(old.maxSeqLen, old.nKVHeads, old.headDim, old.name, window = layer.slidingWindow)
        }
    }
    return replaced
}

/**
 * Runs what the backend has deferred for the [ResidentKVCache]s and
 * [ResidentTurboQuantKVCache]s of this model, all layers in one call. Call it once per forward step, after the step.
 *
 * A backend that defers work computes a step when one of its results is read. A loop that
 * feeds a prompt token by token reads nothing, so without this every step would hang on the
 * buffers of the step before and each would be slower than the last. After a step whose result
 * was read, and on a backend that computes at once, this finds nothing to do.
 */
public fun Module<*, *>.evaluateResidentState(ctx: ExecutionContext) {
    val tensors = ArrayList<Tensor<*, *>>()
    val rows = ArrayList<TurboQuantRows>()
    fun visit(module: Module<*, *>) {
        when (module) {
            is ResidentKVCache<*, *> -> tensors += module.residentTensors()
            is ResidentTurboQuantKVCache<*, *> -> rows += module.residentRows()
            else -> module.modules.forEach(::visit)
        }
    }
    visit(this)
    if (tensors.isNotEmpty()) (ctx.ops as? ResidentTensorOps)?.evaluate(tensors)
    if (rows.isNotEmpty()) (ctx.ops as? ResidentTurboQuantOps)?.evaluateRows(rows)
}
