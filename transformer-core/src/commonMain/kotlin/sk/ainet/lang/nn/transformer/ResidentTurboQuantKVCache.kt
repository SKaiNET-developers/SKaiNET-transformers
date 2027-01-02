package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.turboquant.RandomRotation
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * Rows that a backend keeps as TurboQuant codes in its own storage: [groups] times [capacity]
 * rows of [dim] elements, each stored with [bits] bits an element, one scale for every 32
 * elements and the rotation it was encoded with. Made by [ResidentTurboQuantOps.allocateTurboQuantRows]; what is inside belongs to
 * the backend.
 */
public interface TurboQuantRows {
    /** Row sets that are written and read side by side: the heads of an attention layer. */
    public val groups: Int

    /** Rows each group can hold. */
    public val capacity: Int

    /** Elements of a row. */
    public val dim: Int

    /** Bits a stored element takes: 2, 3, 4 or 8. */
    public val bits: Int

    /** Bytes the backend holds for these rows, written or not. */
    public val sizeInBytes: Long
}

/**
 * Optional operations of a `TensorOps` implementation that encodes rows to TurboQuant codes and
 * decodes them in its own storage, so that a history kept as codes never travels to the host.
 * [ResidentTurboQuantKVCache] is built on them.
 *
 * The codec is the engine's `TurboQuantCodec` without a residual: a row encoded with the seed
 * `s` decodes to what `TurboQuantCodec.decode(TurboQuantCodec.encode(row,
 * TurboQuantConfig.polarOnly(bits, s)))` returns, up to the rounding of the inverse transform.
 * Every row has a seed of its own, and the backend keeps what it needs of it to decode the row.
 *
 * Like resident tensors, the rows belong to no step scope and live until [releaseRows].
 */
public interface ResidentTurboQuantOps {
    /**
     * Storage for `groups × capacity` rows of [dim] elements at [bits] bits. Throws
     * [IllegalArgumentException] for a row or a bit count the backend does not encode.
     */
    public fun allocateTurboQuantRows(groups: Int, capacity: Int, dim: Int, bits: Int): TurboQuantRows

    /**
     * Encodes [rows], `[groups, n, dim]`, into [target] at the row indices `start until start + n`
     * of every group and leaves the other rows as they are. [seeds] holds the rotation seed of
     * every row, `groups × n` of them in the order of [rows]. [rows] may belong to the current step.
     */
    public fun <T : DType, V> encodeRows(target: TurboQuantRows, rows: Tensor<T, V>, start: Int, seeds: IntArray)

    /**
     * The rows `start until start + count` of every group, decoded, as `[groups, count, dim]`.
     * The tensor belongs to the current step.
     */
    public fun <T : DType, V> decodeRows(source: TurboQuantRows, start: Int, count: Int, dtype: KClass<T>): Tensor<T, V>

    /**
     * Copies the first [count] rows of every group of [source], codes and rotations, to the same
     * rows of [target]. Both have the same groups, row length and bits; their capacities may differ.
     */
    public fun copyRows(source: TurboQuantRows, target: TurboQuantRows, count: Int)

    /**
     * Runs the work [rows] still depend on, as `ResidentTensorOps.evaluate` does for tensors. A
     * backend that calculates every operation when it is called does nothing here.
     */
    public fun evaluateRows(rows: List<TurboQuantRows>)

    /** Gives the storage of [rows] back. They must not be used after the call. */
    public fun releaseRows(rows: TurboQuantRows)
}

/**
 * A KV cache whose history stays in the backend's own storage as TurboQuant codes.
 *
 * It is [TurboQuantKVCache] for a backend whose tensors do not live on the heap: a step's keys
 * and values are encoded where they were computed, through [ResidentTurboQuantOps], and the
 * positions attention reads are decoded there. Nothing is read back. Compared with
 * [ResidentKVCache] the history takes `bits / 32` of the memory plus one scale for every 32
 * elements, and attention reads rows that differ from the computed ones by the codec's error.
 *
 * **What attention reads.** Each [update] decodes the positions it returns into tensors of the
 * step, the newly written rows included, so a position gives the same K/V whether it arrived
 * alone or in a chunk. With a [window] only the newest positions the queries of the step can
 * reach are decoded, as [ResidentKVCache] returns them.
 *
 * **Rotation.** Every row has a rotation of its own, with the seeds [TurboQuantKVCache] uses:
 * `RandomRotation.seedFor(seed, head, position)` for a key and the same with another mask for a
 * value. With the same [seed] and bits this cache therefore returns the rows that cache returns,
 * up to the rounding of the backend, and a model can be checked on one against the other. A
 * backend pays for it with what it keeps of a row's rotation, one bit an element.
 *
 * The buffers hold `capacity` positions and double when they are full, up to `maxSeqLen`.
 * While recording, the history is wired with tensor operations and nothing is encoded, as the
 * other caches do. A backend that defers work needs [evaluateResidentState] once per step.
 *
 * The tensors [update] returns are for the step that asked. One sequence at a time, on one
 * thread.
 *
 * @param keyBits bits a stored key element takes: 2, 3, 4 or 8
 * @param valueBits bits a stored value element takes
 * @param seed distinguishes the rotations of this cache from other caches (the layer index)
 * @param window the sliding window of the layer this cache serves, or `null` for a layer that
 *   reads the whole history
 * @param initialCapacity positions the buffers hold at first
 */
public class ResidentTurboQuantKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    public val keyBits: Int,
    public val valueBits: Int,
    name: String = "ResidentTurboQuantKVCache",
    private val seed: Int = 0,
    public val window: Int? = null,
    private val initialCapacity: Int = minOf(ResidentKVCache.DEFAULT_INITIAL_CAPACITY, maxSeqLen),
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    /** A cache with the key and value bits of [preset]. */
    public constructor(
        maxSeqLen: Int,
        nKVHeads: Int,
        headDim: Int,
        preset: TurboQuantKvPreset,
        name: String = "ResidentTurboQuantKVCache",
        seed: Int = 0,
        window: Int? = null,
    ) : this(maxSeqLen, nKVHeads, headDim, preset.keyConfig.bits, preset.valueConfig.bits, name, seed, window)

    init {
        require(keyBits in BITS && valueBits in BITS) { "$name: bits must be 2, 3, 4 or 8, got keys=$keyBits values=$valueBits" }
        require(window == null || window > 0) { "$name: window must be > 0 when set, got $window" }
        require(initialCapacity in 1..maxSeqLen) { "$name: initialCapacity must be in 1..$maxSeqLen, got $initialCapacity" }
    }

    /** The seeds of the rows `[nKVHeads, n]` written from position [start] on. */
    private fun seeds(start: Int, n: Int, mask: Int): IntArray =
        IntArray(nKVHeads * n) { RandomRotation.seedFor(seed, it / n, start + it % n) xor mask }

    private var keys: TurboQuantRows? = null
    private var values: TurboQuantRows? = null
    private var owner: ResidentTurboQuantOps? = null
    private var held = 0

    /** Positions the buffers can hold before they grow; 0 before the first [update]. */
    public var capacity: Int = 0
        private set

    // Functional history kept only while recording (see update()).
    private var tracedKeys: Tensor<T, V>? = null
    private var tracedValues: Tensor<T, V>? = null

    override val position: Int get() = held

    /** Bytes the backend holds for this cache: codes and scales of all positions it has room for. */
    public val reservedBytes: Long get() = (keys?.sizeInBytes ?: 0L) + (values?.sizeInBytes ?: 0L)

    /** Bytes the positions held take as plain floats: `2 × position × nKVHeads × headDim × 4`. */
    public val denseBytes: Long get() = 2L * held * nKVHeads * headDim * 4

    /**
     * [newKey] and [newValue] are `[nKVHeads, newLen, headDim]`; so are the returned histories,
     * decoded, with all positions held or with a [window] the newest `window - 1 + newLen`.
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

        val codec = ops as? ResidentTurboQuantOps
            ?: error("$name: needs a backend that keeps TurboQuant rows (ResidentTurboQuantOps), got ${ops::class.simpleName}")
        require(held + n <= maxSeqLen) { "$name: $held + $n positions exceed maxSeqLen=$maxSeqLen" }
        val current = owner
        check(current == null || current === codec || current::class == codec::class) {
            "$name: the buffers belong to another backend; call close() before changing it"
        }
        owner = codec

        ensureCapacity(held + n, codec)
        val k = keys!!
        val v = values!!
        codec.encodeRows(k, newKey, held, seeds(held, n, 0))
        codec.encodeRows(v, newValue, held, seeds(held, n, VALUE_SEED_MASK))
        held += n

        // The oldest query of the step is `n - 1` positions back and reaches `window - 1` further.
        val kept = if (window == null) held else minOf(held, window - 1 + n)
        return codec.decodeRows<T, V>(k, held - kept, kept, newKey.dtype) to
            codec.decodeRows(v, held - kept, kept, newValue.dtype)
    }

    private fun ensureCapacity(needed: Int, codec: ResidentTurboQuantOps) {
        if (needed <= capacity) return
        var grown = if (capacity == 0) initialCapacity else capacity
        while (grown < needed) grown = minOf(grown.toLong() * 2, maxSeqLen.toLong()).toInt()
        keys = grow(keys, grown, keyBits, codec)
        values = grow(values, grown, valueBits, codec)
        capacity = grown
    }

    private fun grow(old: TurboQuantRows?, grown: Int, bits: Int, codec: ResidentTurboQuantOps): TurboQuantRows {
        val fresh = codec.allocateTurboQuantRows(nKVHeads, grown, headDim, bits)
        if (old == null) return fresh
        if (held > 0) codec.copyRows(old, fresh, held)
        codec.releaseRows(old)
        return fresh
    }

    /** The key and value rows, for [evaluateResidentState]; empty before the first [update]. */
    internal fun residentRows(): List<TurboQuantRows> = listOfNotNull(keys, values)

    /** Forgets the history and keeps the buffers for the next sequence. [close] gives them back. */
    override fun reset() {
        held = 0
        tracedKeys = null
        tracedValues = null
    }

    /**
     * Copies the history as it is stored into rows of its own in the backend; nothing is decoded
     * and nothing is read back. They live until the snapshot is closed: the snapshot is an
     * [AutoCloseable], and `RuntimeSnapshot.close()` closes it with the others.
     *
     * @throws UnsupportedOperationException while recording
     */
    override fun snapshot(): LayerStateSnapshot {
        if (tracedKeys != null) throw UnsupportedOperationException("$name: snapshot is not supported while recording")
        val k = keys
        val v = values
        val codec = owner
        if (held == 0 || k == null || v == null || codec == null) {
            return Snapshot(null, null, 0, nKVHeads, headDim, keyBits, valueBits, seed, null)
        }
        val savedK = codec.allocateTurboQuantRows(nKVHeads, held, headDim, keyBits)
        val savedV = codec.allocateTurboQuantRows(nKVHeads, held, headDim, valueBits)
        codec.copyRows(k, savedK, held)
        codec.copyRows(v, savedV, held)
        // A backend that defers work would otherwise keep the copy hanging on the live buffers.
        codec.evaluateRows(listOf(savedK, savedV))
        return Snapshot(savedK, savedV, held, nKVHeads, headDim, keyBits, valueBits, seed, codec)
    }

    /**
     * Continues from [snapshot], taken from this cache or from a [ResidentTurboQuantKVCache]
     * with the same heads, bits and seed on the same backend. The snapshot stays valid and can
     * be restored again.
     */
    override fun restore(snapshot: LayerStateSnapshot) {
        require(
            snapshot is Snapshot && snapshot.nKVHeads == nKVHeads && snapshot.headDim == headDim &&
                snapshot.keyBits == keyBits && snapshot.valueBits == valueBits && snapshot.seed == seed,
        ) { "$name: the snapshot is not from a ResidentTurboQuantKVCache with $nKVHeads heads of $headDim, $keyBits/$valueBits bits and seed $seed" }
        require(snapshot.position <= maxSeqLen) { "$name: the snapshot holds ${snapshot.position} positions, more than maxSeqLen=$maxSeqLen" }
        reset()
        val savedK = snapshot.keys ?: return
        val savedV = snapshot.values ?: return
        val current = owner
        val saved = snapshot.codec!!
        require(current == null || current === saved || current::class == saved::class) { "$name: the snapshot was taken on another backend" }
        val codec = current ?: saved
        owner = codec
        ensureCapacity(snapshot.position, codec)
        codec.copyRows(savedK, keys!!, snapshot.position)
        codec.copyRows(savedV, values!!, snapshot.position)
        held = snapshot.position
        codec.evaluateRows(listOf(keys!!, values!!))
    }

    private class Snapshot(
        keys: TurboQuantRows?,
        values: TurboQuantRows?,
        val position: Int,
        val nKVHeads: Int,
        val headDim: Int,
        val keyBits: Int,
        val valueBits: Int,
        val seed: Int,
        val codec: ResidentTurboQuantOps?,
    ) : LayerStateSnapshot, AutoCloseable {
        private var closed = false
        private val savedKeys = keys
        private val savedValues = values

        val keys: TurboQuantRows? get() = savedKeys.also { check(!closed) { "the snapshot is closed" } }
        val values: TurboQuantRows? get() = savedValues.also { check(!closed) { "the snapshot is closed" } }

        override fun close() {
            if (closed) return
            closed = true
            savedKeys?.let { codec?.releaseRows(it) }
            savedValues?.let { codec?.releaseRows(it) }
        }
    }

    /** Gives the buffers back to the backend. The cache can be used again; it then allocates anew. */
    public fun close() {
        val codec = owner
        if (codec != null) {
            keys?.let(codec::releaseRows)
            values?.let(codec::releaseRows)
        }
        keys = null
        values = null
        owner = null
        capacity = 0
        reset()
    }

    private companion object {
        val BITS = setOf(2, 3, 4, 8)

        // The mask TurboQuantKVCache gives the seeds of values.
        const val VALUE_SEED_MASK = 0x5A5A5A5A
    }
}

/**
 * Replaces the caches of this model that own their history ([AppendKVCache],
 * [SlidingWindowKVCache], [PositionalKVCache], [ResidentKVCache]) by
 * [ResidentTurboQuantKVCache]s of the same size with the bits of [preset], each with the
 * sliding window of its layer and a seed of its own. For a backend that implements
 * [ResidentTurboQuantOps].
 *
 * A cache that other layers read stays as it is, and so do those layers' caches, as with
 * [useResidentKVCaches].
 *
 * Call it before the first forward step: the history of a replaced cache is not carried over.
 *
 * @return the number of caches replaced
 */
public fun <T : DType, V> Module<T, V>.useResidentTurboQuantKVCaches(
    preset: TurboQuantKvPreset = TurboQuantKvPreset.SAFE_LOWBIT,
): Int {
    val shared = sharedKVCaches()
    var replaced = 0
    replaceKVCaches { layer, old ->
        val owns = old is AppendKVCache || old is SlidingWindowKVCache || old is PositionalKVCache || old is ResidentKVCache
        if (!owns || old in shared) {
            old
        } else {
            if (old is ResidentKVCache) old.close()
            ResidentTurboQuantKVCache(old.maxSeqLen, old.nKVHeads, old.headDim, preset, old.name, seed = replaced++, window = layer.slidingWindow)
        }
    }
    return replaced
}
