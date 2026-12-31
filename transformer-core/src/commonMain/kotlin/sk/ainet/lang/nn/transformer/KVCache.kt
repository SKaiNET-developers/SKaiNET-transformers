package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Slice
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.slice
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.types.DType

/**
 * Base class for KV cache variants used by [MultiHeadAttention].
 *
 * All variants share the same update/reset contract so the attention module
 * does not need to know which storage strategy is in play. Pick a subclass:
 *
 * - [AppendKVCache] — unbounded append-and-concat (default LLaMA/Gemma-global).
 * - [SlidingWindowKVCache] — drops entries older than `window` steps (Gemma
 *   local/sliding attention layers).
 * - [SharedKVCache] — delegates to another cache instance (Gemma 4 "last N
 *   layers share one KV slot").
 *
 * `is KVCache<*, *>` checks in runtime code continue to match every variant.
 *
 * @param maxSeqLen maximum sequence length the cache can hold (informational)
 * @param nKVHeads number of key-value heads
 * @param headDim dimension of each head
 * @param name module name
 */
public abstract class KVCache<T : DType, V>(
    public val maxSeqLen: Int,
    public val nKVHeads: Int,
    public val headDim: Int,
    override val name: String = "KVCache"
) : Module<T, V>(), LayerState {

    override val modules: List<Module<T, V>> = emptyList()

    /**
     * Append new key/value entries and return the cache state the attention
     * step should use. Concrete variants decide whether the returned tensors
     * include all history, only a trailing window, or a shared view from
     * another layer.
     *
     * @param newKey new key tensor for this step [nKVHeads, newLen, headDim]
     * @param newValue new value tensor for this step [nKVHeads, newLen, headDim]
     * @param ctx execution context
     * @return pair of (keys, values) the attention op should read
     */
    public abstract fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>>

    /** Reset the cache (e.g. at start of new sequence). */
    abstract override fun reset()

    /** Supported by [AppendKVCache], [PositionalKVCache] and [ResidentKVCache]; the other variants throw. */
    override fun snapshot(): LayerStateSnapshot =
        throw UnsupportedOperationException("$name (${this::class.simpleName}): snapshot is not supported by this KV cache")

    override fun restore(snapshot: LayerStateSnapshot): Unit =
        throw UnsupportedOperationException("$name (${this::class.simpleName}): restore is not supported by this KV cache")

    /** Current number of cached positions. */
    public abstract val position: Int

    /**
     * Set by a cache that needs its layer to have a sliding window: how many of the newest
     * positions it still holds once it has dropped older ones. A layer may only use such a cache
     * when its attention window is no wider than this. `null` puts no condition on the layer.
     */
    internal open val heldWindow: Int? get() = null

    /**
     * Like [update], but hands back a zero-copy heap view over the cached prefix instead of
     * tensors (SKEEP-005), or `null` when this variant cannot — the caller then falls back to
     * [update]. Eager path only: returns `null` while `ctx.isRecording`, so exports keep the
     * functional K/V history.
     */
    internal open fun updateInPlace(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): KVBufferView? = null

    override fun onForward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
        // KVCache is not used via standard forward() — use update() instead.
        // This passthrough exists for Module tree traversal / tracing compatibility.
        return input
    }

    /**
     * [t] with its data guaranteed to outlive the current forward step.
     *
     * Under a per-step memory scope (#343: `OptimizedLLMRuntime` runs DIRECT
     * decode inside a `ForwardScope`), every tensor produced during the step
     * — including the concatenated K/V history a cache wants to keep — is a
     * slab view that dies at the step boundary (`scope.reset()`). Cache
     * state is the one thing that must survive the step, so it is copied
     * out to plain ambient heap storage here — the module-level analogue of
     * `ForwardScope.retain`. Without an active scope this is the identity:
     * no copy, exactly the pre-#343 behavior.
     */
    protected fun detachFromStep(t: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
        if (ctx.memoryScope == sk.ainet.lang.memory.Scope.Ambient) return t
        val data = DenseFloatArrayTensorData<T>(t.shape, t.data.copyToFloatArray())
        @Suppress("UNCHECKED_CAST")
        return ctx.fromData(data as sk.ainet.lang.tensor.data.TensorData<T, V>, t.dtype)
    }
}

/**
 * Default KV cache: appends every new K/V step and returns the full history.
 * Memory grows unbounded with sequence length (up to [maxSeqLen]).
 */
public class AppendKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    name: String = "AppendKVCache"
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    private var cachedKeys: Tensor<T, V>? = null
    private var cachedValues: Tensor<T, V>? = null
    private var cachePosition: Int = 0

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        val ops = ctx.ops
        val prevK = cachedKeys
        val prevV = cachedValues

        val fullK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = prevK.rank - 2) else newKey
        val fullV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = prevV.rank - 2) else newValue

        // The kept history must survive the step boundary — see detachFromStep.
        cachedKeys = detachFromStep(fullK, ctx)
        cachedValues = detachFromStep(fullV, ctx)
        cachePosition += newKey.shape[newKey.rank - 2]

        return fullK to fullV
    }

    /**
     * The detached history is heap-backed under a forward scope, so attention reads it in place.
     * Without a scope and with tensors that are not heap arrays it is copied out for this read:
     * once the step is appended this must not return `null`, or the caller appends it again.
     */
    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? {
        if (ctx.isRecording) return null
        update(newKey, newValue, ctx)
        val keys = cachedKeys ?: return null
        val values = cachedValues ?: return null
        val kBuf = (keys.data as? FloatArrayTensorData<*>)?.buffer ?: keys.data.copyToFloatArray()
        val vBuf = (values.data as? FloatArrayTensorData<*>)?.buffer ?: values.data.copyToFloatArray()
        return KVBufferView.contiguous(kBuf, vBuf, cachePosition, headDim)
    }

    override fun reset() {
        cachedKeys = null
        cachedValues = null
        cachePosition = 0
    }

    /** Shares the history tensors: an update replaces them and never writes into them. */
    override fun snapshot(): LayerStateSnapshot = Snapshot(cachedKeys, cachedValues, cachePosition, nKVHeads, headDim)

    override fun restore(snapshot: LayerStateSnapshot) {
        require(snapshot is Snapshot<*, *> && snapshot.nKVHeads == nKVHeads && snapshot.headDim == headDim) {
            "$name: the snapshot is not from an AppendKVCache with $nKVHeads heads of $headDim"
        }
        require(snapshot.position <= maxSeqLen) { "$name: the snapshot holds ${snapshot.position} positions, more than maxSeqLen=$maxSeqLen" }
        @Suppress("UNCHECKED_CAST")
        val saved = snapshot as Snapshot<T, V>
        cachedKeys = saved.keys
        cachedValues = saved.values
        cachePosition = saved.position
    }

    private class Snapshot<T : DType, V>(
        val keys: Tensor<T, V>?,
        val values: Tensor<T, V>?,
        val position: Int,
        val nKVHeads: Int,
        val headDim: Int,
    ) : LayerStateSnapshot

    override val position: Int get() = cachePosition
}

/**
 * Sliding-window KV cache: after appending, truncates to the last [window]
 * positions along the sequence dimension. Used by decoder layers that attend
 * to a bounded window (e.g. Gemma 4 local-attention layers with window 512).
 *
 * The [position] counter still advances with every step so RoPE / causal
 * masking see absolute token positions, but the returned keys/values only
 * cover the last [window] of them.
 */
public class SlidingWindowKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    public val window: Int,
    name: String = "SlidingWindowKVCache"
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    init {
        require(window > 0) { "SlidingWindowKVCache: window must be > 0, got $window" }
    }

    private var cachedKeys: Tensor<T, V>? = null
    private var cachedValues: Tensor<T, V>? = null
    private var cachePosition: Int = 0

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        val ops = ctx.ops
        val prevK = cachedKeys
        val prevV = cachedValues

        val seqDim = newKey.rank - 2
        val joinedK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = seqDim) else newKey
        val joinedV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = seqDim) else newValue

        val currentLen = joinedK.shape[seqDim]
        val (trimmedK, trimmedV) = if (currentLen > window) {
            val start = currentLen - window
            // Use slice along seqDim: keep indices [start, currentLen).
            trimSeq(ops, joinedK, seqDim, start, currentLen) to trimSeq(ops, joinedV, seqDim, start, currentLen)
        } else {
            joinedK to joinedV
        }

        // The kept window must survive the step boundary — see detachFromStep.
        cachedKeys = detachFromStep(trimmedK, ctx)
        cachedValues = detachFromStep(trimmedV, ctx)
        cachePosition += newKey.shape[seqDim]

        return trimmedK to trimmedV
    }

    private fun trimSeq(
        ops: sk.ainet.lang.tensor.ops.TensorOps,
        t: Tensor<T, V>,
        seqDim: Int,
        start: Int,
        end: Int
    ): Tensor<T, V> {
        // Build a per-axis Slice.Range for the seq dim, Slice.All for the rest.
        val slices = (0 until t.rank).map { axis ->
            if (axis == seqDim) Slice.Range<T, V>(start, end)
            else Slice.All<T, V>()
        }
        return t.slice(slices)
    }

    override fun reset() {
        cachedKeys = null
        cachedValues = null
        cachePosition = 0
    }

    override val position: Int get() = cachePosition
}

/**
 * KV cache backed by a pre-allocated `[nKVHeads, maxSeqLen, headDim]` buffer.
 *
 * Each [update] writes the incoming K/V at the cache's own `position` counter,
 * then advances the counter. Reads return a fresh tensor of shape
 * `[nKVHeads, position, headDim]` copied from the buffer's used prefix.
 *
 * Unlike [AppendKVCache] (which concats into a growing tensor), this variant's
 * storage is addressable by absolute position. That lets several cache
 * instances share one buffer via [SharedPositionalKVCache], matching the
 * "last writer wins at this slot" semantics of Gemma 4's shared-KV layers.
 *
 * For layers that are *not* part of a shared-KV group, [PositionalKVCache]
 * produces the same observable output as [AppendKVCache] step for step — the
 * trade-off is up-front allocation of `maxSeqLen × nKVHeads × headDim`
 * floats vs the concat cost of the growing variant.
 *
 * **Ring mode.** A sliding-window layer only ever reads the newest [window] positions. With
 * `window` set (and smaller than `maxSeqLen`) the buffer holds exactly that many rows per head
 * and wraps: position `p` lives in row `p % window`, so the cache takes
 * `window × nKVHeads × headDim` floats instead of `maxSeqLen × …` and never overflows. Reads
 * return the positions still held, oldest first — the suffix of the history a windowed layer
 * needs — and the in-place view exposes the two physical runs of a wrapped ring without copying
 * them together (see [KVBufferView]). [position] stays the absolute step count. The layer's
 * attention window must not be wider than `window`; [MultiHeadAttention] checks this.
 *
 * A write of several positions that would push out keys its own earlier rows still attend to (a
 * prefill chunk on a full ring) is served from a one-off contiguous copy of "held history + the
 * chunk", kept until the next write so read-only followers of the same step see it too.
 *
 * @param window positions to keep for a sliding-window layer, or `null` to keep all `maxSeqLen`
 */
public class PositionalKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    name: String = "PositionalKVCache",
    public val window: Int?,
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    /** A cache that keeps all `maxSeqLen` positions. */
    // A separate constructor, not a default for `window`, so the signatures compiled callers use stay.
    public constructor(
        maxSeqLen: Int,
        nKVHeads: Int,
        headDim: Int,
        name: String = "PositionalKVCache",
    ) : this(maxSeqLen, nKVHeads, headDim, name, window = null)

    init {
        require(window == null || window > 0) { "$name: window must be > 0 when set, got $window" }
    }

    /** True when the buffer is a ring of [window] rows; a window that covers `maxSeqLen` changes nothing. */
    internal val ring: Boolean = window != null && window < maxSeqLen

    /** Rows per head in the buffers. */
    internal val capacity: Int = if (ring) window!! else maxSeqLen

    /**
     * What this cache allocates, as the memory planner prices it: float buffers whatever `T` is,
     * so the format is [KvCacheLayout.DENSE_FLOAT].
     */
    public val layout: KvCacheLayout get() = KvCacheLayout(nKVHeads, headDim, window)

    internal val keyBuf: FloatArray = FloatArray(capacity * nKVHeads * headDim)
    internal val valueBuf: FloatArray = FloatArray(capacity * nKVHeads * headDim)
    private var pos: Int = 0

    // Ring mode only: "held history + chunk" of the last multi-position write that evicted keys
    // the chunk's own rows attend to. Valid for reads ending at [chunkEnd]; dropped by the next write.
    private var chunkKeys: FloatArray? = null
    private var chunkValues: FloatArray? = null
    private var chunkLen: Int = 0
    private var chunkEnd: Int = -1

    override val heldWindow: Int? get() = if (ring) capacity else null

    // Functional K/V history kept only while tracing (see update()).
    // Internal so shared-cache wrappers ([OwnerReadOnlyKVCache] et al.) can
    // wire the owner's *traced* history instead of reading the heap buffer
    // back (which under tracing bakes K=V=0 constants — see #194).
    internal var tracedKeys: Tensor<T, V>? = null
    internal var tracedValues: Tensor<T, V>? = null

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        // The eager buffer path below copies tensor *data* into a heap array
        // (writeAt) and reads it back via ctx.fromData (sliceView), bypassing
        // ctx.ops. Under tracing the incoming K/V carry no data, so that path
        // would bake an all-zero buffer as a constant and disconnect the
        // computed k_proj/v_proj from attention (the exported decoder then
        // attends over K=V=0). When recording, wire K/V functionally instead —
        // the same ops.concat history AppendKVCache uses — so the StableHLO
        // export carries the real projections.
        if (ctx.isRecording) {
            val ops = ctx.ops
            val seqDim = newKey.rank - 2
            val prevK = tracedKeys
            val prevV = tracedValues
            val fullK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = seqDim) else newKey
            val fullV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = seqDim) else newValue
            tracedKeys = fullK
            tracedValues = fullV
            pos += newKey.shape[seqDim]
            return fullK to fullV
        }
        val newLen = newKey.shape[newKey.rank - 2]
        writeAt(pos, newKey, newValue)
        pos += newLen
        return currentView(ctx, newKey.dtype)
    }

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? {
        if (ctx.isRecording) return null
        val newLen = newKey.shape[newKey.rank - 2]
        writeAt(pos, newKey, newValue)
        pos += newLen
        return view(pos)
    }

    /**
     * Zero-copy view over the positions held up to `upToPos` (exclusive): `0 until upToPos`, or in
     * ring mode the newest `window` of them; [rowHeadDim] narrows the row for padded sharers.
     */
    internal fun view(upToPos: Int, rowHeadDim: Int = headDim): KVBufferView {
        if (!ring) {
            return KVBufferView(keyBuf, valueBuf, upToPos, headStride = maxSeqLen * headDim, rowStride = headDim, headDim = rowHeadDim)
        }
        val ck = chunkKeys
        val cv = chunkValues
        if (ck != null && cv != null && upToPos == chunkEnd) {
            return KVBufferView(ck, cv, chunkLen, headStride = chunkLen * headDim, rowStride = headDim, headDim = rowHeadDim)
        }
        require(upToPos == pos) {
            "$name: a ring cache (window=$capacity) can only be read at its current position $pos, not $upToPos"
        }
        val held = minOf(upToPos, capacity)
        return KVBufferView(
            keyBuf, valueBuf, held,
            headStride = capacity * headDim, rowStride = headDim, headDim = rowHeadDim,
            ringStart = (upToPos - held) % capacity, ringCapacity = capacity,
        )
    }

    /**
     * Write [newKey] / [newValue] into the buffer starting at absolute position
     * [startPos], without advancing the cache's own position counter. Used by
     * [SharedPositionalKVCache] followers to overwrite the owner's slot at
     * their own step.
     */
    internal fun writeAt(startPos: Int, newKey: Tensor<T, V>, newValue: Tensor<T, V>) {
        val newLen = newKey.shape[newKey.rank - 2]
        require(ring || startPos + newLen <= maxSeqLen) {
            "PositionalKVCache overflow: startPos=$startPos newLen=$newLen maxSeqLen=$maxSeqLen"
        }
        val kHeadDim = newKey.shape[newKey.rank - 1]
        val vHeadDim = newValue.shape[newValue.rank - 1]
        require(kHeadDim == headDim) {
            "$name: K tensor headDim=$kHeadDim does not match cache headDim=$headDim. " +
                "Shared caches on mixed-head_dim groups need a padded variant, not raw writeAt."
        }
        require(vHeadDim == headDim) {
            "$name: V tensor headDim=$vHeadDim does not match cache headDim=$headDim."
        }
        val kHeads = newKey.shape[newKey.rank - 3]
        require(kHeads == nKVHeads) {
            "$name: K tensor nKVHeads=$kHeads does not match cache nKVHeads=$nKVHeads."
        }
        val kData = newKey.data.copyToFloatArray()
        val vData = newValue.data.copyToFloatArray()
        if (ring) {
            writeRing(startPos, newLen, kData, vData)
            return
        }
        // newKey layout: [nKVHeads, newLen, headDim]
        //  buffer layout: [nKVHeads, maxSeqLen, headDim]
        for (h in 0 until nKVHeads) {
            for (s in 0 until newLen) {
                val srcOff = (h * newLen + s) * headDim
                val dstOff = (h * maxSeqLen + startPos + s) * headDim
                kData.copyInto(keyBuf, dstOff, srcOff, srcOff + headDim)
                vData.copyInto(valueBuf, dstOff, srcOff, srcOff + headDim)
            }
        }
    }

    /**
     * Ring-mode write of `[nKVHeads, newLen, headDim]` rows at the cache's own position: row for
     * position `p` goes to `p % capacity`. When the write evicts keys that the chunk's own
     * earlier rows still attend to, "held history + chunk" is first copied out contiguously
     * (see the class doc); a single position on a full ring only replaces the row that has just
     * left every window.
     */
    private fun writeRing(startPos: Int, newLen: Int, kData: FloatArray, vData: FloatArray) {
        require(startPos == pos) {
            "$name: a ring cache (window=$capacity) is written at its own position $pos, not $startPos — " +
                "write-through sharing is not supported in ring mode"
        }
        chunkKeys = null
        chunkValues = null
        chunkEnd = -1
        if (newLen > 1 && startPos + newLen > capacity) {
            val held = minOf(startPos, capacity)
            val total = held + newLen
            val ck = FloatArray(nKVHeads * total * headDim)
            val cv = FloatArray(nKVHeads * total * headDim)
            val oldest = startPos - held
            for (h in 0 until nKVHeads) {
                for (s in 0 until held) {
                    val srcOff = (h * capacity + (oldest + s) % capacity) * headDim
                    val dstOff = (h * total + s) * headDim
                    keyBuf.copyInto(ck, dstOff, srcOff, srcOff + headDim)
                    valueBuf.copyInto(cv, dstOff, srcOff, srcOff + headDim)
                }
                val srcOff = h * newLen * headDim
                val dstOff = (h * total + held) * headDim
                kData.copyInto(ck, dstOff, srcOff, srcOff + newLen * headDim)
                vData.copyInto(cv, dstOff, srcOff, srcOff + newLen * headDim)
            }
            chunkKeys = ck
            chunkValues = cv
            chunkLen = total
            chunkEnd = startPos + newLen
        }
        // Only the newest `capacity` rows of the chunk can stay.
        val first = maxOf(0, newLen - capacity)
        for (h in 0 until nKVHeads) {
            for (s in first until newLen) {
                val srcOff = (h * newLen + s) * headDim
                val dstOff = (h * capacity + (startPos + s) % capacity) * headDim
                kData.copyInto(keyBuf, dstOff, srcOff, srcOff + headDim)
                vData.copyInto(valueBuf, dstOff, srcOff, srcOff + headDim)
            }
        }
    }

    /**
     * Build a `[nKVHeads, held, headDim]` tensor view of the positions currently held: the whole
     * prefix, or in ring mode its newest `window` positions.
     */
    internal fun currentView(
        ctx: ExecutionContext,
        dtype: kotlin.reflect.KClass<T>
    ): Pair<Tensor<T, V>, Tensor<T, V>> = sliceView(ctx, dtype, upToPos = pos, sliceHeadDim = headDim)

    /**
     * Build a `[nKVHeads, upToPos, sliceHeadDim]` view of the buffer. Lets a
     * [PaddedSharedPositionalKVCache] wrapper read back only its layer's
     * `headDim` slice from a buffer whose full `headDim` is the shared-group
     * max, and control how many positions to return without mutating the
     * cache's own position counter.
     */
    internal fun sliceView(
        ctx: ExecutionContext,
        dtype: kotlin.reflect.KClass<T>,
        upToPos: Int,
        sliceHeadDim: Int
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        require(ring || upToPos in 0..maxSeqLen) {
            "$name.sliceView: upToPos=$upToPos out of [0, $maxSeqLen]"
        }
        require(sliceHeadDim in 1..headDim) {
            "$name.sliceView: sliceHeadDim=$sliceHeadDim out of [1, $headDim]"
        }
        // The same rows the in-place view exposes, copied out in position order. Without a ring
        // this is the prefix `0 until upToPos`, one contiguous run.
        val src = view(upToPos, sliceHeadDim)
        val rows = src.length
        val outSize = nKVHeads * rows * sliceHeadDim
        val kOut = FloatArray(outSize)
        val vOut = FloatArray(outSize)
        for (h in 0 until nKVHeads) {
            for (s in 0 until rows) {
                val srcOff = src.rowOffset(h, s)
                val dstOff = (h * rows + s) * sliceHeadDim
                src.keys.copyInto(kOut, dstOff, srcOff, srcOff + sliceHeadDim)
                src.values.copyInto(vOut, dstOff, srcOff, srcOff + sliceHeadDim)
            }
        }
        // Wrap the slice as heap-backed DenseFloatArrayTensorData rather than
        // copying into a fresh `MemorySegmentTensorData` via `ctx.fromFloatArray`.
        // The MemSeg path was leaking direct memory: every Gemma 4 attention
        // layer calls `sliceView` once per forward, each call allocating two
        // MemSegs from `Arena.ofAuto()`. Direct memory pressure doesn't trigger
        // GC, so `Cleaner` never runs and the segments accumulate until
        // `-XX:MaxDirectMemorySize` is exhausted (observed: 42 GB direct on a
        // ~190-token agent demo). Heap arrays GC normally and SDPA accepts
        // `FloatArrayTensorData` inputs natively.
        val shape = sk.ainet.lang.tensor.Shape(nKVHeads, rows, sliceHeadDim)
        val kData = DenseFloatArrayTensorData<T>(shape, kOut)
        val vData = DenseFloatArrayTensorData<T>(shape, vOut)
        @Suppress("UNCHECKED_CAST")
        val k: Tensor<T, V> = ctx.fromData(kData as sk.ainet.lang.tensor.data.TensorData<T, V>, dtype)
        @Suppress("UNCHECKED_CAST")
        val v: Tensor<T, V> = ctx.fromData(vData as sk.ainet.lang.tensor.data.TensorData<T, V>, dtype)
        return k to v
    }

    override fun reset() {
        pos = 0
        tracedKeys = null
        tracedValues = null
        chunkKeys = null
        chunkValues = null
        chunkEnd = -1
    }

    /** Copies the rows in use, not the whole buffer. */
    override fun snapshot(): LayerStateSnapshot {
        // A ring fills its rows from 0 too, so the rows in use are a prefix in both modes.
        val rows = minOf(pos, capacity)
        return Snapshot(copyRows(keyBuf, rows, pack = true), copyRows(valueBuf, rows, pack = true), pos, rows, nKVHeads, headDim, if (ring) capacity else null)
    }

    override fun restore(snapshot: LayerStateSnapshot) {
        require(
            snapshot is Snapshot && snapshot.nKVHeads == nKVHeads && snapshot.headDim == headDim &&
                snapshot.ringCapacity == (if (ring) capacity else null),
        ) { "$name: the snapshot is not from a PositionalKVCache with $nKVHeads heads of $headDim and the same window" }
        require(snapshot.rows <= capacity) { "$name: the snapshot holds ${snapshot.rows} positions, more than maxSeqLen=$maxSeqLen" }
        reset()
        copyRows(snapshot.keys, snapshot.rows, pack = false, into = keyBuf)
        copyRows(snapshot.values, snapshot.rows, pack = false, into = valueBuf)
        pos = snapshot.position
    }

    /** Copy the first [rows] rows of every head between a buffer of [capacity] rows per head and a packed array. */
    private fun copyRows(from: FloatArray, rows: Int, pack: Boolean, into: FloatArray = FloatArray(nKVHeads * rows * headDim)): FloatArray {
        val packed = rows * headDim
        val full = capacity * headDim
        for (h in 0 until nKVHeads) {
            val src = h * (if (pack) full else packed)
            from.copyInto(into, h * (if (pack) packed else full), src, src + packed)
        }
        return into
    }

    private class Snapshot(
        val keys: FloatArray,
        val values: FloatArray,
        val position: Int,
        val rows: Int,
        val nKVHeads: Int,
        val headDim: Int,
        val ringCapacity: Int?,
    ) : LayerStateSnapshot

    override val position: Int get() = pos
}

/**
 * Gemma 4-style shared KV cache: writes through to a [PositionalKVCache]
 * delegate at the follower's own step, overwriting whatever was there before.
 * Multiple followers pointing at the same delegate all share its storage; the
 * LAST layer to write at a given step wins for that position, and reads
 * return the delegate's current state (same view every peer sees).
 *
 * Each follower tracks its own position counter so RoPE in
 * [MultiHeadAttention] sees absolute step count (identical for every layer
 * within a single decode step) rather than aliasing through the delegate.
 *
 * [reset] is a no-op on the owner's buffer — only the follower's step
 * counter resets, matching the "owner layer owns the storage lifecycle"
 * convention used by the hand-coded Gemma 4 reference.
 */
public class SharedPositionalKVCache<T : DType, V>(
    public val delegate: PositionalKVCache<T, V>,
    name: String = "SharedPositionalKVCache"
) : KVCache<T, V>(delegate.maxSeqLen, delegate.nKVHeads, delegate.headDim, name) {

    private var pos: Int = 0

    init {
        require(!delegate.ring) { "$name: write-through sharing needs a full-history delegate, '${delegate.name}' is a ring (window=${delegate.window})" }
    }

    // Functional K/V history kept only while tracing (see update()).
    private var tracedKeys: Tensor<T, V>? = null
    private var tracedValues: Tensor<T, V>? = null

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        // Mirror of PositionalKVCache.update's trace-fidelity branch (#193 /
        // SKaiNET#763): the eager path below round-trips K/V through the
        // delegate's heap buffer (writeAt + currentView), bypassing ctx.ops.
        // Under tracing the incoming tensors carry no data, so that path bakes
        // an all-zero constant and disconnects k_proj/v_proj (#194). When
        // recording, wire this follower's K/V functionally instead.
        if (ctx.isRecording) {
            val ops = ctx.ops
            val seqDim = newKey.rank - 2
            val prevK = tracedKeys
            val prevV = tracedValues
            val fullK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = seqDim) else newKey
            val fullV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = seqDim) else newValue
            tracedKeys = fullK
            tracedValues = fullV
            pos += newKey.shape[seqDim]
            return fullK to fullV
        }
        val newLen = newKey.shape[newKey.rank - 2]
        delegate.writeAt(pos, newKey, newValue)
        pos += newLen
        return delegate.currentView(ctx, newKey.dtype)
    }

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? {
        if (ctx.isRecording) return null
        val newLen = newKey.shape[newKey.rank - 2]
        delegate.writeAt(pos, newKey, newValue)
        pos += newLen
        return delegate.view(pos)
    }

    override fun reset() {
        pos = 0
        tracedKeys = null
        tracedValues = null
    }

    override val position: Int get() = pos
}

/**
 * KV cache that forwards reads and writes to another cache instance.
 *
 * Used by Gemma 4 where the last `kvSharedLayers` decoder layers share the
 * KV state of one owner layer — saving memory and compute for long-context
 * models. Every shared follower points at the same [delegate]; calling
 * [update] on any of them writes through the one underlying storage, so all
 * followers see the same cached history.
 *
 * [reset] is a no-op on a follower — the owner layer is responsible for
 * resetting the shared storage at the start of a sequence. This avoids
 * accidentally clearing a cache that other layers still read from.
 */
public class SharedKVCache<T : DType, V>(
    public val delegate: KVCache<T, V>,
    name: String = "SharedKVCache"
) : KVCache<T, V>(delegate.maxSeqLen, delegate.nKVHeads, delegate.headDim, name) {

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> = delegate.update(newKey, newValue, ctx)

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? =
        delegate.updateInPlace(newKey, newValue, ctx)

    override fun reset() {
        // Intentional no-op: the owner layer resets the delegate; followers
        // clearing it would race with other followers still attending to it.
    }

    override val heldWindow: Int? get() = delegate.heldWindow

    override val position: Int get() = delegate.position
}

/**
 * Mixed-head_dim shared positional KV cache. Wraps a [PositionalKVCache]
 * whose `headDim` is the *maximum* head_dim across every layer in the
 * shared group (e.g. Gemma 4 E2B's last-20-layers group contains SLIDING
 * layers at head_dim=256 and GLOBAL layers at head_dim=512, so the delegate
 * is sized at 512).
 *
 * On write, the incoming K/V — produced at this layer's own [layerHeadDim]
 * — is zero-padded up to `delegate.headDim` before writing to the shared
 * slot. On read, the delegate's full `[nKVHeads, upToPos, delegate.headDim]`
 * view is sliced back down to `[nKVHeads, pos, layerHeadDim]` so the
 * attention kernel sees the shapes its projections are dimensioned for.
 *
 * Direct DSL analogue of `HeapGemma4KvCache.store` (pads to `maxKvDim`) and
 * `HeapGemma4KvCache.getKey` (reads `headDim` values from the padded slot)
 * in the hand-coded `Gemma4Runtime`. Position tracking follows
 * [SharedPositionalKVCache]: each wrapper carries its own counter and
 * advances in lockstep with its peers as layers process each token.
 *
 * [reset] resets this wrapper's position counter only — the delegate
 * buffer lifecycle is owned by the outer runtime (matches
 * [SharedPositionalKVCache] / [SharedKVCache]).
 */
public class PaddedSharedPositionalKVCache<T : DType, V>(
    public val delegate: PositionalKVCache<T, V>,
    public val layerHeadDim: Int,
    name: String = "PaddedSharedPositionalKVCache"
) : KVCache<T, V>(delegate.maxSeqLen, delegate.nKVHeads, layerHeadDim, name) {

    private var pos: Int = 0

    // Functional K/V history kept only while tracing (see update()).
    private var tracedKeys: Tensor<T, V>? = null
    private var tracedValues: Tensor<T, V>? = null

    init {
        require(layerHeadDim in 1..delegate.headDim) {
            "$name: layerHeadDim ($layerHeadDim) must be in [1, ${delegate.headDim}]"
        }
        require(!delegate.ring) { "$name: write-through sharing needs a full-history delegate, '${delegate.name}' is a ring (window=${delegate.window})" }
    }

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        // Trace-fidelity branch (#193 / SKaiNET#763 mirror, see #194): the
        // eager path pads via raw copyToFloatArray + ctx.fromData and reads
        // back through the delegate's heap buffer, both of which bypass
        // ctx.ops and bake K=V=0 constants under tracing. When recording,
        // wire the layer's own-head_dim K/V functionally — pad-then-slice-
        // back is an identity on this layer's data, so no ops.pad is needed;
        // the padded shared slot only matters for the eager cross-layer
        // buffer, which no traced peer reads.
        if (ctx.isRecording) {
            val ops = ctx.ops
            val seqDim = newKey.rank - 2
            val prevK = tracedKeys
            val prevV = tracedValues
            val fullK = if (prevK != null) ops.concat(listOf(prevK, newKey), dim = seqDim) else newKey
            val fullV = if (prevV != null) ops.concat(listOf(prevV, newValue), dim = seqDim) else newValue
            tracedKeys = fullK
            tracedValues = fullV
            pos += newKey.shape[seqDim]
            return fullK to fullV
        }
        val newLen = newKey.shape[newKey.rank - 2]
        val paddedK = padHeadDim(newKey, delegate.headDim, ctx)
        val paddedV = padHeadDim(newValue, delegate.headDim, ctx)
        delegate.writeAt(pos, paddedK, paddedV)
        pos += newLen
        return delegate.sliceView(ctx, newKey.dtype, upToPos = pos, sliceHeadDim = layerHeadDim)
    }

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? {
        if (ctx.isRecording) return null
        val newLen = newKey.shape[newKey.rank - 2]
        val paddedK = padHeadDim(newKey, delegate.headDim, ctx)
        val paddedV = padHeadDim(newValue, delegate.headDim, ctx)
        delegate.writeAt(pos, paddedK, paddedV)
        pos += newLen
        return delegate.view(pos, rowHeadDim = layerHeadDim)
    }

    override fun reset() {
        pos = 0
        tracedKeys = null
        tracedValues = null
    }

    override val position: Int get() = pos

    private fun padHeadDim(
        t: Tensor<T, V>,
        targetHeadDim: Int,
        ctx: ExecutionContext
    ): Tensor<T, V> {
        val srcHeadDim = t.shape[t.rank - 1]
        if (srcHeadDim == targetHeadDim) return t
        val nKV = t.shape[0]
        val seq = t.shape[1]
        val srcBuf = t.data.copyToFloatArray()
        val out = FloatArray(nKV * seq * targetHeadDim)
        for (h in 0 until nKV) {
            for (s in 0 until seq) {
                val srcOff = (h * seq + s) * srcHeadDim
                val dstOff = (h * seq + s) * targetHeadDim
                srcBuf.copyInto(out, dstOff, srcOff, srcOff + srcHeadDim)
                // remaining [srcHeadDim, targetHeadDim) stays zero
            }
        }
        // Heap-backed wrap — fromFloatArray would copy into a fresh
        // Arena.ofAuto MemorySegment per call; padHeadDim runs every
        // attention forward when src/target head_dim differ (Gemma 4
        // value-head padding), so direct memory accumulates without GC
        // pressure. Same root cause as commit 319c394.
        val padShape = sk.ainet.lang.tensor.Shape(nKV, seq, targetHeadDim)
        return ctx.fromData(
            sk.ainet.lang.tensor.data.DenseFloatArrayTensorData<T>(padShape, out) as sk.ainet.lang.tensor.data.TensorData<T, V>,
            t.dtype
        )
    }
}

/**
 * Read-only KV-cache wrapper that *discards* the K/V tensors passed to
 * [update] and instead returns the [delegate]'s currently-cached slice (up
 * to the delegate's own `position`).
 *
 * This is the canonical semantic for Gemma 4's "kv-shared" decoder layers
 * (per HF `Gemma4Attention`, transformers 5.6.0): shared layers don't
 * compute or store their own K/V — they reuse the K/V tensors of the
 * **last non-shared layer of the same attention type** (`sliding` or
 * `global`). The non-shared owner writes its K/V to its own
 * [PositionalKVCache] in the usual way; every shared follower of the same
 * type wraps that cache through this class so its `multiHeadAttention`
 * sees the owner's accumulated K/V history.
 *
 * Differences from the older [PaddedSharedPositionalKVCache]:
 *  - **No write-through.** Followers no longer overwrite the delegate's
 *    slot, so consecutive same-position writes from the 20 followers in
 *    the shared group can't clobber the owner's data.
 *  - **No padding.** Each layer-type group has its own owner cache at
 *    that type's actual head_dim — sliding followers share a 256-wide
 *    cache, global followers share a 512-wide cache. No cross-type slot.
 *  - **No own position counter.** The follower advances in lockstep
 *    with the owner via `delegate.position`; whichever non-shared layer
 *    of this type wrote most recently has bumped it for us.
 *
 * @param delegate the owner layer's positional KV cache. Must already
 *   have its position incremented for the current decode step *before*
 *   any follower wrapping it gets called — i.e. the owner layer must
 *   appear earlier in the decoder than any of its followers, which is
 *   always true for Gemma 4 (owners are layers `firstSharedLayer - 1`
 *   or `firstSharedLayer - 2`).
 */
public class OwnerReadOnlyKVCache<T : DType, V>(
    public val delegate: PositionalKVCache<T, V>,
    name: String = "OwnerReadOnlyKVCache"
) : KVCache<T, V>(delegate.maxSeqLen, delegate.nKVHeads, delegate.headDim, name) {

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
        // Trace-fidelity branch (#193 / SKaiNET#763 mirror, see #194): the
        // eager sliceView below reads the owner's heap buffer, which under
        // tracing carries no data — the follower would attend over a baked
        // K=V=0 constant. When recording, return the owner's *traced* K/V
        // history instead, so the exported graph wires the follower's
        // attention to the owner's computed k_proj/v_proj.
        if (ctx.isRecording) {
            val k = delegate.tracedKeys
            val v = delegate.tracedValues
            check(k != null && v != null) {
                "$name: owner cache '${delegate.name}' has no traced K/V history — " +
                    "the owner layer must update before any read-only follower " +
                    "when tracing (kv-shared owners precede followers in Gemma)."
            }
            return k to v
        }
        // Discard newKey/newValue — they came from the follower's own
        // (unused) k_proj/v_proj. Per HF, shared layers don't have those
        // weights at all; in our build the projections still run because
        // GGUF ships their weights, but their output is dropped here.
        return delegate.sliceView(
            ctx,
            newKey.dtype,
            upToPos = delegate.position,
            sliceHeadDim = delegate.headDim
        )
    }

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? =
        if (ctx.isRecording) null else delegate.view(delegate.position)

    override fun reset() {
        // No-op: the owner layer resets the delegate; clearing it from a
        // follower would race with other followers still attending.
    }

    override val heldWindow: Int? get() = delegate.heldWindow

    override val position: Int get() = delegate.position
}
