package sk.ainet.lang.nn.transformer

/**
 * A heap view over a cache's K/V prefix, read in place by the fused attention kernels
 * (SKEEP-005). Head `g`, position `s`, element `d` of the keys lives at
 * `keys[g * headStride + s * rowStride + d]` for `s < length`, `d < headDim`; values likewise.
 *
 * `headStride` is the *buffer's* per-head stride: `maxSeqLen * headDim` when the view aliases a
 * [PositionalKVCache] buffer, `length * headDim` for a copied view. `rowStride` is normally
 * `headDim`; a padded shared cache may carry a wider row than the layer's `headDim`.
 *
 * A view over a ring buffer (a [PositionalKVCache] with a `window`) keeps the same logical
 * addressing — position `0` is the oldest one held, `length - 1` the newest — but the rows sit in
 * two physical runs once the ring has wrapped: logical position `s` is physical row
 * `ringStart + s`, minus `ringCapacity` from [wrapAt] on. The kernels walk the two runs in order,
 * so nothing is copied together. Such views are made by the cache only.
 *
 * The arrays are read-only for the duration of an attention forward; the coordinator writes the
 * new position before handing the view to any task.
 */
public class KVBufferView internal constructor(
    public val keys: FloatArray,
    public val values: FloatArray,
    public val length: Int,
    public val headStride: Int,
    public val rowStride: Int,
    public val headDim: Int,
    /** Physical row of logical position 0; `0` unless the view is over a wrapped ring. */
    internal val ringStart: Int,
    /** Rows per head in the ring buffer, or `0` when the view is not over a ring. */
    internal val ringCapacity: Int,
) {
    /** A view whose positions are one contiguous run per head. */
    public constructor(
        keys: FloatArray,
        values: FloatArray,
        length: Int,
        headStride: Int,
        rowStride: Int,
        headDim: Int,
    ) : this(keys, values, length, headStride, rowStride, headDim, ringStart = 0, ringCapacity = 0)

    init {
        require(length >= 0) { "KVBufferView: negative length $length" }
        require(headDim in 1..rowStride) { "KVBufferView: headDim=$headDim must be within rowStride=$rowStride" }
        require(ringCapacity >= 0 && (ringCapacity == 0 && ringStart == 0 || ringStart in 0 until ringCapacity)) {
            "KVBufferView: ringStart=$ringStart outside ring of $ringCapacity rows"
        }
        require(ringCapacity == 0 || length <= ringCapacity) { "KVBufferView: length=$length exceeds ring of $ringCapacity rows" }
    }

    /** The first logical position stored in the second physical run; `>= length` when there is one run. */
    internal val wrapAt: Int get() = if (ringCapacity == 0) Int.MAX_VALUE else ringCapacity - ringStart

    /** True when the positions sit in two physical runs. */
    internal val wraps: Boolean get() = wrapAt < length

    /** Offset of row `s` of head `g` in [keys] / [values]. */
    internal fun rowOffset(g: Int, s: Int): Int {
        val row = if (s < wrapAt) ringStart + s else ringStart + s - ringCapacity
        return g * headStride + row * rowStride
    }

    public companion object {
        /** A view over `[nKVHeads, length, headDim]` heads-first contiguous arrays (the copied form). */
        public fun contiguous(keys: FloatArray, values: FloatArray, length: Int, headDim: Int): KVBufferView =
            KVBufferView(keys, values, length, headStride = length * headDim, rowStride = headDim, headDim = headDim)
    }
}
