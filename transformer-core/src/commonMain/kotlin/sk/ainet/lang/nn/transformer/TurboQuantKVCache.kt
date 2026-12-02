package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.ops.turboquant.RandomRotation
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantBlock
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantCodec
import sk.ainet.lang.tensor.ops.turboquant.TurboQuantConfig
import sk.ainet.lang.types.DType

/**
 * Named key/value bit budgets for a [TurboQuantKVCache]. Keys decide where attention looks, so
 * they tolerate less error than values; the presets differ mainly in how many bits the keys get.
 *
 * @property id the name used in configuration and on command lines
 * @property keyConfig codec configuration for keys
 * @property valueConfig codec configuration for values
 */
public enum class TurboQuantKvPreset(
    public val id: String,
    public val keyConfig: TurboQuantConfig,
    public val valueConfig: TurboQuantConfig,
) {
    /** 8-bit keys, 4-bit values: the conservative choice. */
    SAFE_LOWBIT("safe-lowbit", TurboQuantConfig.polarOnly(bits = 8), TurboQuantConfig.polarOnly(bits = 4)),

    /** 4-bit keys and values. */
    BALANCED("balanced", TurboQuantConfig.polarOnly(bits = 4), TurboQuantConfig.polarOnly(bits = 4)),

    /** 3-bit keys and values: smallest, with a visible effect on attention. */
    EXPERIMENTAL_MAX("experimental-max", TurboQuantConfig.polarOnly(bits = 3), TurboQuantConfig.polarOnly(bits = 3));

    public companion object {
        /** The preset with this [id]. */
        public fun byId(id: String): TurboQuantKvPreset =
            entries.firstOrNull { it.id == id }
                ?: throw IllegalArgumentException("Unknown TurboQuant KV preset '$id'. Available: ${entries.map { it.id }}")
    }
}

/**
 * KV cache that stores every K and V row as a TurboQuant block (rotation, low-bit scalar
 * quantization, optional QJL residual — the engine's [TurboQuantCodec]) and decodes the history
 * when attention reads it.
 *
 * It keeps the full history, like [PositionalKVCache] without a window, and is meant for the
 * layers where that history is long (global attention). Rows are encoded once, on write, one
 * block per head and position; a `null` config keeps that side as plain floats.
 *
 * **What attention reads.** Each [update] decodes all cached rows into fresh
 * `[nKVHeads, position, headDim]` arrays, the newly written rows included, so a position gives the
 * same K/V whether it arrived alone or in a prefill chunk. The fused path reads those arrays as a
 * contiguous [KVBufferView]; the general path gets them as tensors. Attention output therefore
 * differs from an uncompressed cache by the codec's error, not bit for bit.
 *
 * **Cost.** The decoded arrays live for one attention call, so at any time one layer's history is
 * held as floats while all other layers stay compressed. Decoding is `O(position × headDim)` per
 * layer per step: this cache trades decode time for memory.
 *
 * While recording, K/V are wired functionally and nothing is encoded, exactly as in
 * [PositionalKVCache], so an export carries the computed projections.
 *
 * @param keyConfig codec configuration for keys, or `null` to store keys as floats
 * @param valueConfig codec configuration for values, or `null` to store values as floats
 * @param seed distinguishes the rotations of this cache from other caches (for example the layer
 *   index); the rotation of a row also depends on its head and position
 */
public class TurboQuantKVCache<T : DType, V>(
    maxSeqLen: Int,
    nKVHeads: Int,
    headDim: Int,
    public val keyConfig: TurboQuantConfig?,
    public val valueConfig: TurboQuantConfig?,
    name: String = "TurboQuantKVCache",
    private val seed: Int = 0,
) : KVCache<T, V>(maxSeqLen, nKVHeads, headDim, name) {

    /** A cache with the key and value budgets of [preset]. */
    public constructor(
        maxSeqLen: Int,
        nKVHeads: Int,
        headDim: Int,
        preset: TurboQuantKvPreset,
        name: String = "TurboQuantKVCache",
        seed: Int = 0,
    ) : this(maxSeqLen, nKVHeads, headDim, preset.keyConfig, preset.valueConfig, name, seed)

    /** One side (keys or values): row `(h, p)` at index `h * maxSeqLen + p`, encoded or plain. */
    private inner class Rows(val config: TurboQuantConfig?, val seedMask: Int) {
        val blocks: Array<TurboQuantBlock?>? = if (config != null) arrayOfNulls(nKVHeads * maxSeqLen) else null
        val plain: Array<FloatArray?>? = if (config == null) arrayOfNulls(nKVHeads * maxSeqLen) else null
        var bytes: Long = 0

        /** Stores `[nKVHeads, newLen, headDim]` rows starting at position [startPos]. */
        fun write(startPos: Int, newLen: Int, data: FloatArray) {
            for (h in 0 until nKVHeads) {
                for (s in 0 until newLen) {
                    val off = (h * newLen + s) * headDim
                    val row = data.copyOfRange(off, off + headDim)
                    val idx = h * maxSeqLen + startPos + s
                    if (config != null) {
                        val rowSeed = RandomRotation.seedFor(seed, h, startPos + s) xor seedMask
                        val block = TurboQuantCodec.encode(row, config.copy(seed = rowSeed))
                        blocks!![idx] = block
                        bytes += block.sizeInBytes
                    } else {
                        plain!![idx] = row
                        bytes += 4L * headDim
                    }
                }
            }
        }

        /** Positions `0 until upTo` of every head, decoded, as `[nKVHeads, upTo, headDim]`. */
        fun read(upTo: Int): FloatArray {
            val out = FloatArray(nKVHeads * upTo * headDim)
            for (h in 0 until nKVHeads) {
                for (p in 0 until upTo) {
                    val idx = h * maxSeqLen + p
                    val row = if (blocks != null) TurboQuantCodec.decode(blocks[idx]!!) else plain!![idx]!!
                    row.copyInto(out, (h * upTo + p) * headDim)
                }
            }
            return out
        }

        fun clear() {
            blocks?.fill(null)
            plain?.fill(null)
            bytes = 0
        }
    }

    private val keys = Rows(keyConfig, seedMask = 0)
    private val values = Rows(valueConfig, seedMask = 0x5A5A5A5A)
    private var pos: Int = 0

    // Functional K/V history kept only while tracing (see PositionalKVCache.update).
    private var tracedKeys: Tensor<T, V>? = null
    private var tracedValues: Tensor<T, V>? = null

    /**
     * Bytes of K/V payload held now: packed codes, scales and seeds of the encoded rows, plus
     * four bytes per element of a side stored as floats. Object headers are not counted.
     */
    public val storedBytes: Long get() = keys.bytes + values.bytes

    /** Bytes the same history takes as plain floats: `2 × position × nKVHeads × headDim × 4`. */
    public val denseBytes: Long get() = 2L * pos * nKVHeads * headDim * 4

    override fun update(
        newKey: Tensor<T, V>,
        newValue: Tensor<T, V>,
        ctx: ExecutionContext
    ): Pair<Tensor<T, V>, Tensor<T, V>> {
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
        write(newKey, newValue)
        val shape = Shape(nKVHeads, pos, headDim)
        @Suppress("UNCHECKED_CAST")
        val k = ctx.fromData(DenseFloatArrayTensorData<T>(shape, keys.read(pos)) as TensorData<T, V>, newKey.dtype)
        @Suppress("UNCHECKED_CAST")
        val v = ctx.fromData(DenseFloatArrayTensorData<T>(shape, values.read(pos)) as TensorData<T, V>, newValue.dtype)
        return k to v
    }

    override fun updateInPlace(newKey: Tensor<T, V>, newValue: Tensor<T, V>, ctx: ExecutionContext): KVBufferView? {
        if (ctx.isRecording) return null
        write(newKey, newValue)
        return KVBufferView.contiguous(keys.read(pos), values.read(pos), pos, headDim)
    }

    private fun write(newKey: Tensor<T, V>, newValue: Tensor<T, V>) {
        val newLen = newKey.shape[newKey.rank - 2]
        require(pos + newLen <= maxSeqLen) { "$name overflow: position=$pos newLen=$newLen maxSeqLen=$maxSeqLen" }
        for (t in listOf(newKey, newValue)) {
            require(t.shape[t.rank - 1] == headDim && t.shape[t.rank - 3] == nKVHeads && t.shape[t.rank - 2] == newLen) {
                "$name: expected [$nKVHeads, $newLen, $headDim] rows, got ${t.shape}"
            }
        }
        keys.write(pos, newLen, newKey.data.copyToFloatArray())
        values.write(pos, newLen, newValue.data.copyToFloatArray())
        pos += newLen
    }

    override fun reset() {
        pos = 0
        keys.clear()
        values.clear()
        tracedKeys = null
        tracedValues = null
    }

    override val position: Int get() = pos
}
