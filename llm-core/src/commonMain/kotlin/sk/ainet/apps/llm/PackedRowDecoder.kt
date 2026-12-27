package sk.ainet.apps.llm

import sk.ainet.lang.tensor.storage.TensorEncoding

/**
 * Decodes whole GGML blocks to floats in plain loops over a byte array, for code that decodes a
 * weight while it computes. The engine's own decoder does the same block by block with checks per
 * element; `PackedRowDecoderTest` holds both to equal values.
 */
internal enum class PackedRowDecoder(val blockSize: Int, val bytesPerBlock: Int) {
    Q8_0(32, 34) {
        override fun block(src: ByteArray, at: Int, out: FloatArray, o: Int, scratch: FloatArray) {
            val d = half(src, at)
            for (i in 0 until 32) out[o + i] = src[at + 2 + i] * d
        }
    },

    /** d, dmin, 12 bytes of scales and minimums, 128 bytes of 4-bit codes. */
    Q4_K(256, 144) {
        override fun block(src: ByteArray, at: Int, out: FloatArray, o: Int, scratch: FloatArray) {
            scalesAndMinimums(src, at, scratch)
            for (half in 0 until 8) {
                val scale = scratch[half]
                val min = scratch[8 + half]
                val codes = at + 16 + (half shr 1) * 32
                val shift = (half and 1) * 4
                val to = o + half * 32
                for (i in 0 until 32) out[to + i] = ((src[codes + i].toInt() ushr shift) and 15) * scale - min
            }
        }
    },

    /** As [Q4_K], with 32 bytes of fifth bits between the scales and the codes. */
    Q5_K(256, 176) {
        override fun block(src: ByteArray, at: Int, out: FloatArray, o: Int, scratch: FloatArray) {
            scalesAndMinimums(src, at, scratch)
            for (half in 0 until 8) {
                val scale = scratch[half]
                val min = scratch[8 + half]
                val codes = at + 48 + (half shr 1) * 32
                val shift = (half and 1) * 4
                val to = o + half * 32
                for (i in 0 until 32) {
                    val low = (src[codes + i].toInt() ushr shift) and 15
                    val high = (src[at + 16 + i].toInt() ushr half) and 1
                    out[to + i] = (low or (high shl 4)) * scale - min
                }
            }
        }
    },

    /** 128 bytes of low nibbles, 64 bytes of upper bit pairs, 16 signed scales, d. */
    Q6_K(256, 210) {
        override fun block(src: ByteArray, at: Int, out: FloatArray, o: Int, scratch: FloatArray) {
            val d = half(src, at + 208)
            for (part in 0 until 8) {
                val low = at + (part shr 2) * 64 + (part and 1) * 32
                val high = at + 128 + (part shr 2) * 32
                val lowShift = ((part shr 1) and 1) * 4
                val highShift = (part and 3) * 2
                for (group in 0 until 2) {
                    val scale = src[at + 192 + part * 2 + group] * d
                    val first = group * 16
                    val to = o + part * 32 + first
                    for (i in 0 until 16) {
                        val l = (src[low + first + i].toInt() ushr lowShift) and 15
                        val h = (src[high + first + i].toInt() ushr highShift) and 3
                        out[to + i] = ((l or (h shl 4)) - 32) * scale
                    }
                }
            }
        }
    };

    /** One block at byte [at] of [src] into `out[o, o + blockSize)`; [scratch] holds 16 floats. */
    protected abstract fun block(src: ByteArray, at: Int, out: FloatArray, o: Int, scratch: FloatArray)

    /** [blocks] consecutive blocks from byte 0 of [src] into [out] from [outAt] on. */
    fun decode(src: ByteArray, blocks: Int, out: FloatArray, outAt: Int, scratch: FloatArray) {
        for (b in 0 until blocks) block(src, b * bytesPerBlock, out, outAt + b * blockSize, scratch)
    }

    companion object {
        const val SCRATCH = 16

        /** `null` for an encoding without a decoder here. */
        fun orNull(encoding: TensorEncoding): PackedRowDecoder? = when (encoding) {
            TensorEncoding.Q8_0 -> Q8_0
            TensorEncoding.Q4_K -> Q4_K
            TensorEncoding.Q5_K -> Q5_K
            TensorEncoding.Q6_K -> Q6_K
            else -> null
        }

        /** The little-endian half float at [at]. */
        fun half(src: ByteArray, at: Int): Float {
            val bits = (src[at].toInt() and 0xFF) or ((src[at + 1].toInt() and 0xFF) shl 8)
            val exponent = (bits ushr 10) and 0x1F
            val fraction = bits and 0x3FF
            val size = when (exponent) {
                0 -> fraction * (1f / (1 shl 24))
                31 -> if (fraction == 0) Float.POSITIVE_INFINITY else Float.NaN
                else -> Float.fromBits(((exponent + 112) shl 23) or (fraction shl 13))
            }
            return if (bits and 0x8000 != 0) -size else size
        }

        /** The eight scales, then the eight minimums, of a Q4_K or Q5_K block: 6 bits each. */
        private fun scalesAndMinimums(src: ByteArray, at: Int, into: FloatArray) {
            val d = half(src, at)
            val dMin = half(src, at + 2)
            for (i in 0 until 4) {
                val s = src[at + 4 + i].toInt() and 0xFF
                val m = src[at + 8 + i].toInt() and 0xFF
                val rest = src[at + 12 + i].toInt() and 0xFF
                into[i] = (s and 63) * d
                into[4 + i] = ((rest and 15) or ((s ushr 6) shl 4)) * d
                into[8 + i] = (m and 63) * dMin
                into[12 + i] = ((rest ushr 4) or ((m ushr 6) shl 4)) * dMin
            }
        }
    }
}
