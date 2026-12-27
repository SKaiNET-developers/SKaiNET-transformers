package sk.ainet.apps.llm

import sk.ainet.backend.api.kernel.KernelRegistry

/** The activation rows of one chunk, ready to be multiplied with blocks of decoded weight rows. */
internal fun interface ChunkActivations {
    /** `out[r, t]` = weight row `r` times activation row `t`. Several threads may call this at once. */
    fun times(weights: FloatArray, rows: Int, out: FloatArray)
}

/**
 * [tokens] rows of [inputs] floats, from [at] on in [activation]; `null` without a dense FP32 kernel.
 * The result is valid until the next call on this thread.
 */
internal expect fun chunkActivations(activation: FloatArray, at: Int, tokens: Int, inputs: Int): ChunkActivations?

/** Through the kernel every platform has, which may copy the activations on each product. */
internal fun arrayChunkActivations(activation: FloatArray, at: Int, tokens: Int, inputs: Int): ChunkActivations? {
    val dense = KernelRegistry.bestAvailable()?.takeIf { it.priority > 0 }?.matmulFp32Wt() ?: return null
    return ChunkActivations { weights, rows, out -> dense.matmulWt(weights, 0, activation, at, out, 0, rows, tokens, inputs) }
}
