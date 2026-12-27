package sk.ainet.apps.kllama

import kotlin.math.sqrt
import sk.ainet.apps.llm.KvCache
import sk.ainet.apps.llm.HeapKvCache
import sk.ainet.apps.llm.RopeType
import sk.ainet.apps.llm.applyRopeRotation
import sk.ainet.apps.llm.softmaxInPlace
import sk.ainet.context.ExecutionContext
import sk.ainet.models.llama.AttentionBackend
import sk.ainet.models.llama.LlamaRuntimeWeights
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * CPU-based attention backend using FloatArray operations.
 *
 * Extracts Q/K/V to CPU buffers, applies RoPE, stores into a KvCache,
 * and computes GQA attention with explicit loops.
 *
 * @param ctx ExecutionContext for tensor creation
 * @param weights Model weights (for RoPE freq tables and metadata)
 * @param kvCache KV cache implementation (uses HeapKvCache if null)
 * @param ropeFreqBase Base frequency for RoPE positional encoding
 */
public class CpuAttentionBackend<T : DType>(
    private val ctx: ExecutionContext,
    private val weights: LlamaRuntimeWeights<T>,
    private val dtype: KClass<T>,
    kvCache: KvCache? = null,
    private val ropeFreqBase: Float = 10000f,
    maxContextLength: Int? = null,
    private val ropeType: RopeType = when (weights.metadata.ropeMode) {
        sk.ainet.lang.nn.transformer.RoPEMode.SPLIT_HALF -> RopeType.HALF_SPLIT
        sk.ainet.lang.nn.transformer.RoPEMode.INTERLEAVED -> RopeType.INTERLEAVED
        sk.ainet.lang.nn.transformer.RoPEMode.SPLIT_HALF_CONTIGUOUS ->
            throw IllegalArgumentException("CpuAttentionBackend has no contiguous partial RoPE")
        null -> RopeType.forArchitecture(weights.metadata.architecture)
    }
) : AttentionBackend<T> {

    private val dim = weights.metadata.embeddingLength
    private val seqLen = maxContextLength?.let { minOf(it, weights.metadata.contextLength) }
        ?: weights.metadata.contextLength
    private val nLayers = weights.metadata.blockCount
    private val nHeads = weights.metadata.headCount
    private val nKvHeads = weights.metadata.kvHeadCount
    private val headSize = dim / nHeads
    private val kvDim = nKvHeads * headSize
    private val ropeDim = weights.metadata.ropeDimensionCount ?: headSize
    private val nHeadsPerKv = nHeads / nKvHeads

    private val cache: KvCache = kvCache ?: HeapKvCache(nLayers, seqLen, kvDim)

    /** Pre-allocated score buffer reused across heads/tokens to avoid per-head allocation. */
    private val scoreBuffer = FloatArray(seqLen)

    override fun attention(
        q: Tensor<T, Float>,
        k: Tensor<T, Float>,
        v: Tensor<T, Float>,
        layerIdx: Int,
        position: Int
    ): Tensor<T, Float> {
        val qBuf = q.expectFloatBuffer()
        val kBuf = k.expectFloatBuffer()
        val vBuf = v.expectFloatBuffer()

        applyRopeGqa(qBuf, kBuf, position)
        cache.store(layerIdx, position, kBuf, 0, vBuf, 0)

        val attnOutRaw = attentionGqa(layerIdx, qBuf, position)
        return ctx.fromFloatArray<T, Float>(Shape(1, dim), dtype, attnOutRaw)
    }

    override fun batchAttention(
        q: Tensor<T, Float>,
        k: Tensor<T, Float>,
        v: Tensor<T, Float>,
        layerIdx: Int,
        startPos: Int,
    ): Tensor<T, Float> {
        val batchSize = q.shape[0]
        val qAll = q.expectFloatBuffer()
        val kAll = k.expectFloatBuffer()
        val vAll = v.expectFloatBuffer()

        val result = FloatArray(batchSize * dim)

        for (i in 0 until batchSize) {
            ctx.scratch.scope {
                val pos = startPos + i

                // Extract per-token slices
                val qBuf = qAll.copyOfRange(i * dim, (i + 1) * dim)
                val kBuf = kAll.copyOfRange(i * kvDim, (i + 1) * kvDim)
                val vBuf = vAll.copyOfRange(i * kvDim, (i + 1) * kvDim)

                // RoPE + KV cache store
                applyRopeGqa(qBuf, kBuf, pos)
                cache.store(layerIdx, pos, kBuf, 0, vBuf, 0)

                // Attention with causal mask (attend to 0..pos); use a pooled
                // output buffer that is recycled on scope exit.
                val attnOut = ctx.scratch.acquireFloatZeroed(dim)
                attentionGqaInto(layerIdx, qBuf, pos, attnOut)
                attnOut.copyInto(result, i * dim)
            }
        }

        return ctx.fromFloatArray<T, Float>(Shape(batchSize, dim), dtype, result)
    }

    override fun reset() {
        cache.reset()
    }

    private fun applyRopeGqa(qBuf: FloatArray, kBuf: FloatArray, pos: Int) {
        val ropeReal = weights.ropeFreqReal?.expectFloatBuffer()
        val ropeImag = weights.ropeFreqImag?.expectFloatBuffer()
        val ropeStride = headSize / 2

        require(headSize % 2 == 0) { "RoPE requires even head size; got $headSize" }

        applyRopeRotation(qBuf, nHeads, headSize, ropeDim, pos, ropeFreqBase, ropeReal, ropeImag, ropeStride, ropeType = ropeType)
        applyRopeRotation(kBuf, nKvHeads, headSize, ropeDim, pos, ropeFreqBase, ropeReal, ropeImag, ropeStride, ropeType = ropeType)
    }

    private fun attentionGqa(layerIdx: Int, qBuf: FloatArray, pos: Int): FloatArray =
        attentionGqaInto(layerIdx, qBuf, pos, FloatArray(dim))

    /**
     * GQA attention that accumulates into a caller-provided buffer. [out] must be
     * sized at least [dim] and zeroed by the caller — enables ScratchPool reuse
     * without forcing a clear on every acquire.
     */
    private fun attentionGqaInto(layerIdx: Int, qBuf: FloatArray, pos: Int, out: FloatArray): FloatArray {
        val scale = 1f / sqrt(headSize.toDouble()).toFloat()
        val scores = scoreBuffer // reuse pre-allocated buffer

        for (h in 0 until nHeads) {
            val qHeadOffset = h * headSize
            val kvHeadIdx = h / nHeadsPerKv
            val kvHeadOffset = kvHeadIdx * headSize

            for (t in 0..pos) {
                var score = 0f
                for (i in 0 until headSize) {
                    score += qBuf[qHeadOffset + i] * cache.getKey(layerIdx, t, kvHeadOffset, i)
                }
                scores[t] = score * scale
            }

            softmaxInPlace(scores, pos + 1)

            for (t in 0..pos) {
                val weight = scores[t]
                for (i in 0 until headSize) {
                    out[qHeadOffset + i] += weight * cache.getValue(layerIdx, t, kvHeadOffset, i)
                }
            }
        }
        return out
    }

    private fun Tensor<T, Float>.expectFloatBuffer(): FloatArray {
        val data = this.data
        if (data is FloatArrayTensorData<*>) return data.buffer
        return data.copyToFloatArray()
    }
}
