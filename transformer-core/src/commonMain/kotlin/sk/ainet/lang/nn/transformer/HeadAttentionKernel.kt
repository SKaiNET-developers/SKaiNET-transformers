package sk.ainet.lang.nn.transformer

import kotlin.math.exp

/**
 * Scalar per-head attention kernels (SKEEP-005). One call handles one query head; heads are the
 * schedule's units and write disjoint output slices, so any number of them may run concurrently
 * as long as each task brings its own [scores] scratch. The loop and rounding order is exactly
 * the pre-schedule `fusedDecodeAttention` (decode) and the engine's `scaledDotProductAttention`
 * (prefill): a scheduled forward is bit-identical to a sequential one.
 *
 * [scoreKeys] and [addValues] interleave independent sums, which changes the order of the work and
 * not the order inside any one sum, so they have the bits of the plain loops.
 */
internal object ScalarHeadAttentionKernel {

    /**
     * `scores[ki] = (q · K[ki]) * scale` for the keys `[from, to)`, key `ki` at
     * `k[base + ki * stride]`; returns the largest of them and [max]. Four keys at a time: a
     * strictly ordered float sum waits for its last addition at every step, and four of them
     * share that wait.
     */
    private fun scoreKeys(
        q: FloatArray, qOff: Int,
        k: FloatArray, base: Int, stride: Int,
        from: Int, to: Int, headDim: Int, scale: Float,
        scores: FloatArray, max: Float,
    ): Float {
        var maxV = max
        var ki = from
        while (ki + 4 <= to) {
            val k0 = base + ki * stride
            val k1 = k0 + stride
            val k2 = k1 + stride
            val k3 = k2 + stride
            var d0 = 0f
            var d1 = 0f
            var d2 = 0f
            var d3 = 0f
            for (d in 0 until headDim) {
                val x = q[qOff + d]
                d0 += x * k[k0 + d]
                d1 += x * k[k1 + d]
                d2 += x * k[k2 + d]
                d3 += x * k[k3 + d]
            }
            scores[ki] = d0 * scale
            scores[ki + 1] = d1 * scale
            scores[ki + 2] = d2 * scale
            scores[ki + 3] = d3 * scale
            for (i in ki until ki + 4) if (scores[i] > maxV) maxV = scores[i]
            ki += 4
        }
        while (ki < to) {
            val kOff = base + ki * stride
            var dot = 0f
            for (d in 0 until headDim) dot += q[qOff + d] * k[kOff + d]
            val s = dot * scale
            scores[ki] = s
            if (s > maxV) maxV = s
            ki++
        }
        return maxV
    }

    /**
     * `out[outOff + d] += scores[ki] * V[ki][d]` for the keys `[from, to)` in ascending order.
     * Row by row, so that V is read in memory order and the inner loop vectorises.
     */
    private fun addValues(
        v: FloatArray, base: Int, stride: Int,
        from: Int, to: Int, headDim: Int,
        scores: FloatArray,
        out: FloatArray, outOff: Int,
    ) {
        for (ki in from until to) {
            val weight = scores[ki]
            val vOff = base + ki * stride
            for (d in 0 until headDim) out[outOff + d] += weight * v[vOff + d]
        }
    }

    /**
     * Decode: one query row `q[qOff until qOff + headDim]` against KV group [g] of [kv]. Writes
     * `out[outOff until outOff + headDim]`; uses `scores[0 until kv.length]`. Softmax as
     * `Σ e·v` then `· 1/sum` — the fused decode order. [kv] must be one contiguous run per
     * head, not a ring view.
     */
    fun decodeHead(
        q: FloatArray, qOff: Int,
        kv: KVBufferView, g: Int,
        scale: Float,
        scores: FloatArray,
        out: FloatArray, outOff: Int,
    ) {
        // Decode is for layers without a window, and only windowed layers read a ring.
        require(kv.ringCapacity == 0) { "decodeHead: a ring view needs the windowed kernel (prefillRows)" }
        val headDim = kv.headDim
        val seqKV = kv.length
        val rs = kv.rowStride
        val base = g * kv.headStride
        val maxV = scoreKeys(q, qOff, kv.keys, base, rs, 0, seqKV, headDim, scale, scores, Float.NEGATIVE_INFINITY)
        var sum = 0f
        for (ki in 0 until seqKV) {
            val e = exp(scores[ki] - maxV)
            scores[ki] = e
            sum += e
        }
        val inv = if (sum > 0f) 1f / sum else 0f
        out.fill(0f, outOff, outOff + headDim)
        addValues(kv.values, base, rs, 0, seqKV, headDim, scores, out, outOff)
        for (d in 0 until headDim) out[outOff + d] *= inv
    }

    /**
     * Prefill: query rows `[qi0, qi1)` of head `h` (row `qi` at `q[qBase + qi * qRowStride]`)
     * against KV group [g]. Keys outside the causal / sliding-window band are excluded by loop
     * bounds — bit-identical to the engine's `-inf` additive mask, since `exp(-inf - max) == 0f`
     * and `0f * v` adds exactly nothing. Softmax divides in place then accumulates — the engine
     * SDPA order. Output row `qi` lands at `out[qi * outRowStride + outOff]`.
     * `absOffset` is the absolute position of query row 0 (`seqKV - seqQ` for a causal prefill).
     */
    fun prefillRows(
        q: FloatArray, qBase: Int, qRowStride: Int,
        qi0: Int, qi1: Int,
        kv: KVBufferView, g: Int,
        scale: Float,
        causal: Boolean, absOffset: Int,
        window: Int?, rightContext: Int,
        scores: FloatArray,
        out: FloatArray, outOff: Int, outRowStride: Int,
    ) {
        val headDim = kv.headDim
        val seqKV = kv.length
        val rs = kv.rowStride
        val base = g * kv.headStride
        val k = kv.keys
        val v = kv.values
        // A ring view holds its positions in two physical runs: logical keys below `wrapAt` start
        // at `base0`, the rest at `base1`. With one run `base0 == base` and the second run is
        // empty, so the loops below are the single-run loops with the same arithmetic and order.
        val wrapAt = kv.wrapAt
        val base0 = base + kv.ringStart * rs
        val base1 = base0 - kv.ringCapacity * rs
        for (qi in qi0 until qi1) {
            val absQ = absOffset + qi
            var lo = 0
            var hi = seqKV                      // exclusive
            if (window != null) {
                // The band subsumes causality (and may look `rightContext` keys ahead), exactly
                // like the sliding mask that replaces SDPA's causal path on the general route.
                lo = maxOf(lo, absQ - window + 1)
                hi = minOf(hi, absQ + rightContext + 1)
            } else if (causal) {
                hi = minOf(hi, absQ + 1)
            }
            val qOff = qBase + qi * qRowStride
            val oOff = outOff + qi * outRowStride
            if (hi <= lo) {
                // The band lies entirely outside the returned keys (a sliding cache that holds
                // fewer positions than the prefill is long). The engine path adds -1e30 to every
                // score, which makes them all equal, so softmax is uniform: reproduce that
                // exactly — mean of V over all keys, engine summation order.
                val w = 1f / seqKV.toFloat()
                val all = minOf(seqKV, wrapAt)
                for (d in 0 until headDim) {
                    var sum = 0f
                    for (ki in 0 until all) sum += w * v[base0 + ki * rs + d]
                    for (ki in all until seqKV) sum += w * v[base1 + ki * rs + d]
                    out[oOff + d] = sum
                }
                continue
            }
            // `[lo, mid)` is in the first run, `[mid, hi)` in the second.
            val mid = minOf(hi, maxOf(lo, wrapAt))
            var maxV = scoreKeys(q, qOff, k, base0, rs, lo, mid, headDim, scale, scores, Float.NEGATIVE_INFINITY)
            maxV = scoreKeys(q, qOff, k, base1, rs, mid, hi, headDim, scale, scores, maxV)
            var sumExp = 0f
            for (ki in lo until hi) {
                val e = exp(scores[ki] - maxV)
                scores[ki] = e
                sumExp += e
            }
            if (sumExp > 0f) for (ki in lo until hi) scores[ki] /= sumExp
            out.fill(0f, oOff, oOff + headDim)
            addValues(v, base0, rs, lo, mid, headDim, scores, out, oOff)
            addValues(v, base1, rs, mid, hi, headDim, scores, out, oOff)
        }
    }
}
