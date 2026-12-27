package sk.ainet.lang.nn.transformer

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * The float array loops of [GatedDeltaNet]. Every function writes only the range it is given, so
 * calls for different channels or heads may run at the same time. Inner loops run along one row
 * without a running sum where possible, which the JIT turns into vector code.
 */
internal object DeltaNetKernel {

    fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

    private fun silu(x: Float): Float = x / (1f + exp(-x))

    /** `exp(decay * softplus(x))`: how much of the memory stays. */
    fun fade(decay: Float, x: Float): Float {
        // softplus without overflow for large x and without losing small results.
        val d = x.toDouble()
        val softplus = if (d > 30.0) d else ln(1.0 + exp(d))
        return exp(decay * softplus).toFloat()
    }

    /**
     * Causal depthwise convolution, then SiLU, for channels `[from, to)`. Row `t` of [x] starts at
     * `t * stride`; [history] holds the `steps - 1` rows before row 0; [kernel] is `[steps, channels]`.
     */
    fun convolve(
        x: FloatArray, stride: Int, tokens: Int,
        history: FloatArray, kernel: FloatArray, steps: Int, channels: Int,
        from: Int, to: Int, out: FloatArray,
    ) {
        for (t in 0 until tokens) {
            val row = t * channels
            for (s in 0 until steps) {
                val source = t - (steps - 1) + s
                val src = if (source < 0) history else x
                val base = if (source < 0) (source + steps - 1) * channels else source * stride
                val w = s * channels
                for (c in from until to) out[row + c] += kernel[w + c] * src[base + c]
            }
            for (c in from until to) out[row + c] = silu(out[row + c])
        }
    }

    /** `x * scale / sqrt(sum(x^2) + 1e-6)` in place. */
    fun normalize(x: FloatArray, at: Int, size: Int, scale: Double) {
        var sum = 0.0
        for (i in at until at + size) sum += x[i].toDouble() * x[i]
        val factor = (scale / sqrt(sum + 1e-6)).toFloat()
        for (i in at until at + size) x[i] *= factor
    }

    /**
     * The arrays of one head's delta rule, `size` long. A memory row is copied to [row] and back: when
     * all arrays of a loop share one index, the JIT knows that they cannot overlap and uses vectors.
     */
    class Scratch(size: Int) {
        val row = FloatArray(size)
        val recalled = FloatArray(size)
        val delta = FloatArray(size)
        val answer = FloatArray(size)
    }

    /** `recalled = S'k` for the memory `S` (`[size, size]`, a row per key element) at [at]. */
    fun recall(memory: FloatArray, at: Int, size: Int, mixed: FloatArray, k: Int, scratch: Scratch) {
        val row = scratch.row
        val recalled = scratch.recalled
        recalled.fill(0f)
        for (i in 0 until size) {
            memory.copyInto(row, 0, at + i * size, at + (i + 1) * size)
            addScaled(recalled, row, mixed[k + i])
        }
    }

    /**
     * One token of one head, after [recall] with its key:
     * `delta = (v - fade * recalled) * rate`, `S = S * fade + k delta'`, `out = S'q`.
     *
     * The same pass over the memory does the [recall] of the next token, whose key is at [nextK]; a
     * negative [nextK] stands for no next token.
     */
    fun step(
        memory: FloatArray, at: Int, size: Int,
        mixed: FloatArray, q: Int, k: Int, v: Int, nextK: Int,
        fade: Float, rate: Float,
        scratch: Scratch, out: FloatArray, outAt: Int,
    ) {
        val row = scratch.row
        val recalled = scratch.recalled
        val delta = scratch.delta
        val answer = scratch.answer
        for (j in 0 until size) delta[j] = (mixed[v + j] - recalled[j] * fade) * rate
        answer.fill(0f)
        recalled.fill(0f)
        for (i in 0 until size) {
            val rowAt = at + i * size
            memory.copyInto(row, 0, rowAt, rowAt + size)
            fadeAndAdd(row, fade, delta, mixed[k + i])
            row.copyInto(memory, rowAt)
            addScaled(answer, row, mixed[q + i])
            if (nextK >= 0) addScaled(recalled, row, mixed[nextK + i])
        }
        answer.copyInto(out, outAt)
    }

    private fun addScaled(to: FloatArray, x: FloatArray, factor: Float) {
        for (j in 0 until minOf(to.size, x.size)) to[j] += x[j] * factor
    }

    private fun fadeAndAdd(to: FloatArray, fade: Float, x: FloatArray, factor: Float) {
        for (j in 0 until minOf(to.size, x.size)) to[j] = to[j] * fade + x[j] * factor
    }

    /** RMS norm with [weight], times SiLU of the gate, in place. */
    fun normAndGate(x: FloatArray, at: Int, size: Int, weight: FloatArray, eps: Double, gate: FloatArray, gateAt: Int) {
        var sum = 0.0
        for (i in 0 until size) sum += x[at + i].toDouble() * x[at + i]
        val factor = (1.0 / sqrt(sum / size + eps)).toFloat()
        for (i in 0 until size) x[at + i] = x[at + i] * factor * weight[i] * silu(gate[gateAt + i])
    }
}
