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
     * One token of one head. With memory `S` (`[size, size]`, a row per key element):
     * `S = S * fade`, `delta = (v - S'k) * rate`, `S = S + k delta'`, `out = S'q`.
     */
    fun step(
        memory: FloatArray, at: Int, size: Int,
        mixed: FloatArray, q: Int, k: Int, v: Int,
        fade: Float, rate: Float,
        delta: FloatArray, out: FloatArray, outAt: Int,
    ) {
        for (j in 0 until size) delta[j] = 0f
        for (i in 0 until size) {
            val row = at + i * size
            val ki = mixed[k + i]
            for (j in 0 until size) {
                val m = memory[row + j] * fade
                memory[row + j] = m
                delta[j] += m * ki
            }
        }
        for (j in 0 until size) delta[j] = (mixed[v + j] - delta[j]) * rate
        for (j in 0 until size) out[outAt + j] = 0f
        for (i in 0 until size) {
            val row = at + i * size
            val ki = mixed[k + i]
            val qi = mixed[q + i]
            for (j in 0 until size) {
                val m = memory[row + j] + ki * delta[j]
                memory[row + j] = m
                out[outAt + j] += m * qi
            }
        }
    }

    /** RMS norm with [weight], times SiLU of the gate, in place. */
    fun normAndGate(x: FloatArray, at: Int, size: Int, weight: FloatArray, eps: Double, gate: FloatArray, gateAt: Int) {
        var sum = 0.0
        for (i in 0 until size) sum += x[at + i].toDouble() * x[at + i]
        val factor = (1.0 / sqrt(sum / size + eps)).toFloat()
        for (i in 0 until size) x[at + i] = x[at + i] * factor * weight[i] * silu(gate[gateAt + i])
    }
}
