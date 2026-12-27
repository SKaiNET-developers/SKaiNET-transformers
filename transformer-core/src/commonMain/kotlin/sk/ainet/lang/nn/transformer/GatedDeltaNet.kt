package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.tensor.DataTensor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * Which key head a value head of [GatedDeltaNet] reads when there are more value heads than key
 * heads. It has to match the order the checkpoint stores the value heads in; a wrong order gives
 * wrong output without any error. With equal head counts both are the same.
 */
public enum class DeltaNetHeadOrder {
    /** Value heads of one key head are neighbours, `key = value / ratio`: Hugging Face checkpoints. */
    GROUPED,

    /** Value heads repeat the row of key heads, `key = value % keyHeads`: GGUF files of llama.cpp. */
    TILED,
}

/**
 * Gated DeltaNet, the linear attention layer of Qwen 3.5.
 *
 * A causal depthwise convolution over the projected Q, K and V feeds one `[stateSize, stateSize]`
 * memory per value head. Every token fades the memory, corrects what it holds for its key towards
 * its value, and reads it with its query. The layer therefore carries a fixed-size [state] instead
 * of a KV cache, and has no positions.
 *
 * One call takes any number of tokens and gives the same as one call per token.
 *
 * Weights, `[out, in]` where they are projections:
 * - `in_proj_qkv`: Q (`keyHeads * stateSize`), K (the same), V (`valueHeads * stateSize`)
 * - `in_proj_z`: the output gate; `in_proj_a` and `in_proj_b`: one decay and one rate per value head
 * - with [mergedProjections] the first two are one weight `in_proj_qkvz` (Q, K, V, gate) and the
 *   other two one weight `in_proj_ba` (**rate first**, then decay), as some GGUF files store them
 * - `conv1d` `[channels, convKernel]`, `decay` (`-exp(A_log)` of the Hugging Face checkpoint),
 *   `dt_bias`, `norm` (a plain factor, not `1 + w`), `out_proj`
 *
 * The projections go through [linearProject], so packed weights stay packed. The rest runs in a
 * kernel over float arrays with the value heads split across the context's schedule.
 *
 * That kernel cannot be recorded. While a graph is being traced the layer uses tensor operations
 * instead, with one copy of the delta rule per token: the traced call has a fixed number of tokens,
 * starts from an empty memory and leaves [state] alone. To export a step that carries its state,
 * trace [forwardWithState].
 */
public class GatedDeltaNet<T : DType, V>(
    public val dim: Int,
    public val keyHeads: Int,
    public val valueHeads: Int,
    public val stateSize: Int,
    public val convKernel: Int = 4,
    public val eps: Double = 1e-6,
    public val headOrder: DeltaNetHeadOrder,
    public val mergedProjections: Boolean = false,
    override val name: String = "GatedDeltaNet",
    private val dtype: KClass<T>? = null,
) : Module<T, V>(), ModuleParameters<T, V>, PaddedBatchAware {

    init {
        require(dim > 0 && keyHeads > 0 && stateSize > 0 && convKernel > 0) {
            "$name: invalid sizes dim=$dim keyHeads=$keyHeads stateSize=$stateSize convKernel=$convKernel"
        }
        require(valueHeads >= keyHeads && valueHeads % keyHeads == 0) {
            "$name: valueHeads ($valueHeads) must be a multiple of keyHeads ($keyHeads)"
        }
    }

    private val keyWidth = keyHeads * stateSize
    private val valueWidth = valueHeads * stateSize
    private val channels = 2 * keyWidth + valueWidth

    public val state: RecurrentState<T, V> = RecurrentState(
        convSteps = convKernel - 1, convChannels = channels,
        heads = valueHeads, keyDim = stateSize, valueDim = stateSize, name = "$name.state",
    )

    override val modules: List<Module<T, V>> = listOf(state)

    @Suppress("UNCHECKED_CAST")
    private fun void(vararg dims: Int): Tensor<T, V> = DataTensor(
        object : TensorData<T, V> {
            override val shape = Shape(dims)
            override fun get(vararg indices: Int): V = 0.0f as V
            override fun set(vararg indices: Int, value: V) {}
        },
        (dtype ?: Any::class) as KClass<T>,
    )

    private fun weight(suffix: String, vararg dims: Int): ModuleParameter<T, V> =
        ModuleParameter.WeightParameter("$name.$suffix", void(*dims))

    /** Q, K, V (and the gate when merged), then the gate, decay and rate projections. */
    private val inputProjections: List<ModuleParameter<T, V>> =
        if (mergedProjections) {
            listOf(weight("in_proj_qkvz.weight", channels + valueWidth, dim), weight("in_proj_ba.weight", 2 * valueHeads, dim))
        } else {
            listOf(
                weight("in_proj_qkv.weight", channels, dim), weight("in_proj_z.weight", valueWidth, dim),
                weight("in_proj_a.weight", valueHeads, dim), weight("in_proj_b.weight", valueHeads, dim),
            )
        }
    private val conv = weight("conv1d.weight", channels, convKernel)
    private val decay = weight("decay", valueHeads)
    private val dtBias: ModuleParameter<T, V> = ModuleParameter.BiasParameter("$name.dt_bias", void(valueHeads))
    private val norm = weight("norm.weight", stateSize)
    private val outProj = weight("out_proj.weight", dim, valueWidth)

    override val params: List<ModuleParameter<T, V>> = inputProjections + listOf(conv, decay, dtBias, norm, outProj)

    override var paddedBatch: PaddedBatch? = null

    /** The small weights as float arrays, read again only when a parameter gets another tensor. */
    private class SmallWeights(val sources: List<Any>, val conv: FloatArray, val decay: FloatArray, val dtBias: FloatArray, val norm: FloatArray)

    private var smallWeights: SmallWeights? = null

    private fun smallWeights(): SmallWeights {
        val sources = listOf(conv.value, decay.value, dtBias.value, norm.value)
        smallWeights?.let { cached -> if (cached.sources.indices.all { cached.sources[it] === sources[it] }) return cached }
        val (c, d, b, n) = sources.map { it.data.copyToFloatArray() }
        require(c.size == channels * convKernel && d.size == valueHeads && b.size == valueHeads && n.size == stateSize) {
            "$name: unexpected weight sizes conv1d=${c.size} decay=${d.size} dt_bias=${b.size} norm=${n.size}"
        }
        // Kernel step first, so that the convolution runs along the channels.
        val byStep = FloatArray(c.size)
        for (ch in 0 until channels) for (k in 0 until convKernel) byStep[k * channels + ch] = c[ch * convKernel + k]
        return SmallWeights(sources, byStep, d, b, n).also { smallWeights = it }
    }

    override fun onForward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> {
        require(paddedBatch == null) { "$name: Gated DeltaNet does not support a padded batch" }
        if (ctx.isRecording) return forwardWithState(input, emptyState(ctx, input.dtype), ctx).output
        val ops = ctx.ops
        val tokens = input.volume / dim
        val x = if (input.rank == 2) input else ops.reshape(input, Shape(tokens, dim))

        val projected = PhaseProfile.time("deltanet.in_proj") { inputProjections.map { floats(linearProject(ops, x, it.value)) } }
        val step = if (mergedProjections) {
            val (qkvz, ba) = projected
            DeltaNetInput(
                tokens, qkvz, channels + valueWidth, gate = qkvz, gateOffset = channels, gateStride = channels + valueWidth,
                rate = ba, rateOffset = 0, decay = ba, decayOffset = valueHeads, headStride = 2 * valueHeads,
            )
        } else {
            val (qkv, z, a, b) = projected
            DeltaNetInput(
                tokens, qkv, channels, gate = z, gateOffset = 0, gateStride = valueWidth,
                rate = b, rateOffset = 0, decay = a, decayOffset = 0, headStride = valueHeads,
            )
        }

        val w = smallWeights()
        val sched = ctx.schedule
        val mixed = PhaseProfile.time("deltanet.conv") { convolve(step, w.conv, sched) }
        val out = PhaseProfile.time("deltanet.state") { attend(step, mixed, w, sched) }

        @Suppress("UNCHECKED_CAST")
        val merged = ctx.fromData(DenseFloatArrayTensorData<T>(Shape(tokens, valueWidth), out) as TensorData<T, V>, input.dtype)
        val result = PhaseProfile.time("deltanet.out_proj") { linearProject(ops, merged, outProj.value) }
        return if (input.rank == 2) result else ops.reshape(result, input.shape)
    }

    /** The state of a new sequence as tensors, for [forwardWithState]. */
    public fun emptyState(ctx: ExecutionContext, dtype: KClass<T>): DeltaNetTensors<T, V> = DeltaNetTensors(
        ctx.fromFloatArray(Shape(convKernel - 1, channels), dtype, FloatArray((convKernel - 1) * channels)),
        ctx.fromFloatArray(Shape(valueHeads, stateSize, stateSize), dtype, FloatArray(valueHeads * stateSize * stateSize)),
    )

    /**
     * The layer as tensor operations, with the state as an argument and a result; [state] is neither
     * read nor changed. This is the form to trace for export. It gives the same as [forward], much
     * slower when run directly.
     */
    public fun forwardWithState(input: Tensor<T, V>, before: DeltaNetTensors<T, V>, ctx: ExecutionContext): DeltaNetStep<T, V> {
        val ops = ctx.ops
        val tokens = input.volume / dim
        val x = if (input.rank == 2) input else ops.reshape(input, Shape(tokens, dim))
        val projected = inputProjections.map { linearProject(ops, x, it.value) }
        val (qkv, gate) = if (mergedProjections) {
            ops.narrow(projected[0], 1, 0, channels) to ops.narrow(projected[0], 1, channels, valueWidth)
        } else {
            projected[0] to projected[1]
        }
        // Merged weights hold the rate first.
        val (decayInput, rateInput) = if (mergedProjections) {
            ops.narrow(projected[1], 1, valueHeads, valueHeads) to ops.narrow(projected[1], 1, 0, valueHeads)
        } else {
            projected[2] to projected[3]
        }

        // Causal depthwise convolution: one shifted, weighted copy of the rows per kernel step.
        val rows = if (convKernel == 1) qkv else ops.concat(listOf(before.convHistory, qkv), 0)
        val kernel = ops.transpose(ops.reshape(conv.value, Shape(channels, convKernel)))
        val convolved = (0 until convKernel)
            .map { ops.multiply(ops.narrow(rows, 0, it, tokens), ops.narrow(kernel, 0, it, 1)) }
            .reduce { sum, step -> ops.add(sum, step) }
        val mixed = ops.silu(convolved)
        val query = perValueHead(ops, normalized(ops, mixed, 0, tokens, 1.0 / kotlin.math.sqrt(stateSize.toDouble())), tokens)
        val key = perValueHead(ops, normalized(ops, mixed, keyWidth, tokens, 1.0), tokens)
        val value = ops.reshape(ops.narrow(mixed, 1, 2 * keyWidth, valueWidth), Shape(tokens, valueHeads, stateSize))

        // softplus(x) = max(x, 0) + log(1 + exp(-|x|)), which does not overflow.
        val shifted = ops.add(decayInput, dtBias.value)
        val softplus = ops.add(ops.relu(shifted), ops.log1p(ops.exp(ops.mulScalar(ops.abs(shifted), -1f))))
        val fade = ops.exp(ops.multiply(softplus, decay.value))
        val rate = ops.sigmoid(rateInput)

        var memory = before.memory
        val answers = List(tokens) { t ->
            fun row(of: Tensor<T, V>, vararg shape: Int) = ops.reshape(ops.narrow(of, 0, t, 1), Shape(shape))
            val k = row(key, valueHeads, 1, stateSize)
            val f = row(fade, valueHeads, 1, 1)
            val recalled = ops.multiply(ops.matmul(k, memory), f)
            val delta = ops.multiply(ops.subtract(row(value, valueHeads, 1, stateSize), recalled), row(rate, valueHeads, 1, 1))
            memory = ops.add(ops.multiply(memory, f), ops.matmul(ops.reshape(k, Shape(valueHeads, stateSize, 1)), delta))
            ops.reshape(ops.matmul(row(query, valueHeads, 1, stateSize), memory), Shape(1, valueHeads, stateSize))
        }
        val answer = if (tokens == 1) answers.single() else ops.concat(answers, 0)
        val meanSquare = ops.unsqueeze(ops.mean(ops.multiply(answer, answer), dim = 2), 2)
        val normed = ops.multiply(ops.divide(answer, ops.sqrt(ops.addScalar(meanSquare, eps.toFloat()))), norm.value)
        val merged = ops.multiply(ops.reshape(normed, Shape(tokens, valueWidth)), ops.silu(gate))
        val out = linearProject(ops, merged, outProj.value)
        val history = if (convKernel == 1) before.convHistory else ops.narrow(rows, 0, tokens, convKernel - 1)
        return DeltaNetStep(if (input.rank == 2) out else ops.reshape(out, input.shape), DeltaNetTensors(history, memory))
    }

    /** The key heads at column [from] of [mixed] as `[tokens, keyHeads, stateSize]`, each `* scale / sqrt(sum(x^2) + 1e-6)`. */
    private fun normalized(ops: TensorOps, mixed: Tensor<T, V>, from: Int, tokens: Int, scale: Double): Tensor<T, V> {
        val heads = ops.reshape(ops.narrow(mixed, 1, from, keyWidth), Shape(tokens, keyHeads, stateSize))
        val sum = ops.unsqueeze(ops.sum(ops.multiply(heads, heads), dim = 2), 2)
        return ops.mulScalar(ops.divide(heads, ops.sqrt(ops.addScalar(sum, 1e-6f))), scale.toFloat())
    }

    /** Repeats key heads so that every value head finds its own at its index, in [headOrder]. */
    private fun perValueHead(ops: TensorOps, heads: Tensor<T, V>, tokens: Int): Tensor<T, V> {
        val ratio = valueHeads / keyHeads
        if (ratio == 1) return heads
        if (headOrder == DeltaNetHeadOrder.TILED) return ops.concat(List(ratio) { heads }, 1)
        val single = ops.unsqueeze(heads, 2)
        return ops.reshape(ops.concat(List(ratio) { single }, 2), Shape(tokens, valueHeads, stateSize))
    }

    private fun floats(t: Tensor<T, V>): FloatArray = (t.data as? FloatArrayTensorData<*>)?.buffer ?: t.data.copyToFloatArray()

    /** Causal convolution and SiLU over Q, K and V; moves the convolution history forward. */
    private fun convolve(step: DeltaNetInput, kernel: FloatArray, sched: Schedule): FloatArray {
        val history = state.convHistory
        val out = FloatArray(step.tokens * channels)
        parallel(sched, channels, step.tokens.toLong() * channels * CONV_COST) { from, to ->
            DeltaNetKernel.convolve(step.qkv, step.qkvStride, step.tokens, history, kernel, convKernel, channels, from, to, out)
        }
        val kept = convKernel - 1
        val fresh = minOf(step.tokens, kept)
        history.copyInto(history, 0, fresh * channels, kept * channels)
        for (i in 0 until fresh) {
            val src = (step.tokens - fresh + i) * step.qkvStride
            step.qkv.copyInto(history, (kept - fresh + i) * channels, src, src + channels)
        }
        return out
    }

    /** The delta rule, norm and gate of every value head: `[tokens, valueWidth]`. */
    private fun attend(step: DeltaNetInput, mixed: FloatArray, w: SmallWeights, sched: Schedule): FloatArray {
        val out = FloatArray(step.tokens * valueWidth)
        // Q and K are shared by the value heads of a key head, so they are normalised once, in place.
        for (t in 0 until step.tokens) for (h in 0 until keyHeads) {
            DeltaNetKernel.normalize(mixed, t * channels + h * stateSize, stateSize, scale = 1.0 / kotlin.math.sqrt(stateSize.toDouble()))
            DeltaNetKernel.normalize(mixed, t * channels + keyWidth + h * stateSize, stateSize, scale = 1.0)
        }
        val ratio = valueHeads / keyHeads
        parallel(sched, valueHeads, step.tokens.toLong() * valueHeads * stateSize * stateSize) { from, to ->
            val scratch = DeltaNetKernel.Scratch(stateSize)
            for (head in from until to) {
                val keyHead = if (headOrder == DeltaNetHeadOrder.GROUPED) head / ratio else head % keyHeads
                val memoryAt = head * stateSize * stateSize
                val key = keyWidth + keyHead * stateSize
                DeltaNetKernel.recall(state.memory, memoryAt, stateSize, mixed, key, scratch)
                for (t in 0 until step.tokens) {
                    val row = t * channels
                    val perHead = t * step.headStride + head
                    val outAt = t * valueWidth + head * stateSize
                    DeltaNetKernel.step(
                        memory = state.memory, at = memoryAt, size = stateSize,
                        mixed = mixed, q = row + keyHead * stateSize, k = row + key,
                        v = row + 2 * keyWidth + head * stateSize,
                        nextK = if (t + 1 < step.tokens) row + channels + key else -1,
                        fade = DeltaNetKernel.fade(w.decay[head], step.decay[step.decayOffset + perHead] + w.dtBias[head]),
                        rate = DeltaNetKernel.sigmoid(step.rate[step.rateOffset + perHead]),
                        scratch = scratch, out = out, outAt = outAt,
                    )
                    DeltaNetKernel.normAndGate(
                        out, outAt, stateSize, w.norm, eps,
                        step.gate, step.gateOffset + t * step.gateStride + head * stateSize,
                    )
                }
            }
        }
        return out
    }

    /** Split `[0, n)` across the schedule when [cost] (float operations) is worth a region. */
    private fun parallel(sched: Schedule, n: Int, cost: Long, body: (Int, Int) -> Unit) {
        if (sched.parallelism <= 1 || cost < MIN_PARALLEL_COST) body(0, n)
        else sched.forRange(n, (n + sched.parallelism - 1) / sched.parallelism, body)
    }

    private companion object {
        const val MIN_PARALLEL_COST: Long = 1L shl 17

        /** One convolved value costs about this many simple operations, most of them in `exp`. */
        const val CONV_COST: Int = 16
    }
}

/**
 * The state of a [GatedDeltaNet] as tensors, in the layout of [RecurrentState]:
 * [convHistory] `[convKernel - 1, channels]`, [memory] `[valueHeads, stateSize, stateSize]`.
 */
public class DeltaNetTensors<T : DType, V>(public val convHistory: Tensor<T, V>, public val memory: Tensor<T, V>)

/** Result of [GatedDeltaNet.forwardWithState]: the layer output and the state after it. */
public class DeltaNetStep<T : DType, V>(public val output: Tensor<T, V>, public val state: DeltaNetTensors<T, V>)

/** The projected input of one call, with the offsets that make the two weight layouts look alike. */
private class DeltaNetInput(
    val tokens: Int,
    val qkv: FloatArray, val qkvStride: Int,
    val gate: FloatArray, val gateOffset: Int, val gateStride: Int,
    val rate: FloatArray, val rateOffset: Int,
    val decay: FloatArray, val decayOffset: Int,
    /** Row length of [rate] and [decay]. */
    val headStride: Int,
)
