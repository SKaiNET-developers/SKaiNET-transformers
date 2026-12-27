package sk.ainet.apps.llm

import sk.ainet.backend.api.kernel.KernelDispatch
import sk.ainet.backend.api.kernel.LayoutClass
import sk.ainet.backend.api.kernel.MappedCapableKernel
import sk.ainet.backend.api.kernel.ViewKernel
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.memory.trace.TraceSink

/**
 * Multiplies a chunk of tokens with a packed row-major weight, for the prompt.
 *
 * The engine's packed kernels multiply one activation row with the whole weight before they take the
 * next row, so a chunk reads and decodes every weight once per token. Here every task takes a block
 * of weight rows, decodes it to floats once, and multiplies all activation rows with it through the
 * engine's dense FP32 kernel. The decoded floats live only as long as their block, so the weight
 * stays packed: one task holds at most [BLOCK_ROWS] rows of it.
 *
 * Outputs may differ from [delegate]: in the last bits, as the products are summed in another order,
 * and for Q4_K by up to about half a percent, as the engine's native Q4_K kernel rounds the
 * activations to 8 bits and this one does not.
 * Calls with fewer than [MIN_TOKENS] activation rows, where decoding does not pay off, encodings
 * without a [PackedRowDecoder] and platforms without a dense FP32 kernel go to [delegate].
 */
internal class ChunkMatmulKernel(private val delegate: ViewKernel) : ViewKernel by delegate, MappedCapableKernel {

    override val name: String = "chunk " + delegate.name

    // The overload with a schedule is the one tensor operations call; the others stay with the delegate.
    override fun run(inputs: List<TensorView>, out: TensorView, sink: TraceSink, schedule: Schedule) {
        if (!runBlocks(inputs[0], inputs[1], out, schedule)) delegate.run(inputs, out, sink, schedule)
    }

    /** `false`, with nothing written, when this call is not one for blocks. */
    private fun runBlocks(a: TensorView, w: TensorView, out: TensorView, schedule: Schedule): Boolean {
        val tokens = a.shape[0]
        if (tokens < MIN_TOKENS) return false
        val inputs = w.shape[1]
        val outputs = w.shape[0]
        val decoder = PackedRowDecoder.orNull(w.format.encoding) ?: return false
        if (inputs % decoder.blockSize != 0 || w.layout.strides[1] != 1 || !a.isContiguous || !out.isContiguous) return false
        val aHeap = a.storage as? Storage.Heap ?: return false
        val outHeap = out.storage as? Storage.Heap ?: return false
        val activation = aHeap.floats ?: return false
        val target = outHeap.floats ?: return false
        val activationAt = (aHeap.arrayOffset + a.layout.offsetElements).toInt()
        val targetAt = (outHeap.arrayOffset + out.layout.offsetElements).toInt()

        val activations = chunkActivations(activation, activationAt, tokens, inputs) ?: return false
        schedule.forRange((outputs + BLOCK_ROWS - 1) / BLOCK_ROWS, 1) { first, last ->
            val blocksPerRow = inputs / decoder.blockSize
            val packed = ByteArray(blocksPerRow * decoder.bytesPerBlock)
            val scratch = FloatArray(PackedRowDecoder.SCRATCH)
            val weights = FloatArray(BLOCK_ROWS * inputs)
            val part = FloatArray(BLOCK_ROWS * tokens)
            for (block in first until last) {
                val from = block * BLOCK_ROWS
                val rows = minOf(BLOCK_ROWS, outputs - from)
                for (r in 0 until rows) {
                    val row = w.layout.offsetElements + (from + r).toLong() * w.layout.strides[0]
                    w.storage.copyInto(packed, 0, row * decoder.bytesPerBlock, packed.size)
                    decoder.decode(packed, blocksPerRow, weights, r * inputs, scratch)
                }
                activations.times(weights, rows, part)
                for (t in 0 until tokens) {
                    val row = targetAt + t * outputs + from
                    for (r in 0 until rows) target[row + r] = part[r * tokens + t]
                }
            }
        }
        return true
    }

    companion object {
        /**
         * The decoded rows of a usual width (1024 to 4096) then stay in or near the second-level cache
         * of a core. 128 rows ran at half the speed.
         */
        private const val BLOCK_ROWS = 32

        private const val MIN_TOKENS = 8

        /** Put a chunk kernel in front of every packed row-major kernel that has none yet. */
        fun install() {
            KernelDispatch.ensureInstalled()
            val seen = mutableSetOf<Any>()
            for (kernel in KernelDispatch.kernels()) {
                val packed = kernel is MappedCapableKernel && kernel.key.operands.lastOrNull()?.layout == LayoutClass.BLOCKED_ROW_MAJOR
                if (packed && seen.add(kernel.key) && kernel !is ChunkMatmulKernel) KernelDispatch.register(ChunkMatmulKernel(kernel))
            }
        }
    }
}
