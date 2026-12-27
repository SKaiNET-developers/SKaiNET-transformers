package sk.ainet.apps.llm

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.backend.api.kernel.MemSegKernelProvider

/**
 * Copies the activations to native memory once per chunk and matrix. The kernel for heap arrays
 * copies both operands on every product, which took about as long as the product itself.
 */
internal actual fun chunkActivations(activation: FloatArray, at: Int, tokens: Int, inputs: Int): ChunkActivations? {
    val native = (KernelRegistry.bestAvailable() as? MemSegKernelProvider)?.matmulFp32WtMemSeg()
        ?: return arrayChunkActivations(activation, at, tokens, inputs)
    val segment = NativeCopy.of(tokens.toLong() * inputs * Float.SIZE_BYTES)
    MemorySegment.copy(activation, at, segment, ValueLayout.JAVA_FLOAT, 0L, tokens * inputs)
    return ChunkActivations { weights, rows, out -> native.matmulWt(weights, 0, segment, 0L, out, 0, rows, tokens, inputs) }
}

/** One native buffer per calling thread, grown when needed and freed by the garbage collector. */
private object NativeCopy {
    private val buffer = ThreadLocal<MemorySegment>()

    fun of(bytes: Long): MemorySegment {
        buffer.get()?.let { if (it.byteSize() >= bytes) return it }
        return Arena.ofAuto().allocate(bytes, 64L).also(buffer::set)
    }
}
