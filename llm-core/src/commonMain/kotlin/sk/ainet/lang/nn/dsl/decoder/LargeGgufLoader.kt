package sk.ainet.lang.nn.dsl.decoder

import sk.ainet.context.ExecutionContext
import sk.ainet.io.RandomAccessSource
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.reflect.KClass

/**
 * Loads a GGUF file that is too large for the engine to map, with every packed weight mapped on its own.
 *
 * The engine maps a file as one region and refuses more than 2 GB. It then copies the weights to the
 * heap, where the CPU backend rearranges each weight for its kernels and keeps 64 of the results. A
 * model with more weights than that is rearranged again for every token: Qwen3.5-4B took 1.6 s per
 * token that way. Single tensors are well below the limit, so mapping them one by one avoids both.
 *
 * Shapes are `[out, in]` and blocks stay as stored, as the engine's mapped form has them. Dense FP32
 * tensors are read to the heap; in a packed file these are the norms and other small ones.
 *
 * @param minBytes files up to this size are left to the engine
 * @return `false`, with nothing delivered, when the engine's loader is the one to use: the file is small
 *   enough or not a local file, holds a type other than FP32 and the packed ones, or the platform cannot map
 */
public suspend fun <T : DType, V> loadLargeGguf(
    ctx: ExecutionContext,
    dtype: KClass<T>,
    sourceProvider: () -> RandomAccessSource,
    minBytes: Long = Int.MAX_VALUE.toLong(),
    onTensorLoaded: (String, Tensor<T, V>) -> Unit,
): Boolean {
    if (dtype != FP32::class) return false
    return StreamingGGUFReader.open(sourceProvider()).use { reader ->
        val path = sourceProvider().use { if (it.size > minBytes) it.filePath else null } ?: return false
        if (reader.tensors.any { it.tensorType != GGMLQuantizationType.F32 && packedEncoding(it.tensorType) == null }) return false
        val file = openTensorFile(path) ?: return false
        file.use {
            for (info in reader.tensors) {
                val shape = Shape(*info.shape.map { it.toInt() }.reversed().toIntArray())
                val encoding = packedEncoding(info.tensorType)
                @Suppress("UNCHECKED_CAST")
                val tensor = if (encoding == null) {
                    ctx.fromFloatArray<T, V>(shape, dtype, floats(reader.loadTensorData(info)))
                } else {
                    ctx.fromData(file.map(info.absoluteDataOffset, info.nBytes, shape, encoding) as TensorData<T, V>, dtype)
                }
                onTensorLoaded(info.name, tensor)
            }
        }
        true
    }
}

/** A local file whose tensors can be mapped one at a time. Mapped tensors stay valid after [close]. */
internal interface TensorFile : AutoCloseable {
    fun map(offset: Long, bytes: Long, shape: Shape, encoding: TensorEncoding): TensorData<*, *>
}

/** `null` when the platform cannot map files or this one is not readable. */
internal expect fun openTensorFile(path: String): TensorFile?

private fun packedEncoding(type: GGMLQuantizationType): TensorEncoding? = when (type) {
    GGMLQuantizationType.Q4_K -> TensorEncoding.Q4_K
    GGMLQuantizationType.Q5_K -> TensorEncoding.Q5_K
    GGMLQuantizationType.Q6_K -> TensorEncoding.Q6_K
    GGMLQuantizationType.Q8_0 -> TensorEncoding.Q8_0
    GGMLQuantizationType.Q4_0 -> TensorEncoding.Q4_0
    GGMLQuantizationType.Q5_0 -> TensorEncoding.Q5_0
    GGMLQuantizationType.Q5_1 -> TensorEncoding.Q5_1
    else -> null
}

private fun floats(bytes: ByteArray): FloatArray = FloatArray(bytes.size / 4) { i ->
    var bits = 0
    for (b in 3 downTo 0) bits = (bits shl 8) or (bytes[i * 4 + b].toInt() and 0xFF)
    Float.fromBits(bits)
}
