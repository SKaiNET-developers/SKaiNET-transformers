package sk.ainet.lang.nn.dsl.decoder

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.quant.PackedRowDequantTensorData
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.storage.PackedBlockStorage
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.reflect.KClass

/**
 * The token-embedding [tensor] in a form `Embedding.gather` can read:
 * packed deliveries are rewrapped as a [PackedRowDequantTensorData]
 * row-dequant source; a packed table whose rows do not lie on block
 * boundaries (no canonical GGUF quantization produces one, but the type
 * system allows it) is dequantized outright rather than left where
 * element access would return raw quantization codes. Dense deliveries
 * pass through untouched.
 */
@Suppress("UNCHECKED_CAST")
public fun <T : DType, V> embeddingReady(
    ctx: ExecutionContext,
    dtype: KClass<T>,
    tensor: Tensor<T, V>,
): Tensor<T, V> {
    val data = tensor.data
    if (data !is PackedBlockStorage) return tensor
    val wrapped = PackedRowDequantTensorData.wrapIfRowDequantable(data as TensorData<FP32, Float>)
    return if (wrapped !== data) {
        ctx.fromData(wrapped as TensorData<T, V>, dtype)
    } else {
        ctx.fromFloatArray<T, V>(tensor.shape, dtype, data.toFloatArray())
    }
}
