package sk.ainet.models.qwen

import sk.ainet.apps.llm.families.TransformerNameMaps
import sk.ainet.context.ExecutionContext
import sk.ainet.io.RandomAccessSource
import sk.ainet.io.weights.MappingConfig
import sk.ainet.io.weights.WeightMapper
import sk.ainet.io.weights.WeightNameResolver
import sk.ainet.io.weights.WeightTensor
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.decoder.DecoderKVCacheKind
import sk.ainet.lang.nn.dsl.decoder.decoderTransformerNetwork
import sk.ainet.lang.nn.dsl.gatedDeltaNet
import sk.ainet.lang.nn.transformer.RoPEMode
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.types.DType

/**
 * The dense Qwen 3.5 and 3.6 text model: the shared decoder with gated attention in the layers
 * [Qwen35Metadata.layerKinds] names and Gated DeltaNet in the others.
 *
 * RoPE rotates only the first quarter of each head. The model has a separate position for time,
 * height and width; for text the three are equal, which makes them plain RoPE.
 */
public inline fun <reified T : DType, V> qwen35Network(
    metadata: Qwen35Metadata,
    maxInferenceLen: Int = minOf(metadata.contextLength, 4096),
    kvCacheKind: DecoderKVCacheKind = DecoderKVCacheKind.APPEND,
): Module<T, V> = decoderTransformerNetwork<T, V>(
    metadata = metadata,
    headDim = metadata.headDim,
    qkNorm = true,
    ropeMode = RoPEMode.SPLIT_HALF_CONTIGUOUS,
    maxInferenceLen = maxInferenceLen,
    kvCacheKind = kvCacheKind,
    partialRotaryFactor = metadata.ropeDimensionCount.toFloat() / metadata.headDim,
    attnOutputGate = true,
    layerKinds = metadata.layerKinds,
    linearAttention = {
        gatedDeltaNet(
            dim = metadata.embeddingLength,
            keyHeads = metadata.deltaKeyHeads,
            valueHeads = metadata.deltaValueHeads,
            stateSize = metadata.deltaStateSize,
            headOrder = metadata.deltaHeadOrder,
            convKernel = metadata.deltaConvKernel,
            eps = metadata.rmsNormEps,
            mergedProjections = metadata.mergedProjections,
            id = "linear_attn",
        )
    },
)

/** Builds a [qwen35Network] with the weights of a checkpoint. */
public object Qwen35NetworkLoader {

    /** @param maxInferenceLen tokens a session can hold, prompt included; sizes the KV caches */
    public inline fun <reified T : DType, V> fromWeights(
        weights: Qwen35Weights<T, V>,
        maxInferenceLen: Int = minOf(weights.metadata.contextLength, 4096),
        kvCacheKind: DecoderKVCacheKind = DecoderKVCacheKind.APPEND,
    ): Module<T, V> = qwen35Network<T, V>(weights.metadata, maxInferenceLen, kvCacheKind).also { bind(it, weights) }

    /** Loads a GGUF file of any size, with the weights packed as stored and mapped from the file. */
    public suspend inline fun <reified T : DType, V> fromGguf(
        ctx: ExecutionContext,
        noinline randomAccessProvider: () -> RandomAccessSource,
        kvCacheKind: DecoderKVCacheKind = DecoderKVCacheKind.APPEND,
    ): Module<T, V> = fromWeights(Qwen35WeightLoader.loadGguf<T, V>(ctx, T::class, randomAccessProvider), kvCacheKind = kvCacheKind)

    @PublishedApi
    internal fun <T : DType, V> bind(model: Module<T, V>, weights: Qwen35Weights<T, V>) {
        val tensors = weights.tensors.toMutableMap()
        if (weights.metadata.tiedEmbeddings) tensors["output.weight"] = tensors.getValue("token_embd.weight")
        val result = WeightMapper.applyWeights(
            model,
            tensors.map { (name, t) -> WeightTensor(name = name, shape = t.shape.dimensions.toList(), tensor = t) },
            MappingConfig(usePathBasedMatching = false, fallbackToShapeMatching = false, nameResolver = Qwen35NameResolver),
        )
        // The output layer always declares a bias, which this model does not have.
        val missing = result.missingParams.filter { "output.bias" !in it }
        require(missing.isEmpty() && result.unusedTensors.isEmpty()) {
            "Qwen 3.5: parameters without a weight: $missing; weights without a parameter: ${result.unusedTensors}"
        }
    }
}

/** Finds the GGUF name of a parameter of [qwen35Network], through the canonical ids of the name map. */
internal object Qwen35NameResolver : WeightNameResolver {
    override fun resolve(modulePath: String, paramName: String): String? {
        val layer = modulePath.split('/').firstNotNullOfOrNull { it.takeIf { s -> s.startsWith("blk.") }?.removePrefix("blk.")?.toIntOrNull() }
        // The decoder calls its FFN `ffn`, the canonical ids `mlp`.
        val parts = paramName.replaceFirst(Regex("^ffn\\."), "mlp.").split('.')
        if (layer == null) return paramName
        val id = TensorId(listOf("model", "layers[$layer]") + parts.dropLast(1), parts.last())
        return TransformerNameMaps.Gguf.qwen35.toCheckpointName(id)
    }
}
