package sk.ainet.models.qwen

import sk.ainet.apps.llm.families.TransformerNameMaps
import sk.ainet.context.ExecutionContext
import sk.ainet.io.RandomAccessSource
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.io.gguf.StreamingGgufParametersLoader
import sk.ainet.io.safetensors.ShardedSafeTensorsParametersLoader
import sk.ainet.io.safetensors.StreamingShardedSafeTensorsReader
import sk.ainet.lang.memory.plan.WeightForm
import sk.ainet.lang.memory.plan.WeightResidency
import sk.ainet.lang.memory.plan.WeightShapeOrientation
import sk.ainet.lang.nn.dsl.decoder.embeddingReady
import sk.ainet.lang.nn.dsl.decoder.loadLargeGguf
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import kotlin.math.exp
import kotlin.reflect.KClass

/** The weights of a Qwen 3.5 or 3.6 text model by their GGUF names; a tied output is not repeated. */
public data class Qwen35Weights<T : DType, V>(
    val metadata: Qwen35Metadata,
    val tensors: Map<String, Tensor<T, V>>,
)

/**
 * Reads the text model of a dense Qwen 3.5 or 3.6 checkpoint. The vision encoder and the layers for
 * multi-token prediction are skipped. Any other tensor that is missing, unknown or of another shape
 * than the metadata says is an error, raised from the header before weights are read.
 */
public object Qwen35WeightLoader {

    /** Keep weights as stored, served from the mapped file where the platform can. */
    private val mapped = WeightForm(shape = WeightShapeOrientation.OUT_IN, residency = WeightResidency.MAPPED)

    /** @param weightForm how to hold the weights; `null` keeps them packed and mapped from the file */
    public suspend fun <T : DType, V> loadGguf(
        ctx: ExecutionContext,
        dtype: KClass<T>,
        randomAccessProvider: () -> RandomAccessSource,
        weightForm: WeightForm? = null,
    ): Qwen35Weights<T, V> {
        val metadata = StreamingGGUFReader.open(randomAccessProvider()).use { reader ->
            val shapes = reader.tensors.associate { t -> t.name to t.shape.map { it.toInt() } }
            Qwen35Metadata.fromGguf(reader.fields, shapes).also { m ->
                m.requireTensors(shapes.filterKeys { !skippedInGguf(it, m) }.mapValues { it.value.reversed() })
            }
        }
        val tensors = linkedMapOf<String, Tensor<T, V>>()
        val deliver = { name: String, tensor: Tensor<T, V> ->
            if (!skippedInGguf(name, metadata)) {
                tensors[name] = if (name == TOKEN_EMBEDDING) embeddingReady(ctx, dtype, tensor) else tensor
            }
        }
        if (weightForm != null || !loadLargeGguf(ctx, dtype, randomAccessProvider, onTensorLoaded = deliver)) {
            StreamingGgufParametersLoader(randomAccessProvider, weightForm = weightForm ?: mapped).load(ctx, dtype, deliver)
        }
        return Qwen35Weights(metadata, tensors)
    }

    /**
     * A Hugging Face checkpoint as dense FP32 weights, converted to the values a GGUF file holds:
     * one is added to the norms stored around zero, and the decay is `-exp(A_log)`. The value heads
     * keep the order of the checkpoint, see [Qwen35Metadata.deltaHeadOrder].
     *
     * @param configJson the content of `config.json`
     * @param indexJson the content of `model.safetensors.index.json`
     * @param shardSource opens a file named in the index
     */
    public suspend fun <T : DType, V> loadSafeTensors(
        ctx: ExecutionContext,
        dtype: KClass<T>,
        configJson: String,
        indexJson: String,
        shardSource: suspend (fileName: String) -> RandomAccessSource?,
    ): Qwen35Weights<T, V> {
        val metadata = checkSafeTensors(configJson, indexJson, shardSource)
        val tensors = linkedMapOf<String, Tensor<T, V>>()
        ShardedSafeTensorsParametersLoader(indexJson, shardSource, tensorFilter = { !skippedInHf(it.name) })
            .load(ctx, dtype) { hfName: String, tensor: Tensor<T, V> ->
                val name = ggufName(hfName)
                val convert: ((Float) -> Float)? = when {
                    name.endsWith(".ssm_a") -> { x -> -exp(x) }
                    ZERO_CENTRED_NORMS.any(name::endsWith) -> { x -> 1f + x }
                    else -> null
                }
                val shape = Shape(*withoutUnitDims(tensor.shape.dimensions.toList()).toIntArray())
                tensors[name] = when {
                    convert != null -> {
                        val values = tensor.data.copyToFloatArray()
                        ctx.fromFloatArray(shape, dtype, FloatArray(values.size) { convert(values[it]) })
                    }
                    shape != tensor.shape -> ctx.fromFloatArray(shape, dtype, tensor.data.copyToFloatArray())
                    else -> tensor
                }
            }
        return Qwen35Weights(metadata, tensors)
    }

    /** Checks the names and shapes in the headers of a Hugging Face checkpoint without reading weights. */
    public suspend fun checkSafeTensors(
        configJson: String,
        indexJson: String,
        shardSource: suspend (fileName: String) -> RandomAccessSource?,
    ): Qwen35Metadata {
        val metadata = Qwen35Metadata.fromConfigJson(configJson)
        StreamingShardedSafeTensorsReader.openFromIndexContent(indexJson, shardSource).use { reader ->
            metadata.requireTensors(
                reader.tensors.filter { !skippedInHf(it.name) }
                    .associate { t -> ggufName(t.name) to withoutUnitDims(t.shape.map { it.toInt() }) },
            )
        }
        return metadata
    }

    private const val TOKEN_EMBEDDING = "token_embd.weight"

    private val ZERO_CENTRED_NORMS =
        listOf("attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "output_norm.weight")

    /** The GGUF name of a Hugging Face tensor, or the name itself when it is unknown. */
    private fun ggufName(hfName: String): String =
        TransformerNameMaps.Hf.qwen35.toTensorId(hfName)?.let(TransformerNameMaps.Gguf.qwen35::toCheckpointName) ?: hfName

    /** The depthwise kernel is `[channels, 1, steps]` in Hugging Face files. */
    private fun withoutUnitDims(shape: List<Int>): List<Int> = if (shape.size == 3) shape.filter { it != 1 } else shape

    private fun skippedInHf(name: String) = name.startsWith("model.visual.") || name.startsWith("mtp.")

    private fun skippedInGguf(name: String, metadata: Qwen35Metadata): Boolean {
        val layer = name.removePrefix("blk.").substringBefore('.').toIntOrNull()
        return name.startsWith("v.") || name.startsWith("mm.") || (layer != null && layer >= metadata.blockCount)
    }
}
