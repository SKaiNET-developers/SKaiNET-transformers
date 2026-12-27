package sk.ainet.models.qwen

import sk.ainet.lang.nn.dsl.decoder.DecoderLayerKind
import sk.ainet.lang.nn.dsl.decoder.DecoderModelMetadata
import sk.ainet.lang.nn.transformer.DeltaNetHeadOrder

/** GGUF `general.architecture` of the dense Qwen 3.5 and Qwen 3.6 models. */
public const val QWEN35_ARCHITECTURE: String = "qwen35"

/**
 * Shape of a dense Qwen 3.5 or 3.6 text model: attention layers and Gated DeltaNet layers, see
 * [layerKinds].
 *
 * @property blockCount text layers, without the multi-token-prediction layers some files add
 * @property headDim size of one attention head
 * @property ropeDimensionCount the leading part of each head that RoPE rotates
 * @property bosTokenId -1 when the file names none
 * @property deltaHeadOrder how the file orders the DeltaNet value heads; GGUF and Hugging Face differ
 * @property mergedProjections whether the DeltaNet input projections are stored as two merged weights
 * @property tiedEmbeddings whether the token embedding is also the output projection
 */
public data class Qwen35Metadata(
    override val embeddingLength: Int,
    override val contextLength: Int,
    override val blockCount: Int,
    override val headCount: Int,
    override val kvHeadCount: Int,
    override val feedForwardLength: Int,
    val headDim: Int,
    override val ropeDimensionCount: Int,
    override val vocabSize: Int,
    override val ropeFreqBase: Float,
    override val rmsNormEps: Float,
    override val bosTokenId: Int,
    override val eosTokenId: Int,
    val layerKinds: List<DecoderLayerKind>,
    val deltaKeyHeads: Int,
    val deltaValueHeads: Int,
    val deltaStateSize: Int,
    val deltaConvKernel: Int,
    val deltaHeadOrder: DeltaNetHeadOrder,
    val mergedProjections: Boolean,
    val tiedEmbeddings: Boolean,
) : DecoderModelMetadata {

    init {
        val sizes = mapOf(
            "embedding length" to embeddingLength, "context length" to contextLength, "layer count" to blockCount,
            "head count" to headCount, "KV head count" to kvHeadCount, "feed forward length" to feedForwardLength,
            "head size" to headDim, "rotated size" to ropeDimensionCount, "vocabulary size" to vocabSize,
            "DeltaNet key heads" to deltaKeyHeads, "DeltaNet value heads" to deltaValueHeads,
            "DeltaNet state size" to deltaStateSize, "DeltaNet conv kernel" to deltaConvKernel,
        )
        val invalid = sizes.filterValues { it <= 0 }
        require(invalid.isEmpty()) { "Qwen 3.5: invalid or missing sizes: $invalid" }
        require(layerKinds.size == blockCount) { "Qwen 3.5: ${layerKinds.size} layer kinds for $blockCount layers" }
        require(headCount % kvHeadCount == 0) { "Qwen 3.5: $headCount heads are not a multiple of $kvHeadCount KV heads" }
        require(deltaValueHeads % deltaKeyHeads == 0) {
            "Qwen 3.5: $deltaValueHeads DeltaNet value heads are not a multiple of $deltaKeyHeads key heads"
        }
        require(ropeDimensionCount <= headDim) { "Qwen 3.5: RoPE rotates $ropeDimensionCount of $headDim dimensions" }
    }

    /** Every tensor the text model needs, by its GGUF name, with its `[out, in]` shape. */
    internal fun expectedTensors(): Map<String, List<Int>> = buildMap {
        put("token_embd.weight", listOf(vocabSize, embeddingLength))
        put("output_norm.weight", listOf(embeddingLength))
        if (!tiedEmbeddings) put("output.weight", listOf(vocabSize, embeddingLength))
        layerKinds.forEachIndexed { layer, kind ->
            fun add(name: String, vararg shape: Int) = put("blk.$layer.$name", shape.toList())
            add("attn_norm.weight", embeddingLength)
            when (kind) {
                DecoderLayerKind.ATTENTION -> {
                    // Q carries the output gate, so it is twice as wide.
                    add("attn_q.weight", 2 * headCount * headDim, embeddingLength)
                    add("attn_k.weight", kvHeadCount * headDim, embeddingLength)
                    add("attn_v.weight", kvHeadCount * headDim, embeddingLength)
                    add("attn_output.weight", embeddingLength, headCount * headDim)
                    add("attn_q_norm.weight", headDim)
                    add("attn_k_norm.weight", headDim)
                }
                DecoderLayerKind.LINEAR_ATTENTION -> {
                    val value = deltaValueHeads * deltaStateSize
                    val channels = 2 * deltaKeyHeads * deltaStateSize + value
                    if (mergedProjections) {
                        add("attn_qkv_gate.weight", channels + value, embeddingLength)
                        add("ssm_beta_alpha.weight", 2 * deltaValueHeads, embeddingLength)
                    } else {
                        add("attn_qkv.weight", channels, embeddingLength)
                        add("attn_gate.weight", value, embeddingLength)
                        add("ssm_alpha.weight", deltaValueHeads, embeddingLength)
                        add("ssm_beta.weight", deltaValueHeads, embeddingLength)
                    }
                    add("ssm_conv1d.weight", channels, deltaConvKernel)
                    add("ssm_a", deltaValueHeads)
                    add("ssm_dt.bias", deltaValueHeads)
                    add("ssm_norm.weight", deltaStateSize)
                    add("ssm_out.weight", embeddingLength, value)
                }
            }
            add("post_attention_norm.weight", embeddingLength)
            add("ffn_gate.weight", feedForwardLength, embeddingLength)
            add("ffn_up.weight", feedForwardLength, embeddingLength)
            add("ffn_down.weight", embeddingLength, feedForwardLength)
        }
    }

    /** Fails with the full list when [found] (GGUF name to shape) is not exactly [expectedTensors]. */
    internal fun requireTensors(found: Map<String, List<Int>>) {
        val expected = expectedTensors()
        val problems = buildList {
            for ((name, shape) in expected) {
                val actual = found[name]
                if (actual == null) add("missing $name $shape")
                else if (actual != shape) add("$name has shape $actual, the metadata says $shape")
            }
            for ((name, shape) in found) if (name !in expected) add("unknown $name $shape")
        }
        require(problems.isEmpty()) {
            "Qwen 3.5: ${problems.size} tensors do not fit the model:\n" +
                problems.take(20).joinToString("\n") { "  - $it" } + if (problems.size > 20) "\n  - ..." else ""
        }
    }

    public companion object {
        /**
         * From the header of a GGUF file: its key-value [fields] and the [tensors] it lists, name to
         * shape in the order GGUF stores it.
         */
        public fun fromGguf(fields: Map<String, Any?>, tensors: Map<String, List<Int>>): Qwen35Metadata {
            val architecture = fields["general.architecture"]
            require(architecture == QWEN35_ARCHITECTURE) {
                "Unsupported architecture: $architecture. This loader reads $QWEN35_ARCHITECTURE (dense Qwen 3.5 and 3.6)."
            }
            fun number(key: String): Number? = when (val v = fields[key]) {
                is Number -> v
                is UInt -> v.toLong()
                is ULong -> v.toLong()
                is UShort -> v.toInt()
                is UByte -> v.toInt()
                else -> null
            }
            fun int(key: String): Int = requireNotNull(number("$QWEN35_ARCHITECTURE.$key")) { "Qwen 3.5: the GGUF has no $QWEN35_ARCHITECTURE.$key" }.toInt()
            fun optional(key: String): Int? = number("$QWEN35_ARCHITECTURE.$key")?.toInt()

            val layers = int("block_count") - (optional("nextn_predict_layers") ?: 0)
            val recurrent = fields["$QWEN35_ARCHITECTURE.attention.recurrent_layers"] as? List<*>
            val kinds = if (recurrent != null) {
                require(recurrent.size >= layers) { "Qwen 3.5: recurrent_layers has ${recurrent.size} entries for $layers layers" }
                recurrent.take(layers).map { if (it == true) DecoderLayerKind.LINEAR_ATTENTION else DecoderLayerKind.ATTENTION }
            } else {
                everyNthIsAttention(layers, int("full_attention_interval"))
            }
            val stateSize = int("ssm.state_size")
            val valueHeads = int("ssm.time_step_rank")
            optional("ssm.inner_size")?.let {
                require(it == valueHeads * stateSize) {
                    "Qwen 3.5: ssm.inner_size $it is not ssm.time_step_rank $valueHeads times ssm.state_size $stateSize"
                }
            }
            val headDim = int("attention.key_length")
            require((optional("attention.value_length") ?: headDim) == headDim) { "Qwen 3.5: key and value heads differ in size" }
            return Qwen35Metadata(
                embeddingLength = int("embedding_length"),
                contextLength = int("context_length"),
                blockCount = layers,
                headCount = int("attention.head_count"),
                kvHeadCount = int("attention.head_count_kv"),
                feedForwardLength = int("feed_forward_length"),
                headDim = headDim,
                ropeDimensionCount = int("rope.dimension_count"),
                vocabSize = requireNotNull(tensors["token_embd.weight"]) { "Qwen 3.5: the GGUF has no token_embd.weight" }.last(),
                ropeFreqBase = number("$QWEN35_ARCHITECTURE.rope.freq_base")?.toFloat() ?: 1e7f,
                rmsNormEps = number("$QWEN35_ARCHITECTURE.attention.layer_norm_rms_epsilon")?.toFloat() ?: 1e-6f,
                bosTokenId = number("tokenizer.ggml.bos_token_id")?.toInt() ?: -1,
                eosTokenId = number("tokenizer.ggml.eos_token_id")?.toInt() ?: -1,
                layerKinds = kinds,
                deltaKeyHeads = int("ssm.group_count"),
                deltaValueHeads = valueHeads,
                deltaStateSize = stateSize,
                deltaConvKernel = int("ssm.conv_kernel"),
                deltaHeadOrder = DeltaNetHeadOrder.TILED,
                mergedProjections = tensors.keys.any { it.endsWith(".attn_qkv_gate.weight") },
                tiedEmbeddings = "output.weight" !in tensors,
            )
        }

        /** From the `config.json` of a Hugging Face checkpoint, with or without the vision part around it. */
        public fun fromConfigJson(json: String): Qwen35Metadata {
            val outer = QwenConfigParser.parseJsonObject(json.trim())
            val config = outer["text_config"]?.let(QwenConfigParser::parseJsonObject) ?: outer
            val type = config["model_type"]
            require(type == "qwen3_5_text") { "Unsupported model_type: $type. This loader reads qwen3_5_text (dense Qwen 3.5 and 3.6)." }
            val rope = config["rope_parameters"]?.let(QwenConfigParser::parseJsonObject).orEmpty()
            fun int(key: String): Int = requireNotNull(config[key]?.toIntOrNull()) { "Qwen 3.5: config.json has no $key" }

            val layers = int("num_hidden_layers")
            val kinds = config["layer_types"]?.let { list ->
                Regex("\"([^\"]+)\"").findAll(list).map {
                    when (val kind = it.groupValues[1]) {
                        "linear_attention" -> DecoderLayerKind.LINEAR_ATTENTION
                        "full_attention" -> DecoderLayerKind.ATTENTION
                        else -> throw IllegalArgumentException("Qwen 3.5: unknown layer type $kind")
                    }
                }.toList()
            } ?: everyNthIsAttention(layers, int("full_attention_interval"))
            val headDim = int("head_dim")
            val stateSize = int("linear_key_head_dim")
            require(int("linear_value_head_dim") == stateSize) { "Qwen 3.5: DeltaNet key and value heads differ in size" }
            return Qwen35Metadata(
                embeddingLength = int("hidden_size"),
                contextLength = int("max_position_embeddings"),
                blockCount = layers,
                headCount = int("num_attention_heads"),
                kvHeadCount = int("num_key_value_heads"),
                feedForwardLength = int("intermediate_size"),
                headDim = headDim,
                ropeDimensionCount = (headDim * (rope["partial_rotary_factor"]?.toFloatOrNull() ?: 0.25f)).toInt(),
                vocabSize = int("vocab_size"),
                ropeFreqBase = rope["rope_theta"]?.toFloatOrNull() ?: 1e7f,
                rmsNormEps = config["rms_norm_eps"]?.toFloatOrNull() ?: 1e-6f,
                bosTokenId = config["bos_token_id"]?.toIntOrNull() ?: -1,
                eosTokenId = config["eos_token_id"]?.toIntOrNull() ?: -1,
                layerKinds = kinds,
                deltaKeyHeads = int("linear_num_key_heads"),
                deltaValueHeads = int("linear_num_value_heads"),
                deltaStateSize = stateSize,
                deltaConvKernel = int("linear_conv_kernel_dim"),
                deltaHeadOrder = DeltaNetHeadOrder.GROUPED,
                mergedProjections = false,
                tiedEmbeddings = (config["tie_word_embeddings"] ?: outer["tie_word_embeddings"]) == "true",
            )
        }

        private fun everyNthIsAttention(layers: Int, interval: Int): List<DecoderLayerKind> {
            require(interval > 0) { "Qwen 3.5: invalid full_attention_interval $interval" }
            return List(layers) { if ((it + 1) % interval == 0) DecoderLayerKind.ATTENTION else DecoderLayerKind.LINEAR_ATTENTION }
        }
    }
}
