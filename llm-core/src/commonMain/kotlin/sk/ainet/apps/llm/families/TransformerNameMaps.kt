package sk.ainet.apps.llm.families

import sk.ainet.lang.tensor.TensorId
import sk.ainet.model.NameMap
import sk.ainet.model.RoleTableNameMap

/**
 * Weight name maps of the transformer families this repository runs: how a checkpoint spells its
 * tensors, per family and format, mapped onto the canonical ids documented on [NameMap].
 * GGUF maps are in [Gguf], Hugging Face / SafeTensors maps in [Hf].
 *
 * A family hands its maps to [TransformersFamily]; callers ask the registry
 * (`TransformersFamilies.registry.nameMapFor(identity)`) and do not pick a map by hand.
 *
 * These tables are model knowledge, so they live here and not in the engine. They started as a
 * copy of the engine's `sk.ainet.model.TransformerNameMaps`.
 */
public object TransformerNameMaps {

    // Canonical id suffixes shared by every family.
    private const val ATTN_Q = "attn.q_proj"
    private const val ATTN_K = "attn.k_proj"
    private const val ATTN_V = "attn.v_proj"
    private const val ATTN_O = "attn.o_proj"
    private const val ATTN_Q_NORM = "attn.q_norm"
    private const val ATTN_K_NORM = "attn.k_norm"
    private const val FFN_GATE = "mlp.gate_proj"
    private const val FFN_UP = "mlp.up_proj"
    private const val FFN_DOWN = "mlp.down_proj"
    private const val ATTN_NORM = "attn_norm"
    private const val FFN_NORM = "ffn_norm"
    private const val POST_ATTN_NORM = "post_attention_norm"
    private const val POST_FFW_NORM = "post_ffw_norm"

    private val topLevelGguf = mapOf(
        "token_embd" to "model.embed_tokens",
        "output_norm" to "model.norm",
        "output" to "model.lm_head",
        "rope_freqs" to "model.rope_freqs",
    )
    private val topLevelHf = mapOf(
        "model.embed_tokens" to "model.embed_tokens",
        "model.norm" to "model.norm",
        "lm_head" to "model.lm_head",
    )

    /** The union of per-layer roles llama.cpp emits for these families. */
    private val ggufLayerRoles = mapOf(
        "attn_q" to ATTN_Q, "attn_k" to ATTN_K, "attn_v" to ATTN_V, "attn_output" to ATTN_O,
        "attn_q_norm" to ATTN_Q_NORM, "attn_k_norm" to ATTN_K_NORM,
        "attn_norm" to ATTN_NORM, "ffn_norm" to FFN_NORM,
        "post_attention_norm" to POST_ATTN_NORM, "post_ffw_norm" to POST_FFW_NORM,
        "ffn_gate" to FFN_GATE, "ffn_up" to FFN_UP, "ffn_down" to FFN_DOWN,
    )

    /** HF Llama / Qwen2: `input_layernorm` is the attention norm, `post_attention_layernorm` the pre-FFN (`ffn_norm`). */
    private val hfLlamaLayerRoles = mapOf(
        "self_attn.q_proj" to ATTN_Q, "self_attn.k_proj" to ATTN_K, "self_attn.v_proj" to ATTN_V, "self_attn.o_proj" to ATTN_O,
        "self_attn.q_norm" to ATTN_Q_NORM, "self_attn.k_norm" to ATTN_K_NORM,
        "input_layernorm" to ATTN_NORM, "post_attention_layernorm" to FFN_NORM,
        "mlp.gate_proj" to FFN_GATE, "mlp.up_proj" to FFN_UP, "mlp.down_proj" to FFN_DOWN,
    )

    /** HF Gemma-3 has four norms per layer; `post_attention_layernorm` is a true post-attention norm here. */
    private val hfGemma3LayerRoles = mapOf(
        "self_attn.q_proj" to ATTN_Q, "self_attn.k_proj" to ATTN_K, "self_attn.v_proj" to ATTN_V, "self_attn.o_proj" to ATTN_O,
        "self_attn.q_norm" to ATTN_Q_NORM, "self_attn.k_norm" to ATTN_K_NORM,
        "input_layernorm" to ATTN_NORM, "post_attention_layernorm" to POST_ATTN_NORM,
        "pre_feedforward_layernorm" to FFN_NORM, "post_feedforward_layernorm" to POST_FFW_NORM,
        "mlp.gate_proj" to FFN_GATE, "mlp.up_proj" to FFN_UP, "mlp.down_proj" to FFN_DOWN,
    )

    // Gated DeltaNet of Qwen 3.5. The two merged projections exist only in some GGUF files.
    private const val DELTA = "linear_attn"

    private val qwen35GgufLayerRoles = ggufLayerRoles - "ffn_norm" - "post_ffw_norm" + mapOf(
        // the norm before the FFN, whatever its name says
        "post_attention_norm" to FFN_NORM,
        "attn_qkv" to "$DELTA.in_proj_qkv", "attn_gate" to "$DELTA.in_proj_z",
        "ssm_alpha" to "$DELTA.in_proj_a", "ssm_beta" to "$DELTA.in_proj_b",
        "attn_qkv_gate" to "$DELTA.in_proj_qkvz", "ssm_beta_alpha" to "$DELTA.in_proj_ba",
        "ssm_conv1d" to "$DELTA.conv1d", "ssm_norm" to "$DELTA.norm", "ssm_out" to "$DELTA.out_proj",
    )
    private val hfQwen35LayerRoles = hfLlamaLayerRoles +
        listOf("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "conv1d", "norm", "out_proj").associate { "$DELTA.$it" to "$DELTA.$it" }
    private val topLevelHfQwen35 = mapOf(
        "model.language_model.embed_tokens" to "model.embed_tokens",
        "model.language_model.norm" to "model.norm",
        "lm_head" to "model.lm_head",
    )

    /** GGUF maps (`blk.N.<role>.<weight|bias>`). */
    public object Gguf {
        public val llama: NameMap = RoleTableNameMap("llama", "gguf", "blk.{N}.", topLevelGguf, ggufLayerRoles)
        public val qwen2: NameMap = RoleTableNameMap("qwen2", "gguf", "blk.{N}.", topLevelGguf, ggufLayerRoles)
        public val gemma3: NameMap = RoleTableNameMap("gemma3", "gguf", "blk.{N}.", topLevelGguf, ggufLayerRoles)

        /** Qwen 3.5 and 3.6, with separate or merged DeltaNet projections. */
        public val qwen35: NameMap = WithLayerParameters(
            RoleTableNameMap("qwen35", "gguf", "blk.{N}.", topLevelGguf, qwen35GgufLayerRoles),
            "blk.{N}.",
            mapOf("ssm_a" to "$DELTA.decay", "ssm_dt.bias" to "$DELTA.dt_bias"),
        )
    }

    /** Hugging Face / SafeTensors maps (`model.layers.N.<role>.<weight|bias>`). */
    public object Hf {
        public val llama: NameMap = RoleTableNameMap("llama", "safetensors", "model.layers.{N}.", topLevelHf, hfLlamaLayerRoles)
        public val qwen2: NameMap = RoleTableNameMap("qwen2", "safetensors", "model.layers.{N}.", topLevelHf, hfLlamaLayerRoles)
        public val gemma3: NameMap = RoleTableNameMap("gemma3", "safetensors", "model.layers.{N}.", topLevelHf, hfGemma3LayerRoles)

        /**
         * The text part of Qwen 3.5 and 3.6. Names only: the values differ from GGUF. `A_log` is
         * the log of the negated decay, and most norms are stored minus one.
         */
        public val qwen35: NameMap = WithLayerParameters(
            RoleTableNameMap("qwen35", "safetensors", "model.language_model.layers.{N}.", topLevelHfQwen35, hfQwen35LayerRoles),
            "model.language_model.layers.{N}.",
            mapOf("$DELTA.A_log" to "$DELTA.decay", "$DELTA.dt_bias" to "$DELTA.dt_bias"),
        )
    }
}

/** [base] plus layer tensors whose names do not end in `weight` or `bias`, as checkpoint name to `module.parameter`. */
private class WithLayerParameters(
    private val base: NameMap,
    private val layerPrefix: String,
    private val parameters: Map<String, String>,
) : NameMap {
    override val family: String get() = base.family
    override val format: String get() = base.format

    private val before = layerPrefix.substringBefore("{N}")

    override fun toTensorId(checkpointName: String): TensorId? {
        if (checkpointName.startsWith(before)) {
            val layer = checkpointName.removePrefix(before).substringBefore('.').toIntOrNull()
            val target = layer?.let { parameters[checkpointName.removePrefix(prefix(it))] }
            if (target != null) return TensorId(listOf("model", "layers[$layer]", target.substringBefore('.')), target.substringAfter('.'))
        }
        return base.toTensorId(checkpointName)
    }

    override fun toCheckpointName(id: TensorId): String? {
        val layer = id.modulePath.getOrNull(1)?.removeSurrounding("layers[", "]")?.toIntOrNull()
        if (layer != null && id.modulePath.size == 3) {
            val target = "${id.modulePath[2]}.${id.parameter}"
            parameters.entries.firstOrNull { it.value == target }?.let { return prefix(layer) + it.key }
        }
        return base.toCheckpointName(id)
    }

    private fun prefix(layer: Int) = layerPrefix.replace("{N}", layer.toString())
}
