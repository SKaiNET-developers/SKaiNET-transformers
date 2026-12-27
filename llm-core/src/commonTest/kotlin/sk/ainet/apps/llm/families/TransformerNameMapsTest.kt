package sk.ainet.apps.llm.families

import sk.ainet.lang.tensor.TensorId
import sk.ainet.model.NameMap
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/**
 * Every tensor of the three reference GGUFs (Llama-3.2-1B, Qwen2.5-0.5B, Gemma-3-1B) maps to a
 * TensorId with zero unmapped names, round trips hold, and unknown names are reported, never
 * dropped. The tensor lists are the names llama.cpp's converter emits for these models.
 *
 * Ported from the engine's `NameMapTest` together with the tables (SKEEP-003 M0-F4 / M0-A2).
 */
class TransformerNameMapsTest {

    /** Llama-3.2-1B-Instruct GGUF: 16 layers, tied embeddings (no output.weight), rope_freqs. */
    private fun llama32_1b(): List<String> = buildList {
        add("token_embd.weight"); add("output_norm.weight"); add("rope_freqs.weight")
        for (n in 0 until 16) for (r in listOf("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")) add("blk.$n.$r.weight")
    }

    /** Qwen2.5-0.5B-Instruct GGUF: 24 layers, q/k/v biases, tied embeddings. */
    private fun qwen25_05b(): List<String> = buildList {
        add("token_embd.weight"); add("output_norm.weight")
        for (n in 0 until 24) {
            for (r in listOf("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")) add("blk.$n.$r.weight")
            for (r in listOf("attn_q", "attn_k", "attn_v")) add("blk.$n.$r.bias")
        }
    }

    /** Gemma-3-1B-it GGUF: 26 layers, q/k norms, four norms per layer, tied embeddings. */
    private fun gemma3_1b(): List<String> = buildList {
        add("token_embd.weight"); add("output_norm.weight")
        for (n in 0 until 26) for (r in listOf(
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm",
            "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
        )) add("blk.$n.$r.weight")
    }

    private fun checkFamily(map: NameMap, names: List<String>) {
        assertEquals(emptyList(), map.unmapped(names), "${map.family}: unmapped")
        val ids = map.toTensorIds(names)
        assertEquals(names.size, ids.values.filterNotNull().toSet().size, "${map.family}: ids must be distinct")
        for (n in names) assertEquals(n, map.toCheckpointName(ids[n]!!), "${map.family}: round trip of $n")
    }

    @Test fun llamaGgufMapsEveryTensor() = checkFamily(TransformerNameMaps.Gguf.llama, llama32_1b())
    @Test fun qwen2GgufMapsEveryTensor() = checkFamily(TransformerNameMaps.Gguf.qwen2, qwen25_05b())
    @Test fun gemma3GgufMapsEveryTensor() = checkFamily(TransformerNameMaps.Gguf.gemma3, gemma3_1b())

    @Test
    fun qwen35MapsEveryTensorInBothFormats() {
        val gguf = TransformerNameMaps.Gguf.qwen35
        val hf = TransformerNameMaps.Hf.qwen35
        val pairs = mapOf(
            "attn_norm.weight" to "input_layernorm.weight", "post_attention_norm.weight" to "post_attention_layernorm.weight",
            "ffn_gate.weight" to "mlp.gate_proj.weight", "attn_q.weight" to "self_attn.q_proj.weight",
            "attn_q_norm.weight" to "self_attn.q_norm.weight", "attn_output.weight" to "self_attn.o_proj.weight",
            "attn_qkv.weight" to "linear_attn.in_proj_qkv.weight", "attn_gate.weight" to "linear_attn.in_proj_z.weight",
            "ssm_alpha.weight" to "linear_attn.in_proj_a.weight", "ssm_beta.weight" to "linear_attn.in_proj_b.weight",
            "ssm_conv1d.weight" to "linear_attn.conv1d.weight", "ssm_a" to "linear_attn.A_log", "ssm_dt.bias" to "linear_attn.dt_bias",
            "ssm_norm.weight" to "linear_attn.norm.weight", "ssm_out.weight" to "linear_attn.out_proj.weight",
        ).entries.associate { (g, h) -> "blk.12.$g" to "model.language_model.layers.12.$h" } +
            mapOf("token_embd.weight" to "model.language_model.embed_tokens.weight", "output_norm.weight" to "model.language_model.norm.weight")
        checkFamily(gguf, pairs.keys.toList() + "blk.0.attn_qkv_gate.weight" + "blk.0.ssm_beta_alpha.weight")
        checkFamily(hf, pairs.values.toList())
        for ((g, h) in pairs) assertEquals(g, gguf.toCheckpointName(hf.toTensorId(h)!!))
        assertEquals("model.layers[12].linear_attn.decay", gguf.toTensorId("blk.12.ssm_a")!!.canonical)
        assertEquals(listOf("blk.0.other", "blk.x.ssm_a"), gguf.unmapped(listOf("blk.0.other", "blk.x.ssm_a")))
    }

    @Test
    fun canonicalIdsAreFamilyNeutral() {
        val m = TransformerNameMaps.Gguf.llama
        assertEquals("model.layers[3].attn.q_proj.weight", m.toTensorId("blk.3.attn_q.weight")!!.canonical)
        assertEquals("model.layers[3].attn.q_proj.bias", TransformerNameMaps.Gguf.qwen2.toTensorId("blk.3.attn_q.bias")!!.canonical)
        assertEquals("model.layers[0].post_ffw_norm.weight", TransformerNameMaps.Gguf.gemma3.toTensorId("blk.0.post_ffw_norm.weight")!!.canonical)
        assertEquals("model.embed_tokens.weight", m.toTensorId("token_embd.weight")!!.canonical)
        assertEquals("model.norm.weight", m.toTensorId("output_norm.weight")!!.canonical)
        assertEquals("model.lm_head.weight", m.toTensorId("output.weight")!!.canonical)
        assertEquals("model.rope_freqs.weight", m.toTensorId("rope_freqs.weight")!!.canonical)
        // the same id resolves to the HF spelling through the HF map
        val id = m.toTensorId("blk.3.attn_q.weight")!!
        assertEquals("model.layers.3.self_attn.q_proj.weight", TransformerNameMaps.Hf.llama.toCheckpointName(id))
        assertEquals("lm_head.weight", TransformerNameMaps.Hf.llama.toCheckpointName(TensorId.parse("model.lm_head.weight")))
    }

    @Test
    fun hfNormsDifferPerFamily() {
        // Llama/Qwen2: post_attention_layernorm is the pre-FFN norm; Gemma-3 has a true post-attention norm
        assertEquals("model.layers[2].ffn_norm.weight", TransformerNameMaps.Hf.llama.toTensorId("model.layers.2.post_attention_layernorm.weight")!!.canonical)
        assertEquals("model.layers[2].post_attention_norm.weight", TransformerNameMaps.Hf.gemma3.toTensorId("model.layers.2.post_attention_layernorm.weight")!!.canonical)
        assertEquals("model.layers[2].ffn_norm.weight", TransformerNameMaps.Hf.gemma3.toTensorId("model.layers.2.pre_feedforward_layernorm.weight")!!.canonical)
        assertEquals("model.layers[2].post_ffw_norm.weight", TransformerNameMaps.Hf.gemma3.toTensorId("model.layers.2.post_feedforward_layernorm.weight")!!.canonical)
        // Gemma-3's GGUF post_attention_norm and HF post_attention_layernorm are the same tensor
        val g = TransformerNameMaps.Gguf.gemma3.toTensorId("blk.2.post_attention_norm.weight")!!
        assertEquals("model.layers.2.post_attention_layernorm.weight", TransformerNameMaps.Hf.gemma3.toCheckpointName(g))
    }

    @Test
    fun unknownNamesAreReportedNotDropped() {
        val m = TransformerNameMaps.Gguf.llama
        val names = listOf("token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight", "some.unknown", "blk.x.attn_q.weight", "blk.0.attn_q.scale")
        assertEquals(listOf("blk.0.ffn_gate_exps.weight", "some.unknown", "blk.x.attn_q.weight", "blk.0.attn_q.scale"), m.unmapped(names))
        assertEquals(6, m.toTensorIds(names).size)
        assertNull(m.toTensorIds(names)["some.unknown"])
        // ids this family has no tensor for
        assertNull(m.toCheckpointName(TensorId.parse("model.layers[0].attn.q_proj.weight#step=1")))
        assertNull(m.toCheckpointName(TensorId.parse("model.layers[0].mystery.weight")))
        assertNull(m.toCheckpointName(TensorId.parse("model.layers[a].attn.q_proj.weight")))
    }
}
