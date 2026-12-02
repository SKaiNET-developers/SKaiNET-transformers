package sk.ainet.apps.llm.families

import sk.ainet.frontend.tokenizer.TextFrontEnds
import sk.ainet.model.InMemoryCheckpointView
import sk.ainet.model.ModelFormat
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Descriptor coverage gate (SKEEP-006 acceptance): architectures disjoint, every shipped family identified. */
class TransformersFamiliesTest {

    @Test
    fun `dense lfm2 safetensors metadata resolves without claiming unsupported variants`() {
        val identity = TransformersFamilies.registry.identify(
            InMemoryCheckpointView(ModelFormat.SAFETENSORS, mapOf("model_type" to "lfm2"))
        )
        assertEquals("lfm2", identity.family)
        assertEquals(Lfm2Family, TransformersFamilies.forFamily("lfm2"))
        assertEquals(false, Lfm2Family.supportsToolCalling)
        assertEquals(null, Lfm2Family.chatTemplateFamily)
        assertEquals(null, TransformersFamilies.forArchitecture("lfm2_moe"))
    }

    @Test
    fun `every architecture string is claimed by exactly one family`() {
        val seen = HashMap<String, String>()
        for (f in TransformersFamilies.all) for (a in f.architectures) {
            val prev = seen.put(a.lowercase(), f.family)
            assertTrue(prev == null, "architecture '$a' claimed by both $prev and ${f.family}")
        }
    }

    @Test
    fun `gguf architectures of the shipped runtimes resolve to their family`() {
        val cases = mapOf(
            "llama" to "llama", "mistral" to "llama", "qwen2" to "qwen", "qwen3" to "qwen", "gemma3" to "gemma",
            "gemma4" to "gemma", "gemma3n" to "gemma", "apertus" to "apertus", "bitnet" to "bitnet", "bitnet-25" to "bitnet",
            "bert" to "bert", "voxtral" to "voxtral", "whisper" to "whisper", "moonshine" to "moonshine", "t5" to "t5",
        )
        for ((arch, family) in cases) {
            val id = TransformersFamilies.registry.identify(InMemoryCheckpointView(ModelFormat.GGUF, mapOf("general.architecture" to arch)))
            assertEquals(family, id.family, arch)
            assertNotNull(TransformersFamilies.forFamily(family), family)
        }
    }

    @Test
    fun `the registry holds exactly the families of this repository`() {
        assertEquals(TransformersFamilies.all.map { it.family }, TransformersFamilies.registry.families)
        assertTrue(TransformersFamilies.registry.all.all { it is TransformersFamily })
    }

    @Test
    fun `llama qwen and gemma carry a name map for gguf and safetensors`() {
        val cases = mapOf("llama" to "llama", "mistral" to "llama", "qwen3" to "qwen2", "gemma4" to "gemma3")
        for ((arch, mapFamily) in cases) for ((format, key) in listOf(ModelFormat.GGUF to "general.architecture", ModelFormat.SAFETENSORS to "model_type")) {
            val id = TransformersFamilies.registry.identify(InMemoryCheckpointView(format, mapOf(key to arch)))
            val map = assertNotNull(TransformersFamilies.registry.nameMapFor(id), "$arch $format")
            assertEquals(mapFamily, map.family, "$arch $format")
        }
        assertNull(LlamaFamily.nameMap(ModelFormat.ONNX))
    }

    @Test
    fun `families without weight tables have no name map`() {
        val withMaps = setOf("llama", "qwen", "gemma")
        for (f in TransformersFamilies.all) if (f.family !in withMaps) {
            for (format in ModelFormat.entries) assertNull(f.nameMap(format), "${f.family} $format")
        }
    }

    @Test
    fun `gguf names map to canonical ids and back`() {
        val map = assertNotNull(GemmaFamily.nameMap(ModelFormat.GGUF))
        val names = listOf(
            "token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight", "blk.11.attn_output.weight",
            "blk.3.post_attention_norm.weight", "blk.3.post_ffw_norm.weight", "blk.7.ffn_gate.weight",
        )
        for (name in names) {
            val id = assertNotNull(map.toTensorId(name), name)
            assertEquals(name, map.toCheckpointName(id), name)
        }
        assertEquals("model.layers[11].attn.o_proj.weight", map.toTensorId("blk.11.attn_output.weight").toString())
        assertEquals(listOf("blk.0.unknown_role.weight"), map.unmapped(names + "blk.0.unknown_role.weight"))
    }

    @Test
    fun `safetensors norms differ between llama and gemma`() {
        val llama = assertNotNull(LlamaFamily.nameMap(ModelFormat.SAFETENSORS))
        val gemma = assertNotNull(GemmaFamily.nameMap(ModelFormat.SAFETENSORS))
        val name = "model.layers.2.post_attention_layernorm.weight"
        assertEquals("model.layers[2].ffn_norm.weight", llama.toTensorId(name).toString())
        assertEquals("model.layers[2].post_attention_norm.weight", gemma.toTensorId(name).toString())
        assertNull(llama.toTensorId("model.layers.2.pre_feedforward_layernorm.weight"))
        assertEquals("model.lm_head.weight", gemma.toTensorId("lm_head.weight").toString())
    }

    @Test
    @Suppress("DEPRECATION")
    fun `deprecated enum view agrees with the registry`() {
        for (f in TransformersFamilies.all) for (a in f.architectures) {
            val enum = sk.ainet.apps.llm.ModelRegistry.detect(a)
            if (enum != sk.ainet.apps.llm.ModelFamily.UNKNOWN) assertEquals(f.family, enum.id, a)
        }
    }

    @Test
    fun `family decoration adds the end-of-turn ids to the stop set`() {
        val json = """
            {"added_tokens":[{"id":2,"content":"<|endoftext|>","special":true},{"id":3,"content":"<|im_end|>","special":true}],
             "model":{"type":"BPE","vocab":{"a":0,"b":1,"<|endoftext|>":2,"<|im_end|>":3,"ab":4},"merges":["a b"]}}
        """.trimIndent()
        val view = InMemoryCheckpointView.ofText(ModelFormat.SAFETENSORS, mapOf("model_type" to "qwen2"), mapOf("tokenizer.json" to json))
        val text = TextFrontEnds.resolver(TransformersFamilies.registry).resolveText(view)
        assertEquals(setOf(2, 3), text.tokenizer.specialTokens.stopIds)
        assertEquals(listOf(4, 3), text.tokenizer.encode("ab<|im_end|>").toList())
    }
}
