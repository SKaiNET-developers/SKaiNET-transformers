package sk.ainet.models.qwen

import java.io.File
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.context.CpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.lang.nn.dsl.decoder.DecoderLayerKind
import sk.ainet.lang.nn.transformer.DeltaNetHeadOrder
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/** Metadata, tensor names and network of Qwen 3.5 on a small model with more value than key heads. */
class Qwen35LoadingTest {
    private val ctx = CpuExecutionContext()

    private val fields: Map<String, Any?> = mapOf(
        "general.architecture" to "qwen35",
        "qwen35.block_count" to 4u, "qwen35.context_length" to 64u, "qwen35.embedding_length" to 16u,
        "qwen35.feed_forward_length" to 24u, "qwen35.attention.head_count" to 4u, "qwen35.attention.head_count_kv" to 2u,
        "qwen35.attention.key_length" to 8u, "qwen35.attention.value_length" to 8u, "qwen35.rope.dimension_count" to 4u,
        "qwen35.rope.freq_base" to 1e7f, "qwen35.attention.layer_norm_rms_epsilon" to 1e-6f,
        "qwen35.ssm.conv_kernel" to 4u, "qwen35.ssm.state_size" to 4u, "qwen35.ssm.group_count" to 2u,
        "qwen35.ssm.time_step_rank" to 6u, "qwen35.ssm.inner_size" to 24u, "qwen35.full_attention_interval" to 4u,
    )
    private val header = mapOf("token_embd.weight" to listOf(16, 50))

    private fun metadata(vararg changes: Pair<String, Any?>, tensors: Map<String, List<Int>> = header) =
        Qwen35Metadata.fromGguf(fields + changes, tensors)

    @Test
    fun readsTheGgufHeader() {
        val m = metadata()
        assertEquals(List(3) { DecoderLayerKind.LINEAR_ATTENTION } + DecoderLayerKind.ATTENTION, m.layerKinds)
        assertEquals(listOf(50, 8, 4, -1), listOf(m.vocabSize, m.headDim, m.ropeDimensionCount, m.bosTokenId))
        assertEquals(DeltaNetHeadOrder.TILED, m.deltaHeadOrder)
        assertTrue(m.tiedEmbeddings)
        val listed = metadata(
            "qwen35.block_count" to 5u, "qwen35.nextn_predict_layers" to 1u,
            "qwen35.attention.recurrent_layers" to listOf(true, false, true, false, false),
        )
        assertEquals(4, listed.blockCount)
        assertEquals(listOf(1, 3), listed.layerKinds.indices.filter { listed.layerKinds[it] == DecoderLayerKind.ATTENTION })
    }

    @Test
    fun aWrongHeaderIsNamed() {
        fun message(block: () -> Unit) = assertFailsWith<IllegalArgumentException> { block() }.message.orEmpty()
        assertContains(message { metadata("qwen35.ssm.time_step_rank" to 5u) }, "ssm.inner_size")
        assertContains(message { metadata("qwen35.ssm.state_size" to null) }, "ssm.state_size")
        assertContains(message { metadata("general.architecture" to "qwen35moe") }, "qwen35moe")
        val m = metadata()
        val shapes = m.expectedTensors()
        assertContains(message { m.requireTensors(shapes - "blk.1.ssm_a") }, "missing blk.1.ssm_a")
        assertContains(message { m.requireTensors(shapes + ("blk.1.extra.weight" to listOf(1))) }, "unknown blk.1.extra.weight")
        assertContains(message { m.requireTensors(shapes + ("blk.1.ssm_a" to listOf(2))) }, "blk.1.ssm_a has shape [2]")
    }

    private fun weights(m: Qwen35Metadata): Qwen35Weights<FP32, Float> = Qwen35Weights(
        m,
        m.expectedTensors().entries.associate { (name, dims) ->
            val shape = Shape(*dims.toIntArray())
            val values = FloatArray(shape.volume) { 0.3f * sin(it * 0.7f + name.hashCode() % 97) }
            if (name.endsWith("ssm_a")) for (i in values.indices) values[i] = -abs(values[i]) - 0.1f
            name to ctx.fromFloatArray<FP32, Float>(shape, FP32::class, values)
        },
    )

    private fun logits(weights: Qwen35Weights<FP32, Float>): List<Float> {
        val runtime = OptimizedLLMRuntime(Qwen35NetworkLoader.fromWeights(weights), ctx, OptimizedLLMMode.DIRECT, FP32::class)
        return listOf(3, 7, 11, 2, 9, 30).flatMap { runtime.forward(it).data.copyToFloatArray().toList() }
    }

    private fun stack(vararg parts: Tensor<FP32, Float>): Tensor<FP32, Float> {
        val values = parts.fold(FloatArray(0)) { a, t -> a + t.data.copyToFloatArray() }
        return ctx.fromFloatArray(Shape(parts.sumOf { it.shape[0] }, parts[0].shape[1]), FP32::class, values)
    }

    @Test
    fun mergedProjectionsGiveTheSameLogits() {
        val separate = weights(metadata())
        val expected = logits(separate)
        assertTrue(expected.all { it.isFinite() })
        val tensors = separate.tensors.toMutableMap()
        for (layer in 0 until 3) {
            fun take(name: String) = tensors.remove("blk.$layer.$name.weight")!!
            tensors["blk.$layer.attn_qkv_gate.weight"] = stack(take("attn_qkv"), take("attn_gate"))
            tensors["blk.$layer.ssm_beta_alpha.weight"] = stack(take("ssm_beta"), take("ssm_alpha"))
        }
        val m = metadata(tensors = header + ("blk.0.attn_qkv_gate.weight" to listOf(16, 64)))
        val actual = logits(Qwen35Weights(m, tensors))
        for (i in expected.indices) assertEquals(expected[i], actual[i], 1e-5f)
    }

    @Test
    fun anUntiedOutputIsUsed() {
        val m = metadata(tensors = header + ("output.weight" to listOf(16, 50)))
        assertNotEquals(logits(weights(metadata())), logits(weights(m)))
    }

    /** Set `QWEN36_27B_HEADERS` to a folder with the headers of both checkpoints; the weights are not read. */
    @Test
    @Tag("integration")
    fun namesAndShapesOfThe27bModelFit() {
        val folder = System.getenv("QWEN36_27B_HEADERS")
        assumeTrue(folder != null && File(folder).exists(), "QWEN36_27B_HEADERS not set or missing")
        val hf = File(folder, "hf")
        val fromHf = runBlocking {
            Qwen35WeightLoader.checkSafeTensors(File(hf, "config.json").readText(), File(hf, "model.safetensors.index.json").readText()) {
                JvmRandomAccessSource.open(File(hf, it).path)
            }
        }
        val gguf = File(folder!!).listFiles()!!.single { it.name.endsWith(".gguf") }
        val fromGguf = StreamingGGUFReader.open(JvmRandomAccessSource.open(gguf.path)).use { reader ->
            val shapes = reader.tensors.associate { t -> t.name to t.shape.map { it.toInt() } }
            Qwen35Metadata.fromGguf(reader.fields, shapes).also { m -> m.requireTensors(shapes.mapValues { it.value.reversed() }) }
        }
        assertEquals(listOf(64, 16, 48), listOf(fromGguf.blockCount, fromGguf.deltaKeyHeads, fromGguf.deltaValueHeads))
        // Both describe the same model, apart from the head order and the special tokens.
        assertEquals(
            fromGguf.copy(deltaHeadOrder = DeltaNetHeadOrder.GROUPED, bosTokenId = 0, eosTokenId = 0),
            fromHf.copy(bosTokenId = 0, eosTokenId = 0),
        )
    }
}
