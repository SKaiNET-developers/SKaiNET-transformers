package sk.ainet.lang.nn.dsl.decoder

import kotlinx.coroutines.runBlocking
import kotlinx.io.Buffer
import kotlinx.io.readByteArray
import kotlinx.io.writeFloatLe
import kotlinx.io.writeIntLe
import kotlinx.io.writeLongLe
import sk.ainet.context.CpuExecutionContext
import sk.ainet.io.ByteArrayRandomAccessSource
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse

/**
 * This loader must refuse a `qwen35` file by name, not run it through the standard Qwen3 network. The CLIs add
 * the file's own architecture to the accepted set, so the refusal has to hold there as well.
 */
class DecoderGgufUnsupportedArchitectureTest {

    @Test
    fun `qwen35 is refused even when the caller accepts it`() {
        for (arch in listOf("qwen35", "qwen35moe")) {
            val message = loadFailure(arch, accepted = setOf("qwen2", "qwen3", arch))
            assertContains(message, "Unsupported architecture: $arch")
            assertContains(message, "Gated DeltaNet")
        }
        assertContains(loadFailure("qwen35", accepted = emptySet()), "Qwen35NetworkLoader")
    }

    @Test
    fun `qwen3 passes the architecture check`() {
        // The header has no tensors, so the load still fails, but on the weights.
        assertFalse("architecture" in loadFailure("qwen3", accepted = setOf("qwen3")))
    }

    private fun loadFailure(arch: String, accepted: Set<String>): String {
        val loader = DecoderGgufWeightLoader(
            randomAccessProvider = { ByteArrayRandomAccessSource(headerOnlyGguf(arch)) },
            acceptedArchitectures = accepted,
        )
        val failure = assertFailsWith<Exception> {
            runBlocking { loader.loadToMapStreaming<FP32, Float>(CpuExecutionContext()) }
        }
        return failure.message.orEmpty()
    }

    /** A GGUF v3 header with the decoder metadata of [arch] and no tensors. */
    private fun headerOnlyGguf(arch: String): ByteArray {
        val uint32 = mapOf(
            "$arch.embedding_length" to 64,
            "$arch.context_length" to 32,
            "$arch.block_count" to 1,
            "$arch.attention.head_count" to 4,
            "$arch.attention.head_count_kv" to 4,
            "$arch.feed_forward_length" to 128,
            "$arch.rope.dimension_count" to 16,
            "$arch.vocab_size" to 100,
        )
        val out = Buffer()
        fun string(s: String) {
            val bytes = s.encodeToByteArray()
            out.writeLongLe(bytes.size.toLong())
            out.write(bytes)
        }
        out.write("GGUF".encodeToByteArray())
        out.writeIntLe(3)
        out.writeLongLe(0) // tensors
        out.writeLongLe(uint32.size + 2L) // key-value pairs
        string("general.architecture"); out.writeIntLe(8); string(arch)
        string("$arch.attention.layer_norm_rms_epsilon"); out.writeIntLe(6); out.writeFloatLe(1e-6f)
        for ((key, value) in uint32) {
            string(key); out.writeIntLe(4); out.writeIntLe(value)
        }
        while (out.size % 32 != 0L) out.writeByte(0)
        return out.readByteArray()
    }
}
