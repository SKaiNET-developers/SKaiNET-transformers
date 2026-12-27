package sk.ainet.models.qwen

import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.io.JvmRandomAccessSource

/**
 * Token ids of the Qwen 3.5 tokenizer (`tokenizer.ggml.pre = qwen35`) against the reference in
 * `qwen35-08b/tokenizer.tsv`. Set `QWEN35_08B_GGUF` to a Qwen3.5-0.8B GGUF; skipped without it.
 */
@Tag("integration")
class Qwen35TokenizerParityTest {

    @Test
    fun idsMatchTheReference() {
        val path = System.getenv("QWEN35_08B_GGUF")
        assumeTrue(path != null && File(path).exists(), "QWEN35_08B_GGUF not set or file missing")
        val tokenizer = TokenizerFactory.fromGgufSource(JvmRandomAccessSource.open(path!!))
        val cases = checkNotNull(javaClass.getResourceAsStream("/qwen35-08b/tokenizer.tsv"))
            .bufferedReader().readLines().filter { it.isNotBlank() && !it.startsWith("#") }
        val wrong = cases.mapNotNull { line ->
            val (ids, json) = line.split('\t', limit = 2)
            val text = Json.decodeFromString<String>(json)
            val actual = tokenizer.encode(text).joinToString(",")
            if (actual == ids) null else "$json\n  expected $ids\n  actual   $actual"
        }
        assertTrue(wrong.isEmpty(), "${wrong.size} of ${cases.size} texts differ:\n${wrong.joinToString("\n")}")
    }
}
