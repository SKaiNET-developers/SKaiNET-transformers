package sk.ainet.apps.llm.tokenizer

import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.serialization.json.*
import sk.ainet.apps.llm.Tokenizer
import sk.ainet.frontend.UnsupportedFrontEndException

/**
 * Run :llm-core:downloadTokenizerGoldenFixtures first or set TOKENIZER_GOLDEN_FIXTURES_DIR.
 * Only an absent default cache skips. A partial or explicitly configured cache must be complete.
 *
 * A case may have expectedToFail = {"GGUFTokenizer.fromTokenizerJson": "<issue URL>"}
 * or the corresponding TokenizerFactory.fromTokenizerJsonString key. Only an ID mismatch
 * is expected. Remove the marker when the case matches. Exceptions never count as a mismatch.
 */
@Suppress("DEPRECATION")
class TokenizerJsonGoldenParityTest {
    private val factory = "TokenizerFactory.fromTokenizerJsonString"
    private val legacy = "GGUFTokenizer.fromTokenizerJson"

    // The pinned MiniLM file uses right padding to 128 with ID 0. No input
    // in the current corpus ends in a literal [PAD]. Keep full-array parity
    // strict while checking the actual non-padding tokens on marked cases.
    private fun onlyMissingMiniLmPadding(expected: IntArray, actual: IntArray): Boolean {
        val contentLength = expected.indexOfLast { it != 0 } + 1
        return expected.size == 128 && contentLength < expected.size &&
            actual.contentEquals(expected.copyOf(contentLength))
    }

    @Test
    fun miniLmMarkerOnlyAllowsMissingRightPadding() {
        val content = intArrayOf(123, 456)
        val padded = content.copyOf(128)
        assertTrue(onlyMissingMiniLmPadding(padded, content))
        assertTrue(onlyMissingMiniLmPadding(IntArray(128), intArrayOf()))
        assertFalse(onlyMissingMiniLmPadding(padded, intArrayOf(123, 457)))
        assertFalse(onlyMissingMiniLmPadding(padded, intArrayOf(123)))
        assertFalse(onlyMissingMiniLmPadding(padded, content.copyOf(3)))
        assertFalse(onlyMissingMiniLmPadding(padded, padded))
    }

    @Test
    fun replay() {
        val override = System.getenv("TOKENIZER_GOLDEN_FIXTURES_DIR")
        val dir = File(System.getProperty("tokenizer.fixtures") ?: override ?: "build/test-fixtures/tokenizer-goldens")
        if (override == null && !dir.exists()) {
            println("[skip] Run :llm-core:downloadTokenizerGoldenFixtures or set TOKENIZER_GOLDEN_FIXTURES_DIR")
            return
        }
        val files = File(System.getProperty("tokenizer.goldens", "../tests/tokenizer-goldens"))
            .listFiles().orEmpty().filter { it.extension == "json" }.sorted()
        require(files.isNotEmpty()) { "No tokenizer goldens found" }
        val failures = mutableListOf<String>()
        for (file in files) {
            val family = file.nameWithoutExtension
            val golden = Json.parseToJsonElement(file.readText()).jsonObject
            val bytes = dir.resolve("$family/tokenizer.json").readBytes()
            val hash = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            require(hash == golden.getValue("sha256").jsonPrimitive.content) { "$family SHA-256 mismatch" }
            val json = bytes.decodeToString()
            val cases = golden.getValue("cases").jsonArray
            require(cases.isNotEmpty())
            for (entry in listOf(factory, legacy)) {
                val tokenizer: Tokenizer = try {
                    if (entry == factory) TokenizerFactory.fromTokenizerJsonString(json)
                    else GGUFTokenizer.fromTokenizerJson(json)
                } catch (e: UnsupportedFrontEndException) {
                    if (entry != factory) throw e
                    println("$family $entry unsupported: ${e.message}")
                    continue
                } catch (e: Exception) {
                    failures += "$family $entry load: $e"
                    continue
                }
                var matched = 0
                var known = 0
                for ((index, item) in cases.withIndex()) {
                    val row = item.jsonObject
                    val text = row.getValue("text").jsonPrimitive.content
                    val expected = row.getValue("ids").jsonArray.map { it.jsonPrimitive.int }.toIntArray()
                    val markers = row["expectedToFail"]?.jsonObject.orEmpty()
                    require(markers.all { (key, value) ->
                        key in listOf(factory, legacy) && value.jsonPrimitive.content.startsWith("https://")
                    }) { "$family[$index] invalid expectedToFail" }
                    val issue = markers[entry]
                    val label = "$family[$index] $entry text=${row["text"]}"
                    val actual = try {
                        tokenizer.encode(text)
                    } catch (e: Exception) {
                        failures += "$label encode: $e"
                        continue
                    }
                    val same = expected.contentEquals(actual)
                    when {
                        same && issue != null -> failures += "$label now passes, remove expectedToFail $issue"
                        same -> matched++
                        issue != null && family == "minilm" && entry == factory -> {
                            if (onlyMissingMiniLmPadding(expected, actual)) known++
                            else failures += "$label differs beyond padding: expected=${row["ids"]} " +
                                "tokens=${row["tokens"]} actual=${actual.contentToString()}"
                        }
                        issue != null -> known++
                        else -> failures += "$label expected=${row["ids"]} tokens=${row["tokens"]} actual=${actual.contentToString()}"
                    }
                }
                println("$family $entry matched=$matched known=$known total=${cases.size}")
            }
        }
        assertTrue(failures.isEmpty(), failures.joinToString("\n"))
    }
}
