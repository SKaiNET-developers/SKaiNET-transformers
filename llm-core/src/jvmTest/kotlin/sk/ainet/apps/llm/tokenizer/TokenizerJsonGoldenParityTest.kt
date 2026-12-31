package sk.ainet.apps.llm.tokenizer

import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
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

    private data class RightPadding(val length: Int, val id: Int) {
        // No case in this corpus ends with a literal pad token.
        fun missingFrom(expected: IntArray, actual: IntArray): Boolean {
            val end = expected.indexOfLast { it != id } + 1
            return expected.size == length && end < length && actual.contentEquals(expected.copyOf(end))
        }
    }

    private fun rightPadding(json: String): RightPadding? {
        val padding = Json.parseToJsonElement(json).jsonObject["padding"] as? JsonObject ?: return null
        if (padding["direction"]?.jsonPrimitive?.content != "Right") return null
        if (padding["pad_to_multiple_of"]?.let { it != JsonNull } == true) return null
        val strategy = padding["strategy"] as? JsonObject ?: return null
        val length = strategy["Fixed"]?.jsonPrimitive?.int ?: return null
        return RightPadding(length, padding.getValue("pad_id").jsonPrimitive.int)
    }

    @Test
    fun factoryMarkerOnlyAllowsCompleteOmissionOfFixedRightPadding() {
        val json = """{"padding":{"direction":"Right","strategy":{"Fixed":4},"pad_id":9}}"""
        val padding = requireNotNull(rightPadding(json))
        val content = intArrayOf(123, 456)
        val padded = intArrayOf(123, 456, 9, 9)
        assertTrue(padding.missingFrom(padded, content))
        assertTrue(padding.missingFrom(IntArray(4) { 9 }, intArrayOf()))
        assertFalse(padding.missingFrom(padded, intArrayOf(123, 457)))
        assertFalse(padding.missingFrom(padded, intArrayOf(123)))
        assertFalse(padding.missingFrom(padded, intArrayOf(123, 456, 9)))
        assertFalse(padding.missingFrom(padded, padded))
        assertFalse(padding.missingFrom(padded.copyOf(3), content))
        assertTrue(rightPadding(json.replace("Right", "Left")) == null)
        assertTrue(rightPadding("""{"padding":null}""") == null)
    }

    private fun unsupportedIssue(golden: JsonObject): String? {
        val issue = golden["unsupportedFactoryIssue"]?.jsonPrimitive?.content ?: return null
        require(Regex("https://github[.]com/[^/]+/[^/]+/issues/[1-9][0-9]*").matches(issue)) {
            "unsupportedFactoryIssue requires a GitHub issue link"
        }
        return issue
    }

    private fun loadFactory(golden: JsonObject, load: () -> Tokenizer): Tokenizer? {
        val issue = unsupportedIssue(golden)
        val tokenizer = try {
            load()
        } catch (e: UnsupportedFrontEndException) {
            if (issue == null) throw e
            println("Factory unsupported for ${golden["repo"]} ($issue): ${e.message}")
            return null
        }
        check(issue == null) { "Factory now loads, remove unsupportedFactoryIssue $issue" }
        return tokenizer
    }

    @Test
    fun unsupportedFactoryRequiresAnExplicitIssue() {
        fun unsupported(): Tokenizer = throw UnsupportedFrontEndException("test", null)
        assertFailsWith<UnsupportedFrontEndException> {
            loadFactory(buildJsonObject {}, ::unsupported)
        }
        assertFailsWith<IllegalArgumentException> {
            loadFactory(buildJsonObject { put("unsupportedFactoryIssue", "skip") }, ::unsupported)
        }
        val marked = buildJsonObject { put("unsupportedFactoryIssue", "https://github.com/example/project/issues/1") }
        assertNull(loadFactory(marked, ::unsupported))
        assertFailsWith<IllegalStateException> { loadFactory(marked) { error("unexpected load failure") } }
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
            val padding by lazy { rightPadding(json) }
            val cases = golden.getValue("cases").jsonArray
            require(cases.isNotEmpty())
            for (entry in listOf(factory, legacy)) {
                val tokenizer: Tokenizer = try {
                    if (entry == factory) {
                        loadFactory(golden) { TokenizerFactory.fromTokenizerJsonString(json) } ?: continue
                    } else GGUFTokenizer.fromTokenizerJson(json)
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
                        issue != null && entry == factory -> {
                            if (padding?.missingFrom(expected, actual) == true) known++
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
