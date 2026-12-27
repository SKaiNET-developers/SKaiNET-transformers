package sk.ainet.apps.llm.tokenizer

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import sk.ainet.frontend.tokenizer.Normalizer
import sk.ainet.frontend.tokenizer.PreTokenizer
import sk.ainet.frontend.tokenizer.QwenByteLevelBpeTokenizer
import sk.ainet.frontend.tokenizer.TextPipeline

/**
 * The byte-level BPE tokenizer of a GGUF file with `tokenizer.ggml.pre = qwen35`.
 *
 * GGUF names the pre-tokenizer instead of storing it, and the engine cuts every byte-level BPE
 * file with the GPT-2 pattern. Qwen 3.5 has a pattern of its own: it joins letters with marks and
 * with one leading symbol (`(x`, `_name`), takes each digit alone and keeps line ends together.
 * With the GPT-2 pattern, source code and tool calls get other ids than the model was trained on.
 * The pattern and the NFC step are those of the checkpoint's `tokenizer.json`.
 */
internal object Qwen35Tokenizer {
    private const val PRE_FIELD = "tokenizer.ggml.pre"
    private const val PRE_NAME = "qwen35"
    private const val TOKENS_FIELD = "tokenizer.ggml.tokens"
    private const val MERGES_FIELD = "tokenizer.ggml.merges"

    private const val SPLIT_PATTERN =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|" +
            " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

    fun matches(fields: Map<String, Any?>): Boolean = fields[PRE_FIELD] == PRE_NAME

    fun fromGgufFields(fields: Map<String, Any?>): QwenByteLevelBpeTokenizer {
        val tokens = strings(fields, TOKENS_FIELD)
        // The engine reads the special tokens and the BOS and EOS rules; it needs no merges for that.
        val policy = QwenByteLevelBpeTokenizer.fromGgufFields(fields + (MERGES_FIELD to emptyList<String>())).specialTokens
        return QwenByteLevelBpeTokenizer(
            tokens = tokens,
            merges = strings(fields, MERGES_FIELD).map(::parseMerge),
            specialTokens = policy.declared.associateBy { tokens[it] },
            bosTokenId = policy.bos,
            eosTokenId = policy.eos,
            pipeline = pipeline(),
            policy = policy,
            source = "gguf",
        )
    }

    private fun strings(fields: Map<String, Any?>, name: String): List<String> =
        (fields[name] as? List<*>)?.filterIsInstance<String>()
            ?: error("$name missing: a $PRE_NAME tokenizer needs it")

    /** `"first second"`; the byte-level alphabet has no plain space, so the first one separates. */
    private fun parseMerge(line: String): Pair<String, String> {
        val space = line.indexOf(' ')
        require(space > 0 && space < line.length - 1) { "$MERGES_FIELD: not a pair: '$line'" }
        return line.substring(0, space) to line.substring(space + 1)
    }

    /** The `normalizer` and `pre_tokenizer` blocks of the checkpoint's `tokenizer.json`. */
    internal fun pipeline(): TextPipeline = TextPipeline(
        normalizer = Normalizer.fromJson(obj("type" to JsonPrimitive("NFC"))),
        preTokenizer = PreTokenizer.fromJson(
            obj(
                "type" to JsonPrimitive("Sequence"),
                "pretokenizers" to JsonArray(
                    listOf(
                        obj(
                            "type" to JsonPrimitive("Split"),
                            "pattern" to obj("Regex" to JsonPrimitive(SPLIT_PATTERN)),
                            "behavior" to JsonPrimitive("Isolated"),
                        ),
                        obj("type" to JsonPrimitive("ByteLevel"), "use_regex" to JsonPrimitive(false)),
                    ),
                ),
            ),
        ),
    )

    private fun obj(vararg entries: Pair<String, JsonElement>) = JsonObject(mapOf(*entries))
}
