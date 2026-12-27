package sk.ainet.apps.kllama.chat

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * Parses the tool calls of Qwen 3.5 and 3.6:
 *
 * ```
 * <tool_call>
 * <function=get_weather>
 * <parameter=city>
 * San Francisco
 * </parameter>
 * </function>
 * </tool_call>
 * ```
 *
 * The outer tags may be missing or cut off. A value carries no type, so one that reads as a JSON
 * number, boolean, `null`, object or array becomes that, and everything else stays text.
 */
public class Qwen35ToolCallParserStrategy : ToolCallParserStrategy {

    override val formatName: String = "qwen35"

    override fun containsToolCall(text: String): Boolean = "<tool_call>" in text || "<function=" in text

    override fun parse(text: String): List<ToolCall> = FUNCTION.findAll(text).map { match ->
        val arguments = PARAMETER.findAll(match.groupValues[2]).associate { p ->
            p.groupValues[1] to value(p.groupValues[2].removePrefix("\n").removeSuffix("\n"))
        }
        ToolCall(id = ToolCallParser.generateCallId(), name = match.groupValues[1], arguments = JsonObject(arguments))
    }.toList()

    /** [text] without its tool calls. */
    internal fun withoutToolCalls(text: String): String =
        text.replace(FUNCTION, "").replace("<tool_call>", "").replace("</tool_call>", "")

    private fun value(text: String): JsonElement {
        val trimmed = text.trim()
        return when {
            trimmed == "true" || trimmed == "True" -> JsonPrimitive(true)
            trimmed == "false" || trimmed == "False" -> JsonPrimitive(false)
            trimmed == "null" || trimmed == "None" -> JsonNull
            NUMBER.matches(trimmed) -> Json.parseToJsonElement(trimmed)
            trimmed.startsWith("{") || trimmed.startsWith("[") ->
                runCatching { Json.parseToJsonElement(trimmed) }.getOrNull()?.takeIf { it is JsonObject || it is JsonArray } ?: JsonPrimitive(text)
            else -> JsonPrimitive(text)
        }
    }

    private companion object {
        val FUNCTION = Regex("""<function=([^>\s]+)>([\s\S]*?)</function>""")
        val PARAMETER = Regex("""<parameter=([^>\s]+)>([\s\S]*?)(?:</parameter>|(?=<parameter=)|$)""")
        val NUMBER = Regex("""-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?""")
    }
}
