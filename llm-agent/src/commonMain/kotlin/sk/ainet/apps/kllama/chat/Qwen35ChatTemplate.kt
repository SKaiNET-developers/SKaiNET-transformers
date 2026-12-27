package sk.ainet.apps.kllama.chat

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/**
 * Chat template of Qwen 3.5 and 3.6, text only, equal to the `chat_template` in their checkpoints.
 * It keeps the ChatML turns of [QwenChatTemplate] and differs in these points:
 *
 * - Tool calls are tags with one block per parameter instead of JSON, see [Qwen35ToolCallParserStrategy].
 * - The tools come before the caller's system message.
 * - The generation prompt always opens the thinking block, and closes it at once without [enableThinking].
 *   The model's text therefore starts inside the block when thinking is on.
 * - Assistant turns after the last user message keep their thinking block; earlier ones lose it.
 *
 * @param enableThinking let the model reason before it answers. Off by default, as in the small Qwen 3.5
 *   checkpoints; the template of Qwen3.6-27B has it on unless told otherwise.
 */
public class Qwen35ChatTemplate(
    private val enableThinking: Boolean = false,
) : ChatTemplate {

    private val parser = Qwen35ToolCallParserStrategy()

    override fun apply(messages: List<ChatMessage>, tools: List<ToolDefinition>, addGenerationPrompt: Boolean): String {
        val sb = StringBuilder()
        val system = messages.firstOrNull()?.takeIf { it.role == ChatRole.SYSTEM }?.content?.trim()
        if (tools.isNotEmpty()) {
            sb.append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
            for (tool in tools) sb.append('\n').append(json(definition(tool)))
            sb.append("\n</tools>").append(INSTRUCTIONS)
            if (!system.isNullOrEmpty()) sb.append("\n\n").append(system)
            sb.append("<|im_end|>\n")
        } else if (system != null) {
            sb.append("<|im_start|>system\n").append(system).append("<|im_end|>\n")
        }

        val lastQuery = messages.indexOfLast { it.role == ChatRole.USER && !isToolResponse(it.content.trim()) }
            .let { if (it < 0) messages.size - 1 else it }
        messages.forEachIndexed { i, message ->
            val content = message.content.trim()
            when (message.role) {
                ChatRole.SYSTEM -> if (i > 0) sb.append("<|im_start|>system\n").append(content).append("<|im_end|>\n")
                ChatRole.USER -> sb.append("<|im_start|>user\n").append(content).append("<|im_end|>\n")
                ChatRole.ASSISTANT -> assistant(sb, message, content, keepThinking = i > lastQuery)
                ChatRole.TOOL -> {
                    // Results that follow each other share one user turn.
                    if (messages.getOrNull(i - 1)?.role != ChatRole.TOOL) sb.append("<|im_start|>user")
                    sb.append("\n<tool_response>\n").append(content).append("\n</tool_response>")
                    if (messages.getOrNull(i + 1)?.role != ChatRole.TOOL) sb.append("<|im_end|>\n")
                }
            }
        }
        if (addGenerationPrompt) sb.append("<|im_start|>assistant\n").append(if (enableThinking) "<think>\n" else "<think>\n\n</think>\n\n")
        return sb.toString()
    }

    private fun assistant(sb: StringBuilder, message: ChatMessage, raw: String, keepThinking: Boolean) {
        var content = raw
        var thinking = ""
        if (THINK_END in raw) {
            thinking = raw.substringBefore(THINK_END).trimEnd('\n').substringAfterLast(THINK_START).trimStart('\n').trim()
            content = raw.substringAfterLast(THINK_END).trimStart('\n')
        }
        val calls = message.toolCalls.orEmpty()
        // The agent loop leaves the model's own markup in the content; the calls are written from toolCalls.
        if (calls.isNotEmpty()) content = parser.withoutToolCalls(content).trim()
        sb.append("<|im_start|>assistant\n")
        if (keepThinking) sb.append("<think>\n").append(thinking).append("\n</think>\n\n")
        sb.append(content)
        calls.forEachIndexed { i, call ->
            if (i > 0) sb.append('\n') else if (content.isNotBlank()) sb.append("\n\n")
            sb.append("<tool_call>\n<function=").append(call.name).append(">\n")
            for ((name, value) in call.arguments) {
                sb.append("<parameter=").append(name).append(">\n").append(argument(value)).append("\n</parameter>\n")
            }
            sb.append("</function>\n</tool_call>")
        }
        sb.append("<|im_end|>\n")
    }

    override fun parseToolCalls(text: String): List<ToolCall> = parser.parse(stripThinking(text))

    override fun containsToolCall(text: String): Boolean = parser.containsToolCall(stripThinking(text))

    override fun parseThinkingBlocks(text: String): List<String> {
        val end = text.indexOf(THINK_END)
        val block = when {
            end >= 0 -> text.substring(0, end)
            opensThinking(text) -> text
            else -> return emptyList()
        }
        return listOf(block.substringAfter(THINK_START).trim()).filter { it.isNotEmpty() }
    }

    override fun stripThinking(text: String): String = when {
        THINK_END in text -> text.substringAfter(THINK_END).trimStart('\n')
        // Generation ended before the block did: there is no answer yet.
        opensThinking(text) -> ""
        else -> text
    }

    private fun opensThinking(text: String) = enableThinking || text.trimStart().startsWith(THINK_START)

    private fun isToolResponse(content: String) = content.startsWith("<tool_response>") && content.endsWith("</tool_response>")

    private fun definition(tool: ToolDefinition): JsonObject = buildJsonObject {
        put("type", "function")
        put("function", buildJsonObject {
            put("name", tool.name)
            put("description", tool.description)
            put("parameters", tool.parameters)
        })
    }

    /** Text as it is, everything else as JSON. Qwen 3.5 itself writes `True` and `None`, Qwen 3.6 JSON. */
    private fun argument(value: JsonElement): String = if (value is JsonPrimitive && value.isString) value.content else json(value)

    /** JSON with a space after `,` and `:`, as Python writes it and the model has seen it. */
    private fun json(value: JsonElement): String = when (value) {
        is JsonObject -> value.entries.joinToString(", ", "{", "}") { (k, v) -> Json.encodeToString(JsonPrimitive(k)) + ": " + json(v) }
        is JsonArray -> value.joinToString(", ", "[", "]") { json(it) }
        else -> Json.encodeToString(value)
    }

    private companion object {
        const val THINK_START = "<think>"
        const val THINK_END = "</think>"
        const val INSTRUCTIONS =
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
                "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
                "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n" +
                "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
                "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested " +
                "within <tool_call></tool_call> XML tags\n" +
                "- Required parameters MUST be specified\n" +
                "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
                "- If there is no function call available, answer the question like normal with your current knowledge and " +
                "do not tell the user about function calls\n</IMPORTANT>"
    }
}
