package sk.ainet.apps.kllama.chat

import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.add
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue

class Qwen35ToolCallingTest {
    private val template = Qwen35ChatTemplate()

    private fun arguments(text: String): JsonObject = template.parseToolCalls(text).single().arguments

    @Test
    fun parsesACall() {
        val call = template.parseToolCalls(
            "I will look.\n\n<tool_call>\n<function=get_recent_commits>\n<parameter=repo_path>\n/tmp/a b\n</parameter>\n" +
                "<parameter=days>\n7\n</parameter>\n</function>\n</tool_call>",
        ).single()
        assertEquals("get_recent_commits", call.name)
        assertEquals(JsonObject(mapOf("repo_path" to JsonPrimitive("/tmp/a b"), "days" to JsonPrimitive(7))).toString(), call.arguments.toString())
    }

    @Test
    fun valuesKeepTheirTextUnlessTheyAreJson() {
        fun value(text: String) = arguments("<tool_call>\n<function=f>\n<parameter=x>\n$text\n</parameter>\n</function>\n</tool_call>").getValue("x")
        for (text in listOf("two\nlines", "  indented", "0012", "NaN", "\"quoted\"", "{not json}", "<b>x</b>", "")) {
            assertEquals(JsonPrimitive(text), value(text))
        }
        assertEquals(JsonPrimitive(true), value("True"))
        assertEquals(JsonNull, value("null"))
        assertEquals("-1.5", value("-1.5").toString())
        assertEquals(buildJsonArray { add(1); add("a") }, value("[1, \"a\"]"))
    }

    @Test
    fun severalCallsMissingTagsAndNoCall() {
        val block = "<function=a>\n</function>"
        assertEquals(listOf("a", "a"), template.parseToolCalls("<tool_call>\n$block\n</tool_call>\n<tool_call>\n$block").map { it.name })
        assertEquals(setOf("x", "y"), arguments("<function=a>\n<parameter=x>\n1\n<parameter=y>\n2\n</parameter>\n</function>").keys)
        assertTrue(template.parseToolCalls("Nothing to call.").isEmpty())
        assertFalse(template.containsToolCall("Nothing to call."))
    }

    @Test
    fun thinkingIsSeparatedFromTheAnswer() {
        val thinking = Qwen35ChatTemplate(enableThinking = true)
        // The prompt opened the block, so the text has only its end.
        val text = "maybe <function=a></function>\n</think>\n\nThe answer"
        assertEquals("The answer", thinking.stripThinking(text))
        assertEquals(1, thinking.parseThinkingBlocks(text).size)
        assertTrue(thinking.parseToolCalls(text).isEmpty())
        assertEquals("", thinking.stripThinking("still thinking"))
        assertEquals("The answer", template.stripThinking("The answer"))
        assertEquals("The answer", template.stripThinking("<think>\n\n</think>\n\nThe answer"))
    }

    @Test
    fun aReplayedCallIsWrittenOnce() {
        val raw = "Looking.\n\n<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        val message = ChatMessage(ChatRole.ASSISTANT, raw, toolCalls = template.parseToolCalls(raw))
        val prompt = template.apply(listOf(ChatMessage(ChatRole.USER, "q"), message), addGenerationPrompt = false)
        assertEquals("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n$raw<|im_end|>\n", prompt)
    }

    @Test
    fun theArchitectureSelectsTheTemplate() {
        fun template(architecture: String?, template: String? = null) = ToolCallingSupportResolver
            .resolveOrFallback(ModelMetadata(family = "qwen", architecture = architecture, chatTemplate = template)).createChatTemplate()
        assertIs<Qwen35ChatTemplate>(template("qwen35"))
        assertIs<Qwen35ChatTemplate>(template("qwen3_5"))
        assertIs<Qwen35ChatTemplate>(template(null, "<|im_start|> <function=example_function_name>"))
        assertIs<QwenChatTemplate>(template("qwen3"))
        assertIs<QwenChatTemplate>(template("qwen2"))
    }
}
