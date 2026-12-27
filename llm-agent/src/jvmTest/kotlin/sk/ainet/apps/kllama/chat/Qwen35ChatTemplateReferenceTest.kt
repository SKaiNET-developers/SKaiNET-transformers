package sk.ainet.apps.kllama.chat

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * [Qwen35ChatTemplate] against `qwen35/prompts.json`: prompts that Hugging Face transformers 5.27.1
 * rendered with the `chat_template` of Qwen3.5-0.8B and of Qwen3.6-27B.
 */
class Qwen35ChatTemplateReferenceTest {

    private fun JsonElement.text(key: String) = jsonObject.getValue(key).jsonPrimitive.content

    @Test
    fun promptsEqualTheCheckpointsTemplate() {
        val cases = Json.parseToJsonElement(checkNotNull(javaClass.getResource("/qwen35/prompts.json")).readText()).jsonArray
        assertEquals(28, cases.size)
        for (case in cases) {
            val messages = case.jsonObject.getValue("messages").jsonArray.map { m ->
                ChatMessage(
                    role = ChatRole.valueOf(m.text("role").uppercase()),
                    content = m.text("content"),
                    toolCalls = (m.jsonObject["tool_calls"] as? JsonArray)?.map {
                        val f = it.jsonObject.getValue("function")
                        ToolCall("id", f.text("name"), f.jsonObject.getValue("arguments").jsonObject)
                    },
                )
            }
            val tools = case.jsonObject.getValue("tools").jsonArray.map {
                val f = it.jsonObject.getValue("function")
                ToolDefinition(f.text("name"), f.text("description"), f.jsonObject.getValue("parameters").jsonObject)
            }
            val template = Qwen35ChatTemplate(enableThinking = case.jsonObject.getValue("thinking").jsonPrimitive.boolean)
            assertEquals(case.text("prompt"), template.apply(messages, tools), case.text("name"))
        }
    }
}
