package sk.ainet.apps.kllama

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import kotlinx.serialization.json.add
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Tag
import sk.ainet.apps.kllama.chat.AgentListener
import sk.ainet.apps.kllama.chat.ChatSession
import sk.ainet.apps.kllama.chat.ModelMetadataExtraction
import sk.ainet.apps.kllama.chat.Tool
import sk.ainet.apps.kllama.chat.ToolDefinition
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.apps.llm.UnifiedModelLoader
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.context.CpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.lang.types.FP32
import sk.ainet.models.qwen.Qwen35NetworkLoader

/**
 * A whole tool-call conversation with Qwen3.5-0.8B Q8_0 through [ChatSession]: question, call,
 * result, answer. Both replies have to equal llama.cpp's (commit 3c13a6e3, greedy) for the same
 * conversation. Set `QWEN35_08B_GGUF`; skipped without it.
 */
@Tag("integration")
class Qwen35ToolCallParityTest {

    private class RecentCommits : Tool {
        val calls = mutableListOf<JsonObject>()
        override val definition = ToolDefinition(
            name = "get_recent_commits",
            description = "List the commits of a git repository, newest first",
            parameters = buildJsonObject {
                put("type", "object")
                putJsonObject("properties") {
                    putJsonObject("repo_path") { put("type", "string"); put("description", "Path of the repository") }
                    putJsonObject("days") { put("type", "integer"); put("description", "How many days to look back") }
                }
                putJsonArray("required") { add("repo_path"); add("days") }
            },
        )

        override fun execute(arguments: JsonObject): String {
            calls += arguments
            return "3f2a1c Fix rounding of the basket total\n9be041 Add a dark theme to the settings page"
        }
    }

    @Test
    fun repliesEqualLlamaCpp() {
        val path = System.getenv("QWEN35_08B_GGUF")
        assumeTrue(path != null && File(path).exists(), "QWEN35_08B_GGUF not set or missing")
        val source = { JvmRandomAccessSource.open(path!!) }
        val fields = UnifiedModelLoader.peek(source).fields
        val ctx = CpuExecutionContext()
        val model = runBlocking { Qwen35NetworkLoader.fromGguf<FP32, Float>(ctx, source) }
        val session = ChatSession(
            OptimizedLLMRuntime(model, ctx, OptimizedLLMMode.DIRECT, FP32::class),
            TokenizerFactory.fromGgufFields(fields),
            ModelMetadataExtraction.fromGgufFields(fields),
        )
        assertEquals("qwen35", session.providerFamily)

        val replies = mutableListOf<String>()
        val tool = RecentCommits()
        val answer = session.runSingleTurn(
            prompt = "What changed in /home/dev/shop during the last 7 days?",
            tools = listOf(tool),
            temperature = 0f,
            systemPrompt = "You prepare a stand-up. Use the tools to look things up.",
            listener = object : AgentListener {
                override fun onAssistantMessage(text: String) { replies += text }
            },
        )
        assertEquals(listOf("{\"repo_path\":\"/home/dev/shop\",\"days\":7}"), tool.calls.map { it.toString() }, "replies: $replies")
        assertEquals(
            "The last 7 days in `/home/dev/shop` have been updated with the following changes:\n\n" +
                "*   **3f2a1c**: Fixed rounding of the basket total.\n*   **9be041**: Added a dark theme to the settings page.",
            answer.removeSuffix("<|im_end|>"),
        )
    }
}
