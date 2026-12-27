package sk.ainet.apps.llm.tokenizer

import sk.ainet.apps.llm.Tokenizer
import kotlin.test.Test
import kotlin.test.assertEquals

class PromptTokensTest {
    private fun tokenizer(bos: Int?): Tokenizer = TokenizerFactory.fromGgufFields(
        mapOf(
            "tokenizer.ggml.model" to "gpt2", "tokenizer.ggml.tokens" to listOf("a", "b", "<s>"),
            "tokenizer.ggml.merges" to emptyList<String>(), "tokenizer.ggml.token_type" to listOf(1, 1, 3),
        ) + if (bos != null) mapOf("tokenizer.ggml.bos_token_id" to bos) else emptyMap(),
    )

    private fun ids(bos: Int?, addBos: Boolean?, prompt: String = "ab") =
        tokenizer(bos).encodeWithBos(prompt, if (addBos != null) mapOf("tokenizer.ggml.add_bos_token" to addBos) else emptyMap()).toList()

    @Test
    fun bosIsAddedOnceAndOnlyWhenTheModelWantsIt() {
        assertEquals(listOf(2, 0, 1), ids(bos = 2, addBos = true))
        assertEquals(listOf(2, 0, 1), ids(bos = 2, addBos = null))
        assertEquals(listOf(0, 1), ids(bos = 2, addBos = false))
        assertEquals(listOf(0, 1), ids(bos = null, addBos = null))
        assertEquals(listOf(2, 0), ids(bos = 2, addBos = true, prompt = "<s>a"))
    }
}
