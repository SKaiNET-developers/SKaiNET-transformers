package sk.ainet.apps.llm.tokenizer

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class Qwen35TokenizerTest {

    // Byte-level chunks: 'Ġ' is a space and 'Ċ' a line end.
    private fun chunks(text: String) = Qwen35Tokenizer.pipeline().chunks(text)

    @Test
    fun `one leading symbol stays with the word`() {
        assertEquals(listOf("def", "Ġf", "(x", "):Ċ"), chunks("def f(x):\n"))
        assertEquals(listOf("<function", "=get", "_weather", ">Ċ"), chunks("<function=get_weather>\n"))
    }

    @Test
    fun `every digit is its own chunk`() {
        assertEquals(listOf("Ġ", "1", "2", ",", "3"), chunks(" 12,3"))
    }

    @Test
    fun `contractions are split in either case`() {
        assertEquals(listOf("DON", "'T"), chunks("DON'T"))
    }

    @Test
    fun `text is composed before it is split`() {
        assertEquals(chunks("\u00e9cole"), chunks("e\u0301cole"))
    }

    @Test
    fun `only the qwen35 pre-tokenizer is taken over`() {
        assertTrue(Qwen35Tokenizer.matches(mapOf("tokenizer.ggml.pre" to "qwen35")))
        assertFalse(Qwen35Tokenizer.matches(mapOf("tokenizer.ggml.pre" to "qwen2")))
        assertFalse(Qwen35Tokenizer.matches(emptyMap()))
    }
}
