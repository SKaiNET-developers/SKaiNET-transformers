package sk.ainet.lang.nn.transformer

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The TS-201 files are complete and say what their README says. */
class Ts201CasesTest {

    @Test
    fun everyCaseLoads() {
        for (name in Ts201Case.NAMES) {
            val case = Ts201Case.load(name)
            val (operation, inputs) = when {
                name.startsWith("rope") -> "qwen35_rope" to 1
                name == "gated_attention" -> "qwen35_gated_attention" to 7
                else -> "qwen35_gated_delta_net" to 10
            }
            assertEquals(operation, case.operation, name)
            assertEquals(inputs, case.inputCount, name)
            assertEquals(case.shape(0), case.resultShape, name)
            assertTrue(case.result.all { it.isFinite() } && case.result.any { it != 0f }, name)
        }
    }

    @Test
    fun deltaNetCasesHaveTheHeadCountsTheyAreFor() {
        fun heads(name: String) = Ts201Case.load(name).let { it.int("key_heads") to it.int("value_heads") }
        assertEquals(2 to 2, heads("delta_net_equal_heads"))
        assertEquals(2 to 6, heads("delta_net_grouped_heads"))
        assertEquals(2 to 6, heads("delta_net_two_calls"))
        assertEquals(37, Ts201Case.load("delta_net_two_calls").int("split"))
    }
}
