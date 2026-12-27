package sk.ainet.apps.llm

import sk.ainet.lang.tensor.DataTensor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** What `generate` feeds the model in front of the prompt. */
class GenerateBosTest {
    private class Recorder : InferenceRuntime<FP32> {
        val fed = mutableListOf<Int>()
        override fun reset() = fed.clear()
        override fun forward(tokenId: Int): Tensor<FP32, Float> {
            fed += tokenId
            return DataTensor(DenseFloatArrayTensorData(Shape(3), floatArrayOf(0f, 1f, 0f)), FP32::class)
        }
    }

    private fun fed(prompt: IntArray, bos: Int) = Recorder().also { it.generate(prompt, steps = 1, temperature = 0f, bosToken = bos) { } }.fed.toList()

    @Test
    fun aNegativeBosAddsNothing() {
        assertEquals(listOf(7, 8), fed(intArrayOf(7, 8), bos = -1))
        assertEquals(listOf(2, 7, 8), fed(intArrayOf(7, 8), bos = 2))
        assertEquals(listOf(2, 7), fed(intArrayOf(2, 7), bos = 2))
        assertEquals(listOf(2), fed(intArrayOf(), bos = 2))
        assertFailsWith<IllegalArgumentException> { fed(intArrayOf(), bos = -1) }
    }
}
