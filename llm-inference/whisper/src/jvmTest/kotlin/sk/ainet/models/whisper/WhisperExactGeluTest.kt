package sk.ainet.models.whisper

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Whisper is trained with the exact (erf) GELU (`activation_function: "gelu"`). The tanh approximation differs by
 * up to 4.7e-4 per activation, which a model fine-tuned on the encoder's rows sees as several 1e-3 on its output.
 */
class WhisperExactGeluTest {
    /** [base], recording which GELU form each call asks for. */
    private class Recording(private val base: ExecutionContext) : ExecutionContext by base {
        val approximate = mutableListOf<Boolean>()
        private val recording: TensorOps = object : TensorOps by base.ops {
            override fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean): Tensor<T, V> {
                this@Recording.approximate += approximate
                return base.ops.gelu(tensor, approximate)
            }
        }
        override val ops: TensorOps get() = recording
    }

    /** Small deterministic values in every parameter: the test is about which op is called, not about the output. */
    private fun fill(module: Module<FP32, Float>, cpu: DirectCpuExecutionContext) {
        for (p in module.params) {
            @Suppress("UNCHECKED_CAST")
            val parameter = p as ModuleParameter<FP32, Float>
            val shape = parameter.value.shape
            parameter.value = cpu.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { ((it * 31) % 17 - 8) * 0.01f })
        }
        for (child in module.modules) fill(child, cpu)
    }

    @Test
    fun theEncoderAsksForTheExactGelu() {
        val cfg = WhisperConfig(nMels = 8, dim = 16, nHeads = 2, headDim = 8, encoderLayers = 2, decoderLayers = 1, ffnDim = 32, audioCtx = 4)
        val cpu = DirectCpuExecutionContext()
        val ctx = Recording(cpu)
        val mel = cpu.fromFloatArray<FP32, Float>(Shape(1, cfg.nMels, cfg.melFrames), FP32::class, FloatArray(cfg.nMels * cfg.melFrames) { (it % 7) * 0.1f - 0.3f })
        val encoder = WhisperEncoderModel<FP32, Float>(cfg, FP32::class)
        fill(encoder, cpu)
        encoder.forward(mel, ctx)
        // Two in the convolution stem, one in each layer's MLP.
        assertEquals(2 + cfg.encoderLayers, ctx.approximate.size)
        assertTrue(ctx.approximate.none { it }, "every GELU of the encoder must be exact: ${ctx.approximate}")
    }
}
