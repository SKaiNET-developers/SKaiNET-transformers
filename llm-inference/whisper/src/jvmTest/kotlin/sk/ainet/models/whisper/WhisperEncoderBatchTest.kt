package sk.ainet.models.whisper

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The encoder takes any batch: a batch gives, window for window, what each window gives alone, and under a
 * training tape one optimizer step moves parameters throughout the encoder.
 */
class WhisperEncoderBatchTest {
    private val cfg = WhisperConfig(nMels = 8, dim = 16, nHeads = 2, headDim = 8, encoderLayers = 2, decoderLayers = 1, ffnDim = 32, audioCtx = 4)
    private val window = cfg.nMels * cfg.melFrames

    /** Small deterministic values in every parameter, different per parameter. */
    private fun fill(module: Module<FP32, Float>, ctx: ExecutionContext, seed: IntArray = intArrayOf(0)) {
        for (p in module.params) {
            @Suppress("UNCHECKED_CAST")
            val parameter = p as ModuleParameter<FP32, Float>
            val shape = parameter.value.shape
            val offset = seed[0]++
            // Norm scales near one, everything else near zero.
            val base = if (p.name.endsWith("norm.weight") || p.name.endsWith("ln_post.weight")) 1f else 0f
            parameter.value = ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { base + (((it + offset) * 31) % 17 - 8) * 0.02f })
        }
        for (child in module.modules) fill(child, ctx, seed)
    }

    private fun parameters(module: Module<FP32, Float>, out: MutableList<ModuleParameter<FP32, Float>> = mutableListOf()): List<ModuleParameter<FP32, Float>> {
        @Suppress("UNCHECKED_CAST")
        for (p in module.params) out += p as ModuleParameter<FP32, Float>
        for (child in module.modules) parameters(child, out)
        return out
    }

    private fun mel(index: Int) = FloatArray(window) { ((it * (index + 3)) % 11) * 0.1f - 0.5f }

    @Test
    fun aBatchGivesWhatEachWindowGivesAlone() {
        val cpu = DirectCpuExecutionContext()
        val encoder = WhisperEncoderModel<FP32, Float>(cfg, FP32::class)
        fill(encoder, cpu)
        val windows = List(3) { mel(it) }
        val batch = encoder.forward(cpu.fromFloatArray(Shape(3, cfg.nMels, cfg.melFrames), FP32::class, windows.reduce { a, b -> a + b }), cpu)
        assertEquals(listOf(3, cfg.audioCtx, cfg.dim), batch.shape.dimensions.toList())
        val together = batch.data.copyToFloatArray()
        val rows = cfg.audioCtx * cfg.dim
        var worst = 0f
        for ((i, w) in windows.withIndex()) {
            val alone = encoder.forward(cpu.fromFloatArray(Shape(1, cfg.nMels, cfg.melFrames), FP32::class, w), cpu).data.copyToFloatArray()
            assertEquals(rows, alone.size)
            for (j in 0 until rows) worst = maxOf(worst, abs(alone[j] - together[i * rows + j]))
        }
        assertTrue(worst < 1e-5f, "largest difference between a window alone and in a batch: $worst")
        // The windows differ, so equal rows across the batch would mean the batch was collapsed.
        assertTrue((0 until rows).any { abs(together[it] - together[rows + it]) > 1e-4f }, "the batch's windows came out identical")
    }

    @Test
    fun oneTrainingStepOnABatchMovesParametersThroughoutTheEncoder() {
        val cpu = DirectCpuExecutionContext()
        val ctx = DefaultGraphExecutionContext(baseOps = cpu.ops, phase = Phase.TRAIN, createTapeFactory = { _ -> DefaultGradientTape() })
        val encoder = WhisperEncoderModel<FP32, Float>(cfg, FP32::class)
        fill(encoder, ctx)
        val before = parameters(encoder).associate { it.name to it.value.data.copyToFloatArray().copyOf() }
        val runner = training<FP32, Float> {
            model { encoder }
            loss { MSELoss() }
            optimizer { sgd(lr = 0.05).apply { encoder.trainableParameters().forEach { addParameter(it) } } }
        }
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, cfg.nMels, cfg.melFrames), FP32::class, mel(0) + mel(1))
        val y = ctx.fromFloatArray<FP32, Float>(Shape(2, cfg.audioCtx, cfg.dim), FP32::class, FloatArray(2 * cfg.audioCtx * cfg.dim) { (it % 5) * 0.1f })
        val loss = runner.step(ctx, x, y).data.get()
        assertTrue(loss.isFinite() && loss > 0f, "loss $loss")
        val moved = parameters(encoder).filter { p -> val was = before.getValue(p.name); p.value.data.copyToFloatArray().indices.any { abs(p.value.data.copyToFloatArray()[it] - was[it]) > 1e-9f } }.map { it.name }.toSet()
        val still = before.keys - moved
        println("WhisperEncoderBatchTest: ${moved.size} of ${before.size} parameters moved; unchanged: $still")
        for (expected in listOf("enc_conv1", "enc_pos.weight", "enc.0.attn.q_proj", "enc.0.fc1", "enc.1.attn.o_proj", "enc.1.fc2", "enc_ln_post")) {
            assertTrue(moved.any { it.startsWith(expected) }, "no parameter under '$expected' moved; unchanged: $still")
        }
    }
}
