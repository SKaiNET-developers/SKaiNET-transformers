package sk.ainet.apps.llm

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import sk.ainet.backend.api.kernel.KernelDispatch
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.schedule.CoroutineSchedule
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.StorageBlockDecoder
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.memory.trace.NoopTraceSink
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.packedBlockTensorData
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.FP32

class PackedRowDecoderTest {

    private val random = Random(7)

    /** Random codes and scales, with half floats that are ordinary numbers. */
    private fun randomBlocks(decoder: PackedRowDecoder, blocks: Int): ByteArray {
        val bytes = random.nextBytes(blocks * decoder.bytesPerBlock)
        val halves = if (decoder == PackedRowDecoder.Q6_K) listOf(208) else if (decoder == PackedRowDecoder.Q8_0) listOf(0) else listOf(0, 2)
        for (b in 0 until blocks) for (h in halves) bytes[b * decoder.bytesPerBlock + h + 1] = (0x14 + random.nextInt(8)).toByte()
        return bytes
    }

    @Test
    fun decodesLikeTheEngine() {
        for (encoding in listOf(TensorEncoding.Q8_0, TensorEncoding.Q4_K, TensorEncoding.Q5_K, TensorEncoding.Q6_K)) {
            val decoder = PackedRowDecoder.orNull(encoding)!!
            val reference = StorageBlockDecoder.orNull(encoding)!!
            assertEquals(reference.blockSize to reference.bytesPerBlock, decoder.blockSize to decoder.bytesPerBlock)
            val bytes = randomBlocks(decoder, 5)
            val expected = FloatArray(5 * decoder.blockSize)
            for (b in 0 until 5) reference.decodeBlock(Storage.Heap.wrap(bytes), b.toLong(), expected, b * decoder.blockSize)
            val actual = FloatArray(expected.size)
            decoder.decode(bytes, 5, actual, 0, FloatArray(PackedRowDecoder.SCRATCH))
            for (i in expected.indices) assertEquals(expected[i], actual[i], 1e-6f * maxOf(1f, kotlin.math.abs(expected[i])), "$encoding element $i")
        }
    }

    @Test
    fun halfFloats() {
        fun half(bits: Int) = PackedRowDecoder.half(byteArrayOf(bits.toByte(), (bits shr 8).toByte()), 0)
        assertEquals(listOf(1f, -2f, 0f, 65504f, 5.9604645E-8f), listOf(0x3C00, 0xC000, 0, 0x7BFF, 1).map(::half))
    }

    /** Against products of the decoded weight, for sizes that do and do not fill the last block of rows. */
    @Test
    fun aChunkGivesTheExactProducts() {
        ChunkMatmulKernel.install()
        assertTrue(KernelRegistry.bestAvailable()?.matmulFp32Wt() != null, "needs the native kernels")
        val inputs = 512
        for (encoding in listOf(TensorEncoding.Q8_0, TensorEncoding.Q4_K, TensorEncoding.Q5_K, TensorEncoding.Q6_K)) {
            for ((tokens, outputs) in listOf(8 to 300, 13 to 128, 64 to 5)) {
                val decoder = PackedRowDecoder.orNull(encoding)!!
                val blocks = outputs * inputs / decoder.blockSize
                val bytes = randomBlocks(decoder, blocks)
                val dense = FloatArray(outputs * inputs)
                decoder.decode(bytes, blocks, dense, 0, FloatArray(PackedRowDecoder.SCRATCH))
                val a = FloatArray((tokens + 1) * inputs) { random.nextFloat() - 0.5f }
                val expected = List(tokens * outputs) { at ->
                    val (t, o) = at / outputs to at % outputs
                    (0 until inputs).sumOf { a[(t + 1) * inputs + it].toDouble() * dense[o * inputs + it] }.toFloat()
                }
                val scale = expected.maxOf { kotlin.math.abs(it) }
                // A weight from its second row on and activations from their second row on: views with offsets.
                val weight = packedBlockTensorData(encoding, Shape(outputs, inputs), bytes)!!.view!!
                val input = TensorView.dense(Storage.Heap.wrap(a), Shape(tokens + 1, inputs), FP32).narrow(0, 1, tokens)
                for (schedule in listOf(Schedule.Sequential, CoroutineSchedule(parallelism = 4))) for (skip in 0..1) {
                    val rows = outputs - skip
                    val out = FloatArray(tokens * rows)
                    val target = TensorView.dense(Storage.Heap.wrap(out), Shape(tokens, rows), FP32)
                    assertTrue(KernelDispatch.matmulExact(input, weight.narrow(0, skip, rows), target, NoopTraceSink, schedule), "$encoding has no kernel")
                    for (t in 0 until tokens) for (o in 0 until rows) {
                        assertEquals(expected[t * outputs + skip + o], out[t * rows + o], 1e-5f * scale, "$encoding $tokens x $rows, [$t, $o]")
                    }
                }
            }
        }
    }
}
