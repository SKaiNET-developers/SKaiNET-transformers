package sk.ainet.lang.nn.dsl.decoder

import kotlinx.coroutines.runBlocking
import sk.ainet.context.CpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.StreamingGgufParametersLoader
import sk.ainet.lang.memory.plan.WeightForm
import sk.ainet.lang.memory.plan.WeightResidency
import sk.ainet.lang.memory.plan.WeightShapeOrientation
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LargeGgufLoaderTest {

    private class Entry(val name: String, val type: Int, val dims: List<Int>, val bytes: ByteArray)

    private val ctx = CpuExecutionContext()

    private val packed = listOf(
        Entry("q8.weight", 8, listOf(64, 3), blocks(6, 34)),
        Entry("q4k.weight", 12, listOf(512, 2), blocks(4, 144)),
        Entry("q5k.weight", 13, listOf(256, 3), blocks(3, 176)),
        Entry("q6k.weight", 14, listOf(256, 2), blocks(2, 210)),
        Entry("norm.weight", 0, listOf(5), ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN).apply { for (i in 0 until 5) putFloat(i - 1.5f) }.array()),
    )

    @Test
    fun givesTheTensorsOfTheEngineLoader() = runBlocking {
        val file = gguf(packed)
        val mine = linkedMapOf<String, Tensor<FP32, Float>>()
        assertTrue(loadLargeGguf<FP32, Float>(ctx, FP32::class, { open(file) }, minBytes = 0) { name, t -> mine[name] = t })
        val engine = linkedMapOf<String, Tensor<FP32, Float>>()
        StreamingGgufParametersLoader({ open(file) }, weightForm = WeightForm(shape = WeightShapeOrientation.OUT_IN, residency = WeightResidency.MAPPED))
            .load<FP32, Float>(ctx, FP32::class) { name, t -> engine[name] = t }

        assertEquals(engine.keys, mine.keys)
        for ((name, expected) in engine) {
            val actual = mine.getValue(name)
            assertEquals(expected.shape, actual.shape, name)
            if (name == "norm.weight") {
                for (i in 0 until 5) assertEquals(expected.data.get(i), actual.data.get(i))
                continue
            }
            assertContentEquals(expected.data.view!!.toFloatArray(), actual.data.view!!.toFloatArray(), name)
            // Heap storage would send a packed weight through the backend's 64-entry cache.
            assertFalse(actual.data.view!!.storage is Storage.Heap, name)
        }
    }

    @Test
    fun leavesOtherFilesToTheEngine() = runBlocking {
        val none = { name: String, _: Tensor<FP32, Float> -> error("$name was delivered") }
        val small = gguf(packed)
        assertFalse(loadLargeGguf<FP32, Float>(ctx, FP32::class, { open(small) }, onTensorLoaded = none))
        // Half floats have no packed form here; nothing may arrive before that is noticed.
        val narrow = gguf(packed + Entry("half.weight", 1, listOf(4), ByteArray(8)))
        assertFalse(loadLargeGguf<FP32, Float>(ctx, FP32::class, { open(narrow) }, minBytes = 0, onTensorLoaded = none))
    }

    private fun open(file: File) = JvmRandomAccessSource.open(file)

    /** Random blocks without the scale values that decode to infinity or NaN. */
    private fun blocks(count: Int, size: Int): ByteArray {
        val bytes = Random(size).nextBytes(count * size)
        val halves = when (size) { 34 -> listOf(0); 210 -> listOf(208); else -> listOf(0, 2) }
        for (b in 0 until count) for (h in halves) bytes[b * size + h + 1] = 0x2C
        return bytes
    }

    private fun gguf(entries: List<Entry>): File {
        val out = ByteArrayOutputStream()
        fun int(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun long(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun text(s: String) { long(s.length.toLong()); out.write(s.toByteArray()) }
        fun pad() { while (out.size() % 32 != 0) out.write(0) }
        out.write("GGUF".toByteArray()); int(3); long(entries.size.toLong()); long(1)
        text("general.architecture"); int(8); text("test")
        var offset = 0L
        for (e in entries) {
            text(e.name); int(e.dims.size); e.dims.forEach { long(it.toLong()) }; int(e.type); long(offset)
            offset += (e.bytes.size + 31) / 32 * 32
        }
        pad()
        for (e in entries) { out.write(e.bytes); pad() }
        return File.createTempFile("large", ".gguf").apply { deleteOnExit(); writeBytes(out.toByteArray()) }
    }
}
