package sk.ainet.lang.nn.transformer

import sk.ainet.context.ExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.io.path.toPath
import kotlin.math.abs
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** One reference case of the ground-truth suite TS-201 (see `resources/ts-201/README.md`). */
internal class Ts201Case private constructor(
    val operation: String,
    private val params: Map<String, Any?>,
    private val tensors: Map<String, Pair<IntArray, FloatArray>>,
) {
    val inputCount: Int get() = tensors.keys.count { it.startsWith("input_") }
    val resultShape: List<Int> get() = tensors.getValue("result").first.toList()
    val result: FloatArray get() = tensors.getValue("result").second

    fun shape(input: Int): List<Int> = tensors.getValue("input_$input").first.toList()
    fun values(input: Int): FloatArray = tensors.getValue("input_$input").second

    fun tensor(input: Int, ctx: ExecutionContext, shape: IntArray = shape(input).toIntArray()): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(shape), FP32::class, values(input).copyOf())

    fun number(name: String): Double = checkNotNull(params["op.$name"]) { "no op.$name in ${params.keys}" }.toString().toDouble()
    fun int(name: String): Int = number(name).toInt()

    /** Every value within [tolerance] of the reference, relative to the largest reference value. */
    fun assertResult(actual: FloatArray, tolerance: Double, label: String) {
        assertEquals(result.size, actual.size, "$label: size")
        val largest = result.maxOf { abs(it) }
        val worst = result.indices.maxOf { abs(result[it].toDouble() - actual[it]) } / largest
        assertTrue(worst <= tolerance, "$label: largest relative difference $worst exceeds $tolerance")
    }

    companion object {
        val NAMES = listOf(
            "rope", "rope_later_position", "gated_attention",
            "delta_net_equal_heads", "delta_net_grouped_heads", "delta_net_two_calls",
        )

        fun load(name: String): Ts201Case {
            val url = checkNotNull(Ts201Case::class.java.getResource("/ts-201/TS_201_UC_001.$name.gguf")) { "no case $name" }
            val file: Path = url.toURI().toPath()
            return JvmRandomAccessSource.open(file.toString()).use { source ->
                StreamingGGUFReader.open(source).use { reader ->
                    val tensors = reader.tensors.associate { info ->
                        assertEquals(GGMLQuantizationType.F32, info.tensorType, "${info.name} in $name")
                        val floats = ByteBuffer.wrap(reader.loadTensorData(info)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                        // GGUF lists the fastest dimension first.
                        val shape = info.shape.map { it.toInt() }.reversed().toIntArray()
                        info.name to (shape to FloatArray(floats.remaining()).also { floats.get(it) })
                    }
                    Ts201Case(reader.fields.getValue("general.name").toString(), reader.fields.toMap(), tensors)
                }
            }
        }
    }
}
