package sk.ainet.lang.nn.transformer

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.schedule.CoroutineSchedule
import sk.ainet.lang.memory.ForwardScope
import sk.ainet.context.ScopedExecutionContext
import sk.ainet.lang.graph.recording
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.exp
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** Gated DeltaNet against TS-201, in both head orders and both weight layouts. */
class GatedDeltaNetTest {
    private val ctx = CpuExecutionContext()

    /** Rows of a weight, one per output. */
    private fun rows(values: FloatArray, outputs: Int): List<FloatArray> {
        val n = values.size / outputs
        return List(outputs) { values.copyOfRange(it * n, (it + 1) * n) }
    }

    /**
     * The layer with the weights of [case], converted to [order] and [merged] the way llama.cpp's
     * converter writes them. The case itself is in Hugging Face order.
     */
    private fun layer(case: Ts201Case, order: DeltaNetHeadOrder, merged: Boolean): GatedDeltaNet<FP32, Float> {
        val dim = case.int("hidden_size")
        val k = case.int("key_heads")
        val v = case.int("value_heads")
        val size = case.int("state_size")
        val kernel = case.int("conv_kernel")
        val ratio = v / k
        // tiled position -> grouped position of a value head
        val source = IntArray(v) { if (order == DeltaNetHeadOrder.GROUPED) it else (it % k) * ratio + it / k }
        fun <E> perHead(items: List<E>, width: Int): List<E> = source.flatMap { items.subList(it * width, (it + 1) * width) }
        fun afterKeys(items: List<FloatArray>) = items.take(2 * k * size) + perHead(items.drop(2 * k * size), size)
        fun flat(items: List<FloatArray>) = items.fold(FloatArray(0)) { a, b -> a + b }

        val qkv = afterKeys(rows(case.values(1), (2 * k + v) * size))
        val z = perHead(rows(case.values(2), v * size), size)
        val a = perHead(rows(case.values(3), v), 1)
        val b = perHead(rows(case.values(4), v), 1)
        val conv = afterKeys(rows(case.values(5), (2 * k + v) * size))
        val decay = perHead(case.values(6).map { -exp(it) }, 1).toFloatArray()
        val dtBias = perHead(case.values(7).toList(), 1).toFloatArray()
        val out = flat(rows(case.values(9), dim).map { row -> perHead(row.toList(), size).toFloatArray() })

        val layer = GatedDeltaNet<FP32, Float>(dim, k, v, size, kernel, case.number("eps"), order, merged)
        val inputs = if (merged) listOf(flat(qkv + z), flat(b + a)) else listOf(flat(qkv), flat(z), flat(a), flat(b))
        val weights = inputs + listOf(flat(conv), decay, dtBias, case.values(8), out)
        assertEquals(weights.size, layer.params.size)
        layer.params.zip(weights) { p, w -> p.value = ctx.fromFloatArray(p.value.shape, FP32::class, w) }
        return layer
    }

    private fun run(layer: GatedDeltaNet<FP32, Float>, case: Ts201Case, calls: List<Int>, ctx: ExecutionContext = this.ctx): FloatArray {
        val dim = case.int("hidden_size")
        var from = 0
        return calls.flatMap { n ->
            val x = case.values(0).copyOfRange(from * dim, (from + n) * dim)
            from += n
            layer.forward(ctx.fromFloatArray(Shape(n, dim), FP32::class, x), ctx).data.copyToFloatArray().toList()
        }.toFloatArray()
    }

    private val cases = listOf("delta_net_equal_heads", "delta_net_grouped_heads", "delta_net_two_calls")

    @Test
    fun matchesTheReferenceInEveryLayout() {
        for (name in cases) for (order in DeltaNetHeadOrder.entries) for (merged in listOf(false, true)) {
            val case = Ts201Case.load(name)
            val tokens = case.int("tokens")
            val calls = if (name == "delta_net_two_calls") listOf(case.int("split"), tokens - case.int("split")) else listOf(tokens)
            case.assertResult(run(layer(case, order, merged), case, calls), 1e-5, "$name $order merged=$merged")
        }
    }

    /** The form used for export, with the state passed from call to call as tensors. */
    @Test
    fun theTensorOperationsGiveTheSameAsTheKernel() {
        for (name in cases) for (order in DeltaNetHeadOrder.entries) for (merged in listOf(false, true)) {
            val case = Ts201Case.load(name)
            val dim = case.int("hidden_size")
            val layer = layer(case, order, merged)
            var state = layer.emptyState(ctx, FP32::class)
            var from = 0
            val out = listOf(37, 1, 2, 24).flatMap { n ->
                val x = case.values(0).copyOfRange(from * dim, (from + n) * dim)
                from += n
                val step = layer.forwardWithState(ctx.fromFloatArray(Shape(n, dim), FP32::class, x), state, ctx)
                state = step.state
                step.output.data.copyToFloatArray().toList()
            }.toFloatArray()
            assertEquals(0f, layer.state.memory.maxOf { kotlin.math.abs(it) }, "forwardWithState must leave the layer's own state alone")
            val label = "$name $order merged=$merged"
            case.assertResult(out, 1e-5, label)
            val expected = run(layer, case, listOf(64))
            for (i in expected.indices) assertEquals(expected[i], out[i], 1e-5f, "$label at $i")
            state.memory.data.copyToFloatArray().forEachIndexed { i, v -> assertEquals(layer.state.memory[i], v, 1e-5f, "$label memory $i") }
            state.convHistory.data.copyToFloatArray().forEachIndexed { i, v -> assertEquals(layer.state.convHistory[i], v, 1e-6f, "$label history $i") }
        }
    }

    @Test
    fun aRecordedCallUsesTensorOperationsAndKeepsTheState() {
        val case = Ts201Case.load("delta_net_grouped_heads")
        val layer = layer(case, DeltaNetHeadOrder.GROUPED, false)
        run(layer, case, listOf(64))
        val memory = layer.state.memory.copyOf()
        val dim = case.int("hidden_size")
        val recording = ctx.recording()
        var out = FloatArray(0)
        recording.record {
            out = layer.forward(recording.fromFloatArray(Shape(8, dim), FP32::class, case.values(0).copyOf(8 * dim)), recording).data.copyToFloatArray()
        }
        // Causal, so the first tokens do not depend on the later ones.
        for (i in out.indices) assertEquals(case.result[i], out[i], 1e-5f, "at $i")
        assertContentEquals(memory, layer.state.memory)
    }

    @Test
    fun theWrongHeadOrderIsVisible() {
        val case = Ts201Case.load("delta_net_grouped_heads")
        val tiled = layer(case, DeltaNetHeadOrder.TILED, false)
        val wrong = GatedDeltaNet<FP32, Float>(tiled.dim, 2, 6, tiled.stateSize, headOrder = DeltaNetHeadOrder.GROUPED)
        wrong.params.zip(tiled.params) { to, from -> to.value = from.value }
        assertFailsWith<AssertionError> { case.assertResult(run(wrong, case, listOf(64)), 1e-2, "wrong order") }
    }

    @Test
    fun anySplitIntoCallsGivesTheSame() {
        for (name in cases) {
            val case = Ts201Case.load(name)
            val whole = layer(case, DeltaNetHeadOrder.GROUPED, false)
            val expected = run(whole, case, listOf(64))
            for (calls in listOf(List(64) { 1 }, listOf(2, 1, 3, 58), listOf(37, 27))) {
                val split = layer(case, DeltaNetHeadOrder.GROUPED, false)
                val actual = run(split, case, calls)
                for (i in expected.indices) assertEquals(expected[i], actual[i], 1e-6f, "$name $calls at $i")
                for (i in whole.state.memory.indices) assertEquals(whole.state.memory[i], split.state.memory[i], 1e-6f)
                assertContentEquals(whole.state.convHistory, split.state.convHistory, "$name $calls")
            }
        }
    }

    @Test
    fun aParallelScheduleAndAForwardScopeChangeNothing() {
        // Large enough to pass the threshold for splitting the work.
        fun large() = GatedDeltaNet<FP32, Float>(32, 4, 12, 32, headOrder = DeltaNetHeadOrder.TILED).also { layer ->
            layer.params.forEachIndexed { p, param ->
                val shape = param.value.shape
                val sign = if (param.name.endsWith("decay")) -1f else 1f
                param.value = ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { sign * (0.05f + 0.04f * kotlin.math.sin(it * 0.37f + p)) })
            }
        }
        fun outputs(ctx: ExecutionContext, between: () -> Unit = {}): List<Float> {
            val layer = large()
            return listOf(40, 1, 1, 20).flatMapIndexed { call, n ->
                between()
                layer.forward(ctx.fromFloatArray(Shape(n, 32), FP32::class, FloatArray(n * 32) { kotlin.math.cos(it * 0.11f + call) }), ctx)
                    .data.copyToFloatArray().toList()
            }
        }
        val expected = outputs(CpuExecutionContext(schedule = Schedule.Sequential))
        assertEquals(expected, outputs(CpuExecutionContext(schedule = CoroutineSchedule(parallelism = 4))))
        val base = CpuExecutionContext(schedule = Schedule.Sequential)
        val scope = ForwardScope(1 shl 16, base.traceSink)
        assertEquals(expected, outputs(ScopedExecutionContext(base, scope)) { scope.reset() })
    }

    @Test
    fun theStateHasAFixedSizeAndResets() {
        val case = Ts201Case.load("delta_net_grouped_heads")
        val layer = layer(case, DeltaNetHeadOrder.GROUPED, false)
        val first = run(layer, case, listOf(64))
        assertEquals(6 * 8 * 8, layer.state.memory.size)
        assertEquals(3 * (2 * 2 + 6) * 8, layer.state.convHistory.size)
        layer.state.reset()
        assertContentEquals(first, run(layer, case, listOf(64)))
    }
}
