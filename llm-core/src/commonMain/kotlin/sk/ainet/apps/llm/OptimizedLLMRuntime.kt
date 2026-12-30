package sk.ainet.apps.llm

import kotlin.random.Random
import kotlin.reflect.KClass
import sk.ainet.context.ExecutionContext
import sk.ainet.io.weights.MappingConfig
import sk.ainet.io.weights.WeightMapper
import sk.ainet.io.weights.WeightNameResolver
import sk.ainet.io.weights.WeightTensor
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.graph.recording
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.Sequential
import sk.ainet.lang.nn.transformer.LayerState
import sk.ainet.lang.nn.transformer.LayerStateSnapshot
import sk.ainet.lang.nn.transformer.evaluateResidentState
import sk.ainet.lang.nn.transformer.RecurrentState
import sk.ainet.lang.nn.transformer.VoidDense
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.DataTensor
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.types.DType

/**
 * A saved [OptimizedLLMRuntime] state; see [OptimizedLLMRuntime.snapshot].
 *
 * A layer state that lives in the backend's own storage keeps its copy there until [close];
 * for the other kinds [close] does nothing. A closed snapshot cannot be restored.
 */
public class RuntimeSnapshot internal constructor(
    public val position: Int,
    internal val layers: List<LayerStateSnapshot>,
) : AutoCloseable {
    override fun close() {
        for (layer in layers) (layer as? AutoCloseable)?.close()
    }
}

/**
 * Unified, optimized LLM runtime that replaces per-architecture runtimes
 * (`LlamaRuntime`, `BertRuntime`, `ApertusRuntime`).
 *
 * The runtime supports two execution modes from the same `network {}` definition:
 *
 * 1. **Direct mode** (development/debugging): The `Module<T,V>` tree executes forward
 *    passes directly. No compilation step needed.
 *
 * 2. **Optimized mode** (production): The module is traced into a DAG, optimization
 *    passes (transpose elimination, weight dedup, RMSNorm/SwiGLU/QKV fusion, DCE) are
 *    applied, and the resulting graph is executed with fused kernels.
 *
 * Adding a new model family (Gemma, Qwen, etc.) requires only:
 * - A `network {}` function (e.g., `gemmaNetwork(config)`)
 * - A config parser
 * No hand-coded runtime, custom weight loader, or custom tensor names.
 *
 * @param T The data type for model weights (FP32, FP16, Q8_0, etc.)
 * @param model The `Module<T, V>` tree built from a `network {}` definition
 * @param ctx Execution context providing tensor operations
 * @param mode Execution mode: [OptimizedLLMMode.DIRECT] or [OptimizedLLMMode.OPTIMIZED]
 * @param dtype KClass for the DType (needed to create tensors)
 * @param bos Beginning-of-sequence token ID that [generate] puts in front of a prompt; negative for a model without one
 * @param random Random generator for sampling
 */
public class OptimizedLLMRuntime<T : DType>(
    private val model: Module<T, Float>,
    private val ctx: ExecutionContext,
    private val mode: OptimizedLLMMode = OptimizedLLMMode.DIRECT,
    private val dtype: KClass<T>,
    public val bos: Int = 1,
    private val random: Random = Random.Default,
    /**
     * Slab size (floats) for the per-step [sk.ainet.lang.memory.ForwardScope]
     * on the DIRECT path (#343). Steady-state decode bump-allocates its
     * activations from this slab and recycles them every step — zero new
     * heap bytes per token once warm. A step that outgrows the slab
     * overflows to tracked heap storage (freed at the step boundary and
     * counted in `ForwardScope.overflowBytes`), so undersizing is a
     * performance report, never an error. `0` disables the scope entirely.
     */
    private val forwardSlabFloats: Int = DEFAULT_FORWARD_SLAB_FLOATS,
) : InferenceRuntime<T> {

    public companion object {
        /**
         * 8M floats (32 MB): comfortably holds a decode step of every model
         * this repo ships (activations scale with embedding/FFN width plus
         * one vocab-sized logits row) and a 256-token prefill chunk of the
         * small ones; larger prefill chunks overflow gracefully.
         */
        public const val DEFAULT_FORWARD_SLAB_FLOATS: Int = 8 * 1024 * 1024
    }

    public val dim: Int get() = modelDim
    public val vocabSize: Int get() = modelVocabSize
    public val seqLen: Int get() = modelSeqLen
    public val nLayers: Int get() = modelNLayers

    /** Current position in the sequence (incremented on each forward call). */
    public var position: Int = 0
        private set

    // Extracted from the model's module tree structure
    private val modelDim: Int
    private val modelVocabSize: Int
    private val modelSeqLen: Int
    private val modelNLayers: Int

    // Optimized graph (only populated in OPTIMIZED mode after compile())
    private var optimizedGraph: ComputeGraph? = null
    private var graphExecutor: ComputeGraphExecutor? = null
    // Maps graph input node IDs to weight tensors for execution-time resolution
    private var weightTensorMap: Map<String, Tensor<T, Float>> = emptyMap()
    // The graph node ID that receives the dynamic token input (vs static weights)
    private var inputNodeId: String? = null

    init {
        val info = extractModelInfo(model)
        modelDim = info.dim
        modelVocabSize = info.vocabSize
        modelSeqLen = info.seqLen
        modelNLayers = info.nLayers
        if (mode == OptimizedLLMMode.OPTIMIZED) requireTraceableState() else ChunkMatmulKernel.install()
    }

    // ---- Forward scope (#343): per-step activation slab on the DIRECT path ----

    private var stepScope: sk.ainet.lang.memory.ForwardScope? = null

    private var stepScopeCtx: ExecutionContext? = null

    /**
     * The scope's counters (`peakFloats`, `overflowBytes`, `steps`) for
     * plan-vs-actual checks and tests; `null` until the first DIRECT
     * forward, or when the scope is disabled / the mode never uses it.
     */
    public val forwardScopeMetrics: sk.ainet.lang.memory.ForwardScope? get() = stepScope

    /**
     * The context a DIRECT forward step runs in. First call arms the scope;
     * every later call `reset()`s it — invalidating the PREVIOUS step's
     * activations, including its logits tensor. The reset sits at the entry
     * of the next forward, which for every generation loop is strictly
     * after `sampleFromLogits` consumed those logits; a caller holding a
     * logits tensor across forwards fails loudly (`StorageClosedException`),
     * never silently. KV-cache state is untouched: the cache copies into
     * its own model-lifetime rings, and only step-scoped views die here.
     */
    private fun stepCtx(): ExecutionContext {
        if (mode != OptimizedLLMMode.DIRECT || forwardSlabFloats <= 0) return ctx
        val scope = stepScope
        if (scope != null) {
            scope.reset()
            return stepScopeCtx!!
        }
        val s = sk.ainet.lang.memory.ForwardScope(forwardSlabFloats, ctx.traceSink)
        stepScope = s
        return sk.ainet.context.ScopedExecutionContext(ctx, s).also { stepScopeCtx = it }
    }

    /**
     * After a step on the module tree: a backend that defers work runs the cache writes of the
     * step here, so a step whose result nobody reads does not hang on the step before it. For
     * caches that keep their history in the backend; with the others there is nothing to do.
     */
    private fun endStep(stepCtx: ExecutionContext) {
        model.evaluateResidentState(stepCtx)
    }

    // ---- InferenceRuntime implementation ----

    /**
     * Single-token forward pass.
     *
     * In DIRECT mode, runs the module tree's forward pass.
     * In OPTIMIZED mode, runs the compiled graph with fused kernels.
     */
    override fun forward(tokenId: Int): Tensor<T, Float> {
        require(position < seqLen) { "Context length exceeded: pos=$position seqLen=$seqLen" }

        val logits = when (mode) {
            OptimizedLLMMode.DIRECT, OptimizedLLMMode.HYBRID -> {
                // HYBRID uses the same model.forward() path as DIRECT, but
                // HybridTransformerBlock instances internally dispatch to
                // compiled subgraphs for compute-heavy operations.
                // DIRECT runs inside the per-step forward scope (#343):
                // stepCtx() recycles the previous step's activations first.
                val input = createTokenTensor(tokenId)
                val stepCtx = stepCtx()
                model.forward(input, stepCtx).also { endStep(stepCtx) }
            }
            OptimizedLLMMode.OPTIMIZED -> {
                executeOptimized(tokenId)
            }
        }

        position++
        return logits
    }

    /**
     * Single-token forward that stops **before the model's final module** — the lm_head
     * projection — returning the last-position hidden state (`[1, dim]`) instead of logits
     * (transformers#358).
     *
     * This is the pre-lm_head hook a candidate-based decode needs: score the vocabulary
     * outside the module tree (e.g. `BitNetTwoStageDecode` over a `BITNET_PLANES` head) and
     * hand `sampleFromCandidates` a candidate list, never materializing full-vocab logits.
     * It is equally useful for prompt ingestion, where logits are discarded anyway — skipping
     * the head saves a full-vocab projection per prefill position.
     *
     * State semantics are identical to [forward]: the KV cache and [position] advance exactly
     * as they would on a full step — only the final, stateless projection is skipped. The top
     * module executes its children in order ([sk.ainet.lang.nn.topology.MLP] semantics), so
     * this runs `modules.dropLast(1)` inside the same per-step forward scope; like a logits
     * tensor, the returned hidden state is only valid until the next forward begins.
     *
     * Module-tree path only (DIRECT / HYBRID): OPTIMIZED mode compiles the whole graph,
     * head included — there is no partial execution to offer there.
     */
    public fun forwardHidden(tokenId: Int): Tensor<T, Float> {
        require(position < seqLen) { "Context length exceeded: pos=$position seqLen=$seqLen" }
        require(mode != OptimizedLLMMode.OPTIMIZED) {
            "forwardHidden runs the module tree; OPTIMIZED mode executes the compiled full graph"
        }
        val trunk = model.modules
        require(trunk.size >= 2) {
            "forwardHidden needs a top-level module pipeline ending in the lm_head; " +
                "got ${trunk.size} child module(s)"
        }
        var hidden = createTokenTensor(tokenId)
        val stepCtx = stepCtx()
        for (i in 0 until trunk.size - 1) {
            hidden = trunk[i].forward(hidden, stepCtx)
        }
        endStep(stepCtx)
        position++
        return hidden
    }

    /**
     * Single batched forward over [tokenIds]. Builds an `[N]`-shaped input
     * tensor, feeds it through the model in one shot, and returns the
     * logits at the LAST position only — shape `[vocab]`, same contract as
     * [forward]. Equivalent in semantics to calling [forward] once per
     * token and keeping only the final logits, but ~5–10× faster on
     * long-prompt prefill because the graph dispatch and per-layer setup
     * happen once instead of N times.
     *
     * Diagnostic note: a numerical match between batched prefill output
     * and the equivalent autoregressive sequence at the LAST position is
     * the tightest test of whether the autoregressive prefill path has
     * any step-to-step accumulation drift. (See `position_collapse_bug.md`.)
     *
     * Only supported in DIRECT / HYBRID modes — the OPTIMIZED graph is
     * compiled for a fixed input shape `[1]` and would need re-tracing
     * for `[N]`. In OPTIMIZED mode this falls back to the default loop
     * over [forward] (still correct, just no speedup).
     */
    override fun forwardBatched(tokenIds: IntArray): Tensor<T, Float> {
        require(tokenIds.isNotEmpty()) { "forwardBatched: tokenIds must not be empty" }
        require(position + tokenIds.size <= seqLen) {
            "Context length exceeded: pos=$position newLen=${tokenIds.size} seqLen=$seqLen"
        }
        if (mode == OptimizedLLMMode.OPTIMIZED) {
            // Compiled graph is shape-[1]; fall through to interface default.
            return super.forwardBatched(tokenIds)
        }
        val shape = Shape(intArrayOf(tokenIds.size))
        val data = DenseFloatArrayTensorData<T>(shape, FloatArray(tokenIds.size) { tokenIds[it].toFloat() })
        val input: Tensor<T, Float> = DataTensor(data = data, dtype = dtype)
        val fctx = stepCtx()
        // Only the last row's logits are returned, so a network that ends in a plain projection
        // runs it on that row alone: N rows of a large vocabulary cost more than several layers.
        val n = tokenIds.size
        val head = model.modules.lastOrNull() as? VoidDense<T, Float>
        val lastRow = if (model is Sequential && head != null) {
            var hidden: Tensor<T, Float> = input
            for (module in model.modules.dropLast(1)) hidden = module.forward(hidden, fctx)
            head.forward(fctx.ops.narrow(hidden, 0, n - 1, 1), fctx)
        } else {
            fctx.ops.narrow(model.forward(input, fctx), 0, n - 1, 1)
        }
        endStep(fctx)
        position += n
        return lastRow
    }

    /** Reset to initial state (clear KV caches, rewind position to 0, recycle the step slab). */
    override fun reset() {
        resetModuleState(model)
        position = 0
        stepScope?.reset()
    }

    /**
     * Everything needed to continue from this point later: [position] and the state of every
     * layer. Take it between forward calls, for example after a shared prompt prefix.
     *
     * @throws UnsupportedOperationException in OPTIMIZED mode, or when a layer's state cannot be copied
     */
    public fun snapshot(): RuntimeSnapshot {
        requireModuleState("snapshot")
        return RuntimeSnapshot(position, layerStates().map { it.snapshot() })
    }

    /** Continue from [snapshot], taken from this runtime or from one over the same architecture. */
    public fun restore(snapshot: RuntimeSnapshot) {
        requireModuleState("restore")
        val states = layerStates()
        require(states.size == snapshot.layers.size) {
            "restore: the snapshot has ${snapshot.layers.size} layer states, the model has ${states.size}"
        }
        require(snapshot.position <= seqLen) { "restore: snapshot position ${snapshot.position} exceeds seqLen=$seqLen" }
        states.forEachIndexed { i, state -> state.restore(snapshot.layers[i]) }
        position = snapshot.position
    }

    private fun requireModuleState(what: String) {
        if (mode == OptimizedLLMMode.OPTIMIZED) {
            throw UnsupportedOperationException("$what: OPTIMIZED mode runs a compiled graph, which keeps no layer state")
        }
    }

    // ---- Convenience generation ----

    /**
     * Auto-regressive generation loop.
     *
     * Delegates to the standalone [generate] extension on [InferenceRuntime].
     */
    public fun generate(
        prompt: IntArray,
        steps: Int,
        temperature: Float,
        onToken: (Int) -> Unit
    ) {
        (this as InferenceRuntime<T>).generate(
            prompt = prompt,
            steps = steps,
            temperature = temperature,
            bosToken = bos,
            random = random,
            onToken = onToken
        )
    }

    // ---- Compilation / Optimization ----

    /**
     * Test each optimization pass individually and report which ones introduce divergence.
     * Returns a list of (passName, maxDiff) pairs for diagnostic purposes.
     */
    public fun compileDiagnostic(dummyTokenId: Int = bos): List<Pair<String, Float>> {
        // First get the DIRECT reference
        requireTraceableState()
        val directInput = createTokenTensor(dummyTokenId)
        val directLogits = model.forward(directInput, ctx).data.copyToFloatArray()
        // Reset state after DIRECT forward
        resetModuleState(model)

        val results = mutableListOf<Pair<String, Float>>()
        for ((name, pipeline) in getLLMOptimizationPassesForDebug()) {
            // Re-trace for each pass (tracing mutates model state)
            resetModuleState(model)
            compileWith(dummyTokenId, pipeline)
            val optimizedLogits = executeOptimized(dummyTokenId).data.copyToFloatArray()
            var maxDiff = 0f
            for (i in directLogits.indices) {
                val d = kotlin.math.abs(directLogits[i] - optimizedLogits[i])
                if (d > maxDiff) maxDiff = d
            }
            results.add(name to maxDiff)
            // Reset for next iteration
            position = 0
        }
        // Leave runtime in uncompiled state
        optimizedGraph = null
        graphExecutor = null
        weightTensorMap = emptyMap()
        inputNodeId = null
        position = 0
        resetModuleState(model)
        return results
    }

    /**
     * Compile the model for optimized execution.
     *
     * Creates a tracing [RecordingExecutionContext], runs a forward pass through the
     * module tree to capture the computation graph, applies the LLM optimization pipeline,
     * and prepares a [ComputeGraphExecutor] for subsequent forward passes.
     *
     * @param dummyTokenId A token ID to use for the tracing forward pass
     * @return Diagnostics from the optimization passes
     */
    public fun compile(dummyTokenId: Int = bos): List<String> {
        return if (mode == OptimizedLLMMode.HYBRID) {
            compileHybrid()
        } else {
            compileWith(dummyTokenId, getLLMOptimizationPipeline())
        }
    }

    /**
     * Compile all [HybridTransformerBlock] instances in the module tree.
     * Each block compiles its own per-layer subgraphs (attn_compute, ffn_compute).
     */
    private fun compileHybrid(): List<String> {
        val diagnostics = mutableListOf<String>()
        val pipeline = getLLMOptimizationPipeline()
        val blocks = findHybridBlocks(model)
        diagnostics.add("Found ${blocks.size} HybridTransformerBlock(s)")
        for (block in blocks) {
            diagnostics.addAll(block.compile(ctx, dtype, pipeline))
        }
        return diagnostics
    }

    private fun findHybridBlocks(module: Module<*, *>): List<HybridTransformerBlock<T, Float>> {
        val result = mutableListOf<HybridTransformerBlock<T, Float>>()
        val queue = mutableListOf<Module<*, *>>(module)
        var i = 0
        while (i < queue.size) {
            val m = queue[i++]
            @Suppress("UNCHECKED_CAST")
            if (m is HybridTransformerBlock<*, *>) {
                result.add(m as HybridTransformerBlock<T, Float>)
            }
            queue.addAll(m.modules)
        }
        return result
    }

    @PublishedApi
    internal fun compileWith(
        dummyTokenId: Int = bos,
        pipeline: sk.ainet.compile.opt.GraphOptimizationPipeline
    ): List<String> {
        requireTraceableState()
        val diagnostics = mutableListOf<String>()

        // 1. Create a tape-recording context that traces operations with
        //    full tensor reference tracking (needed to wire edges correctly)
        val tapingCtx = ctx.recording()

        // 2. Record the forward pass
        tapingCtx.startRecording()
        val input = createTokenTensor(dummyTokenId)
        model.forward(input, tapingCtx)
        val tape = tapingCtx.stopRecording()

        // 3. Convert tape to ComputeGraph.
        //    We save the session for weight resolution at execution time, then
        //    clear it before graph conversion to avoid embedding weight float arrays
        //    (which would OOM for large models). External inputs become lightweight
        //    placeholder nodes instead.
        val tapeObj = tape as? DefaultExecutionTape
            ?: error("Expected DefaultExecutionTape but got ${tape?.let { it::class.simpleName }}")

        // Keep the original session for graph building (needed for correct edge wiring
        // of ops with List<Tensor> params like concat). Use embedConstants=false to avoid
        // OOM from embedding weight float arrays into graph nodes.
        val tracingSession = tapeObj.session

        val rawGraph = tapeObj.toComputeGraph(
            synthesizeExternalInputs = true,
            inputTensorIds = emptySet(),
            embedConstants = false
        )

        diagnostics.add("Traced graph: ${rawGraph.nodes.size} nodes, ${rawGraph.edges.size} edges")

        // 4. Validate the raw traced graph before optimization
        try {
            rawGraph.getTopologicalOrder()
        } catch (e: IllegalStateException) {
            diagnostics.add("WARNING: Raw traced graph has cycles — skipping optimization passes")
            optimizedGraph = rawGraph
            graphExecutor = ComputeGraphExecutor(rawGraph, ctx.ops)
            val (wMap, inNodeId) = buildWeightTensorMap(tracingSession, rawGraph, input)
            weightTensorMap = wMap
            inputNodeId = inNodeId
            diagnostics.add("Input node: $inNodeId, weight map: ${wMap.size} entries")
            return diagnostics
        }

        // 5. Apply the LLM optimization pipeline
        val result = pipeline.optimize(rawGraph)
        optimizedGraph = result.graph
        diagnostics.addAll(result.passResults.flatMap { it.diagnostics })
        val optimizedGraphForExec = result.graph

        // 6. Create executor for the optimized graph
        graphExecutor = ComputeGraphExecutor(optimizedGraphForExec, ctx.ops)

        // 7. Build the weight tensor map for execution-time resolution
        val (wMap, inNodeId) = buildWeightTensorMap(tracingSession, optimizedGraphForExec, input)
        weightTensorMap = wMap
        inputNodeId = inNodeId
        diagnostics.add("Input node: $inNodeId, weight map: ${wMap.size} entries")

        return diagnostics
    }

    /**
     * Alternative compilation path that skips optimization passes.
     *
     * Traces the forward pass into a ComputeGraph but only applies the graph
     * executor without any optimization. Useful for debugging when optimization
     * passes cause issues.
     *
     * @param dummyTokenId A token ID to use for the tracing forward pass
     * @return Diagnostics
     */
    public fun compileUnoptimized(dummyTokenId: Int = bos): List<String> {
        requireTraceableState()
        val diagnostics = mutableListOf<String>()

        val tapingCtx = ctx.recording()
        tapingCtx.startRecording()
        val input = createTokenTensor(dummyTokenId)
        model.forward(input, tapingCtx)
        val tape = tapingCtx.stopRecording()

        val tapeObj = tape as? DefaultExecutionTape
            ?: error("Expected DefaultExecutionTape but got ${tape?.let { it::class.simpleName }}")

        val tracingSession = tapeObj.session

        val rawGraph = tapeObj.toComputeGraph(
            synthesizeExternalInputs = true,
            inputTensorIds = emptySet(),
            embedConstants = false
        )

        diagnostics.add("Traced graph (unoptimized): ${rawGraph.nodes.size} nodes, ${rawGraph.edges.size} edges")

        optimizedGraph = rawGraph
        graphExecutor = ComputeGraphExecutor(rawGraph, ctx.ops)
        val (wMap, inNodeId) = buildWeightTensorMap(tracingSession, rawGraph, input)
        weightTensorMap = wMap
        inputNodeId = inNodeId
        diagnostics.add("Input node: $inNodeId, weight map: ${wMap.size} entries")

        return diagnostics
    }

    @Suppress("UNCHECKED_CAST")
    private fun executeOptimized(tokenId: Int): Tensor<T, Float> {
        val executor = graphExecutor
            ?: error("Model not compiled. Call compile() before using OPTIMIZED mode.")
        val nodeId = inputNodeId
            ?: error("Input node ID not resolved during compilation. Graph may be missing the token input.")

        val input = createTokenTensor(tokenId)

        // Build input map: token input (at its exact node ID) + all weight tensors
        val inputMap = mutableMapOf<String, Tensor<DType, Float>>()
        inputMap[nodeId] = input as Tensor<DType, Float>
        for ((wNodeId, tensor) in weightTensorMap) {
            inputMap[wNodeId] = tensor as Tensor<DType, Float>
        }

        val results = executor.execute(inputMap)

        // The last output is the logits tensor
        return results.values.lastOrNull() as? Tensor<T, Float>
            ?: error("Graph execution produced no outputs")
    }

    // ---- Weight Loading ----

    /**
     * Load weights from model file tensors using a name resolver.
     *
     * This is the Module-based path (works for both DIRECT and pre-compile OPTIMIZED mode).
     */
    public fun loadWeights(
        tensors: List<WeightTensor<T, Float>>,
        resolver: WeightNameResolver
    ): WeightMapper.MappingResult {
        return WeightMapper.applyWeights(
            model, tensors,
            MappingConfig(
                usePathBasedMatching = true,
                fallbackToShapeMatching = true,
                nameResolver = resolver
            )
        )
    }

    // ---- Internals ----

    /**
     * Build a map from graph input node IDs to actual weight tensors.
     *
     * During compilation, unresolved tensor refs become input placeholder nodes.
     * This method resolves those placeholders back to the actual weight tensors
     * from the tracing session, so they can be provided at execution time.
     *
     * The [tracingInputTensor] (the token tensor used during tracing) is excluded
     * from the weight map and its node ID is returned separately so that
     * [executeOptimized] can feed the dynamic token input to the correct node.
     *
     * @return Pair of (weightMap, inputNodeId) where inputNodeId is the graph node
     *   that should receive the dynamic token input at execution time.
     */
    @Suppress("UNCHECKED_CAST")
    private fun buildWeightTensorMap(
        session: sk.ainet.lang.trace.TraceSession,
        graph: ComputeGraph,
        tracingInputTensor: Tensor<T, Float>
    ): Pair<Map<String, Tensor<T, Float>>, String?> {
        val result = mutableMapOf<String, Tensor<T, Float>>()
        var detectedInputNodeId: String? = null

        // Count input/weight nodes vs total for diagnostics
        val inputWeightNodes = graph.nodes.filter {
            it.operationName in setOf("input", "weight", "parameter", "constant")
        }

        for (node in inputWeightNodes) {
            val outputSpec = node.outputs.firstOrNull() ?: continue
            val tensorId = outputSpec.name
            val tensor = session.resolve(tensorId)
            // Identify the token input node: it has a small shape (typically [1] for a
            // single token ID) while weight tensors are much larger. The embedding module
            // converts the FP32 token tensor to Int32 internally, so we can't match by
            // object identity with the original input — we match by shape instead.
            val resolvedShape = tensor?.shape?.dimensions
            if (resolvedShape != null && resolvedShape.contentEquals(tracingInputTensor.shape.dimensions)
                && (tensor?.volume ?: 0) <= 1) {
                detectedInputNodeId = node.id
                continue // Don't add the dynamic input to the static weight map
            }
            @Suppress("UNCHECKED_CAST")
            val typedTensor = tensor as? Tensor<T, Float> ?: continue
            result[node.id] = typedTensor
        }
        return result to detectedInputNodeId
    }

    private fun createTokenTensor(tokenId: Int): Tensor<T, Float> {
        val shape = Shape(intArrayOf(1))
        val data = DenseFloatArrayTensorData<T>(shape, floatArrayOf(tokenId.toFloat()))
        return DataTensor(data = data, dtype = dtype)
    }

    private fun resetModuleState(module: Module<*, *>) {
        for (child in module.modules) {
            resetModuleState(child)
        }
        if (module is LayerState) {
            module.reset()
        }
    }

    /** Every layer state in module order. */
    private fun layerStates(): List<LayerState> {
        val found = mutableListOf<LayerState>()
        fun visit(module: Module<*, *>) {
            if (module is LayerState) found += module
            module.modules.forEach(::visit)
        }
        visit(model)
        return found
    }

    /** A traced graph holds one step and drops what the layers carry over, which breaks a recurrent layer. */
    private fun requireTraceableState() {
        require(layerStates().none { it is RecurrentState<*, *> }) {
            "This model has recurrent layers, whose state a compiled graph would lose. Use DIRECT or HYBRID mode."
        }
    }

    private fun extractModelInfo(module: Module<*, *>): ModelInfo {
        var dim = 0
        var vocabSize = 0
        var seqLen = 4096
        var nLayers = 0

        val modules = mutableListOf<Module<*, *>>()
        modules.add(module)
        var i = 0
        while (i < modules.size) {
            val m = modules[i++]

            if (m is sk.ainet.lang.nn.layers.EmbeddingAdapter<*, *>) {
                if (vocabSize == 0) {
                    vocabSize = m.numEmbeddings
                    dim = m.embeddingDim
                }
            } else if (m is sk.ainet.lang.nn.transformer.KVCache<*, *>) {
                seqLen = m.maxSeqLen
            }

            modules.addAll(m.modules)
        }

        for (m in module.modules) {
            val name = m.name ?: ""
            if (name.startsWith("blk.") || name.contains("layer")) {
                nLayers++
            }
        }

        return ModelInfo(dim, vocabSize, seqLen, nLayers)
    }
}
