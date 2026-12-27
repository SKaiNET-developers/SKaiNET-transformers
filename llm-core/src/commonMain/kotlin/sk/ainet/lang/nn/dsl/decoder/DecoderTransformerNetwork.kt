package sk.ainet.lang.nn.dsl.decoder

import sk.ainet.apps.llm.HybridTransformerBlock
import sk.ainet.lang.nn.DefinitionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.NeuralNetworkDslImpl
import sk.ainet.lang.nn.dsl.StageImpl
import sk.ainet.lang.nn.dsl.embedding
import sk.ainet.lang.nn.dsl.multiHeadAttention
import sk.ainet.lang.nn.dsl.residual
import sk.ainet.lang.nn.dsl.rmsNorm
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.bitNetFFN
import sk.ainet.lang.nn.dsl.swiGluFFN
import sk.ainet.lang.nn.transformer.RoPEMode
import sk.ainet.lang.nn.transformer.VoidDense
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.DTypePolicy

/**
 * Architecture-neutral decoder-only transformer body builder.
 *
 * Architecture: `Embedding → N × (RMSNorm → MHA(RoPE, KVCache, [QK-norm]) →
 * Residual → RMSNorm → SwiGLU FFN → Residual) → RMSNorm → output Dense`.
 *
 * Each model's `xNetwork(metadata)` function should call this with that
 * model's specific knobs. Per-model `*NetworkDef.kt` files are expected to
 * be thin (≤ 10 lines) — all composition happens here.
 *
 * Currently FFN is hardcoded to SwiGLU (Llama / Qwen / Mistral / Gemma all
 * use it). When a model with a different FFN variant lands, add an
 * `ffnKind` parameter rather than copying this builder.
 *
 * @param metadata model shape (dim, heads, layers, vocab, …)
 * @param ropeBase RoPE rotary frequency base. Llama: 10_000, Qwen3: 1_000_000.
 * @param eps RMSNorm epsilon. Typically 1e-5 (Llama) or 1e-6 (Qwen3).
 * @param qkNorm whether to apply per-head RMSNorm to Q and K post-projection.
 *   Qwen3: true. Llama / Mistral: false.
 * @param qkNormUnitOffset whether the QK-norm uses unit-offset weights
 *   (Gemma-style). Defaults to false.
 * @param ropeMode pairing convention for RoPE rotation. [RoPEMode.INTERLEAVED]
 *   (`(buf[2i], buf[2i+1])`, llama.cpp NORM mode 0) is the LLaMA / Mistral /
 *   Gemma default. [RoPEMode.SPLIT_HALF] (`(buf[i], buf[i+ropeDim/2])`,
 *   llama.cpp NEOX mode 2) is what Qwen 2/3, Phi, Falcon, StableLM,
 *   Starcoder2 store in GGUF. Mirrors `RopeType.forArchitecture()` in
 *   [sk.ainet.apps.llm.RopeUtils] — picking the wrong mode produces
 *   subtly-wrong logits per token (correct-by-accident at very small
 *   contexts; compounds across positions).
 * @param maxInferenceLen sequence length used to size the KV cache and RoPE
 *   tables. Capped at min(metadata.contextLength, 4096) by default.
 * @param dtypePolicy declarative dtype constraint for this block. Currently a
 *   forward-compat parameter — the DSL accepts the value at this boundary but
 *   does not yet propagate it into the underlying `DagBuilder.op(..., dtypePolicy = …)`
 *   slot that SKaiNET 0.25.0 introduced. Set to a non-`Any` policy to express
 *   intent now; full per-op resolution lands when [HybridTransformerBlock]'s
 *   compile step is taught to consume per-module dtype metadata. Default
 *   [DTypePolicy.Any] preserves the current adaptive behaviour.
 */
/**
 * Which FFN variant a decoder block uses — the `ffnKind` parameter this builder's KDoc
 * promised for the first non-SwiGLU model. BitNet b1.58 is that model.
 */
public enum class DecoderFfnKind {
    /** `down(silu(gate(x)) * up(x))` — Llama / Qwen / Mistral / Gemma. */
    SWIGLU,

    /** `down(subNorm(relu(gate(x))² * up(x)))` — BitNet b1.58 (squared ReLU + `ffn_sub_norm`). */
    RELU2_SUBLN,
}

public inline fun <reified T : DType, V> decoderTransformerNetwork(
    metadata: DecoderModelMetadata,
    ropeBase: Float = metadata.ropeFreqBase,
    eps: Float = metadata.rmsNormEps,
    qkNorm: Boolean = false,
    qkNormUnitOffset: Boolean = false,
    /** Q/K/V/O projection biases — real tensors in Qwen2/Qwen2.5 GGUFs (absent in LLaMA/Qwen3). */
    attnBias: Boolean = false,
    ropeMode: RoPEMode = RoPEMode.INTERLEAVED,
    maxInferenceLen: Int = minOf(metadata.contextLength, 4096),
    ffnKind: DecoderFfnKind = DecoderFfnKind.SWIGLU,
    /** BitNet-style `attn_sub_norm` between the attention output and o_proj. */
    attnSubNorm: Boolean = false,
    @Suppress("UNUSED_PARAMETER") dtypePolicy: DTypePolicy = DTypePolicy.Any,
    /** Which KV cache each layer gets; [DecoderKVCacheKind.POSITIONAL] lets attention read it in place (SKEEP-005). */
    kvCacheKind: DecoderKVCacheKind = DecoderKVCacheKind.APPEND,
): Module<T, V> = decoderTransformerNetwork(
    metadata = metadata,
    headDim = metadata.ropeDimensionCount ?: (metadata.embeddingLength / metadata.headCount),
    ropeBase = ropeBase,
    eps = eps,
    qkNorm = qkNorm,
    qkNormUnitOffset = qkNormUnitOffset,
    attnBias = attnBias,
    ropeMode = ropeMode,
    maxInferenceLen = maxInferenceLen,
    ffnKind = ffnKind,
    attnSubNorm = attnSubNorm,
    dtypePolicy = dtypePolicy,
    kvCacheKind = kvCacheKind,
)

/** What a decoder layer uses to mix tokens. */
public enum class DecoderLayerKind {
    ATTENTION,

    /** A recurrent layer that carries a fixed-size state instead of a KV cache. */
    LINEAR_ATTENTION,
}

/**
 * [decoderTransformerNetwork] for models with an explicit head size, gated attention or more than
 * one kind of layer (Qwen 3.5). The other parameters mean the same as in the overload without
 * [headDim].
 *
 * @param headDim size of one attention head, whatever part of it RoPE rotates
 * @param partialRotaryFactor part of the head that RoPE rotates
 * @param attnOutputGate scale the attention output by a sigmoid gate from `q_proj`
 * @param layerKinds the kind of every layer; `null` means attention everywhere
 * @param linearAttention adds the token mixer of a [DecoderLayerKind.LINEAR_ATTENTION] layer, given
 *   the layer's index; norm, residual and FFN around it come from this builder
 */
public inline fun <reified T : DType, V> decoderTransformerNetwork(
    metadata: DecoderModelMetadata,
    headDim: Int,
    ropeBase: Float = metadata.ropeFreqBase,
    eps: Float = metadata.rmsNormEps,
    qkNorm: Boolean = false,
    qkNormUnitOffset: Boolean = false,
    /** Q/K/V/O projection biases — real tensors in Qwen2/Qwen2.5 GGUFs (absent in LLaMA/Qwen3). */
    attnBias: Boolean = false,
    ropeMode: RoPEMode = RoPEMode.INTERLEAVED,
    maxInferenceLen: Int = minOf(metadata.contextLength, 4096),
    ffnKind: DecoderFfnKind = DecoderFfnKind.SWIGLU,
    /** BitNet-style `attn_sub_norm` between the attention output and o_proj. */
    attnSubNorm: Boolean = false,
    @Suppress("UNUSED_PARAMETER") dtypePolicy: DTypePolicy = DTypePolicy.Any,
    /** Which KV cache each layer gets; [DecoderKVCacheKind.POSITIONAL] lets attention read it in place (SKEEP-005). */
    kvCacheKind: DecoderKVCacheKind = DecoderKVCacheKind.APPEND,
    partialRotaryFactor: Float = 1.0f,
    attnOutputGate: Boolean = false,
    layerKinds: List<DecoderLayerKind>? = null,
    noinline linearAttention: (StageImpl<T, V>.(layer: Int) -> Unit)? = null,
): Module<T, V> {
    val dim = metadata.embeddingLength
    val nHeads = metadata.headCount
    val nKVHeads = metadata.kvHeadCount
    val nLayers = metadata.blockCount
    val ffnDim = metadata.feedForwardLength
    val seqLen = maxInferenceLen
    val vocabSize = metadata.vocabSize

    require(layerKinds == null || layerKinds.size == nLayers) {
        "decoderTransformerNetwork: ${layerKinds?.size} layer kinds for $nLayers layers"
    }
    require(linearAttention != null || layerKinds == null || DecoderLayerKind.LINEAR_ATTENTION !in layerKinds) {
        "decoderTransformerNetwork: a LINEAR_ATTENTION layer needs the linearAttention builder"
    }

    return sequential<T, V> {
        val dslImpl = this as NeuralNetworkDslImpl<T, V>
        dslImpl.embedding(vocabSize, dim, id = "token_embd")

        val nnCtx = DefinitionContext()
        for (layer in 0 until nLayers) {
            val stage = StageImpl<T, V>(nnCtx, "blk.$layer", T::class)
            stage.rmsNorm(dim, eps, id = "attn_norm")
            when (layerKinds?.get(layer) ?: DecoderLayerKind.ATTENTION) {
                DecoderLayerKind.LINEAR_ATTENTION -> linearAttention!!.invoke(stage, layer)
                DecoderLayerKind.ATTENTION -> {
                    stage.multiHeadAttention(
                        dim = dim,
                        nHeads = nHeads,
                        nKVHeads = nKVHeads,
                        causal = true,
                        qkNorm = qkNorm,
                        qkNormUnitOffset = qkNormUnitOffset,
                        qkNormEps = eps,
                        bias = attnBias,
                        attnSubNorm = attnSubNorm,
                        attnSubNormEps = eps,
                        id = "attn",
                    ) {
                        rope(headDim, seqLen, mode = ropeMode, base = ropeBase, partialRotaryFactor = partialRotaryFactor)
                        if (attnOutputGate) outputGate()
                        when (kvCacheKind) {
                            DecoderKVCacheKind.APPEND -> kvCache(seqLen, nKVHeads, headDim)
                            DecoderKVCacheKind.POSITIONAL -> positionalKvCache(seqLen, nKVHeads, headDim)
                        }
                    }
                }
            }
            stage.residual()

            stage.rmsNorm(dim, eps, id = "ffn_norm")
            when (ffnKind) {
                DecoderFfnKind.SWIGLU -> stage.swiGluFFN(dim, ffnDim, id = "ffn")
                DecoderFfnKind.RELU2_SUBLN -> stage.bitNetFFN(dim, ffnDim, subNormEps = eps, id = "ffn")
            }
            stage.residual()

            dslImpl.modules += HybridTransformerBlock(stage.modules.toList(), name = "blk.$layer")
        }

        dslImpl.rmsNorm(dim, eps, id = "output_norm")
        // VoidDense placeholder — avoids allocating a [vocabSize, dim] zero
        // tensor before WeightMapper binds the real `output.weight`.
        dslImpl.modules += VoidDense<T, V>("output", vocabSize, dim)
    }
}
