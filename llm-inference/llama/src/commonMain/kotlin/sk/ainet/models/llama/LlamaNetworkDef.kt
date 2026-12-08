package sk.ainet.models.llama

import sk.ainet.lang.nn.dsl.decoder.GgufDecoderMetadata

import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.decoder.decoderTransformerNetwork
import sk.ainet.lang.types.DType

/**
 * Llama architecture defined via the network DSL.
 *
 * Thin caller of the shared [decoderTransformerNetwork] builder with
 * Llama-specific knobs:
 * - RoPE base from `metadata.ropeFreqBase` (typically 10_000)
 * - RoPE pairing from `metadata.ropeMode`: interleaved for a GGUF, split-half for a
 *   Hugging Face checkpoint, whose Q/K rows llama.cpp reorders on conversion (#483)
 * - RMSNorm eps from `metadata.rmsNormEps` (typically 1e-5)
 * - No QK-norm (Llama has no `attn_q_norm` / `attn_k_norm` weights)
 * - SwiGLU FFN
 *
 * Architecture: `Embedding → N × (RMSNorm → MHA(RoPE, KVCache) → Residual →
 * RMSNorm → SwiGLU FFN → Residual) → RMSNorm → Dense`.
 */
public inline fun <reified T : DType, V> llamaNetwork(
    metadata: GgufDecoderMetadata,
    maxInferenceLen: Int = minOf(metadata.contextLength, 4096),
    kvCacheKind: sk.ainet.lang.nn.dsl.decoder.DecoderKVCacheKind = sk.ainet.lang.nn.dsl.decoder.DecoderKVCacheKind.APPEND,
    ropeMode: sk.ainet.lang.nn.transformer.RoPEMode =
        metadata.ropeMode ?: sk.ainet.lang.nn.transformer.RoPEMode.INTERLEAVED,
): Module<T, V> = decoderTransformerNetwork<T, V>(
    metadata = metadata,
    qkNorm = false,
    ropeMode = ropeMode,
    maxInferenceLen = maxInferenceLen,
    kvCacheKind = kvCacheKind,
)
