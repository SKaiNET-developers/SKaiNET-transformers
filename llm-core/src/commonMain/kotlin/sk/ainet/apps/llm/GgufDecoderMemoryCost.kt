package sk.ainet.apps.llm

import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.io.gguf.getInt
import sk.ainet.lang.nn.transformer.DecoderMemoryCost

/**
 * The memory cost of a decoder whose layers all own a full-length KV cache, read from the GGUF
 * header (`<arch>.block_count`, `<arch>.attention.head_count`, …), or `null` when the header
 * lacks the keys.
 *
 * This is the layout `decoderTransformerNetwork` builds (Llama, Qwen, Mistral, BitNet, Apertus).
 * A family with sliding-window or shared caches supplies its own cost model.
 */
public fun StreamingGGUFReader.decoderMemoryCost(
    prefillChunk: Int = DecoderMemoryCost.DEFAULT_PREFILL_CHUNK,
): DecoderMemoryCost? {
    val arch = fields["general.architecture"] as? String ?: return null
    val layers = fields.getInt("$arch.block_count") ?: return null
    val embeddingLength = fields.getInt("$arch.embedding_length") ?: return null
    val heads = fields.getInt("$arch.attention.head_count") ?: return null
    val kvHeads = fields.getInt("$arch.attention.head_count_kv") ?: heads
    val headDim = fields.getInt("$arch.attention.key_length") ?: (embeddingLength / heads)
    val vocabSize = fields.getInt("$arch.vocab_size")
        ?: (fields["tokenizer.ggml.tokens"] as? List<*>)?.size
        ?: tensors.firstOrNull { it.name == "token_embd.weight" }?.shape?.lastOrNull()?.toInt()
        ?: 0
    return DecoderMemoryCost.uniform(
        layers = layers,
        heads = heads,
        kvHeads = kvHeads,
        headDim = headDim,
        embeddingLength = embeddingLength,
        feedForwardLength = fields.getInt("$arch.feed_forward_length") ?: (4 * embeddingLength),
        vocabSize = vocabSize,
        prefillChunk = prefillChunk,
    )
}
