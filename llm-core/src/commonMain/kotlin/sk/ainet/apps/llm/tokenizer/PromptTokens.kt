package sk.ainet.apps.llm.tokenizer

import sk.ainet.apps.llm.Tokenizer

/**
 * The ids of a raw [prompt] with the BOS token in front, unless the model has none, the prompt
 * starts with it already, or the GGUF [fields] say `add_bos_token = false`.
 */
public fun Tokenizer.encodeWithBos(prompt: String, fields: Map<String, Any?>): IntArray {
    val ids = encode(prompt)
    val add = bosTokenId >= 0 && fields["tokenizer.ggml.add_bos_token"] != false && ids.firstOrNull() != bosTokenId
    return if (add) intArrayOf(bosTokenId) + ids else ids
}
