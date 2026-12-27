package sk.ainet.apps.llm

internal actual fun chunkActivations(activation: FloatArray, at: Int, tokens: Int, inputs: Int): ChunkActivations? =
    arrayChunkActivations(activation, at, tokens, inputs)
