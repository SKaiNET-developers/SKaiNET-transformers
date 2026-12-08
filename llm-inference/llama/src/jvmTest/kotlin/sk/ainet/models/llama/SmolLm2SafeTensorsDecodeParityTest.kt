package sk.ainet.models.llama

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.runBlocking
import sk.ainet.apps.llm.OptimizedLLMMode
import sk.ainet.apps.llm.OptimizedLLMRuntime
import sk.ainet.apps.llm.generateUntilStop
import sk.ainet.apps.llm.tokenizer.TokenizerFactory
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.lang.types.FP32

/**
 * Greedy decode of a Hugging Face Llama checkpoint loaded from safetensors, against
 * **Hugging Face transformers** on the same files (transformers#483).
 *
 * The oracle tokens below come from `AutoModelForCausalLM.generate(do_sample=False)` in FP32
 * (transformers 4.46.3, torch 2.4.1, CPU) on `HuggingFaceTB/SmolLM2-135M-Instruct` at revision
 * `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
 *
 * Model-gated: runs when `SMOLLM2_135M_DIR`, or the SKaiNET model cache
 * (`~/.cache/skainet/models/HuggingFaceTB_SmolLM2-135M-Instruct`), holds `config.json`,
 * `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`; skips quietly otherwise.
 */
class SmolLm2SafeTensorsDecodeParityTest {

    private val dir: File? = (System.getenv("SMOLLM2_135M_DIR")
        ?: (System.getProperty("user.home") + "/.cache/skainet/models/HuggingFaceTB_SmolLM2-135M-Instruct"))
        .let(::File).takeIf { File(it, "model.safetensors").isFile }

    private fun greedy(prompt: String, maxTokens: Int): List<Int> {
        val d = checkNotNull(dir)
        val configJson = File(d, "config.json").readText()
        // No overrides: rope_theta (100 000 here) and the RoPE pairing both come from config.json.
        val metadata = LlamaConfigParser.parse(configJson)
        val ctx = ParityEnv.context()
        val model = runBlocking {
            LlamaNetworkLoader.fromSafeTensors(
                metadata = metadata,
                randomAccessProvider = { JvmRandomAccessSource.open(File(d, "model.safetensors").path) },
                tiedEmbeddings = LlamaConfigParser.isTiedEmbeddings(configJson),
            ).withKVCacheKind(ParityEnv.kvCacheKind).load<FP32, Float>(ctx)
        }
        val runtime = OptimizedLLMRuntime(model, ctx, OptimizedLLMMode.DIRECT, FP32::class, bos = metadata.bosTokenId)
        val tokenizer = TokenizerFactory.fromTokenizerJsonString(
            File(d, "tokenizer.json").readText(),
            File(d, "tokenizer_config.json").readText(),
        )
        val out = mutableListOf<Int>()
        runtime.generateUntilStop(
            tokenizer.encode(prompt), maxTokens = maxTokens, eosTokenIds = setOf(EOS), temperature = 0f,
            onToken = { out += it },
        )
        println("PARITY smollm2 ${ParityEnv.describe()} -> ${tokenizer.decode(out.toIntArray())}")
        return out
    }

    private fun skipped(): Boolean {
        if (dir != null) return false
        println("PARITY skipped: SmolLM2-135M-Instruct checkpoint not found")
        return true
    }

    @Test
    fun chatAnswerMatchesHuggingFace() {
        if (skipped()) return
        // "The capital of France is Paris." — the pre-fix decode stopped after "France".
        assertEquals(listOf(504, 3575, 282, 4649, 314, 7042, 30), greedy(CHAT, maxTokens = 24).filter { it != EOS })
    }

    @Test
    fun countingContinuationMatchesHuggingFace() {
        if (skipped()) return
        // " 10 11 1" — the positions canary; the pre-fix decode gave " 1 1 1 1".
        assertEquals(listOf(216, 33, 32, 216, 33, 33, 216, 33), greedy("1 2 3 4 5 6 7 8 9", maxTokens = 8))
    }

    @Test
    fun longPromptMatchesHuggingFace() {
        if (skipped()) return
        // 210 prompt tokens; the pre-fix decode degenerated on prompts of this length.
        assertEquals(
            listOf(17911, 473, 216, 35, 42, 378, 18284, 20427, 1217, 1777, 22675, 314, 253, 32639, 1642, 29),
            greedy(LONG_CHAT, maxTokens = 16),
        )
    }

    private companion object {
        const val EOS = 2

        const val SYSTEM = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"

        const val CHAT = SYSTEM +
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"

        const val LONG_CHAT = SYSTEM +
            "<|im_start|>user\nUse the passages to answer the question.\n\n" +
            "Passage 1: Virtual threads are lightweight threads that reduce the effort of writing, maintaining, " +
            "and debugging high-throughput concurrent applications. They were introduced as a preview feature " +
            "in JDK 19 and became a final feature in JDK 21 with JEP 444.\n\n" +
            "Passage 2: Structured concurrency treats groups of related tasks running in different threads as a " +
            "single unit of work, which streamlines error handling and cancellation and improves reliability.\n\n" +
            "Passage 3: The garbage collector called ZGC is a scalable low-latency collector. Generational ZGC " +
            "was added in JDK 21 with JEP 439 and keeps separate generations for young and old objects.\n\n" +
            "Question: Which JEP made virtual threads a final feature, and in which JDK release?<|im_end|>\n" +
            "<|im_start|>assistant\n"
    }
}
