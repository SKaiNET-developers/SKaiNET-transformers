# SKaiNET-transformers

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENCE)
[![Maven Central](https://img.shields.io/maven-central/v/sk.ainet.transformers/skainet-transformers-agent.svg)](https://central.sonatype.com/artifact/sk.ainet.transformers/skainet-transformers-agent)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/SKaiNET-developers/SKaiNET-transformers)

Tranformers based LLM application layer on top of the [SKaiNET](https://github.com/SKaiNET-developers/SKaiNET) engine. Provides model-specific inference, agentic chat with tool calling, and a unified CLI for transformer-based models, all in Kotlin Multiplatform.

> [!WARNING]
> **Project status — early / experimental.**
> This repository is an **initial version**. Nothing here is stable, and there is
> **no support or status guarantee for any feature, model, or API**. Model
> coverage and the runtime APIs are work in progress and may not work for a given
> model or model version. Tool calling is verified per family by model-gated
> smoke tests (see the [tool-calling table](#tool-calling-native-vs-generic-support)),
> but outside those families the `GENERIC` fallback can still fail to trigger or
> parse even on a model that generates plain text correctly. The capabilities
> described below are **goals, not promises**. Treat everything as a preview and
> expect things to break.

## Start in 5 minutes

SKaiNET Transformers is Kotlin Multiplatform. The fastest way to verify it on
your machine is the unified `skainet-cli`:

1. Get a local **GGUF** model file (e.g. a small quantized TinyLlama or Qwen).
2. Run the CLI, pointing it at the model.
3. Confirm the prompt returns a generated answer.

```bash
./gradlew :llm-apps:skainet-cli:run \
  --args="-m /absolute/path/to/model.gguf 'The capital of France is'"
```

Expected result: the CLI auto-detects the model architecture, loads the model,
and streams a generated answer. See the
[getting-started tutorial](docs/modules/ROOT/pages/tutorials/getting-started.adoc)
for model setup notes.

Working in Java? SKaiNET Transformers ships first-class Java support — see the
[`kllama-java-sample`](llm-apps/kllama-java-sample/README.md) starter and the
[Java getting-started guide](docs/modules/ROOT/pages/tutorials/getting-started-java.adoc).

Use the version shown in this README as the source of truth for first-run snippets.

## Key features

> The list below describes the project's **intended** scope. Maturity varies
> widely per item and many paths are unverified — see the project-status note above.

- **Multi-model support.** Llama / Mistral, Qwen 2 / 2.5 / 3, Gemma 3 / 4, Apertus (Swiss AI) and BitNet b1.58 are each **verified token-for-token against a reference implementation** (mainline llama.cpp; bitnet.cpp + the HF BF16 reference for BitNet) by model-gated golden-token parity tests on the DSL path the CLIs ship. BERT (vs sentence-transformers) and T5/GTR (real-weights round-trip) are verified on the embedding side. Voxtral is the remaining unverified family — see the status table below.
- **Native CPU performance.** Auto-discovers SKaiNET's priority-100 FFM (Foreign Function & Memory) native kernel provider when present (4–6× faster Q4_K matmul, 1.5–1.8× faster FP32 SGEMM vs the priority-50 Panama Vector path; Linux x86_64 / macOS ARM64 / Windows x86_64 in the published JAR — no manual setup). On **Android**, the runtime facades ship the engine's JNI NEON backend the same way — native kernels out of the box, ~6.4× measured on SmolLM2-135M Q8_0 (see the [supported-targets matrix](#supported-targets)).
- **Tool calling.** Each model family ships its own chat template and tool-call parser as a `ToolCallingSupport` provider (Llama 3, Qwen 2.5 / 3, Gemma 2 / 3 / 4, FunctionGemma, Apertus, SmolLM2, ChatML/Hermes), auto-selected from model metadata by `ToolCallingSupportResolver`, with a Java surface (`KLlamaJava`, `JavaTools.definition`, `JavaAgentLoop`). The NATIVE providers are **verified end-to-end on real checkpoints** by model-gated smoke tests that run a full agent round-trip (prompt → parsed tool call → tool execution → final answer): Qwen3-0.6B / 1.7B Q8_0 (`QwenToolCallSmokeTest`), Gemma 4 E2B Q4_K_M (`Gemma4E2BToolCallSmokeTest`), FunctionGemma 270M (`FunctionGemmaOfficialGgufTest`), SmolLM2-1.7B (`SmolLM2ToolCallSmokeTest`); last re-run against engine 0.57.0 on 2026-10-09. Only the `GENERIC` fallback for unknown families is best-effort — see [native vs. generic support](#tool-calling-native-vs-generic-support). Zero-shot tool-call *quality* is still the model's: on an 8-utterance set Qwen2.5-0.5B lands 4–5/8 with its faithful template, so pick a checkpoint that was trained for tools.
- **Parallel attention heads (unreleased, SKaiNET SKEEP-005).** `MultiHeadAttention` spreads heads over all cores through the engine's `Schedule` on the execution context — bit-identical to the sequential path — and reads K/V in place from the positional cache (`withKVCacheKind(POSITIONAL)`), instead of copying the prefix per token. No DSL change; see the *Parallel Attention — Getting Started* tutorial.
- **GGUF + SafeTensors loading.** Streaming reader for any model size; `NATIVE_OPTIMIZED` quant policy keeps weights in their packed SIMD-friendly form.
- **Kotlin Multiplatform.** JVM, Android, Kotlin/Native (Linux x64/ARM64, macOS ARM64, iOS arm64/sim arm64), JS, Wasm targets — see the [supported targets matrix](#supported-targets) for exactly which module publishes which target.

For the experimental dense LFM2 CPU model, verified local checkpoint loading, and fixed-shape StableHLO export, see [`llm-inference:lfm2`](llm-inference/lfm2/README.md). The checkpoint-specific text facade is documented in [`llm-runtime:klfm2`](llm-runtime/klfm2/README.md).

## Roadmap

### Architecture goal

SKaiNET Transformers follows the SKaiNET engine's core path: **a transformer model
is defined once in the Kotlin DSL, captured as a tape or DAG, and then either
compiled to native code or executed eagerly — without rewriting it.**

1. **Define** the model with the decoder DSL (`llamaNetwork()`, `apertusNetwork()`, …).
2. **Capture** it as a *tape* (traced execution) or a *DAG* (explicit graph).
3. **Run** it one of two ways:
   - **Compile** — lower the graph to MLIR / StableHLO and compile to **native** code.
   - **Eager** — execute directly on a backend. On the **JVM this is the primary, go-to path.**

```mermaid
flowchart LR
    DSL["Transformer model — Kotlin DSL"] --> Graph["Tape / DAG"]
    Graph --> HLO["MLIR / StableHLO"]
    Graph --> Eager["Eager backend (JVM, …)"]
    HLO --> Native["Native code"]
```

The **eager JVM path** is the primary way every model family runs today. The
StableHLO / native path is shared with the engine and wired for the first
families: FunctionGemma exports a compiled edge build (0.35.0), and the BERT
encoder traces to an optimized ComputeGraph and lowers to StableHLO (0.36.0);
full generative-model coverage is still in progress.

### Where each architecture fits

Honest status — see the project-status note at the top of this README.

| Architecture | State |
|---|---|
| **Llama / Mistral** | Verified: `LlamaGoldenTokenParityTest` asserts **full greedy text equality against mainline llama.cpp** on Llama-3.2-1B-Instruct Q8_0, on the DSL path the CLIs ship; smoke rows exercise the same path. |
| **Qwen 2 / 2.5 / 3** | Verified: `QwenGoldenTokenParityTest` asserts **full greedy text equality against mainline llama.cpp** for both family variants — Qwen2.5-0.5B-Instruct Q8_0 (attention projection biases) and Qwen3-1.7B Q8_0 (QK-norm); smoke rows for both. |
| **Qwen 3.5 / 3.6** | Text generation for the dense models (gated attention + Gated DeltaNet), GGUF in the CLIs and `KLlamaJava`, sharded SafeTensors through the loader. `Qwen35GoldenTokenParityTest` asserts **greedy text equality against mainline llama.cpp** on Qwen3.5-0.8B Q8_0; Qwen3.6-27B Q4_K_M was compared by hand (three prompts, 64 tokens). No images, no mixture-of-experts variant. Both layer kinds export to StableHLO (`GatedDeltaNet.forwardWithState` carries the state); no whole checkpoint has been exported yet. |
| **Gemma 3 / 4** | Verified: `Gemma4ChatGoldenTokenTest` asserts golden-token parity against llama.cpp on Gemma-4 E2B GGUF; gemma3 (FunctionGemma) and gemma4 checkpoints run the same DSL lane (`gemmaNetwork()`), GGUF and SafeTensors. **Gemma 2 has no supported path** (the CLI refuses it loudly). |
| **Gemma 3n** | Verified: `Gemma3nGoldenTokenParityTest` asserts **full greedy text equality against mainline llama.cpp** on gemma-3n-E2B-it Q4_K_M — the DSL lane (`gemma3nNetwork()`: AltUp × 4 streams, Laurel, activation sparsity, PLE, shared KV) with packed/MAPPED loading. Exports StableHLO for the IREE mobile path (`exportGemma3n`); see `docs/…/explanation/gemma3n.adoc`. |
| **Apertus** | Verified: `ApertusGoldenTokenParityTest` asserts **full greedy text equality against mainline llama.cpp** on Apertus-8B-Instruct Q4_K_S — QK-norm, xIELU per-layer activations and the ungated FFN exercised end-to-end. |
| **BitNet b1.58** | Packed I2_S path end-to-end on the eager JVM path: 2-bit ternary weights (0.25 B/weight), fused `BITNET_PLANES` lm_head, two-stage candidate decode. Greedy decode verified **token-for-token against bitnet.cpp and the HF BF16 reference** on 2B4T; model-gated parity + smoke tests. See `docs/modules/ROOT/pages/explanation/bitnet.adoc`. |
| **BERT** | Sentence embeddings on the DSL path (`bertNetwork()` + `BertEncoderRuntime`, eager or traced/fused) — verified against sentence-transformers on MongoDB/mdbr-leaf. One-call `BertEmbeddingModel.fromHuggingFace(...)` with built-in Hub download; MEAN or CLS pooling and retrieval prefixes cover LEAF, BGE and E5-style models. No text generation, no tool calling. |
| **T5 / GTR** | Encoder-decoder runtime (hand-coded, batch 1, no KV cache) + `GtrEmbedder`, powering the **vec2text** embedding-inversion pipeline, with greedy and beam-search decoding — verified with a real-weights gtr-base round-trip test. |
| **Voxtral** | TTS / voice; architecture code only — no runtime facade or CLI yet. |
| **Laya** | Typed decisions, not text: `LayaDecisionAdapter` answers `choice` / `score` / `boolean probability` questions about a state through the shared `sk.ainet.decisions` API, abstaining under the caller's policy. ModernBERT-family encoder (mmBERT-base `multilingual`, ModernBERT-large `typed-decisions`) + decision head, FP32 or Q8_0 at load, common loader on every target; verified against the reference fixtures (sequences, tokenizer corpus, predictions within 5e-5). Expert heads fine-tuned on the frozen encoder load on their own (`LayaExpertLoader`) and a prompted router picks one per request (`LayaMixtureAgent`, `LayaMixtureDecisionAdapter`), verified against the published layaMOE evaluation. See `docs/…/reference/typed-decisions.adoc`. |

### Near term

- Make the **eager JVM path reliable per family** before extending scope
  (tool calling is covered for the NATIVE families; a Llama 3 real-checkpoint
  smoke test is still missing).
- Verify each generative architecture end-to-end with smoke tests.
- Wire the **StableHLO / native compilation path** for full transformer models.
  As of 0.28.1 a full gemma3 graph exports to StableHLO and `iree-compile`s to a
  `vmfb` (`GemmaMlirDumpTest`); next is running the compiled module and extending
  the same path to the other families.

## Current release

The current release is **0.72.0**, against **SKaiNET 1.0.0-beta02**: a KV cache can keep its history in the backend's own storage. `ResidentKVCache` asks the backend for tensors that live between forward steps (the engine's `ResidentTensorOps`), writes each step into them and hands attention a part of them, so a backend that keeps its tensors elsewhere reads nothing back per layer and step. `Module.useResidentKVCaches()` swaps it into a loaded model, `OptimizedLLMRuntime` evaluates the pending writes once per step, and the cache can be saved and restored without leaving the backend. On the CPU backends the default caches stay the default. Ten tokenizer files have pinned Hugging Face reference encodings under `tests/tokenizer-goldens`. A consumer has to use `sk.ainet` 1.0.0-beta02.

It builds on **0.71.0**, against **SKaiNET 1.0.0-beta01**: Qwen 3.5 and the dense Qwen 3.6 models generate text, from 0.8B to 27B, with their chat template and tool calls, and their layers can be exported to StableHLO. A backend that keeps its tensors in its own storage can take over eager self-attention, the KV caches and the interleaved RoPE of a loaded model (`attentionPath`, `BackendAttentionOps`, `Module.replaceKVCaches`). On Android, `IreeModuleRunner.runAll` runs a compiled module with several tensors in and out. Prompts are read in chunks of 64 tokens, and GGUF files over 2 GB are memory-mapped on the JVM. That engine is a beta, and the 0.x line is kept although the engine is at 1.0 (see the changelog).

It builds on **0.70.0**, against **SKaiNET 0.70.0**: the library moves to engine 0.70.0, which names its execution contexts by role and removes the operations from the tensor. A caller has to rename the contexts it creates (`DirectCpuExecutionContext` is `CpuExecutionContext`, `DefaultNeuralNetworkExecutionContext` is `DefinitionContext`, a tracing context is `RecordingExecutionContext.symbolic()`), and `EmbeddingTransform.project` takes the context. A Gemma module exported with this version takes its RMS-norm weights as `[N]` arguments and needs parameters exported with this version.

It builds on **0.69.0**, against **SKaiNET 0.69.0**: the library moves to engine 0.69.0 and Kotlin 2.5.0, and the exported modules keep their `i32` token output although the engine's `argMax` now returns `Int64` (#586). Nothing else in this library's own code changed. A Kotlin/Native consumer needs a Kotlin compiler of version 2.5.0 or later.

It builds on **0.67.0**, against **SKaiNET 0.67.0**: a Hugging Face Llama checkpoint loaded from safetensors decodes correctly (the loader used the GGUF RoPE pairing on Hugging Face weight rows; SmolLM2-135M-Instruct now matches Hugging Face transformers token for token, and `LlamaConfigParser` reads `rope_theta`, `rms_norm_eps` and the BOS / EOS ids), `PositionalKVCache` has a ring mode that Gemma and Gemma 3n use for their sliding-window layers (Gemma 4 E2B KV buffers go from 144 MiB to 60 MiB), `TurboQuantKVCache` stores K and V compressed, `DecoderMemoryCost` gives the engine's memory planner the real allocation, model families carry their own weight name maps, `skainet-transformers-inference-bert` is published for `iosArm64` and `iosSimulatorArm64` (not yet run on a simulator or a device), and Voxtral uses its backbone RoPE base of 1,000,000 and rounds acoustic codes like Mistral's reference. 0.66.0, against SKaiNET 0.66.0: GGUF-BERT checkpoints load into `BertEncoderRuntime` (`BertGgufNameResolver` accepts both LayerNorm naming conventions of published llama.cpp conversions), the Whisper encoder takes any batch and trains on one under a gradient tape, Whisper computes GELU in the exact form it was trained with, and the streaming Moonshine runtime no longer cuts speech after a pause from the final transcript. The library follows the engine's single storage model: the export harnesses read external parameters through `ConstantSource`. There was no 0.65 release of this library. 0.64.2 gave LFM2 a decode step for an NPU, one fixed-capacity single-token graph with Q8_0 / Q4_0 weights kept packed; `Lfm2DecodeStepExportCli` writes it from a verified checkpoint, and LFM2.5-350M compiled with Torq 2.3.0 is one NPU dispatch on an SL2610 at 533 ms per step, with the same top-1 as FP32. 0.64.1 was a packaging fix: Maven Central refused 0.64.0 (the `skainet-transformers-inference-lfm2` POM lacked dependency versions), so 0.64.0 was never published and its content ships here. `DecodeStepExport` (`llm-core`) traces one single-token step of any KV-cache decoder with a static past and keeps Q8_0 / Q4_0 weights packed for the engine's block-quant matmul fusion, so FunctionGemma 270M's decode step compiles to one dispatch on the Torq NPU of an SL2610 (162 ms per step, same top-1 as the f32 reference); the with-past types (`RopeCosSin`, `ChunkContext`, `KvStepOutput`) are shared by Gemma and the generic KV decoder in `sk.ainet.lang.nn.dsl.decoder`. LFM2 arrives as `llm-inference:lfm2` (dense hybrid short-conv + GQA model, verified checkpoint loading, fixed-shape StableHLO export) and the `llm-runtime:klfm2` chat frontend. 0.63.3 let the streaming Moonshine runtime hand the decoder to an external native library too (`ext:<library.so>|<model dir>` as the prefill path), so with 0.63.2's external encoder the whole model can run on an accelerator outside IREE while the runtime keeps the streaming loop, greedy decoding and its guards. 0.63.2 handed the encoder side to an external library (`ext:` as the encoder path) while the decoder stays on the IREE device. 0.63.1 gave the streaming Moonshine runtime an incremental frontend (an optional `frontend_step.vmfb` takes most of the frontend out of the end-of-utterance flush, transcripts unchanged) and `IreeModuleRunner` runs one compiled IREE module on Android. 0.63.0 brought expert heads and routing for Laya — a decision head fine-tuned on top of the frozen encoder (`expert.safetensors` + `expert.json`) loads on its own with `LayaExpertLoader`, any number of heads share one encoder pass per question (`LayaDecisionModel.logitsFrom`), `LayaRouterSpec` + `LayaMixtureAgent` route a request by asking the base head what kind of text it is, and `LayaMixtureDecisionAdapter` puts the mixture behind the typed decision contract; verified against the published layaMOE evaluation. The ModernBERT-large `laya-typed-decisions` checkpoint loads (`position_embedding_type: absolute`). The whisper StableHLO export ships as `WhisperExportCli`. Engine 0.62.0 brings the JVM ↔ Kotlin/Wasm parity: every kernel on the wasm tier, resident activations, fused attention / norms / softmax, browser IO parity. The Laya Q8_0 lane on the desktop JVM with the native provider needs engine 0.62.1 (SKaiNET #1436).

It builds on **0.62.2**, against **SKaiNET 0.61.0**: a transformers-only fix, the Android runtime's streaming Moonshine libraries are rebuilt with the utterance-start fix (#500; 0.62.0 and 0.62.1 packed the old build, which garbles transcripts on device). It builds on **0.62.1**, a transformers-only fix on 0.62.0, whose JVM `LayaModelLoader.load(directory, …)` had become an extension function that existing callers did not import; it is a member again (`@JvmOverloads`, so Java callers keep the 0.61 signature).

It builds on **0.62.0**, against **SKaiNET 0.61.0**:

**Laya on the packed Q8_0 lane.** SKaiNET 0.61.0 (SKEEP-007, the browser lane) brings quantize-at-load for the SafeTensors and GGUF loaders, a SIMD128 kernel sidecar for browser builds and the packed-weight dispatch order. The Laya loader is common code over a `RandomAccessSource`, so the JVM, Android and browser builds share one loader, and `LayaWeightForms.q8_0For` quantizes the encoder and head projections and the 256k × 768 token table to Q8_0 at load — about a quarter of the FP32 bytes, served by the packed kernels on every tier. The lane is gated on decision quality: every `predict.json` choice agrees with FP32 and no value shifts by more than 0.05 (measured 0.035, 5/5 choices). FP32 parity stays the contract of the reference lane.

It builds on **0.61.0**, against **SKaiNET 0.60.0**:

**Padded batches for the encoders.** SKaiNET 0.60.0 gives `scaledDotProductAttention` key lengths, a window and a right context carried as op metadata (`maskKind`), with a `skainet.sdpa` composite for targets that have a fused attention kernel. BERT-class encoders and the Laya decision models run the sequences of one request as right-padded batches (#490): `BertEncoderRuntime.encodeBatch` / `encodePadded`, `LayaDecisionModel.logitsBatch`, the Laya adapter with `batchSupport = true`. One attention node per layer takes the batch's lengths instead of a dense mask, so the compiled path gets the lengths as a graph input. The multilingual predict fixtures reproduce through the batched path (55 values, max |diff| 4.99e-5) and batched and single logits agree within 1.9e-6. On the eager FP32 CPU path a batch saves about 10 % per question at best; the gain is for the compiled lane and accelerators. The SKEEP-006 legacy tokenizer surface stays at WARNING in 0.61; the schedule moves by one more minor (ERROR in 0.62, gone in 0.63).

It builds on **0.60.0**, against **SKaiNET 0.59.0**:

**Exact GELU from the engine.** SKaiNET 0.59.0 makes `erf` a first-class op and gives `gelu` an `approximate` flag that travels as op metadata through the graph executor, the backward rule and the StableHLO export. Laya's decision models now run their exact GELU through `gelu(approximate = false)` instead of a host-side loop per FFN per layer, and the multilingual predict fixtures still reproduce (55 values, max |diff| 4.99e-5). The SKEEP-006 legacy tokenizer surface stays at WARNING in 0.60; the schedule moves by one more minor (ERROR in 0.61, gone in 0.62).

It builds on **0.59.0**, against **SKaiNET 0.58.0**:

**Typed decisions, not text.** Three new modules bring decision models to the JVM path. `skainet-transformers-decisions-api` (`sk.ainet.decisions`, no engine dependency) is the contract: a `DecisionRequest` carries a state and up to 64 questions of three primitives — `choice` (one option out of a list), `score` (an ordinal scale), `boolean probability` — and every question ends in `Accepted`, `Abstained(reason, candidate)` or `Failed(error)`, never a silent guess; the caller owns the `AcceptancePolicy`. `skainet-transformers-decisions-runtime` validates a request against the adapter's capabilities and applies the policy. `skainet-transformers-inference-laya` is the first adapter: the Laya multilingual checkpoint (mmBERT-base encoder, decision head, Apache 2.0, Convai Innovations) on the FP32 CPU path with exact GELU, verified against the fixtures shipped with the checkpoint (26/26 packed sequences, a 40-text tokenizer corpus, predictions within 5e-5). The Kotlin DSL — `decisionSchema { }` declares questions, policy and model once and stamps out a request per state; `decisionRequest { }`, `acceptancePolicy { }`; `choice(id)` / `score(id)` / `boolean(id)` readback — follows the NN and data pipeline DSLs. Eager FP32 is seconds per decision on a laptop; the compiled and quantized lanes, batching across questions (#490) and an exact GELU op in the engine (SKaiNET#1342) are the open items. `HuggingFaceBPETokenizer` is removed; the remaining SKEEP-006 deprecations stay at WARNING and leave in 0.61.

It builds on **0.58.0**, in lock-step with **SKaiNET 0.58.0**:

**Tokenization is the engine's job (SKEEP-006).** `sk.ainet.apps.llm.Tokenizer` is a sub-interface of the
engine's `sk.ainet.frontend.text.Tokenizer`, and `TokenizerFactory` resolves every format through the
engine's input front ends: byte-level BPE, Metaspace BPE, SentencePiece, Unigram, WordPiece and Tekken, from
a GGUF or a Hugging Face directory (`fromCheckpoint(view)`), with `tokenizer_config.json` read on the
SafeTensors paths. Token ids on the former legacy paths change to the reference ids, exact against
Hugging Face `tokenizers` on the engine's goldens. **Families are descriptors**: `TransformersFamilies`
(Llama, Qwen, Gemma, Apertus, BitNet, BERT, Voxtral, Whisper, Moonshine, T5) replaces the `ModelFamily`
enum and `ModelRegistry.detect`; `GGUFModelInfo.identity` exposes the engine's model identity. The
transformers-side tokenizer classes (`GGUFTokenizer` and its strategies, `HuggingFaceBPETokenizer`, bert's
`HuggingFaceTokenizer`, `TekkenTokenizerAdapter`) are deprecated at WARNING and leave in 0.60. The three
`tokenizer.json` parity fixes of #471 (array-form merges, Metaspace `prepend_scheme`, the full byte-level
table) are in, contributed by [@Sehul07](https://github.com/Sehul07). Java sources compile unchanged;
Java binaries built against 0.57 must be recompiled.

Before that, **0.57.1** gave the streaming Moonshine partial decode a real-time budget, and on
**0.57.0**:

**Qwen on the compiled IREE KV path.** `QwenExportHarness` / `QwenExportCli` trace Qwen2 and Qwen3
checkpoints to the three graphs of the `qwen-kv-v1` contract (catalog-prefix prefill, one-call chunk,
dynamic-cache decode step), `IreeKvSession` runs grouped-query models, and `Qwen25ChatTemplate` renders
Qwen2.5's official tool-calling template. Qwen3-0.6B compiles for Vulkan and arm32 and reproduces
llama.cpp's greedy tokens exactly on host IREE; it has not been run on a device yet, and Qwen2.5 export
waits on an engine fix for attention bias. **The Moonshine v2 stream** caps its final re-decode at the
model card's length budget, so short commands finish sooner.

**Engine 0.57.0 and Kotlin 2.4.20.** The engine fixes the StableHLO export of an explicit attention mask
under grouped-query attention and onto a dynamic key length, the shape of a chunked-prefill graph over a
KV cache. **The FunctionGemma export contract now carries the embedding geometry** (`vocabSize`,
`nHeads`, `hiddenSize`, `slidingWindow`) into `manifest.json`, read from the checkpoint, so a fine-tune
with added special tokens exports and runs without its new tokens silently collapsing to token 0.

It builds on **0.56.2**, which released `IreeMoonshineStream`, the streaming Moonshine v2 runtime on the
device; **0.56.1**, which released `MoonshineV2ExportCli` (a Hugging Face snapshot in, the five
StableHLO graphs and two host-side tables out, no Python, nothing to configure per language or size), and
**0.56.0**, which put the two version lines back in lock-step with **SKaiNET 0.56.0** (the engine skipped
0.55.0 to realign them).

**Grouped-query attention without head expansion, and the compiled leg of SKEEP-005.** The engine's
`scaledDotProductAttention` is grouped-query native, so `MultiHeadAttention` and
`HybridTransformerBlock` hand it K/V with their own head count: `repeatKVHeads` is gone from tapes,
traced graphs and StableHLO exports, which now batch attention over the head groups. The SmolLM2
and FunctionGemma export harnesses stamp the structural schedule (`parallel_dims = [batch, heads]`,
never a core count) into the module; OPTIMIZED mode runs the compiled JVM graph under the caller's
schedule, bit-identical sequential vs. parallel; and on Android the IREE runtime takes its core
count at run time (`IreeRedecodeSession(taskTopologyGroupCount)`, `SKAINET_TASK_GROUPS`).

It builds on **0.55.0**, a transformers-only release against SKaiNET 0.54.0.

**A new `asr-domain` module, and `BackendProvider` learns capabilities/options.** Generic ASR
task types (`Transcription`, `DecodingOptions`, `FeatureFrames`, ...) move up from the downstream
ASR cartridge ecosystem, where they lived only because that's where the original `whisper-cli`
extraction happened to put them — both the Whisper and Moonshine cartridge families depend on
these, so keeping them in one family's repo made the other structurally dependent on it for
generic plumbing. `BackendProvider` gains a `capabilities: BackendCapabilities` property and a
defaulted `createContext(options: BackendOptions = BackendOptions())` (was parameterless) —
source-compatible with every existing implementer. Downstream's own execution-backend registry
seam is *not* duplicated as a second module here; it's unified into this existing
`BackendProvider`/`BackendRegistry` instead, since both already did the same job. (#432)

It builds on **0.54.1**, which made attention heads run in parallel and stopped positional K/V
caches from copying the whole prefix per layer per token.

**Attention heads run in parallel.** `MultiHeadAttention` is the first consumer of the engine's
SKEEP-005 `Schedule`: heads (or GQA groups) map onto cores via `AttentionSchedulePolicy`
(`Sequential` / `PerHead` / `PerKVGroup` / `Auto`), bit-identical to the sequential path.
`KVCache.updateInPlace` returns copy-free `KVBufferView`s for positional caches instead of copying
the whole prefix per layer per token, and `DecoderKVCacheKind.POSITIONAL` brings that to Llama and
Qwen. Verified on Llama-3.2-1B, Qwen2.5-0.5B and Qwen3-1.7B against mainline llama.cpp.

It builds on **0.54.0**, which restored version lock-step with the engine, plus two bugs fixed on
real hardware and the FunctionGemma/IREE-Android chunked-KV work closed out.

**A stateful Android KV session for FunctionGemma.** `IreeKvSession` / `IreeKvDecoder`
(`llm-runtime/iree-android`) prefill the tool catalog once per process, snapshot the KV state, and
per-turn prefill only the new chunk — device-resident K/V, zero-copy tail views for the sliding
layers, embedding rows read straight from the archive. Measured on an arm32 Android device (Mali via
Vulkan): **p50 5.87 s / max 6.25 s per utterance**, down from minutes on the stateless redecode
contract. Position-selected graphs (`gemma_at`/`gemma_prefill_at`) and a chunk prefill-with-past
graph (`gemma_prefill_with_past`, #415, #417) get there without every step re-running the LM head
over the whole sequence.

**Two bugs found on real hardware, fixed.** `runtime-kgemma`'s published POM depended on an
unpublished `:llm-runtime:kgemma3n` coordinate and failed to resolve for any external consumer —
fixed by unpublishing Gemma 3n itself rather than papering over the dependency (it's maturity-gate
0/5 and postponed per its own tracking issue). The official FunctionGemma tool-call parser crashed
with `PatternSyntaxException` on every Android device (ICU rejects an unescaped `}` that the JVM's
regex engine tolerates) — a one-character fix.

It builds on **0.53.0**, which restored version lock-step with the engine (SKaiNET 0.53.0's
billion-parameter export fixes and sharded SafeTensors loader), collapsed the per-family
hand-rolled SafeTensors materialization onto the engine's loaders, shipped `skainet-decode` as the
repository's first Android application, and re-verified tool calling against the new engine.

It builds on **0.40.2**, which rounded out the **compiled on-device path** (standalone
DSL → StableHLO → IREE export modules for FunctionGemma and SmolLM2, the generic Android JNI
runtime `llm-runtime/iree-android`), landed the tool-calling epic substrate behind #35
(chat-template auto-detection, registerable parser strategies, resolution diagnostics), hoisted
the packed-quant packing into `BlockQuantPacking` with Q5_0/Q5_1 kept packed, and brought
SmolLM2 into the tool-calling families.

It builds on **0.38.0**, which completed **Moonshine v2 streaming ASR entirely in the SKaiNET NN
DSL** (frontend, sliding-window encoder, adapter, KV-cache decoder — no vendor neural binaries,
with true-dynamic KV-cache graphs on engine 0.38.0's `Dim`) and added **narrow-float
`KEEP_NATIVE` weights** — FP16/BF16 stay packed on the SafeTensors and GGUF paths instead of
widening to FP32 (BF16 1.8–1.9×, FP16 1.5–1.7× over FP32), wired across llama / qwen / gemma /
apertus / voxtral — plus Gemma row-dequant of the packed `token_embd` at load.

It builds on **0.36.1**, which added **BGE embedding models** on the BERT DSL path (CLS pooling +
retrieval prefixes) and **beam search** for the T5 decoder and the vec2text inversion loop — both
additive, drop-in for existing consumers.

It builds on **0.36.0**, in which **BERT became completely defined in the SKaiNET NN DSL** and the
deprecated hand-coded eager BERT stack was **removed (BREAKING)**:

- `bertNetwork()` is a numerically complete `tokens → hidden-states` encoder: the new
  `BertEmbeddings` module adds the absolute-position and token-type embeddings the DSL definition
  previously omitted, and each encoder layer is wired as two post-norm blocks so every residual
  lands on the right value.
- `BertEncoderRuntime` runs the same definition **eagerly** (`DIRECT`, default) or as a traced,
  LLM-pipeline-**optimized ComputeGraph** (`OPTIMIZED`, bit-exact vs eager), adds masked mean
  pooling, the optional sentence-transformers `2_Dense` projection, and L2 normalization — and
  `exportTape(...)` lowers the encoder to StableHLO.
- One-call consumption: `BertEmbeddingModel.fromHuggingFace("MongoDB/mdbr-leaf-mt")` /
  `fromSafeTensors(dir)` behind the neutral `EmbeddingModel` SPI, with built-in Hub download
  (`HF_TOKEN`-aware, cached, offline-safe after the first run).
- Downstream effect: indexing the leaf-cli reference corpus dropped **676.9 s → 44.5 s (~15×)**
  with identical embeddings. Migration notes for the removed `BertRuntime` stack are in the
  [CHANGELOG](CHANGELOG.md) and the
  [BERT-as-DSL explanation](docs/modules/ROOT/pages/explanation/bert-dsl.adoc).

0.36.0 also added the **T5 encoder-decoder** runtime (`llm-inference/t5`) with `GtrEmbedder`, and
the **vec2text embedding-inversion** pipeline (`llm-inference/vec2text`) that iteratively
reconstructs text from a GTR embedding — verified end-to-end against real
`sentence-transformers/gtr-t5-base` weights. That is the pipeline 0.36.1's beam search extends.

Both build on **0.35.0**, which added **FunctionGemma** self-compiled from the SKaiNET NN DSL: a
one-dependency function-calling sLLM (`skainet-transformers-runtime-kgemma`) with an eager one-line
API (`FunctionGemma.fromGguf(gguf).call("turn the light on")` → `ToolCall(set_lights, {state="on"})`,
runs anywhere on CPU, no iree) **and** a no-Python compiled edge export
(`FunctionGemma.exportCompiled` / `compile-gemma.sh`) verified token-for-token against llama.cpp on
the SL2610 board, using the engine's new `argMax` op to fold the `logits → token-ids` argmax tail
into the DSL trace; and on **0.34.1** — a patch that layer-qualifies the
Moonshine encoder's attention/LayerNorm parameter names so by-name weight loading can tell the
layers apart (no public API change) — and on **0.34.0**, which adds the first **Moonshine**
speech-to-text encoder authored entirely in the SKaiNET NN DSL (`skainet-transformers-inference-moonshine`,
bf16-native) — it emits portable StableHLO and transcribes correctly on both CPU and the Synaptics Torq
NPU. Supporting this, `transformer-core` RoPE now computes its rotation and `cos`/`sin` tables in **f32**
and uses the **full-head (ONNX) interleaved form** for bit-exact accuracy on NPU targets, and gains
**partial-rotary** support (`partialRotaryFactor` / `freqDenomRotaryDim`); `VoidDense` gains an optional
`addBias` for faithful FFNs. On top of the **0.33.0** engine adoption, the **0.32.1**
streaming-detokenization fix and the **0.32.0** real-GGUF **Llama** eager + StableHLO/IREE export work:

- The eager **`NATIVE_OPTIMIZED` path now works for Llama** (`Q4_K`/`Q6_K`): weights stay
  packed and `LlamaNetworkLoader.fromGguf(NATIVE_OPTIMIZED) + OptimizedLLMRuntime` decodes
  coherently, matching llama.cpp — fixing the packed token-embedding
  `gather: unsupported input rank 1`.
- **Fused decode-attention** (`seqQ == 1`) skips the `repeatKVHeads` concat + SDPA plumbing
  for a faster decode loop (~1.5×), bit-identical output.
- **Interleaved RoPE is now traceable**, so Llama/Mistral/GGUF graphs export to StableHLO
  (and `iree-compile` to a `vmfb`) instead of baking a disconnected constant.

The earlier `transformer-core` extraction (0.31.1) and the Gemma `NATIVE_OPTIMIZED`
footprint work (0.31.0) still apply.

The recommended way to consume is via the BOM. It pins every published `skainet-transformers-*` artifact and re-exports the upstream `sk.ainet:skainet-bom`, so the engine-side `sk.ainet.core:skainet-*` artifacts get the matching version too — you only need to declare the BOM version in one place.

```kotlin
dependencies {
    implementation(platform("sk.ainet.transformers:skainet-transformers-bom:0.72.0"))

    // Versions resolved from the BOM:
    implementation("sk.ainet.transformers:skainet-transformers-core")
    implementation("sk.ainet.transformers:skainet-transformers-runtime-kllama") // or runtime-kgemma, inference-qwen, inference-apertus
    implementation("sk.ainet.transformers:skainet-transformers-agent")          // chat templates + tool calling
}
```

To opt in to the native FFM CPU provider (recommended for JVM consumers):

```kotlin
dependencies {
    implementation("sk.ainet.core:skainet-backend-cpu")        // priority-50 Panama Vector
    implementation("sk.ainet.core:skainet-backend-native-cpu") // priority-100 FFM (auto-discovered)
}
```

`KernelRegistry` picks the highest-priority available provider; on hosts where the native lib doesn't load (sandboxed JDKs, unsupported arches), it cleanly falls back to Panama with no functional regression.

## Project structure

| Module               | Purpose                                                                 |
| -------------------- | ----------------------------------------------------------------------- |
| `llm-api`            | Framework-neutral interfaces (`ChatModel`, `EmbeddingModel`, `ToolDefinition`) — Spring AI-shaped. |
| `transformer-core`   | Framework NN primitives (attention, KV-cache family, embedding, norms, RoPE, FFNs, linear projection). `lang-core`-only → **all targets incl. `androidNative`**; re-exported by `llm-core`. |
| `llm-core`           | `OptimizedLLMRuntime`, `ModelRegistry`, `UnifiedModelLoader`, shared abstractions. |
| `llm-inference/<arch>` | Per-architecture network DSLs and weight loaders (`llama`, `gemma`, `qwen`, `apertus`, `bert`, `t5`, `vec2text`). |
| `llm-runtime/<arch>` | Per-architecture runtime facades (`kllama`, `kgemma`, `kqwen`, `kapertus`). |
| `llm-agent`          | Chat templates, tool-call parsers, agent loops; Java surface.           |
| `llm-apps`           | CLIs: `skainet-cli` (unified), `kllama-cli`, `kbert-cli`, plus `kllama-java-sample`. |
| `llm-test/llm-test-java` | JUnit 5 end-to-end tests for the Java surface (gated on `TINYLLAMA_MODEL_PATH`). |
| `asr-domain`         | Generic ASR task types (`Transcription`, `DecodingOptions`, `FeatureFrames`) — framework-free, no dependency on the rest of this repo. Consumed by downstream ASR cartridges (Whisper, Moonshine). |

## Supported targets

Which Maven artifact publishes which Kotlin target (derived from each module's
`build.gradle.kts`; "iOS" = `iosArm64` + `iosSimulatorArm64`, "Linux" =
`linuxX64` + `linuxArm64`):

| Module | JVM | Android | iOS | macOS arm64 | Linux | JS | wasmJs | wasmWasi |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `transformer-core` ¹ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-core` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-api` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-agent` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-inference`: `llama`, `qwen`, `gemma`, `apertus`, `voxtral` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-inference/bert` | ✓ | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-inference/moonshine` ² | ✓ | — | ✓ | — | ✓ | — | — | — |
| `llm-inference`: `t5`, `vec2text` | ✓ | — | — | — | ✓ | — | — | — |
| `llm-runtime/kllama` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `llm-runtime/kgemma` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `llm-runtime/gemma-iree` | ✓ | — | — | ✓ | ✓ | — | — | — |
| `llm-runtime/kapertus` | ✓ | — | — | — | — | — | — | — |
| `llm-performance` | ✓ | ✓ | — | ✓ | — | ✓ | ✓ | ✓ |
| `llm-providers`, `llm-apps/*`, `llm-test/*` | ✓ | — | — | — | — | — | — | — |
| `asr-domain` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

¹ `transformer-core` additionally publishes `androidNativeArm32`/`androidNativeArm64`.
² `moonshine` publishes `iosArm64` and `androidNativeArm64` but no simulator or Android (AGP) variant.

On Android, the runtime facades `kllama` and `kgemma` ship the engine's NEON kernel
backend (`sk.ainet.core:skainet-backend-jni-cpu`, engine ≥ 0.39.1) as a transitive
runtime dependency, so apps get native ARM kernels out of the box instead of the
scalar Kotlin fallback. Apps that drive `llm-inference/llama` + `transformer-core`
directly (the same wiring the iOS path uses) should add that AAR themselves;
excluding the artifact opts back into pure-Kotlin execution.

## Getting started

### Prerequisites

- JDK 21 or higher
- Gradle 8.10+

### CLI: unified `skainet-cli`

```bash
# Plain generation
./gradlew :llm-apps:skainet-cli:shadowJar
java -jar llm-apps/skainet-cli/build/libs/skainet-all.jar \
  -m /path/to/model.gguf "The capital of France is"

# Tool-calling demo (calculator + file-listing tools auto-registered)
java -jar skainet-all.jar -m model.gguf --demo --template=llama3 "What is 17 * 23?"

# Interactive agent
java -jar skainet-all.jar -m model.gguf --agent --template=apertus
```

`--template` accepts `llama3`, `chatml`, `qwen`, `gemma`, `apertus`, `smollm` (auto-detected if omitted — from GGUF metadata, or from `tokenizer_config.json` / `chat_template.json` / `config.json` next to safetensors checkpoints).

### Tool calling: native vs. generic support

Tool calling is modeled as a capability (#35/#36): each model family ships a
`ToolCallingSupport` provider bundling its chat template and tool-call parser,
and `ToolCallingSupportResolver` picks one per model. Resolution order:

1. **Explicit** — `--template=NAME` (or a `templateName` passed to `ChatSession`) always wins.
2. **Auto-detection** — best-effort, from model metadata (GGUF `general.architecture` /
   `tokenizer.chat_template`, or HF sidecar configs). Metadata is a hint, not proof of
   tool-calling capability.
3. **Generic fallback** — if nothing matches, a ChatML-based generic provider is used
   and reported as `mode=GENERIC` so the demo/agent output makes fallback selection visible.

**NATIVE** means a dedicated, family-tested template + parser; **GENERIC** is
best-effort and may fail to trigger or parse on models that were not trained
for Hermes-style `<tool_call>` blocks. New families register at runtime via
`ToolCallingSupportResolver.register(provider)` (and, for custom output
formats, `ToolCallParser.registerStrategy(strategy)`) — no llm-agent changes
needed; the FunctionGemma provider in `:llm-runtime:gemma-iree` is the
reference example.

| Family | Provider (`family`) | Mode | Tool-call wire format | Detected from |
|---|---|---|---|---|
| Llama 3.x | `llama3` | NATIVE | bare JSON (`{"name": ..., "parameters": ...}`), legacy `<function=...>` selectable | arch `llama`, `<\|start_header_id\|>` in template |
| Qwen 2.5 / 3 | `qwen` | NATIVE | Hermes `<tool_call>` JSON | arch `qwen*` except `qwen35`, `Qwen` in template |
| Qwen 3.5 / 3.6 | `qwen35` | NATIVE | XML `<tool_call><function=…><parameter=…>` | arch `qwen35` |
| Gemma 2 / 3 | `gemma` | NATIVE | `functionCall` JSON | arch `gemma*`, `<start_of_turn>` |
| Gemma 4 | `gemma4` | NATIVE | Gemma 4 template format | arch `gemma4`, `<\|turn>` marker |
| FunctionGemma | `functiongemma` | NATIVE | compact `<tool_N>(k="v")<end>` tokens | registered by `:llm-runtime:gemma-iree` |
| Apertus | `apertus` | NATIVE | Apertus tool format | arch/template markers |
| SmolLM2 | `smollm` | NATIVE | Hermes `<tool_call>` JSON + SmolLM2 system recipe | `smol` in arch/family, `SmolLM` in template |
| ChatML / Hermes | `chatml` | NATIVE | Hermes `<tool_call>` JSON | `<\|im_start\|>` (non-Qwen) |
| anything else | `generic` | GENERIC | Hermes `<tool_call>` JSON over ChatML | fallback only |

### Embeddings: LEAF in one call

Sentence embeddings with MongoDB's compact LEAF retrieval models need a single factory call —
the model downloads from the Hugging Face Hub and is cached on first use:

```kotlin
import sk.ainet.llm.providers.BertEmbeddingModel

BertEmbeddingModel.fromHuggingFace("MongoDB/mdbr-leaf-ir").use { model ->
    val vector = model.embed("The quick brown fox")   // L2-normalized FloatArray
}
```

See the [Getting Started with LEAF tutorial](docs/modules/ROOT/pages/tutorials/getting-started-leaf.adoc)
and the [BERT-as-DSL explanation](docs/modules/ROOT/pages/explanation/bert-dsl.adoc).

### Java consumers

```java
try (KLlamaSession session = KLlamaJava.loadGGUF(modelPath, /* systemPrompt */ null)) {
    JavaTool calc = new JavaTool() {
        @Override public ToolDefinition getDefinition() {
            return JavaTools.definition(
                "calculator", "Evaluate an arithmetic expression.",
                "{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\"}},\"required\":[\"expression\"]}"
            );
        }
        @Override public String execute(Map<String, ?> args) { /* ... */ }
    };
    JavaAgentLoop agent = JavaAgentLoop.builder()
        .session(session).tool(calc).template("llama3").build();
    String response = agent.chat("What is 17 * 23?");
}
```

See `llm-test/llm-test-java/src/test/java/.../KLlamaJavaToolCallingTest.java` for a runnable reference.

## What's new in 0.32.1

- **Streaming detokenization keeps word spaces.** A generation loop decoding one token at a time
  (`tokenizer.decode(tokenId)`) no longer runs words together. `SentencePieceSpecialTokens` and
  `UpstreamTokenizerAdapter` route `decode(Int)` through engine 0.32.4's `Tokenizer.decodeToken`,
  which preserves each SentencePiece piece's leading space (llama.cpp `token_to_piece` semantics).
  Engine pin `0.32.2 → 0.32.4`.

## What's new in 0.32.0

- **Eager `NATIVE_OPTIMIZED` for real-GGUF Llama.** `LlamaNetworkLoader.fromGguf(NATIVE_OPTIMIZED)`
  now keeps `Q4_K`/`Q6_K` weights packed and runs them through `OptimizedLLMRuntime`, mirroring the
  Gemma path (new `LlamaQuantLayout` + `LlamaPackedWeights.convertLlamaWeightsPacked`). Output is
  coherent and matches llama.cpp; fixes the packed token-embedding `gather: unsupported input rank 1`.
  This is the low-footprint path real-GGUF Llama inference on constrained ARM was missing. (ccbd87e)
- **Fused decode-attention fast path.** For the decode step (`seqQ == 1`), `MultiHeadAttention` runs
  scores → softmax → GQA-weighted-V straight from the cached K/V, bypassing the `repeatKVHeads` concat
  and the `unsqueeze → SDPA → squeeze → permute` chain. ~1.5× decode throughput on the JVM eager path;
  bit-for-bit-equivalent output. Prefill keeps the general SDPA path. (3791f88)
- **Traceable interleaved RoPE (graph export).** `RoPE` in `INTERLEAVED` mode (Llama / Mistral / most
  GGUF) used a raw-array path (`copyToFloatArray` / `fromFloatArray`) that, under graph tracing, recorded
  the rotated Q/K as a *disconnected constant* — severing them from the projection weights and crashing
  `iree-compile` downstream. It now records the rotation as tensor ops when tracing (gated on the tracing
  wrapper; eager keeps the fast raw-array path byte-identical). Unblocks TinyLlama → StableHLO → IREE. (019b049)
- **Engine pin `skainet 0.31.0 → 0.32.2`.**

## What's new in 0.31.1

- **`transformer-core` module — NN primitives reusable on all targets incl. `androidNative`.** The
  attention / KV-cache / embedding / norm / RoPE / FFN / linear-projection primitives were trapped in
  `llm-core` (whose io/compile/backend deps lack `androidNative`); they only need `skainet-lang-core`
  (which has it), so they're extracted into `transformer-core` and `llm-core` re-exports them. Existing
  consumers are unaffected; ARM-native downstreams (on-device whisper, future models) reuse them instead of
  reimplementing. Ships against engine **0.31.0** (additive, no engine change). (#183)

## What's new in 0.31.0

- **Tied Q8_0 lm_head stays packed (eager `NATIVE_OPTIMIZED`).** FunctionGemma's
  `token_embd` is Q8_0 and tied, so `convertGemmaWeightsPacked` was dequantizing
  *both* `token_embd` and `output` to FP32 (2×~0.67 GB) — OOM on the 1.9 GB
  SL2610. `output`/lm_head now packs as Q8_0 (runs on the NEON Q8_0 kernel);
  `token_embd` stays FP32 (it's gathered) but is wrapped no-copy. Footprint
  ~1.34 GB → ~0.76 GB; byte-identical decode (`GemmaQ5KPackedParityTest`),
  stable ~1.06 GB load on the SL2610.
- **`GemmaNetworkLoader.load(maxInferenceLen = …)`** — cap the context so the KV
  cache + RoPE tables stay tiny on constrained devices (default
  `min(contextLength, 4096)`).
- **Engine pin `skainet 0.30.0 → 0.31.0`** — picks up `ops.transpose`'s
  lazy-rewrap fix for all packed matmul dtypes (Q8_0/Q4_0), required so the
  packed lm_head transposes through `linearProject` instead of `ClassCastException`.

## What's new in 0.30.0

- **Q5_K stays packed in the eager Gemma runtime.** `GemmaMemSegConverter` used to
  dequantize Q5_K weights to FP32 on load; SKaiNET 0.30.0 provides a first-class
  Q5_K packed matmul (`Q5_KBlockTensorData` + `Q5KMatmulKernel`), so the converter
  now relayouts the GGUF bytes to block-major and keeps them packed (176 B/block).
  FunctionGemma-270M (`Q5_K_M`) decodes byte-identically to the FP32 baseline
  (`GemmaQ5KPackedParityTest`).
- **Gemma `NATIVE_OPTIMIZED` path is Kotlin/Native–ready.** The reusable layout +
  packing helpers (`GemmaQuantLayout.kt`, `GemmaPackedWeights.kt`) moved to
  `commonMain`, and `GemmaNetworkLoader.load()` now runs `convertGemmaWeightsPacked`
  under `NATIVE_OPTIMIZED` — so the board binary keeps K-quant weights packed with
  no `java.lang.foreign` MemSeg dependency. Verified on JVM and `linuxX64`.
- **Engine pin `skainet 0.28.1 → 0.30.0`** — released Q5_K packed matmul, NEON
  native kernels, and Kotlin/Native cinterop. The `mavenLocal()`-first dev shim is
  reverted; the release resolves the engine from Maven Central.
- **Fixes.** Kernel-less quant types under `NATIVE_OPTIMIZED` now dequant to FP32
  `[out, in]` instead of crashing on a rank-1 transpose; `DecoderGgufMemSegConverter`
  dequantizes Q4_1 and every other non-packed quant type instead of passing raw
  bytes through to a matmul crash ([#654](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/654)).

## What's new in 0.28.1

- **Engine pin `skainet 0.27.0 → 0.28.1`.** Picks up the completed Kotlin DSL →
  StableHLO → IREE export path. Every shape-changing op now declares its inferred
  output type (`reshape`/`matmul`/`concatenate`, [#673](https://github.com/SKaiNET-developers/SKaiNET/issues/673);
  `conv1d`/`gather`/pooling/`flatten`, [#675](https://github.com/SKaiNET-developers/SKaiNET/issues/675)),
  and `reduce_window` is emitted in IREE's generic region form — so a full gemma3
  graph traced via `GemmaMlirDumpTest` lowers to StableHLO that `iree-compile`s to
  a `vmfb`. No transformers-side API changes; existing callers compile unchanged.
- Verified end-to-end: `:llm-inference:gemma:jvmTest` green against the published
  0.28.1 (`GemmaMlirDumpTest`, `GemmaTraceTest` pass).

## What's new in 0.25.0

> **Superseded (unreleased, engine 0.38.0).** The narrow-float limits described below are gone:
> the GGUF chain now honors `DTypePolicy` and keeps F16/BF16 packed, `Require(FP16)` is accepted
> alongside `Require(BF16)`, and the two formats are resolved independently. Conversely, Gemma
> and Apertus now *reject* `Require(BF16)` — their own weight chains never honored it. See the
> `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md).

- **`DTypePolicy` on every `*NetworkLoader.fromGguf` / `.fromSafeTensors`
  entry.** A sealed `DTypePolicy` type (`Any | Require | Prefer | OneOf`,
  upstream of SKaiNET 0.25.0) is now accepted on every loader companion in
  `LlamaNetworkLoader`, `QwenNetworkLoader`, `GemmaNetworkLoader`,
  `ApertusNetworkLoader`, and `VoxtralNetworkLoader`. The policy is
  validated eagerly via `sk.ainet.apps.llm.DTypePolicyValidation` —
  `Require(BF16)` rejects on GGUF paths (no KEEP_NATIVE GGUF yet),
  accepts on SafeTensors paths. Default `DTypePolicy.Any` keeps the
  existing adaptive behaviour; every existing caller compiles
  unchanged.
- **SafeTensors BF16 KEEP_NATIVE** in `DecoderSafeTensorsLoader`. With
  `Require(BF16)` (or `Prefer(BF16)` / `OneOf` containing BF16) the
  loader stops dequanting BF16 SafeTensors weights and instead wraps
  the packed 2-bytes-per-element buffer in `Bf16DenseTensorData`. The
  matmul dispatch in `DefaultCpuOpsJvm` detects `Bf16TensorData` at
  runtime and routes to the SIMD BF16 kernel — a BF16 checkpoint now
  stays near its on-disk footprint in RAM instead of ~2× FP32 inflation.
- **Catalog goes BOM-only.** Every `skainet-*` alias in
  `gradle/libs.versions.toml` is now coordinate-only (no `version.ref`).
  Versions come from the `sk.ainet:skainet-bom` platform constraint
  re-exported by `:llm-bom`, and every consumer module pulls in
  `implementation(project.dependencies.platform(project(":llm-bom")))`
  in each affected source set. Engine bumps are still a one-line edit
  at the top of the catalog, but every internal build now exercises
  the BOM end-to-end — a missing-from-BOM regression fails locally
  instead of leaking into a published artifact.
- **Three reference smoke tests with `@Tag("smoke-reference")`** —
  the smoke tier that pins the architectures we always want to run end-
  to-end: `Qwen3ReferenceSmokeTest` (Qwen3-1.7B Q8 GGUF; exercises the
  new 0.25.0 `Q8_0MatmulKernel` + Qwen's `RoPEMode.SPLIT_HALF` +
  QK-Norm), `Gemma4ReferenceSmokeTest` (Gemma-4 E2B SafeTensors;
  sliding-window attention + per-layer KV sharing), and
  `BertLeafReferenceSmokeTest` (MongoDB `mdbr-leaf-ir` SafeTensors via
  the Java `KBertJava` surface). Run with
  `./gradlew test -PsmokeReference -PincludeIntegration`. Each test
  self-skips via JUnit `Assumptions` when the model file isn't
  reachable through the standard `~/.lmstudio/models/` /
  `~/.cache/huggingface/hub/` / env-var fallback chain.

### Earlier in the 0.23.x line

**0.23.5** — `skainet-cli` reliability on JDKs without the
`jdk.incubator.vector` module: `--enable-preview --add-modules
jdk.incubator.vector` flags reach the generated launchers (previously
only `gradle :run`); detection of scalar-fallback CPU ops with auto
weight dequant to FP32; backend label printed after the real ops
probe so it can't disagree with the warning beside it.

**0.23.4** — BOM is now correct and self-maintaining: `:llm-inference:apertus`
and `:llm-inference:voxtral` were missing from the BOM's constraints and are now
covered, so consumers pulling them through the BOM get proper version alignment;
the constraint list is auto-discovered by a `buildSrc/` convention plugin. The
README and tutorial dependency snippets were also fixed to use the published
artifact IDs (`skainet-transformers-core` etc.) via the BOM pattern.

**0.23.3** — Prefill progress callback: `generateUntilStop` and
`AgentLoop` expose `(done, total)` progress during the autoregressive
prefill loop via a default-no-op `AgentListener.onPrefillProgress`
method, so UIs on CPU-only runtimes can show that work is happening
between round start and the first generated token.

**0.23.2** — `kllama-cli`, `kllama-native`, `kllama-wasm`, and
`KLlamaJava` swapped to the DSL path (`OptimizedLLMRuntime` +
`llamaNetwork()`); GPU stubs deleted; SentencePiece + GGUF tokenizers
unified through upstream `sk.ainet.io.tokenizer`; markdown-fenced Llama 3
JSON tool calls now parse correctly; Qwen3 NEOX RoPE pairing fix; QK-norm
RMSNorm-eps wiring fix.

**0.23.1** — Apertus end-to-end (routing through `OptimizedLLMRuntime` +
`apertusNetwork()`, chat template + tool calling, real-GGUF Q4_K
loading); Gemma 4 chat-model JVM facade with mmap-arena cleanup; multi-id
EOS / stop-token support in the chat layer; SentencePiece auto-detect in
`fromTokenizerJson`; LEAF + Llama 3 single-JVM smoke test;
`ServiceLoader` shadow-jar fix-up so the priority-100 native-cpu provider
is picked up post-merge.

See [`CHANGELOG.md`](CHANGELOG.md) for the full set of changes.

## Engine

This project uses [**SKaiNET**](https://github.com/SKaiNET-developers/SKaiNET) as its underlying execution engine — tensor ops, neural-network DSL, kernel SPI, GGUF / SafeTensors I/O.

## License

MIT — see [LICENCE](LICENCE).
