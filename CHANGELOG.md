# Changelog

All notable changes to **SKaiNET-transformers** are documented here. The
version line tracks the underlying SKaiNET engine (`sk.ainet.core:*`): a transformers
release carries **at least** the engine's `X.Y`, and its **patch number may advance on its
own** — a fix confined to transformers ships as `X.Y.Z+1` against engine `X.Y.Z` without
requiring an engine release. `0.57.1` against engine `0.57.0` is such a release.

The format roughly follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- **`GGUFTokenizer` is removed** (#608), a breaking change announced by its deprecation since 0.58 (SKEEP-006).
  With it go `BPEStrategy`, `SentencePieceStrategy`, `WordPieceStrategy`, `UnknownStrategy`, `TokenizerType`,
  `TokenizerStrategy` (all `llm-core`) and the alias `sk.ainet.apps.kllama.GGUFTokenizer` (`kllama`). Use
  `TokenizerFactory`: `fromGgufSource(source)` in place of `fromRandomAccessSource` and `fromSource`,
  `fromTokenizerJsonString(json)` in place of `fromTokenizerJson`. Token ids change to the reference ids where the
  legacy class differed: on the pinned Hugging Face tokenizer files it matched 143 of 196 cases, the factory 177
  (the other 19 are MiniLM padding). `NativeFunctionGemma` (androidNativeArm32), its last caller outside tests,
  reads the tokenizer through `TokenizerFactory` now. `TokenizerJsonGoldenParityTest` replays one entry point.

### Added

- **`ResidentTurboQuantKVCache`** (`transformer-core`): a KV cache whose history stays in the backend's own
  storage as TurboQuant codes. It is `TurboQuantKVCache` for a backend whose tensors do not live on the heap: a
  step's keys and values are encoded where they were computed and the positions attention reads are decoded
  there, so nothing is read back. The backend supplies the codec through the new optional interface
  **`ResidentTurboQuantOps`** (allocate, encode, decode, copy, evaluate and release rows, held as
  **`TurboQuantRows`**). Every row has the rotation `TurboQuantKVCache` gives it, so with the same seed and bits
  both caches return the same rows. The cache grows by doubling, takes the sliding
  window of its layer, and supports `snapshot` and `restore` without decoding.
  `Module.useResidentTurboQuantKVCaches(preset)` installs it in a model, and `evaluateResidentState` covers it.
- **`FusedRopeOps`** (`transformer-core`): an optional interface of a `TensorOps` implementation that rotates
  the pairs of a rotary position embedding in one operation. `RoPE` asks for it before it composes the rotation
  from `narrow`, `multiply`, `subtract`, `add` and `concat` (nine operations and two uploaded tables for every
  query and key tensor of a layer), and takes its own path when the ops do not implement it or return `null`.
  One signature covers the three pairings (`INTERLEAVED`, `SPLIT_HALF`, `SPLIT_HALF_CONTIGUOUS`) and partial
  rotation.

### Fixed

- **A snapshot with resident KV caches continues in another runtime** (#611). `ResidentKVCache` told backends apart
  by the identity of the ops object, and every `OptimizedLLMRuntime` computes through an ops object of its own. A
  snapshot restored into a second runtime therefore failed at the next step ("the buffers belong to another
  backend"), and a runtime that had already been used refused the restore. Two ops objects now count as one backend
  when they are of the same class and keep resident tensors in the same memory domain.

## [0.72.0] — 2026-12-31

Against engine **1.0.0-beta02** (was 1.0.0-beta01), the first with `ResidentTensorOps` (SKaiNET SKEEP-015).
Headline: **a KV cache can keep its history in the backend's own storage.** `ResidentKVCache` is built on the engine's
resident tensors, so a backend that keeps its tensors elsewhere reads nothing back and uploads nothing per layer and
step, and no backend needs a cache class of its own. Nothing breaks against 0.71.0. A consumer has to use engine
1.0.0-beta02; the 0.x line is kept while the engine is in beta.

### Added

- **`ResidentKVCache`**: a KV cache whose history stays in the backend's own storage. It asks the backend, through
  the engine's `ResidentTensorOps`, for two tensors that belong to no step, writes each step into them and hands
  attention a part of them, so a backend that keeps its tensors elsewhere reads nothing back and uploads nothing per
  layer and step. The buffers double up to `maxSeqLen`; with the layer's sliding window the cache returns only the
  positions a step can reach. `reset()` keeps the buffers for the next sequence, `close()` gives them back.
  `snapshot()` copies the history into tensors of its own in the backend and `restore()` writes it back, both
  without a read-back; the snapshot holds those tensors until it is closed.
- **`RuntimeSnapshot` is an `AutoCloseable`**: `close()` gives back what the layer states keep in the backend. For
  the caches that keep their history on the host it does nothing.
- **`Module.useResidentKVCaches()`** replaces the caches of a loaded model that own their history by resident ones,
  each with the window of its layer. Caches that other layers read are left as they are.
- **`Module.evaluateResidentState(ctx)`** runs what a deferring backend has pending for those caches, all layers in
  one call. `OptimizedLLMRuntime` calls it after every step on the module tree, so a prompt fed token by token does
  not get slower with every token.

On the CPU backends the history is already in host memory; a resident cache is not expected to be faster there, and
the default caches stay the default.

- **Reference encodings for ten tokenizer files** (`tests/tokenizer-goldens`, `scripts/tokenizer_goldens.py`; #476):
  196 cases from the Hugging Face `tokenizers` library for BERT base, MiniLM, Gemma 4, the two Laya tokenizers,
  LFM2.5, Llama 3.2, Qwen2.5, Qwen3 and SmolLM2, each with the hash of the tokenizer file and the pinned revision.
  No tokenizer file is in the repository. The Kotlin test that replays them is not in this release.

## [0.71.0] — 2026-12-28

Against engine **1.0.0-beta01**. Headline: **Qwen 3.5 and the dense Qwen 3.6 models generate text**, from 0.8B to 27B.
A backend that keeps its tensors in its own storage can take over attention, the KV caches and the interleaved RoPE of
a loaded model.

This release keeps the 0.x line although the engine it is built against is at 1.0: the rule above ("at least the
engine's `X.Y`") is set aside while the engine is in beta. A consumer has to use engine 1.0.0-beta01.

### Added

- **Qwen 3.5 and 3.6 text models** (`qwen35` in GGUF, `qwen3_5_text` in Hugging Face files). Every fourth layer is gated
  attention and the others are Gated DeltaNet, a linear attention with a fixed-size memory. `Qwen35NetworkLoader` reads
  both GGUF tensor layouts in circulation and sharded SafeTensors; `skainet-decode`, `skainet-cli`, `kllama` and
  `KLlamaJava` pick it for a `qwen35` GGUF file. Greedy text equals mainline llama.cpp on three prompts each for
  Qwen3.5-0.8B Q8_0 (32 tokens) and Qwen3.6-27B Q4_K_M (64 tokens). Not supported: images, multi-token prediction
  and the mixture-of-experts variant (`qwen35moe`, still refused with a message).
- **The Qwen 3.5 layers can be exported to StableHLO.** While a graph is traced, `GatedDeltaNet` uses tensor operations
  instead of its array kernel, unrolled over a fixed number of tokens. `GatedDeltaNet.forwardWithState` takes the state
  as tensors and returns the new one, for a compiled step that carries its state. Checked on IREE (CPU) for both layer
  kinds and a two-layer network with small weights; a whole checkpoint has not been exported yet.
- **Chat template and tool calls of Qwen 3.5 and 3.6** (`Qwen35ToolCallingSupport`), chosen by architecture. Thinking is
  off by default.
- **Building blocks for hybrid decoders** in `transformer-core` and `llm-core`: `GatedDeltaNet`, an output gate for
  `MultiHeadAttention`, a contiguous partial `RoPE` layout, and a layer kind per layer in the shared decoder network.
  They are checked against reference values computed with the Hugging Face modules.
- **`OptimizedLLMRuntime.snapshot()` and `restore()`** save and bring back the state of every layer. `KVCache` implements the
  new `LayerState`; cache types that cannot do it throw a clear error.
- **`scripts/decode-baseline.sh` takes a heap size** as its fourth argument, for models that need more than 4 GB.

- **A layer can send eager self-attention to the backend's own op** (#597). `MultiHeadAttention.attentionPath` chooses
  between the host kernels and `ops.scaledDotProductAttention`; the default, `AUTO`, picks the op for ops that implement
  the new marker `BackendAttentionOps`, and the host kernels otherwise, as before. `Module.setAttentionPath` and
  `Module.replaceKVCaches` set the path and swap the KV caches of every attention layer of a loaded model, for a cache
  that keeps the history in the backend's storage. The factory can take the layer as well, for its `slidingWindow`.
- **Interleaved RoPE stays in the backend** for `BackendAttentionOps`: the rotation of a Llama-style GGUF model runs as
  tensor ops there instead of on a float array, which read the queries and keys of every layer back at every token.
- **`IreeModuleRunner.runAll(inputs, maxOutputs)`** (`runtime-iree-android`): several float32 tensors in, in argument
  order, and every result back with its shape, for a module with more than one argument or result (a decode step
  whose state goes in and comes back out). `libskainet_iree_module.so` rebuilt for both ABIs with Vulkan.
  LFM2.5-350M's decode step (27 arguments, 23 results) on an arm32 Mali GPU: 152 ms per step.

### Changed

- **Prompts are read in chunks of 64 tokens**, and the output head runs only for the last one. On Qwen3.5-0.8B Q8_0 a prompt
  of 1,024 tokens takes 12.9 s instead of 52.5 s (i7-9750H), with the same tokens.
- **Attention on the CPU reads its cache in memory order** (`transformer-core`). The loops over keys and values are
  rearranged so that the JVM can vectorise them; on the JVM the results keep every bit.
- **GGUF files over 2 GB are memory-mapped on the JVM**, one tensor at a time. Before, their weights went to the heap and
  were repacked for every token: Qwen3.5-4B Q4_K_M goes from 1.7 s to 0.28 s per token. Mapped Q4_K weights use a kernel that
  rounds activations to 8 bits, so where two tokens are almost equally likely the choice can differ from llama.cpp.
- **`HYBRID` compilation leaves some attention layers uncompiled**: gated ones, and those whose query width differs from the
  model width. The compiled path split their projections at the wrong size.
- **Built against engine 1.0.0-beta01** (was 0.70.0). The engine renamed `MLP` to `Sequential`; the only use here was
  the shape inference registry. The modules that use the engine's shared storage, memory and tracing API opt in to
  `@InternalSkainetApi` and `@ExperimentalSkainetApi`, in one list in the root `build.gradle.kts`.

### Fixed

- **`AppendKVCache` appended a step twice** when it was read in place without a forward scope and its tensors were not
  heap arrays: it had appended the step and then reported that it could not serve the read (#597).
- **`DecodeStepExport.exportPorts` returns exactly the results the step names.** A result that the step also reads itself,
  such as a new state, was missing from the module without an error, and a value nothing reads was an extra result.
- **Qwen 3.5 files are tokenized with their own split pattern** (`tokenizer.ggml.pre` = `qwen35`). They were split like
  GPT-2, which gave wrong ids for 12 of 28 test texts.
- **`add_bos_token = false` is honoured**: no BOS token is put in front of the prompt when the file says so, or has none.
- **`skainet-decode` runs a model whose tokenizer has no BOS token.** It prepended the id `-1` and failed in the
  embedding, for example on a Qwen3 GGUF without `tokenizer.ggml.bos_token_id`.

## [0.70.0] — 2026-12-24

Against engine **0.70.0**. Headline: **the library moves to engine 0.70.0, and a caller has to rename the
execution contexts it creates.** The engine names its execution contexts by role and removes the operations from the
tensor: the execution context in scope decides what runs. The engine's changelog and its page "Migrate to the new execution context names" give the
full table and a script.

### Changed

- **Built against engine 0.70.0** (was 0.69.0). There are no deprecated aliases in the engine, so code that
  uses an old context name does not compile. What a caller of this library meets most often:
  `DirectCpuExecutionContext` is `CpuExecutionContext`, `DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())`
  is `RecordingExecutionContext.symbolic()`, and `DefaultNeuralNetworkExecutionContext` is `DefinitionContext`.
- **Breaking: signatures that name a context type use the new name.** `loadLfm2Model(...)` and the LFM2 model
  take a `CpuExecutionContext`.
- **Breaking: `EmbeddingTransform.project` takes the execution context** (`llm-inference/vec2text`):
  `project(embedding, ctx)`. A tensor no longer carries operations, so the projection needs the context that
  computes it.
- **The placeholder weights of a model definition are `DataTensor`** (was `VoidOpsTensor`, which the engine
  removed): `VoidDense`, `RMSNormalization`, `MultiHeadAttention`, the FFN layers and the `embedding` of the
  transformer DSL. They hold a shape and no values until a weight loader replaces them, as before.
- **`RoPE` chooses its traceable path by the context** (`ctx.ops is KspTensorOps`), not by the operations of
  its input. A model traced on a recording context takes the same path as before.
- **Breaking for exported modules: an RMS-norm weight is an argument of shape `[N]`, and its reshape is in the
  graph.** `RMSNormalization` reshapes its gain to `[1, N]` in the decomposed path. Before, that reshape ran on
  the operations of the weight and was not traced, so a traced model took the gain as a `[1, N]` argument. It
  now runs on the recording context: the argument has the shape of the stored weight, `[N]`, and one
  `reshape` per norm is in the graph. Measured on the Gemma export (`RealGemmaMlirDumpTest`): 1960 nodes
  become 2069, and every norm argument changes from `[1, 640]` / `[1, 256]` to `[640]` / `[256]`. A module
  exported with this version needs parameters exported with this version; a host that passes the norm weights
  as arguments has to pass them as `[N]`. Moonshine, Whisper, BERT and the attention trace are unchanged.
- **Layers no longer bind their input to the context.** `MultiHeadAttention`, the Moonshine and Whisper
  encoders and decoders and `DecodeStepExport` called `input.bind(ctx)` so that operators ran on the recording
  context; every operation now runs on the context that `forward` is given.

## [0.69.0] — 2026-12-23

Against engine **0.69.0**. Headline: **the library moves to engine 0.69.0 and Kotlin 2.5.0.** There is no 0.68.0 of
this library; the version follows the engine. The exported modules keep their `i32` token output although the
engine's `argMax` now returns `Int64`. Nothing else in this library's own code changed; what changes for a caller
comes from the engine and is listed in its changelog (the image and media modules left the engine, `argMax`
returns `Int64`, layers start with Glorot uniform weights).

Compatibility note: a Kotlin/Native consumer needs a Kotlin compiler of version 2.5.0 or later.

### Changed

- **Built against engine 0.69.0 with Kotlin 2.5.0** (was engine 0.67.0, Kotlin 2.4.21). A Kotlin/Native consumer
  needs a compiler of version 2.5.0 or later.
- **The exported modules keep their `i32` token output (#586).** From engine 0.69.0 on `TensorOps.argMax` returns
  `Int64` indices, and the StableHLO export would write the token result as `i64`. The hosts read 32-bit integers
  (`iree_redecode_jni.c`, `iree_kv_jni.c`, `GemmaKvDecoder`), so the export harnesses of FunctionGemma, Qwen,
  Gemma 3n and SmolLM2 convert the result to `Int32`, at all 11 sites. The exported signature is unchanged; the
  module contains one `stablehlo.convert` from `i64` to `i32` before the result.

## [0.67.0] — 2026-12-08

Against engine **0.67.0**. Headline: **a Hugging Face Llama checkpoint loaded from safetensors decodes correctly
(#483), `PositionalKVCache` gets a ring mode for sliding-window layers, `TurboQuantKVCache` stores K and V
compressed, and the BERT module is published for iOS.** Voxtral gets its backbone RoPE base and two parity fixes in the acoustic runtime.

Compatibility note: `GgufDecoderMetadata` gains a constructor parameter (`ropeMode`), so code compiled against the
old constructor or `copy` must be recompiled. `LlamaConfigParser` now returns the BOS and EOS ids of `config.json`
where it returned 1 and 2 before.

### Added

- **`skainet-transformers-inference-bert` is published for iOS** (`iosArm64`, `iosSimulatorArm64`). The module had
  no iOS targets, although all of its code is in `commonMain` and every dependency already ships iOS klibs. Not yet
  run on a simulator or a device.

- **`PositionalKVCache` has a ring mode for sliding-window layers** (`transformer-core`). With
  `PositionalKVCache(maxSeqLen, nKVHeads, headDim, window = N)` the cache holds `N` rows per head instead of
  `maxSeqLen`: position `p` lives in row `p % N`, so the buffers take `N × nKVHeads × headDim` floats and the cache
  does not overflow at `maxSeqLen`. Reads return the positions still held, oldest first. The fused attention path
  reads a wrapped ring in place (`KVBufferView` addresses its two physical runs) and gives the same bits as over the
  full history; the general path matches within float tolerance. A layer may use a ring only if its `slidingWindow`
  is no wider than the cache's `window`; `MultiHeadAttention` checks this on forward. `OwnerReadOnlyKVCache` and
  `SharedKVCache` followers work on a ring owner; the write-through variants (`SharedPositionalKVCache`,
  `PaddedSharedPositionalKVCache`) reject one. Without `window`, or with a window that covers `maxSeqLen`, nothing
  changes.

- **`DecoderMemoryCost`: what a decoder allocates besides its weights, for the engine's memory planner**
  (`transformer-core`). It implements the engine's `RuntimeCostModel`: pass it as `runtime` to `planInput` and the
  plan's `kv cache` and `forward` lines come from this library. A `KvCacheLayout` describes one cache that owns
  storage (`nKVHeads`, `headDim`, and `window` for a ring); its size is the size of the float buffers
  `PositionalKVCache` allocates. `DecoderMemoryCost.uniform(...)` covers a decoder whose layers all own a
  full-length cache. Three sources build one:
  `StreamingGGUFReader.decoderMemoryCost()` (`llm-core`) from a GGUF header, and
  `GemmaModelMetadata.memoryCost()` / `Gemma3nModelMetadata.memoryCost()`, which leave out the layers of the shared
  group and give sliding layers their window (`kvCacheLayouts()`).
- `GemmaWeightLoader.peekMetadata()` and `Gemma3nWeightLoader.peekMetadata()` return the model's metadata from the
  GGUF header without reading tensor data.
- **A `KvCacheLayout` has a storage `format`** (`transformer-core`), an engine `Format`, and prices its elements
  through it. The default is `KvCacheLayout.DENSE_FLOAT`: the dense caches hold 4-byte floats whatever the model's
  dtype is, so the numbers do not change. `PositionalKVCache.layout` returns the layout of a cache, and
  `DecoderMemoryCost.uniform(...)` takes a `format`. The plan line names what the caches store (`Float32 @ ctx N`
  where it said `fp32`).

- **`TurboQuantKVCache`: a KV cache that stores K and V compressed** (`transformer-core`), on the engine's
  `TurboQuantCodec`. Each K/V row is encoded once on write (one block per head and position) and the history is
  decoded when attention reads it, on the fused and the general path alike; one layer's history is held as floats
  at a time, all others stay compressed. `TurboQuantKvPreset` names three key/value bit budgets: `safe-lowbit`
  (8-bit keys, 4-bit values), `balanced` (4/4) and `experimental-max` (3/3); a side may also stay uncompressed.
  `storedBytes` and `denseBytes` report the payload. While recording nothing is encoded, so exports are unchanged.
  It keeps the full history (no ring) and no model builder selects it yet: assign it to
  `MultiHeadAttention.kvCache`. Measured on FunctionGemma 270M (48 greedy steps, logits against uncompressed
  caches, only the three global layers compressed): `safe-lowbit` 4.5x smaller, same top token on 47 of 48 steps;
  `balanced` 6.2x, 41 of 48; `experimental-max` 7.8x, 27 of 48. Decoding costs `O(position x headDim)` per layer
  and step.

- **Model families carry their own weight name maps** (`llm-core`). `TransformerNameMaps` (package
  `sk.ainet.apps.llm.families`) holds the GGUF and Hugging Face tensor-name tables for Llama, Qwen and Gemma, and
  `TransformersFamily` takes them as `nameMaps: Map<ModelFormat, NameMap>`. The existing constructor without name
  maps is kept. A new family can now ship its own table without a change in the engine.

### Changed

- **Built against engine 0.67.0** (`sk.ainet.core:*`), the release in which the engine dropped its KV cache family
  and its built-in model families and gained the planner's `RuntimeCostModel` input.

- **Sliding-window layers of Gemma and Gemma 3n keep their K/V in a ring** (`llm-inference:gemma`,
  `llm-inference:gemma3n`). A sliding layer that owns its cache gets `PositionalKVCache(window = slidingWindow)`,
  so it allocates `slidingWindow` rows instead of `maxInferenceLen`; global layers and the kv-shared followers are
  unchanged (a follower reads its owner's ring). Output is the same bits as before. For Gemma 4 E2B (35 layers,
  12 sliding and 3 global cache owners, window 512) at the default `maxInferenceLen` of 4096 the KV buffers go from
  144 MiB to 60 MiB: 8 MiB to 1 MiB per sliding layer, 16 MiB per global layer as before.
- `HybridTransformerBlock.compile` leaves a block with sliding-window attention on the direct path, because the
  imperative attention of hybrid mode applies no window mask. Gemma blocks were never compiled (their FFN is not a
  `SwiGLUFFN`), so no model changes behaviour.
- **`TransformersFamilies.registry` is built from this repository's families alone** (`llm-core`): it is
  `ModelFamilyRegistry.empty + all` and no longer starts from the engine's `ModelFamilyRegistry.builtIn`. The
  registry holds the same eleven families as before, and Llama, Qwen and Gemma resolve to the same name maps;
  `TransformersFamily.nameMap` reads the family's own `nameMaps` and no longer asks the engine. This removes the
  last use of the engine's built-in family descriptors, so the engine can drop them.
- The `skainet` CLI passes the name map of `TransformersFamilies.registry` to the memory plan it prints, so the
  plan identifies weights through this repository's families and does not rely on a default in the engine.
- **The memory plan the `skainet` CLI prints matches what the CLI allocates.** The CLI passes the cost model of
  the network it builds, and plans at the length that network's KV caches are built with. Before, the engine
  estimated both from the header alone, and the numbers differed from the allocation in three ways:
  the KV cache was priced at 2 bytes per element (`bf16`) although the caches hold floats, so it now reads twice as
  large; Gemma's sliding layers were priced at the full context and its shared layers as if they owned a cache;
  and the plan used `--context` or the trained context even where the load caps the caches at 4096 positions
  (Llama, Qwen, Gemma) or ignores the flag. The plan no longer offers a TurboQuant KV cache, which the CLI cannot
  select. For Gemma 4 E2B the `kv cache` line is 60 MB.

### Fixed

- **Voxtral backbone now uses its RoPE base of 1,000,000** (`llm-inference:voxtral`). `VoxtralConfigParser` did not
  read `rope_theta` (or `norm_eps`) from `params.json`, and `VoxtralDefaults.BACKBONE` did not set a base, so the
  safetensors backbone was built with the generic default of 10,000. Both now carry the value from
  `mistralai/Voxtral-4B-TTS-2603`. The RoPE pairing is unchanged: Mistral-native checkpoints use adjacent pairs,
  which is what the backbone already applied.

- **Voxtral acoustic codes are rounded, not truncated** (`llm-inference:voxtral`). `VoxtralAcousticRuntime.generate`
  cut the scaled flow-matching sample down to an integer, where Mistral's reference rounds to the nearest of the 21
  levels, so codes came out up to one level too low. The default number of Euler steps is now 7, the reference's
  value when `params.json` gives none (it was 8).

- **A Hugging Face Llama checkpoint loaded from safetensors decodes correctly** (#483). Hugging Face stores the
  attention Q/K rows for `rotate_half` RoPE, which pairs dimension `i` with `i + headDim/2`; llama.cpp reorders those
  rows when it writes a GGUF, so a GGUF needs the adjacent pairing `(2i, 2i+1)`. The safetensors path used the GGUF
  pairing on Hugging Face rows, which scrambled positions: SmolLM2-135M-Instruct stopped after "The capital of
  France", continued `1 2 3 … 9` with ` 1 1 1 1`, and degenerated on long prompts. `GgufDecoderMetadata` has a new
  `ropeMode` (default `null`, the family's GGUF convention); `LlamaConfigParser.parse` sets it to `SPLIT_HALF`, and
  `llamaNetwork()` and the legacy `CpuAttentionBackend` follow it. The three cases now match Hugging Face
  transformers token for token (`SmolLm2SafeTensorsDecodeParityTest`, model-gated). GGUF loading is unchanged.
  `GgufDecoderMetadata` gains a constructor parameter, so code compiled against the old constructor or `copy` must be
  recompiled.
- **`LlamaConfigParser` reads `rope_theta`, `rms_norm_eps`, `bos_token_id` and `eos_token_id`** from `config.json`.
  It ignored them, so a checkpoint with a RoPE base other than 10 000 (SmolLM2 uses 100 000) or a BOS id other than
  1 (Llama 3.x uses 128000) needed a manual `copy(...)`. A list-valued `eos_token_id` still falls back to 2.
- **`skainet --context=N` is applied to Llama, Qwen and Mistral checkpoints.** The CLI printed "Context length
  capped to N" but built the network for the model's own context (capped at 4096), so the KV caches and RoPE
  tables were not smaller. The flag now caps the context the network is built with, as it already did for BitNet.
  On the Gemma and Apertus paths the flag is still ignored, and the CLI says so.

## [0.66.0] — 2026-11-30

Against engine **0.66.0**. Headline: **GGUF-BERT checkpoints load into `BertEncoderRuntime`, and the Whisper encoder
takes any batch and computes GELU exactly.** The library also moves to the engine's single storage model, which the
engine introduced in 0.65.0.

Version note: there was no 0.65 release of this library; 0.66.0 follows 0.64.2.

### Added

- **GGUF-BERT checkpoints load into `BertEncoderRuntime`** (`llm-inference:bert`): `BertGgufNameResolver` maps the
  network's parameters to llama.cpp GGUF-BERT tensor names (`token_embd`, `blk.N.attn_q`, `blk.N.ffn_up`, ...) and
  accepts both LayerNorm naming conventions found in published conversions (`token_embd_norm` / `attn_output_norm` /
  `layer_output_norm` and `output_norm` / `attn_norm` / `ffn_norm`). `BertGguf.weightFormFor(name)` is the
  `weightFormFor` for `StreamingGgufParametersLoader`: 2-D weights are relabelled `[out, in]`, quantized encoder
  weights stay packed (or are dequantized with `keepQuantizedPacked = false`), embedding tables are dequantized to
  FP32. Pass the resolver to `createBertEncoderRuntime(resolver = ...)`.

- **The Whisper encoder takes any batch** (`llm-inference:whisper`). `WhisperEncoderModel` maps
  `[batch, nMels, melFrames]` to `[batch, audioCtx, dim]`: the attention head reshapes read the batch from their input
  instead of fixing it at one. A batch of one is unchanged. Under a gradient tape the encoder trains on a batch.

### Fixed

- **Moonshine streaming: speech after a pause is no longer cut from the final transcript**
  (`moonshine_stream_jni.c`, `libskainet_moonshine_stream.so` both ABIs; released from the 0.63 line as 0.63.4).
  `finish()` ended the final text at the first sentence end, as a guard against the greedy decode starting the
  utterance over on a silent tail ("Go to the next. Go to next"). A speaker who pauses mid-command makes the model
  write a sentence end at the pause ("Play. Some jazz"), and everything after it was dropped. The text is now ended
  only at a sentence end whose next sentence starts with the first word of the utterance, which is what a restart
  looks like; a sentence that starts differently stays. Partial transcripts are unchanged.

- **Whisper computes GELU exactly** (`llm-inference:whisper`). The encoder and decoder called `ops.gelu(x)`, whose
  default is the tanh approximation; Whisper is trained with the exact (erf) form. The two differ by up to 4.7e-4 per
  activation, and through a Whisper-tiny encoder with a small classifier on top (smart-turn) that moved the output
  probability by up to 4e-3 near 0.5. All five calls now pass `approximate = false`.

### Changed

- **Engine 0.66.0** (`sk.ainet.core:*`), from 0.63.0. In 0.65.0 the engine removed its old storage layer
  (`TensorStorage`, `BufferHandle`, `DefaultBufferResolver`, the per-format source factories); 0.66.0 needed no
  source change. What changes here:
  - The export harnesses (SmolLM2, Qwen, Whisper, LFM2, Gemma 3n, FunctionGemma) and the IRPA bake tests read an
    external parameter through `ConstantSource` and the engine's `readBytes(offset, length)`, instead of resolving a
    `BufferHandle`. The copied `bytesOf` helpers shrink to one call; the harnesses that matched `BufferHandle.Owned` /
    `Floats` match `ConstantSource.Bytes` / `Floats`.
  - `GemmaSafeTensorsMappedPle` takes the per-layer table's path, offset and size from the sharded reader
    (`shardPathOf`, `absoluteDataOffset`, `sizeInBytes`) instead of `loadTensorStorageMapped`.
  - `createRandomAccessSource` (from `skainet-io-gguf`) becomes `sk.ainet.io.openRandomAccessSource`.
  - `skainet-io-iree-params` is a dependency of the modules whose harness reads constants.

## [0.64.2] — 2026-11-08

Against engine **0.63.0**, transformers-only and additive.

### Added

- **LFM2 decode step for an NPU with block-quantized weights** (`llm-inference:lfm2`): `Lfm2DecodeStep` is the
  fixed-capacity single-token step of `Lfm2CachedTensorNetwork` from an already embedded token, with its own output
  head, so one graph serves every position up to the capacity (mask and one-hot write mask as inputs, conv histories
  and K/V as explicit state). `exportLfm2DecodeStep` traces it through `DecodeStepExport.exportPorts` with Q8_0 / Q4_0
  weights kept packed and folded; `Lfm2DecodeStepExportCli` (Gradle `exportLfm2DecodeStep`) writes
  `decode_step.mlir`, the port table, the host's bf16 embedding rows and an export manifest from a verified local
  checkpoint. LFM2.5-350M with Q8_0 projections and a Q4_0 head: all 93 matmuls fold; against the FP32 model the
  logits cosine is 0.997–0.999 with the same top-1 over a 10-token sequence. Compiled with Torq 2.3.0 it is one NPU
  dispatch and runs on an SL2610 at 533 ms per step, logits cosine 0.996 to FP32 with the same top-1.
- `Lfm2DecodeStepExportCli --parameters external-bf16`: every weight as a model-scope parameter, written as BF16
  safetensors, with the parameter globals typed bf16 and converted to f32 where they load, for a GPU that serves
  weights from an archive. Writes the same port table, export manifest and embedding rows as the inline mode.
- `ShortConvLowering.MULTIPLY_SUM`: the single-token short convolution as `sum(window * taps)` instead of a grouped
  `conv1d`, numerically equal, for compilers without grouped convolutions (the decode step's default).
- `DecodeStepExport.exportPorts(inputs, dtype) { ports, ctx -> results }` (`llm-core`, jvm): the decode-step export
  over arbitrary named ports, for decoders whose state is more than K/V; `export` is built on it, unchanged.
- `loadLfm2Model(..., weightFormFor)` and `lfm2ProjectionsAs(encoding)`: load the projections requantized (e.g. Q8_0),
  the embedding, norms and convolution taps dense.

## [0.64.1] — 2026-11-07

Against engine **0.63.0**. A packaging fix: Maven Central refused the 0.64.0 deployment, so **0.64.0 was never
published** and its content (below) ships with this release.

### Fixed

- `skainet-transformers-inference-lfm2` imports the BOM as `api`: it declares `skainet-lang-core` and
  `skainet-backend-cpu` as `api` dependencies, and with the BOM only as `implementation` its POM listed both without a
  version, which Central rejects.

## [0.64.0] — 2026-11-06

Against engine **0.63.0** (block-quantized weights through StableHLO export: SKaiNET#1478 and SKaiNET#1479, plus
the Unicode Split fix in the JVM tokenizer, SKaiNET#1477). Headline: **one decode step of a KV-cache decoder as an NPU
graph with block-quantized weights** — FunctionGemma 270M runs its decode step on the Torq NPU of an SL2610 in one
dispatch, 162 ms per step against about 610 ms per token on the CPU path, with the same top-1. Plus the **LFM2**
model family and its chat frontend.

Version note: the with-past types moved to `llm-core` and the Gemma / `DecoderKvModel` nested classes are gone (see
Changed); code that constructs `ChunkContext` directly needs one change. Everything else is additive.

### Added

- **LFM2** (`llm-inference:lfm2`, `skainet-transformers-inference-lfm2`, JVM): the dense, bias-free LFM2 hybrid
  (gated causal short convolution with a fixed `[D,K]` history, grouped-query attention with per-head Q/K RMS norms
  before rotation, SiLU-gated MLP, tied head). `Lfm2Config.parse`, `loadLfm2Model` (single SafeTensors checkpoint,
  BF16 / F16 / F32 sources, full weight-manifest verification, optional checkpoint SHA-256), `Lfm2Session` with
  explicit per-layer hybrid state, and a fixed-shape StableHLO export (`Lfm2ExportHarness`, `Lfm2GenerationExport`).
  `BALANCED_FP32` RMS reduction is the default. Validated against the reference implementation of LFM2.5-350M
  (4,924,416 teacher-forced and greedy logit comparisons, exact bounded generation traces) on x86-64 and ARM64.
  `Lfm2Family` is registered in `TransformersFamilies` (#527).
- **`llm-runtime:klfm2`** (`skainet-transformers-runtime-klfm2`, JVM): the LFM2 chat frontend.
  `loadLfm2TextFrontend` byte-pins the validated LFM2.5-350M metadata by default (`Lfm2MetadataPins`; `pins = null`
  accepts other checkpoints through structural validation), renders the checkpoint's chat template (only verified
  template revisions, never relaxed), and generates greedily with streaming, stop tokens and per-request state
  isolation. An IREE path (`Lfm2IreeChatCli`, `Lfm2IreeGenerationRuntime`) runs the exported graphs (#527).
- **Decode step for an NPU with block-quantized weights** (`llm-core`, jvm): `DecodeStepExport.export(spec, dtype) { inputs, ctx -> … }`
  traces one single-token step of any KV-cache decoder with a static past, the embedding lookup left to the host, keeps
  Q8_0 / Q4_0 weights packed and folds them with the engine's `BlockQuantMatmulFusionPass`, and returns the StableHLO
  module with every argument and result named (`embedded`, `cosGlobal`/`sinGlobal`, `cosSliding`/`sinSliding`,
  `l<i>.k`/`l<i>.v`, `logits`). FunctionGemma 270M (Q8_0 projections, Q4_0 copy of the tied head, past 16) compiles
  with Torq 2.3.0 to one dispatch on its `mixed_quant_matmul` kernel and runs on an SL2610 at 162 ms per step with the
  same top-1 as the f32 reference (`TorqDecodeStepExportTest`, gated on `TORQ_DECODE_OUT` and `GEMMA_GGUF`).
- `forwardEmbeddedWithPast(embedded, rope, selfKIn, selfVIn, ctx, lmHeadWeight = null)` on `GemmaModel` and
  `DecoderKvModel`: the decode step from an already embedded token, optionally projecting with a replacement output
  weight (e.g. a differently encoded copy of a tied embedding). `forwardWithPast` delegates to it.

### Changed

- **The with-past inputs and outputs are shared** (`llm-core`, `sk.ainet.lang.nn.dsl.decoder`): `RopeTables`,
  `RopeCosSin` (tables per RoPE base: `global`, and `sliding` for Gemma 3), `ChunkContext` (`rope` plus a mask per
  layer type), `KvStepOutput` and `buildRopeCosSin(attention, position, dtype, ctx, rows)` replace
  `GemmaModel.RopeCosSin` / `ChunkContext` / `GemmaPrefillOutput` / `GemmaWithPastOutput` and
  `DecoderKvModel.RopeCosSin` / `ChunkContext` / `PrefillOutput` / `WithPastOutput`. Both models route per layer by
  `MultiHeadAttention.slidingWindow`. `RopeCosSin(cos, sin)` and `RopeCosSin(cosGlobal, sinGlobal, cosSliding,
  sinSliding)` keep the old call shapes; `ChunkContext` now takes a `RopeCosSin`. `:llm-inference:gemma` exposes
  `:llm-core` as `api`.
- Engine pin **SKaiNET 0.63.0** (`skainet-bom:0.63.0` re-exported by the BOM). The llama `ForwardScopeSteadyStateTest`
  pins the scoped decode to four ulp of each step's largest logit instead of four ulp of each value: 0.63.0 changes
  the accumulation order, so a logit of 0.0066 moves by 7.5e-9, 16 of its own ulps but under one ulp of the largest.
- Dependencies: Ktor 3.6.1 (#525), kotlinx-io 0.9.2 (#526), logback 1.6.6 (#523).

## [0.63.3] — 2026-10-28

Against engine **0.62.0**, transformers-only and additive. The Android runtime (`runtime-iree-android`) gains an
external-decoder hook for streaming Moonshine, next to 0.63.2's external encoder; it still depends on nothing but the
Kotlin standard library.

### Added

- **Moonshine streaming: external decoder hook** (`moonshine_stream_jni.c`, `libskainet_moonshine_stream.so` both
  ABIs). A prefill path of the form `ext:<library.so>|<model dir>` replaces the prefill and step graphs with a native
  library loaded by `dlopen` that exports `moonshine_ext_decoder()` (ABI 1: `create(dir, vocab, dim, maxtok)`,
  `cross(memory, rows)`, `reset`, `step(embedded token, logits)`, `destroy`). The streaming loop, greedy choice, token
  budgets, repeat guard and text handling stay in the runtime, and partial transcripts keep their locked prefix
  (`cross` refreshes the memory without dropping decoded tokens). The step path is then ignored; with both sides
  external no params archive is needed. Without the prefix nothing changes: the IREE step moved into one helper,
  behaviour identical (444/444 transcripts identical on the external-encoder + Vulkan-decoder path). Checked on an
  arm32 device over 444 German commands with an external encoder and decoder on an accelerator outside IREE: 13.5 %
  WER, transcript 238 ms after the end of the audio (p50; 1080 ms with the Vulkan decoder), no GPU use.
- `native/moonshine_stream_check.c`: `MOONSHINE_DEC` replaces the prefill path (e.g. an `ext:` decoder).

## [0.63.2] — 2026-10-27

Against engine **0.62.0**, transformers-only and additive. The Android runtime (`runtime-iree-android`) gains an
external-encoder hook for streaming Moonshine; it still depends on nothing but the Kotlin standard library.

### Added

- **Moonshine streaming: external encoder hook** (`moonshine_stream_jni.c`, `libskainet_moonshine_stream.so` both
  ABIs). An encoder path of the form `ext:<library.so>|<model dir>` replaces the frontend, encoder and adapter graphs
  with a native library loaded by `dlopen` that exports `moonshine_ext_encoder()` (ABI 1: one whole window of audio
  in, the window's 64 memory rows out). An accelerator outside IREE can then run the encoder side while the decoder
  stays on the IREE device (Vulkan or CPU). A bare library name resolves among the app's own native libraries. Without
  the prefix nothing changes; `IreeMoonshineStream` passes the path through, so the Kotlin API is unchanged.
  Checked on an arm32 Mali device over 444 German commands with an external encoder: 13.1 % WER against 13.9 % for
  the all-Vulkan path from the same library.
- `native/moonshine_stream_check.c`: `MOONSHINE_ENC` replaces the encoder path (e.g. an `ext:` encoder).

## [0.63.1] — 2026-10-22

Against engine **0.62.0**, transformers-only and additive. The Android runtime (`runtime-iree-android`) gains the
incremental Moonshine frontend and a generic single-module IREE runner; it still depends on nothing but the Kotlin
standard library.

### Changed

- **Moonshine streaming: incremental frontend** (`moonshine_stream_jni.c`, `libskainet_moonshine_stream.so` both
  ABIs). With an optional `frontend_step.vmfb` next to `frontend.vmfb` (the frontend exported with
  `MOONSHINE_FE_SAMPLES=6400`) the frontend runs in 0.32 s chunks as the audio arrives, windows run only the encoder
  and adapter on cached features, and frames that can only see zero padding take the frontend's constant silence
  feature. On an arm32 Mali device, 40 German commands paced like a microphone, against 0.62.2: features
  bit-identical (141/141 windows), transcripts identical (40/40), the end-of-utterance flush p50 319 → 172 ms, end of
  audio → final text p50 −275 ms. Without the file nothing changes. `IreeMoonshineStream.OPTIONAL_FILE_NAMES` names
  it; `stats()` gains `feStepCalls` / `feStepMs`.

### Added

- `native/moonshine_stream_check.c`: drives `libskainet_moonshine_stream.so` on a device without an app (fake
  JNIEnv), feeding PCM files paced like a microphone and printing transcript and stats per file.

- **`IreeModuleRunner` + `libskainet_iree_module.so`** (`runtime-iree-android`, `arm64-v8a` / `armeabi-v7a`,
  CPU and Vulkan drivers): a generic single-shot runner for one compiled IREE module — one float32 tensor in,
  one float32 tensor out, weights from an optional `.irpa` (scope `model`). For batch cartridges such as the
  `detection-yolov8-iree` blueprint, which extracts the `.so` from this AAR. `FloatTensor` carries data + shape.

### Fixed

- `native/build-moonshine-stream.sh` always passes `CMAKE_C_FLAGS`, so a plain build after a `GEOMETRY=…` one no
  longer keeps the previous flags from the CMake cache.

## [0.63.0] — 2026-10-21

Against engine **0.62.0** (the JVM ↔ Kotlin/Wasm parity release: every kernel on the wasm tier, resident
activations, fused attention / norms / softmax through FFM on the JVM and in the SIMD128 sidecar, browser IO
parity, `skainet-data-source` on JS and wasm). Headline: **expert heads and routing for Laya** — a decision
head fine-tuned on top of the frozen encoder loads on its own, any number of heads share one encoder pass
per question, a prompted router picks one per request, and a mixture stands behind the typed decision
contract. Verified against the published layaMOE evaluation. Plus the whisper StableHLO export as a shipped
CLI.

Version note: every API change is additive. The Laya Q8_0 lane on the desktop JVM with
`skainet-backend-native-cpu` on the classpath needs engine 0.62.1 (SKaiNET #1436: the native Q8_0 / Q4_0 /
Q5_0 / Q5_1 bindings zeroed every row but the last of a multi-row product); the FP32 lane and the browser's
Q8_0 lane are unaffected.

### Added

- **iree-android: a Whisper session over the `WhisperExportCli` graphs** — `IreeWhisperSession` with the prebuilt `libskainet_whisper_session.so`, the README section and `IreeWhisperContractTest` (#512).
- **Whisper export ships as `WhisperExportCli`** in the whisper module's `jvmMain` (was `jvmTest`), like `MoonshineV2ExportCli`: `WhisperExportHarness` is configurable (`WhisperConfig` + `WhisperExportOptions`: audio context, KV length, prompt length, manifest language, parameter scope), `configFromHf` reads geometry and vocabulary from a Hugging Face `config.json` (tiny, base, small and `*.en`), and the Gradle task `exportWhisper` is env-driven (`WHISPER_MODEL_DIR`, `WHISPER_OUT_DIR`, `WHISPER_AUDIO_CTX`, `WHISPER_MAX_POSITIONS`, `WHISPER_LANGUAGE`), so a blueprint can produce the encoder, masked prefill and KV-step graphs with one merged `params.irpa` from the released artifact (#510).

- **Expert heads and routing for Laya** (`sk.ainet.models.laya`): a Laya decision head can be loaded on its own and run on the base model's encoder output. `LayaExpertLoader.load(metaJson, weights, base, ctx)` binds an `expert.safetensors` (the `type_emb.*` / `head.*` / `scorer.*` tensors of a head copied from the base checkpoint and fine-tuned for a domain) with its `expert.json` (name, domains, calibration temperatures) into a `LayaExpert`; `LayaWeightPreparation.prepareHead` and `LayaDecisionModel.buildHead` are the steps underneath, and a head prepared on its own reproduces the base model bit for bit. `LayaDecisionModel.logitsFrom` / `logitsBatchFrom` and `LayaAgent.encodeFor` / `logitsFrom` run any `LayaDecisionHead` on an encoder output computed once, so several heads answer the same sequences for one encoder pass each. `LayaRouterSpec` is the prompted router (the base head answers a choice over kinds of text with descriptions; kind → expert; threshold; `general` fallback), `LayaMixtureAgent.decide(state, questions, expert, compare)` routes and answers with the chosen head (forced head reported as overridden; `compare` adds the base head's answers on the same encoder output; encoder and head timings), and `LayaMixtureDecisionAdapter` puts a mixture behind the typed decision contract with `onRouted` reporting the head that answered. Verified against the published evaluation of layaMOE (gated `LayaMoeEvalTest`, fixtures under `laya-moe/`, Apache-2.0).
- `LayaAgent.decide` / `decideAll` / `logitsFor` overloads that take a head and a decoder; `LayaAgent.decodeAll`; `LayaDecisionModel.encodeBatch(sequences, padId)` returning a `LayaEncodedBatch`; `LayaDecisionModel.defaultHead`. The existing signatures are unchanged.

### Changed

- Engine pin **SKaiNET 0.62.0** (`skainet-bom:0.62.0` re-exported by the BOM); kotest 6.2.6. The llama `ForwardScopeSteadyStateTest` pins the scoped decode to within four ulp of the unscoped one instead of raw-bit identity: since 0.62.0 the JVM ops route slab-backed and heap activations through kernels whose accumulation order can differ by one ulp.
- `LayaEncoderConfig.requireSupported()` accepts `position_embedding_type: "absolute"` beside `"sans_pos"`: ModernBERT positions are rotary whatever the field says, and transformers 5 exports (`convaiinnovations/laya-typed-decisions`) write `absolute`. The English checkpoint loads and its `sequences.json` section reproduces (gated on `LAYA_TYPED_DECISIONS_PATH`).

## [0.62.2] — 2026-10-18

Against engine **0.61.0**, a transformers-only fix: the Android runtime's streaming Moonshine libraries
(`libskainet_moonshine_stream.so`, both ABIs) are rebuilt with the utterance-start fix. The source fix was
merged after 0.62.1 and the prebuilt libraries were not rebuilt with it, so the 0.62.0 and 0.62.1 AARs carry the old
code. Nothing else changes; the BOM re-exports `skainet-bom:0.61.0`.

### Fixed

- **Moonshine streaming: no zero-audio context at the utterance start** (`moonshine_stream_jni.c`). The first
  encoder window fed the frontend four frames of zero samples as left context; past the first convolution's bias those
  are non-zero features where the model zero-pads, which corrupted the first memory rows and, through attention, whole
  transcripts (an empty final for "Fail again, fail better."). The window at frame 0 now starts at sample 0 and keeps
  its first 64 frontend frames. Finals on the test clips match the reference model. (#500)

## [0.62.1] — 2026-10-17

Against engine **0.61.0**, a transformers-only fix: the JVM Laya loader overload is a member again
(0.62.0 had made it an extension, which no existing caller imported). Nothing else changes; the BOM
re-exports `skainet-bom:0.61.0`.

### Fixed

- **`LayaModelLoader.load(directory: Path, …)` is a member again.** 0.62.0 had turned the JVM
  convenience into an extension function on the common `LayaModelLoader` object; an extension needs
  an explicit `import sk.ainet.models.laya.load`, so every existing Kotlin caller of
  `LayaModelLoader.load(dir, ctx, exactGelu = true)` stopped compiling against 0.62.0 — the opposite
  of the source compatibility 0.62.0 claimed. `LayaModelLoader` is now an `expect` object: the common
  `load(files, weights, ctx, …)` is unchanged on every target, and the JVM `actual` adds
  `load(directory, ctx, exactGelu, weightFormFor)` as a member, `@JvmOverloads` so that Java callers
  get the 0.61 `load(Path, ExecutionContext, boolean)` signature back as well.

## [0.62.0] — 2026-10-17

**Laya on the packed Q8_0 lane.** Against engine **0.61.0** (SKEEP-007, the browser lane:
quantize-at-load for the SafeTensors and GGUF loaders, the `skainet-backend-wasm-simd` SIMD128
sidecar, packed-weight dispatch order). The Laya loader is common code over a `RandomAccessSource`,
and `LayaWeightForms.q8_0For` quantizes the encoder and head projections and the token table to
Q8_0 at load — about a quarter of the FP32 bytes, served by the packed kernels on every tier. A
decision-quality gate (every fixture choice agrees with FP32, no value shifts by more than 0.05,
measured 0.035) is the contract of that lane. The BOM re-exports `skainet-bom:0.61.0`. Engine
0.61.0 removed its SKEEP-006 compatibility aliases as scheduled; nothing here referenced them. The
transformers SKEEP-006 schedule moves by one more minor (see *Deprecated*).

### Added

- **Laya on the packed Q8_0 lane** (SKEEP-007 Tier 2 consumer). `LayaModelLoader.load` is common code: the four side files as text plus a `RandomAccessSource` for `model.safetensors`, so the JVM, Android and browser builds share one loader; the JVM `load(directory: Path, …)` is now an extension over it (source-compatible). `weightForm` / `weightFormFor` pass through to the engine's SafeTensors loader, and `LayaWeightForms.q8_0For` quantizes the encoder and head projections and the 256k × 768 token table to Q8_0 at load — about a quarter of the FP32 bytes, served by the packed kernels on every tier. `LayaWeightPreparation` splits the fused `Wqkv` / `Wi` / `in_proj` matrices in their packed form (row blocks are contiguous byte ranges) and wraps the token table as a `PackedRowDequantTensorData`, so the embedding reads rows on demand.
- **Decision-quality gate for the quantized lane**: `LayaQuantizedParityTest` (model-gated) requires every `predict.json` choice of the Q8_0 agent to agree with the FP32 agent's and no probability, score, noul value or confidence to shift by more than 0.05 (`LAYA_Q8_TOL`; measured 2026-10-16 on the multilingual checkpoint: 5/5 choices agree, 45 values, max shift 0.035). FP32 parity (1.5e-4) remains the contract of the reference lane. On the eager JVM path the Q8_0 lane is a memory measure, not a speed one — the row-major packed kernels run one activation row at a time, so the six fixture cases take 173 s against 69 s in FP32 on a 12-core laptop; the speed comes with the browser sidecar and the compiled lane.

### Changed

- **Engine 0.61.0.** The version catalog moves `sk.ainet.core:*` to 0.61.0; the new
  `skainet-backend-wasm-simd` module is available to browser builds through the engine BOM.

### Deprecated

- **Schedule moved by one more minor.** The SKEEP-006 legacy surface (`GGUFTokenizer` and its
  strategies, `TokenizerType`, `SentencePieceSpecialTokens`, `TekkenTokenizerAdapter`, `ModelRegistry`,
  the `sk.ainet.apps.kllama.GGUFTokenizer` alias) stays at WARNING in 0.62, goes to ERROR in 0.63
  and leaves in 0.64; `TokenizerFactory` and the `sk.ainet.apps.llm.Tokenizer` sub-interface are
  deprecated in 0.63 and removed in 0.64. This release carries the engine bump and the quantized
  Laya lane; the runtimes, CLIs and benchmarks still reach the engine through the factory, and that
  migration stays a release of its own.

## [0.61.0] — 2026-10-16

**Padded batches for the encoders.** Against engine **0.60.0**, which gives
`scaledDotProductAttention` key lengths, a window and a right context carried as op metadata
(`maskKind`) and a `skainet.sdpa` composite for fused attention kernels. BERT-class encoders and the
Laya decision models run the sequences of one request as right-padded batches (#490): one attention
node per layer takes the batch's lengths instead of a dense `[b, 1, S, S]` mask, the lengths are a
graph input on the compiled path, and the Laya adapter reports `batchSupport = true`. Parity holds
(the multilingual predict fixtures reproduce through the batched path, 55 values, max |diff| 4.99e-5;
batched vs single logits within 1.9e-6). On the eager FP32 CPU path a batch saves about 10 % per
question at best, since that path is compute-bound; the gain is for the compiled lane and for
accelerators. The BOM re-exports `skainet-bom:0.60.0`. Engine 0.60.0 made its io-core compatibility
aliases errors; the transformers SKEEP-006 schedule moves by one more minor (see *Deprecated*).

### Added

- **Padded batches for the encoders** (#490): `PaddedBatch` (`transformer-core`) describes a
  right-padded batch flattened into rows, `row = sequence * seqLen + position`. Every row-wise module
  stays unchanged; `MultiHeadAttention` and `BertEmbeddings` implement `PaddedBatchAware` and, under
  `withPaddedBatch(model, batch) { … }`, run attention as `[batch, heads, seqLen, headDim]` with the
  batch's lengths passed to the engine's `scaledDotProductAttention(keyLengths, window, rightContext)`
  (engine 0.60): padded keys are excluded by the op's rule and the recorded node carries `maskKind`
  metadata instead of a dense `[b, 1, S, S]` mask. The single-sequence path is untouched.
- `BertEncoderRuntime.forwardBatch`, `encodeBatch(tokenIds, seqLen, attentionMask)` (the layout
  `BatchTokenizer.encodeBatch` produces) and `encodePadded(tokenIds, seqLen, lengths)`: masked mean or
  CLS pooling over the real rows, projection and L2 normalization per sequence, on the DIRECT and the
  OPTIMIZED path (the lengths are a graph input, one compiled graph per `batch × seqLen`). Each
  embedding equals the single-sequence `encode` within 1e-5 on the synthetic checkpoints.
- `LayaDecisionModel.encodeBatch` / `hiddenBatch` / `logitsBatch` (REQ-EXE-005) and
  `LayaAgent.logitsFor`: the questions of one request run as padded batches under
  `LayaAgent.maxBatchTokens` (default 4096 tokens per pass); `decideAll` uses them, `decide` keeps the
  unpadded single pass. `LayaDecisionAdapter.predict` packs every question first, batches the ones
  that fit and reports `batchSupport = true`.

### Changed

- **Engine 0.60.0** (`scaledDotProductAttention` with `keyLengths`, `window`, `rightContext`;
  `skainet.sdpa` composite). The version catalog moves `sk.ainet.core:*` to 0.60.0.

### Deprecated

- **Schedule moved by one more minor.** The SKEEP-006 legacy surface (`GGUFTokenizer` and its
  strategies, `TokenizerType`, `SentencePieceSpecialTokens`, `TekkenTokenizerAdapter`, `ModelRegistry`,
  the `sk.ainet.apps.kllama.GGUFTokenizer` alias) stays at WARNING in 0.61, goes to ERROR in 0.62
  and leaves in 0.63; `TokenizerFactory` and the `sk.ainet.apps.llm.Tokenizer` sub-interface are
  deprecated in 0.62 and removed in 0.63. The runtimes, CLIs and benchmarks still reach the engine
  through the factory; this release carries the engine bump and the batched encoders, and that
  migration stays a release of its own. The engine's own io-core aliases (`sk.ainet.io.tokenizer.*`,
  `sk.ainet.io.model.ModelFormat`, the weight name maps) are errors since engine 0.60.0; the two
  tests here that still imported `sk.ainet.io.tokenizer.SentencePieceTokenizer` use the
  `sk.ainet.frontend.tokenizer` home.

## [0.60.0] — 2026-10-15

**Exact GELU from the engine.** Against engine **0.59.0**, which makes `erf` a first-class op and
gives `gelu` an `approximate` flag carried as op metadata. Laya's decision models now run their
exact GELU through `gelu(approximate = false)` instead of a host-side loop per FFN per layer, so the
activation is a regular op on the compiled path (graph executor, backward rule, StableHLO `chlo.erf`
or `skainet.gelu` composite) and the multilingual predict fixtures still reproduce (55 values,
max |diff| 4.99e-5). The BOM re-exports `skainet-bom:0.59.0`. The SKEEP-006 deprecation schedule
moves by one more minor (see *Deprecated*).

### Changed

- **Engine 0.59.0.** The version catalog moves `sk.ainet.core:*` to 0.59.0.
- **Laya's exact GELU is the engine op.** `LayaGelu` calls `gelu(approximate = false)` (new in
  engine 0.59.0) instead of copying every activation to the host, applying erf there and copying
  it back; `exactGelu = true` keeps its meaning and the parity gates are unchanged. The activation
  is now a regular op on the compiled path (graph executor, backward rule, StableHLO export), and
  the 22-layer encoder no longer pays 44 host round trips per decision. `LayaGelu.geluErf` /
  `erf` stay as the double-precision reference the engine kernel is checked against.

### Deprecated

- **Schedule moved by one more minor.** The SKEEP-006 legacy surface (`GGUFTokenizer` and its
  strategies, `TokenizerType`, `SentencePieceSpecialTokens`, `TekkenTokenizerAdapter`, `ModelRegistry`,
  the `sk.ainet.apps.kllama.GGUFTokenizer` alias) stays at WARNING in 0.60, goes to ERROR in 0.61
  and leaves in 0.62; `TokenizerFactory` and the `sk.ainet.apps.llm.Tokenizer` sub-interface are
  deprecated in 0.61 and removed in 0.62. The runtimes, CLIs and benchmarks still reach the engine
  through the factory (about thirty main-source files); that migration is a release of its own and
  did not fit next to the engine bump. This matches the engine, whose io-core aliases also stay at
  WARNING in 0.59.

## [0.59.0] — 2026-10-13

**Typed decisions.** Three new modules on the JVM path, against engine **0.58.0**: the
`sk.ainet.decisions` contract (choice, score, boolean probability; accepted, abstained or failed,
never a silent guess), the runtime that validates a request and applies the caller's acceptance
policy, and **Laya** (mmBERT-base encoder + decision head, Apache 2.0) as the first
`DecisionAdapter`, verified against the reference fixtures of the multilingual checkpoint. A Kotlin
DSL (`decisionSchema { }`, `decisionRequest { }`, `acceptancePolicy { }`) and typed readback on
`DecisionResult` round it off. `HuggingFaceBPETokenizer` is gone; the remaining SKEEP-006
deprecations move one minor (see *Deprecated*). No engine bump: the BOM re-exports `skainet-bom:0.58.0`.

### Added

- **Typed decisions and the Laya adapter.** Three new modules bring decision models
  ("System 1": a typed answer instead of generated text) to the JVM path:
  - `skainet-transformers-decisions-api` (`sk.ainet.decisions`, no engine dependency): a
    `DecisionRequest` carries a text or structured state and up to 64 questions of three
    primitives, `ChoiceQuestion` (one option out of a list), `ScoreQuestion` (an ordinal scale)
    and `BooleanProbabilityQuestion` (P(statement is true)). Every question ends in a
    `QuestionOutcome`: `Accepted(decision)`, `Abstained(reason, candidate)` or `Failed(error)`,
    never a silent guess; an `AcceptancePolicy` sets the inclusive confidence, margin and
    probability thresholds. `Provenance` records model, policy, preprocessing version, calibration
    status and per-question packing traces.
  - `skainet-transformers-decisions-runtime`: `DecisionRuntime(adapters).openSession(model)
    .decide(request, policy)` validates the request against the adapter's `AdapterCapabilities`
    and applies the policy (`AcceptanceEngine`); `FakeAdapter`-based conformance tests document
    the contract any adapter must meet.
  - `skainet-transformers-inference-laya` (`sk.ainet.models.laya`): the Laya multilingual
    checkpoint (mmBERT-base encoder, two-layer decision head, type embedding and scorer; Apache
    2.0, Convai Innovations) as a `DecisionAdapter`. Preprocessing is a port of the reference
    `build_sequence` (CPython `json.dumps` parity included), the encoder runs on the FP32 CPU
    path with exact (erf) GELU, and the JVM `LayaModelLoader` reads the SafeTensors directory.
    Verified against the reference fixtures shipped with the checkpoint: 26/26 sequences, a
    40-text tokenizer corpus and the six `predict.json` cases within 5e-5. The Metaspace BPE
    tokenizer and the added-token `lstrip` flag it needs are engine 0.58.0 features (SKEEP-006).
- **Decision DSL** (`sk.ainet.decisions.dsl`, in `decisions-api`): `decisionSchema(id) { }` declares
  the questions, policy and model once and stamps out a `DecisionRequest` per state;
  `decisionRequest(id) { }` and `acceptancePolicy(id, version) { }` build a single request or policy;
  `choice`/`score`/`probability` take blocks or varargs. `decisions-runtime` adds
  `DecisionRuntime.openSession(schema)` and `DecisionSession.decide(schema, requestId, state)`.
  Typed readback on `DecisionResult`: `choice(id)`, `score(id)`, `boolean(id)` (null when abstained
  or failed), `probabilityTrue(id)`, `outcome.candidate`, `accepted(id)`, `isComplete`, `summary()`.
  The DSL produces the same data classes as the constructors, so nothing changes on the wire.

### Removed

- `HuggingFaceBPETokenizer` (deprecated in 0.58 with no callers; the engine's `QwenByteLevelBpeTokenizer`
  and `MetaspaceBpeTokenizer` replace it through `TokenizerFactory.fromTokenizerJsonString`).

### Deprecated

- **Schedule moved by one minor.** The remaining SKEEP-006 legacy surface (`GGUFTokenizer` and its
  strategies, `TokenizerType`, `SentencePieceSpecialTokens`, `TekkenTokenizerAdapter`, `ModelRegistry`,
  the `sk.ainet.apps.kllama.GGUFTokenizer` alias) stays at WARNING in 0.59, goes to ERROR in 0.60
  and leaves in 0.61; `TokenizerFactory` and the `sk.ainet.apps.llm.Tokenizer` sub-interface are
  deprecated in 0.60 and removed in 0.61. The runtimes, CLIs and benchmarks still reach the engine
  through the factory, and moving them is a release of its own.

## [0.58.0] — 2026-10-13

Lock-step with **SKaiNET engine 0.58.0** (input front ends and model identity, SKEEP-006). The
tokenizers move into the engine; this release makes every transformers path consume them and
introduces the family descriptors that replace the `ModelFamily` enum. Java binaries built against
0.57 must be recompiled (see *Binary compatibility*).

The three tokenizer fixes below are the Lane 2 work of the `tokenizer.json` parity gate (#471),
contributed by [@Sehul07](https://github.com/Sehul07) in #480, #481 and #482.

### Fixed

- **`GGUFTokenizer.fromTokenizerJson` reads array-form merges** (#472). `tokenizers` 0.20+ writes
  each BPE merge as `["a", "b"]` instead of `"a b"`; the merges block was only parsed in the string
  form, so every merge of a modern `tokenizer.json` was dropped and encoding fell back to
  character-by-character merges in vocabulary order. Both forms now produce the same ranks.
- **`GGUFTokenizer.fromTokenizerJson` honours the Metaspace `prepend_scheme`** (#473). The JSON path
  assumed that no `▁` is prepended to the first word; files that declare
  `"prepend_scheme": "always"` (or a legacy `Prepend` normalizer) encoded the first word one id off
  from the reference. Gemma 4, which declares neither, is unchanged.
- **`BPEStrategy.preprocess` applies the full byte-to-unicode table** (#474). Only spaces were
  mapped to `Ġ`; newlines, tabs and every non-ASCII character were passed through as is, so their
  byte-level vocabulary entries (`Ċ`, `ĉ`, `Ã¼`, …) never matched and they encoded as unknown.
  `postprocess` already had the inverse table; the forward pass now uses the same one.

### Changed

- **Tokenization is the engine's job (SKEEP-006).** `sk.ainet.apps.llm.Tokenizer` is now a
  sub-interface of the engine's `sk.ainet.frontend.text.Tokenizer` (same `encode` / `decode`,
  plus `vocabulary`, `specialTokens`, the `addSpecialTokens` / `skipSpecialTokens` overloads
  and `decodeToken`; the `-1` bos/eos sentinels and `decode(Int)` stay for two releases).
  `TokenizerFactory` is engine-backed on every path — byte-level BPE, Metaspace BPE, SentencePiece,
  Unigram, WordPiece, Tekken — and gains `fromTekkenJson`, `resolve(view)` and `fromCheckpoint(view)`;
  `GemmaStopTokens.resolve` accepts any engine tokenizer. Every runtime, CLI, Java facade and
  benchmark now resolves its tokenizer through the factory: kgemma (`GemmaChatModel`,
  `FunctionGemma`, CLI), kllama (JVM / native / browser CLIs, `KLlamaJava`), `gemma-iree`,
  `llm-performance`, `skainet-cli`, `skainet-decode-core`; the bert Java facade and
  `BertEmbeddingModel` use the engine `WordPieceTokenizer`. SafeTensors paths also read
  `tokenizer_config.json`. Token ids on the former legacy paths change to the reference ids.
- **Families are descriptors.** `sk.ainet.apps.llm.families.TransformersFamilies` (Llama, Qwen,
  Gemma, Apertus, BitNet, BERT, Voxtral, Whisper, Moonshine, T5) replaces the `ModelFamily` enum
  and `ModelRegistry.detect`; `GGUFModelInfo.identity` / `.view` expose the engine identity and
  checkpoint view. `skainet-cli` and `skainet-decode-core` switch on the string family.
- Engine pin `skainet 0.57.0 → 0.58.0`; new dependency aliases
  `skainet-model-identity`, `skainet-frontend-core`, `skainet-frontend-text`.

### Binary compatibility

- The JVM dumps of `llm-core`, `bert`, `voxtral`, `kgemma` and `kllama` show signature changes,
  not removals: `Tokenizer.getBosTokenId()` / `getEosTokenId()` now return the boxed `Integer`
  the engine contract declares (Kotlin and Java sources compile unchanged; Java binaries built
  against 0.57 must be recompiled), `GemmaStopTokens.resolve` takes the engine `Tokenizer`,
  `KBertSession` takes the engine `WordPieceTokenizer`, and the constructors of the deprecated
  `SentencePieceSpecialTokens` / `TekkenTokenizerAdapter` name the engine classes behind the
  former `sk.ainet.io.tokenizer` aliases.

### Deprecated (WARNING; ERROR in 0.59; removed in 0.60)

- `GGUFTokenizer`, its strategies (`BPEStrategy`, `SentencePieceStrategy`, `WordPieceStrategy`,
  `UnknownStrategy`), `TokenizerType` / `TokenizerStrategy`, `HuggingFaceBPETokenizer`
  (removed in 0.59, no callers), `SentencePieceSpecialTokens`, bert `HuggingFaceTokenizer` /
  `TokenizerOutput`, `TekkenTokenizerAdapter` (now reads bos/eos/vocab size from the file),
  the kllama `GGUFTokenizer` alias, the `ModelFamily` enum and `ModelRegistry`. Behaviour of the
  deprecated classes is unchanged; they are never silently forwarded to the engine (FE-D-01).
  The `androidNativeArm32` `NativeFunctionGemma` keeps the legacy GGUF parser until that target
  has a random-access file source.

## [0.57.1] — 2026-09-27

Ships against **SKaiNET engine 0.57.0**: this release touches only the Android IREE runtime's
streaming Moonshine path, no engine API.

### Changed

- **The streaming partial decode now has a real-time budget.** On an ARM Android device with a Mali GPU the stream did
  not keep up with the microphone: per 0.88 s hop it spent ~350 ms on the encoder window and another
  ~350 ms on a prefill plus greedy steps, so it ran at 1.2–1.45× real time and the whole backlog was
  still owed at the moment the user stopped speaking. The encoder path is mandatory — it builds the
  cross memory the final transcript is decoded from — but the decode hops only produce text to show
  while the user is still talking, and `finish()` re-decodes from that memory regardless. Past
  `MOONSHINE_LAG_BUDGET_MS` (default 250) the window runs and the decode is skipped, which provably
  cannot change the final result. Measured on that device: RTF 1.23 → 0.67, drain 656 ms → 6 ms. Verified
  against a 444-utterance German evaluation set: on 311 comparable rows 310 final transcripts were
  byte-identical, and the single difference is a runaway repetition on both sides. The budget is disabled when `MOONSHINE_FAST_FINISH` is on, where the
  incremental result *is* the answer.

### Added

- **`IreeMoonshineStream.stats()`** — what the last `finish()` cost, by stage. These numbers only ever
  went to logcat, so a caller that wanted to know where recognition spent its time had to scrape the
  device log. Now: the flush/decode split of the final decode, how far the stream fell behind the
  microphone, how many partial decodes the budget gave up, encoder windows and decode hops run, and the
  utterance's size in frames, tokens and milliseconds. A `timeline` entry carries each event with its
  timestamp and cost (`w`/`p`/`h`/`d` records), so the shape of an utterance can be drawn rather than
  only totalled. A string map rather than a typed record on purpose: the values cross two more
  artifacts before anything consumes them, and adding a counter must not change a signature on the way.

- **Audio that arrives before a run is open is held instead of dropped.** `sendAudioChunk` was
  `activeRun?.feed(...)`: with no run open the chunk vanished silently. Opening a run costs 229 ms of
  the 259 ms measured between a push-to-talk trigger and the first recorded sample, and a host that
  waited for it lost that much speech off the *front* — enough to swallow the first word of an
  utterance entirely. Chunks now go into a pre-roll, bounded to 1 s keeping the newest
  and discarded entirely past 2 s of age, and are fed in order once the run opens. Measured: 259 ms →
  68 ms, and an utterance whose first word was previously lost transcribes in full.

## [0.57.0] — 2026-09-25

Lock-step with **SKaiNET engine 0.57.0**. Headline: **Qwen on the compiled IREE KV path**: the
qwen-kv-v1 export, runtime and templates, with Qwen3-0.6B verified token-for-token against llama.cpp
on host IREE; on-device validation is still to come (see the entry below for exact status).

### Changed

- **Engine 0.57.0, Kotlin 2.4.20** (#453). The engine fixes the StableHLO export of an explicit
  attention mask under grouped-query attention and onto a dynamic key length (SKaiNET#1302), and
  makes kotlinx-io part of `skainet-data-source`'s API. This repo moves to Kotlin 2.4.20 with it.
- **Dependencies**: Ktor client 3.6.0 (#448), kctfork 0.14.0 (#449), jackson-databind 2.22.3 (#454).

### Added

- **FunctionGemma export contract carries the embedding geometry** (#452). `FunctionGemmaSpec` gains
  `vocabSize` (default 262144), `nHeads`, `hiddenSize` and `slidingWindow`, and `manifest.json` emits
  them, so `IreeKvSpec.fromManifest` no longer falls back to the stock constants. The export CLI reads
  the vocabulary size from the checkpoint's `token_embd.weight` (`GEMMA_VOCAB` overrides): a fine-tune
  that added special tokens has more rows, and the native KV session locates the embedding table by
  `vocabSize × hiddenSize` bytes and clamps ids ≥ `vocabSize` to 0, so with the stock constant those
  tokens would silently have become token 0. `IreeKvSpec.functionGemma270m` takes `vocabSize`.

### Fixed

- **Stale `functiongemma` API dump.** #452 changed the public API without re-dumping it, so
  `apiCheck` failed on `develop`; refreshed in #453.

### Added — Qwen on the compiled IREE KV path (closes #411, #409)

Status in this release: Qwen3-0.6B exports, compiles for Vulkan (valhall4) and arm32, and matches
mainline llama.cpp's 32 greedy tokens on host IREE (`QwenVmfbParityTest`). Not yet run on a device.
Qwen2.5-0.5B export is blocked by a SKaiNET core gap (attention bias does not externalize).

- **`IreeKvSession` / `IreeKvSpec` generalized for GQA and single-RoPE-base models**
  (`llm-runtime:iree-android`): `nKvHeads` may now be any value with `nHeads % nKvHeads == 0`
  (grouped-query attention — Qwen2.5-0.5B nKvHeads=2, Qwen3-0.6B nKvHeads=8), not just
  FunctionGemma's plain multi-head `nKvHeads == 1`. `globalLayerPeriod == 1` (every layer
  "global") skips building the sliding-side RoPE/mask tensors entirely for models with no
  sliding-window/global split — the qwen-kv-v1 shape. New optional `IreeKvSpec.maskHeads`
  (`0` = `nHeads`, the default and FunctionGemma's per-head mask; `1` = one head-shared chunk mask
  `[1, 1, C, past+C]`, what the Qwen factories and `manifest.json` set, read by `fromManifest`);
  the mask rows never depended on the head, so this only shrinks the buffer. The 11-argument
  constructor stays (`@JvmOverloads`). `nativeCreate` opens one shared IREE session
  when the same vmfb+irpa path is passed for all three graphs — the merged-module design a
  three-archive-per-model contract can't fit in a 32-bit process. `IreeKvSpec.qwen25_05bInstruct()`
  / `qwen3_06b()` factories. FunctionGemma's behaviour and binary compatibility are unchanged.
- **`DecoderKvModel`** (`llm-core`): an architecture-neutral KV-cache decode path
  (`forwardPrefillAt` / `forwardPrefillWithPast` / `forwardWithPast`) over any
  `decoderTransformerNetwork`-built module — the `GemmaModel` with-past forwards, generalized:
  GQA-native SDPA (no `expandKV`), Q/K/V/O projection bias support, one RoPE base, no sandwich
  norms/PLE/softcapping. Verified numerically identical to the eager reference path.
- **`QwenKvArch` / `QwenKvContract`** (`llm-inference:qwen`, commonMain): the qwen-kv-v1
  manifest contract (`manifest.json` emission, arg/output orders for `qwen_prefill_at` /
  `qwen_prefill_with_past` / `qwen_with_past`), architecture facts derived from the loaded
  checkpoint (GQA, QK-norm, attention bias) rather than hardcoded per model.
- **`QwenExportHarness` / `QwenExportCli`** (`llm-inference:qwen`, jvmMain,
  `:llm-inference:qwen:exportQwen`): traces the three qwen-kv-v1 graphs from a Qwen2/Qwen3 GGUF
  and emits StableHLO MLIR + bf16 safetensors + `manifest.json`, following
  `FunctionGemmaExportHarness`'s structure. Verified against both real checkpoints: Qwen3-0.6B
  exports correctly end to end (all three graphs, real weights, dynamic KV-cache dims). **Known
  gap**: Qwen2.5-0.5B-Instruct's attention bias does not externalize as a baked weight during
  tracing — it leaks into the compiled function's signature as a runtime argument instead (a
  SKaiNET core tracer gap: `ModuleParameter.BiasParameter` isn't recognized as an externalizable
  constant the way `WeightParameter` is; no existing harness in this repo had ever traced a
  bias-bearing attention layer before this one). Qwen2.5-0.5B export is blocked on a SKaiNET core
  fix; Qwen3-0.6B is not. Per-graph archives for now, not the merged single-archive design
  qwen-kv-v1 calls for — `IreeKvSession`'s non-shared path already supports this at
  FunctionGemma's existing three-archive memory cost; the merge is tracked as a follow-up.
  **Vulkan (valhall4) compiles.** The first real compile crashed in
  `SPIRVInitialVectorLoweringPass`; bisecting on real Qwen3-0.6B exports found three independent
  causes, none of them bf16: (1) IREE 3.11's SPIR-V backend cannot lower the fused argMax
  reduction unless its extent is a multiple of 2048 (the 151936 vocab fails, FunctionGemma's
  262144 does not), so the harness pads the logits row with a finite minimum to 153600 before the
  argMax, leaving real logits and the returned id unchanged; (2) the in-graph token-embedding
  gather does not lower either, so `QWEN_HOST_GATHER=1` applies the host-gather rewrite to every
  function (the contract's `emb` argument, what the native runtime already passes) — both are
  post-emit rewrites, unit-tested in `QwenExportRewriteTest`; (3) SKaiNET 0.56.0's SDPA converter
  emitted a static `broadcast_in_dim` of the chunk mask onto the dynamic grouped-query scores
  shape, invalid on every backend — fixed in the engine (SKaiNET#1302, 0.57.0), which now emits
  the hinted `dynamic_broadcast_in_dim` IREE 3.11 lowers for the head-shared chunk mask.
  With all three, the Qwen3-0.6B `qwen_prefill_at` (seq 1024), `qwen_prefill_with_past` and
  `qwen_with_past` graphs compile for both `vulkan-spirv valhall4` and `llvm-cpu arm32`.
- **`QwenVmfbParityTest`** (`llm-inference:qwen`, gated on `QWEN3_06B_GGUF` and docker): the compiled
  Qwen3-0.6B graphs, exported as they ship (bf16, host-gather, padded argMax, head-shared mask), run on
  host IREE through `iree-run-module` exactly as the native session drives them (prefill-at over 3
  prompt tokens, one 32-token chunk call, 31 decode steps) and reproduce mainline llama.cpp's 32 greedy
  tokens exactly (fixture `qwen3-06b/golden-greedy-06b.txt`, smallest top-1/top-2 gap 2.35 nats). The
  run's evidence record is `llm-inference/qwen/validation/L3-qwen3-06b-host-vmfb.json`.
- **`Qwen25ChatTemplate`** (`llm-agent`): faithful to Qwen2.5-Instruct's official `chat_template`
  (verified against a real Jinja2 render of `Qwen/Qwen2.5-0.5B-Instruct`'s `tokenizer_config.json`
  fetched from huggingface.co) — a default "You are Qwen, created by Alibaba Cloud…" persona when
  the caller supplies no system message, and no `<think>` handling anywhere (Qwen2.5 predates
  thinking mode entirely; `QwenChatTemplate(enableThinking = false)`'s empty `<think></think>`
  prefill is itself out-of-distribution for it). Measured on an 8-utterance zero-shot tool-calling set: 0/8 and 1/8
  under generic ChatML / `QwenChatTemplate` vs 4-5/8 with this template.

### Changed — Moonshine v2 streaming: the final decode budget follows the model card (#455)

- **`nativeFinish` caps the exact re-decode at `max_new_tokens = samples * 6.5/16000 + 2`**
  (`llm-runtime:iree-android`, `moonshine_stream_jni.c`), the output-length cap the Moonshine v2
  model card specifies, instead of a fixed 24 tokens regardless of how much audio the utterance
  held. Without it a short clip keeps decoding long after the audio is spent, and the greedy decode
  spends the remaining budget restarting the utterance rather than stopping. The budget is floored
  at 4 so a one-word command still has room and ceilinged at the previous fixed 24, so nothing
  decodes longer than before — above roughly 3.4 s of audio the formula exceeds the ceiling and the
  change is a no-op. The `finish` trace line now reports tokens used against the budget.
- **Measured** on 183 German command-and-control recordings on a Mali device, using clips above the
  threshold as a control group: below it the turn finishes **0.58 s sooner** (paired median, faster
  in 135 of 172); above it unchanged (+0.09 s, 11 recordings). Median word error rate does not move.
  The saving appears exactly where the cap can act and nowhere else.
- The zero-padded final encoder window is a separate, still-open gap (#458): the encoder graph takes
  features only and carries no attention mask, and moving the window is not the fix — a variant that
  end-aligned it measured no effect on those same 11 control recordings and was dropped from #455.

## [0.56.2] — 2026-09-22

A transformers-only release against **SKaiNET engine 0.56.0** (unchanged).

### Added

- **`IreeMoonshineStream`** (`llm-runtime:iree-android`, `libskainet_moonshine_stream.so`, arm64-v8a +
  armeabi-v7a, Vulkan + local-task): the streaming Moonshine v2 speech-to-text runtime over the five
  graphs of `MoonshineV2ExportCli` — PCM in, cumulative partial transcripts out, exact final on
  `finish()`. The counterpart of `IreeKvSession` for ASR: the last piece a Moonshine cartridge needed
  from a released artifact. `native/build-moonshine-stream.sh` builds it with the same image and
  cache as the other two libraries.

## [0.56.1] — 2026-09-21

A transformers-only release against **SKaiNET engine 0.56.0** (unchanged).

### Added — Moonshine v2 streaming: every checkpoint of the family, exported from the published artifact

- **`MoonshineV2ExportCli`** (`:llm-inference:moonshine:exportMoonshineV2`, JVM): a Hugging Face
  `moonshine_streaming` snapshot in (`config.json`, `model.safetensors`, `tokenizer.json`), the five
  StableHLO graphs of the streaming contract out — `frontend`, `encoder`, `adapter`, masked fixed-pad
  `prefill`, dynamic-cache `with_past` — plus `dec_embed.bin`, `vocab.bin` and a `manifest.json`.
  Geometry, per-layer attention bands, vocabulary size and the positional-table length are read from
  the snapshot; the export fails if a checkpoint tensor was not used. The export used to live in
  `jvmTest` behind per-tensor `.bin` dumps made by Python scripts, so it could not be run from the
  published module; it now can, and needs no Python. Output is byte-identical to the previous flow for
  the German tiny checkpoint (all five graphs and both tables); for the English one the encoder,
  adapter and both decoder graphs are byte-identical and the frontend differs only in conv-weight
  constants by ≤ 7.2e-7 (the old flow took them from a weight-norm-folded ONNX).
- **`MoonshineV2HfWeightMap`** (common): DSL parameter → checkpoint tensor for frontend, encoder,
  adapter and decoder, including the three things that are not a plain copy (transposed filterbank,
  zero-centred encoder norm scales, absent biases).
- **`MoonshineV2Config.slidingWindows`**: explicit `(left, right)` context per encoder layer, in the
  checkpoint's own convention. The German checkpoints need it (their middle layers look one frame
  ahead); `null` keeps the English edge-layer rule.
- **Split encoder/decoder widths** (`decoderDim`, `decoderFfnDim`, the adapter's `proj`, explicit
  encoder head dim, frontend width) for the small checkpoints. Defaults are unchanged.

## [0.56.0] — 2026-09-20

Back in lock-step with the engine: ships against **SKaiNET engine 0.56.0** (the engine skipped
0.55.0 to realign the two version lines). The engine's `scaledDotProductAttention` is now
grouped-query native, so GQA models stop tiling K/V up to the query heads — eagerly, on the tape and
in the exported StableHLO — and the compiled leg of SKEEP-005 lands here: structure at compile time,
cores at run time.

### Added — SKEEP-005 phase 2: the compiled leg, structure at compile time, cores at run time

- **GQA without head expansion on the tape**: the engine's SDPA is grouped-query native, so
  `MultiHeadAttention` and `HybridTransformerBlock` hand K/V to it with their own head count —
  `repeatKVHeads` (nKV × narrow + concat per K and V per layer per step) is gone from tapes, traced
  graphs and StableHLO exports, which now batch attention over the head groups.
- **Structure in the export header**: the SmolLM2 and FunctionGemma harnesses run
  `ScheduleAnnotationPass`, so every exported attention states `parallel_dims = [batch, heads]`
  (advisory `skainet.schedule`; no core count is ever written into a module).
- **Compiled JVM leg under the schedule**: OPTIMIZED mode runs `ComputeGraphExecutor` over
  `ctx.ops`, so a scheduled context parallelises it too — `OptimizedModeScheduleParityTest` (bit-identical
  sequential vs hardware, compiled ≈ eager), two OPTIMIZED rows in `AttentionScheduleSpeedProfile`.
- **IREE run-time core knob**: `IreeRedecodeSession(taskTopologyGroupCount)`,
  `IreeRedecodeDecoder.fromAssets(taskTopologyGroupCount = IreeTaskTopology.fromEnv())`,
  `IreeTaskTopology` (`SKAINET_TASK_GROUPS`, `groupCountFor(schedule.parallelism)`), JNI
  `nativeCreateWithTopology` (feeds `--task_topology_group_count` to IREE before the local-task
  device is created); both ABIs' `libskainet_iree_redecode.so` rebuilt. `gemma-iree` reads
  `SKAINET_TASK_GROUPS` too (`GEMMA_TASK_GROUPS` deprecated alias). Docs: spec "Phase 2", explanation
  "The compiled leg", IREE Android runtime reference "Task topology", eager-vs-compiled row.

### Changed

- **Engine 0.56.0** (`skainet = "0.56.0"`): grouped-query-native SDPA, its StableHLO lowering with the
  head groups as a batching dimension, structural schedule defaults, schedule-aware graph contexts.
- **`IreeRedecodeSession` qualifies bare function names in both create paths**: the module-qualified
  name (`module.<fn>`) now feeds `nativeCreate` and `nativeCreateWithTopology` alike.
- **Convention plugins 1.1.0** (`sk.ainet.multiplatform`, `sk.ainet.npm-pins`,
  `sk.ainet.transformers.bom-coverage`); `asr-domain`, `llm-core` and `transformer-core` pin
  `jvmTarget = JVM_21` — 1.1.0 defaults to 17, which cannot inline the engine's JVM 21 bytecode.
- Benchmark notes describe the measurement hardware by device class; the MiniLM export harness uses
  domain-neutral probe sentences.
- Dependency bumps: AGP 9.4.1, kotest 6.2.5, kotlinpoet 2.4.0, binary-compatibility-validator 0.18.2.

## [0.55.0] — 2026-09-11

A transformers-only release, same pattern as 0.54.1: no new engine version, still against
**SKaiNET engine 0.54.0**. Adds a new `asr-domain` module and extends `BackendProvider`,
generalizing plumbing that used to live downstream in one ASR cartridge family's repo.

### Added — `asr-domain` module + `BackendProvider` capabilities/options (#432)

- **New `asr-domain` module** (`sk.ainet.asr.domain`, publishes as
  `skainet-transformers-asr-domain`): generic ASR task types — `Transcription`,
  `TranscriptionTimings`, `StopReason`, `AsrEvent`, `DecodingOptions`, `FeatureFrames`. Moved up
  from the downstream ASR cartridge ecosystem, where they lived only because that's where the
  original `whisper-cli` extraction happened to put them, not because they're Whisper-specific —
  both the Whisper and Moonshine cartridge families depend on these, and keeping them downstream
  in one family's repo made the other structurally dependent on it for generic plumbing.
  Framework-free (empty `commonMain` deps), full KMP target spread matching `llm-api`'s
  convention for consumer-facing SPI modules (ios/linux/macos/jvm/js/wasm/android).
- **`BackendProvider` gains `capabilities: BackendCapabilities`** (supported dtypes, compile
  support, NPU usage, max sequence length — defaulted, so existing implementers don't need to
  change) **and `createContext(options: BackendOptions = BackendOptions())`** (was
  parameterless). `kllama`'s `CpuBackendProvider` updated to match.
- **No second backend-registry module.** Downstream's own `backend-spi`
  `ExecutionContextFactory`/`BackendRegistry` seam is *not* duplicated here — unified into this
  existing `BackendProvider`/`BackendRegistry` instead, since both did the same job (select a
  strategy producing a SKaiNET `ExecutionContext`). `BackendRegistry` itself is unchanged.
- Verified: `:asr-domain:build`, `:llm-core:build`, `:llm-runtime:kllama:build` and the
  corresponding `allTests` all green; `apiDump` regenerated for both `llm-core` and `kllama`'s
  binary-compatibility-validator baselines. Downstream (`asr-whisper-iree-cartridge`, `asr-cli`)
  verified against this branch via the `useLocalSkainet`-style opt-in composite substitution
  pattern before this release — full `check` green in both, including a Docker smoke test of the
  shipped `asr-cli` image.

## [0.54.1] — 2026-09-07

A transformers-only release, same pattern as 0.40.2: no new engine version, still against
**SKaiNET engine 0.54.0**. `MultiHeadAttention` becomes the first consumer of the engine's
SKEEP-005 `Schedule`, and positional KV caches stop copying the whole prefix per layer per token.

### Added — schedule-driven attention: parallel heads, copy-free K/V (SKaiNET SKEEP-005)

- **Attention heads run in parallel** (#413): `MultiHeadAttention` maps heads (or GQA groups) onto
  cores through the engine's new `ExecutionContext.schedule`
  ([SKaiNET SKEEP-005](https://skainet-developers.github.io/SKaiNET/skainet/skeep/005-schedules-structured-concurrency.html)).
  `AttentionSchedulePolicy` (`Sequential` / `PerHead` / `PerKVGroup` / `Auto`, default `Auto`)
  plans the tasks; `ScalarHeadAttentionKernel` keeps the exact per-head rounding order, so the
  result is bit-identical to 0.53.0. The fused path now also covers batched prefill and
  sliding-window layers (engine SDPA rounding order), removing `repeatKVHeads`/`permute`/`reshape`
  from the hot path. The DSL is unchanged; override per layer with `mha.schedule` /
  `mha.schedulePolicy` or `Module.configureAttention(...)`.
- **Copy-free K/V views** (#412): `KVCache.updateInPlace` returns a `KVBufferView` over the cache's
  own buffers for `PositionalKVCache` and its shared / padded / read-only wrappers (best-effort for
  `AppendKVCache`), so decode no longer copies the whole prefix per layer per token.
- **Positional cache for Llama and Qwen**: `DecoderKVCacheKind` (`APPEND` default, `POSITIONAL`),
  `decoderTransformerNetwork(kvCacheKind = …)`, the `ATTENTION.positionalKvCache(...)` DSL clause,
  and `LlamaNetworkLoader / QwenNetworkLoader.withKVCacheKind(...)` / `fromWeights(weights,
  kvCacheKind = …)`.
- **Verification**: `MultiHeadAttentionScheduleParityTest`, `KVCacheInPlaceViewTest`; the Llama and
  Qwen golden gates accept `SKAINET_ATTN_SCHEDULE=sequential|parallel` and
  `SKAINET_KV_CACHE=append|positional` (verified on Llama-3.2-1B, Qwen2.5-0.5B and Qwen3-1.7B
  Q8_0); `AttentionScheduleSpeedProfile` (opt-in) measures all four combinations. Docs: `docs/specs/attention-schedule.md`, the *Parallel Attention Heads via
  Schedules* explanation and the *Parallel Attention — Getting Started* tutorial.

## [0.54.0] — 2026-09-07

Version lock-step with the engine continues: this release ships against **SKaiNET 0.54.0**
(SKEEP-005's `Schedule` API, the `CoroutineSchedule` pool-deadlock fix, `SafeTensorsParametersLoader`
`tensorFilter` parity, and the `ExperimentalMemoryApi` opt-in gate removed). It also closes out the
FunctionGemma/IREE-Android chunked-KV work (#410) and fixes two bugs found on real hardware: a
broken `runtime-kgemma` Maven Central POM (#408) and an Android crash in FunctionGemma tool-call
parsing (#407).

### Added — chunked prefill and a stateful Android KV session for FunctionGemma (#406, #410)

- **Position-selected graphs `gemma_at` / `gemma_prefill_at`** (#415): the LM head runs on one
  one-hot-selected position instead of every position in `SEQ`, cutting the redecode step's wasted
  work (#406).
- **Chunk prefill-with-past graph `gemma_prefill_with_past`** (#417): a fixed 64-token chunk against
  the dynamic cache in one call, with per-head chunk masks (a broadcast over heads to a dynamic
  shape isn't expressible in static StableHLO).
- **`IreeKvSession` / `IreeKvDecoder`** (#416, #418): the Android-native stateful KV session —
  three IREE sessions, device-resident K/V, zero-copy 512-position tail views for the sliding
  layers, native RoPE tables + chunk masks, embedding rows read from the archive, snapshot/restore
  without copies. Measured on an arm32 Android device (Mali via Vulkan, bf16 archives): a once-per-process
  843-token catalog prefill, then **p50 5.87 s / max 6.25 s per utterance** (restore + one chunk +
  16 decode tokens), down from minutes on the stateless redecode contract.
- **`iree-android` failure reporting** (#404): native failures surface as reported errors instead
  of a silent `null`; bare function names are qualified with `module.` automatically.

### Fixed

- **FunctionGemma export `ClassCastException` on `BufferHandle.Floats`** (#405, #420):
  `FunctionGemmaExportHarness`, `SmolLm2ExportHarness`, and the bake-irpa tests hard-cast every
  external constant to `BufferHandle.Owned`; since engine 0.53.0 (SKaiNET#1247) a constant can
  arrive as the aliased `BufferHandle.Floats` instead. Both export harnesses now read every handle
  through `DefaultBufferResolver`.
- **`runtime-kgemma`'s Maven Central POM depended on an unpublished coordinate** (#408): pulling
  in `:llm-runtime:kgemma3n` (never published) leaked
  `SKaiNET-transformers.llm-runtime:kgemma3n-jvm:unspecified` into the POM, breaking resolution for
  any external consumer. Rather than just changing the dependency's scope, Gemma 3n itself stops
  being published (SKaiNET-transformers#377: maturity gate 0/5, hand-rolled runtime that
  force-dequantizes the whole model, postponed by decision) — source-only until #377's maturity
  gate is met. `runtime-kgemma`'s CLI loses its `--arch gemma3n` variant accordingly;
  `skainet-cli` (never published) is unaffected.
- **Android crash in the official FunctionGemma tool-call parser** (#407):
  `FunctionGemmaOfficialToolCallParserStrategy.CALL_RE` had an unescaped closing `}` — tolerated by
  `java.util.regex` on the JVM, rejected by Android's ICU-backed engine with a
  `PatternSyntaxException` at class-init, so every tool-call parse crashed on ART before the first
  match. One-character fix; no-op on the JVM.

## [0.53.0] — 2026-09-02

Version lock-step with the engine is restored: this release ships against **SKaiNET 0.53.0**
(#397), which brings the billion-parameter export fixes
([SKaiNET#1247](https://github.com/SKaiNET-developers/SKaiNET/issues/1247)) and the sharded
SafeTensors `ParametersLoader` ([SKaiNET#1246](https://github.com/SKaiNET-developers/SKaiNET/issues/1246))
this repository's Gemma 3n export and family loaders were waiting on. Everything accumulated under
"Unreleased" since 0.40.2 — BitNet, the engine-loader migration, the Gemma 3n DSL path, the Qwen and
Apertus fixes — ships here too.

### Added — skainet-decode on Android (SKaiNET#1244)

- **`llm-apps:skainet-decode-core`** (#395): the decode-and-measure flow extracted from the JVM CLI
  into a common `DecodeSession` (jvm + android) — traced prefill/decode/sample loop,
  `MemoryProbe.sample().emitTo(sink)` inside every decode span so the page-fault/RSS rows of
  `GenerationMetrics` populate on Android *and* Linux, optional extra `TraceSink` for Perfetto.
  The JVM `skainet-decode` CLI is a thin caller with identical output.
- **`llm-apps:skainet-decode-android`** (#395): the repository's first `com.android.application` —
  a single-activity app that loads a pushed GGUF through `MappedRandomAccessSource`, refuses via
  `AndroidGguf.fits` before allocating, decodes on one dedicated thread, and reports
  `GenerationMetrics` plus RSS/page-fault deltas to screen, logcat and `decode-report.md`. The APK
  carries both JNI kernel variants and the `ViewKernelPack`/`KernelProvider` ServiceLoader entries,
  so the engine's self-healing dispatch survives packaging. The physical-device measurement lane
  (the SKEEP-002 numbers) is documented in the module README and still to be recorded.

### Changed — SafeTensors loading rides the engine (SKaiNET#1246)

- **Gemma** (#398), **the shared decoder loader** (#400), **Apertus and Gemma 3n** (#401): the
  hand-rolled per-family SafeTensors materialization (bf16/f16 widening, byte decoding, size guards,
  dead transposes) collapses onto the engine's `ShardedSafeTensorsParametersLoader` /
  `SafeTensorsParametersLoader`. Each family keeps only its HF→GGUF slot table, name allowlist
  (as the engine's `tensorFilter`) and any shape normalization; every dtype decision — including
  `Require(BF16)`/`Require(FP16)` keep-native, now accepted on the SafeTensors lane — is the
  engine's. Every collapsed loader gains a `dtypePolicy: DTypePolicy = Any` parameter (existing
  call sites source-compatible) and a synthetic 2-shard fixture test written with the engine's
  `SafeTensorsWriter`. Not yet collapsed: Voxtral (custom `QUANT4` format) and llm-core's legacy
  Q4/non-float path, both waiting on a single-file `tensorFilter`
  ([SKaiNET#1256](https://github.com/SKaiNET-developers/SKaiNET/issues/1256)).

### Fixed — Gemma 3n export writes weights through the BufferResolver (SKaiNET#1247)

- **`Gemma3nExportHarness.writeSafetensors`** (#396) no longer casts every constant to
  `BufferHandle.Owned`: with engine 0.53.0, ≥2 GiB FP32 constants arrive as an aliased
  `BufferHandle.Floats` (the tied embedding is exactly `Int.MAX_VALUE + 1` bytes), so the harness
  streams every handle through `DefaultBufferResolver` in bounded chunks with the same chunked
  bf16 conversion. The full 30-layer E2B export now emits a 15k-line StableHLO module with zero
  failure comments and a 4.6 GB safetensors in under a minute, where it previously OOMed a
  46 GB heap.

### Verified — tool calling against engine 0.53.0

- **`Gemma4E2BToolCallSmokeTest` re-enabled** (#399): the real Gemma 4 E2B Q4_K_M checkpoint now
  emits `<|tool_call>call:calculator{expression:...}` and every assertion holds (it had been
  `@Ignore`d for emitting prose without markup). Also re-run green in the same pass:
  `FunctionGemmaOfficialGgufTest` (parsed `get_weather` call) and `QwenToolCallSmokeTest` with
  Qwen3-1.7B-Q8 (well-formed `<tool_call>` calculator call).

### Added — Gemma 3n StableHLO/IREE export harness + hybrid-AI design note

- **`exportGemma3n`** (`Gemma3nExportHarness`, SmolLM2/FunctionGemma redecode pattern):
  traces `gemma3nNetwork()` to StableHLO with external bf16 params and an in-graph argMax
  tail. Mobile-honest contract: **`per_layer_inputs` is a graph INPUT** computed on the
  CPU from the packed PLE table at runtime (PLE's design point — those parameters stay
  off the accelerator), so the parameter archive carries the trunk + token embedding
  only. `PerLayerEmbedding` gained a traceable `indexSelect` path while recording;
  `GEMMA3N_LAYERS` truncates the trunk for pipeline verification on smaller hosts. Full
  E2B emission is **blocked on engine SKaiNET#1247** (trace memory co-residency + an HLO
  converter operand-linkage defect) — the harness hard-fails on both signatures instead
  of shipping a silently-unservable module.
- New antora explanation page `explanation/gemma3n.adoc` (why Gemma 3n's mobile-first
  architecture and why SKaiNET fits it) and pre-PRD design note
  `docs/specs/matformer-hybrid-on-device-ai.md` (MatFormer elasticity in SKaiNET +
  hybrid on-device/cloud routing: draft-first, escalate-on-evidence).

### Added — Gemma 3n runs on the DSL path, parity-gated (#377)

- **`gemma3nNetwork()` + `Gemma3nModel`** — the full Gemma 3n text architecture declared
  in the DSL, faithful to HF `modeling_gemma3n.py`: **AltUp** (four parallel hidden
  streams with the tanh modality router; `Gemma3nAltUpBlock` per layer,
  `Gemma3nAltUpGlobals` for the magnitude-renormed stream init/merge), **Laurel**,
  **Gaussian-top-k activation sparsity** on the first ten layers (driven by the GGUF's
  precomputed per-layer std multipliers; `-inf` = off), **PLE feeding the non-active
  streams** (reusing the gemma-4 lane's `PerLayerEmbedding` — the math is identical),
  per-type **shared KV** for the last ten layers, hybrid sliding/global attention with
  dual RoPE bases, q/k-norm + parameterless v-norm, attention scale 1.0. All math goes
  through `ctx.ops`, so the model is traceable for the StableHLO → IREE mobile path.
- **The hand-rolled `Gemma3nRuntime` was never faithful to real checkpoints**: it loaded
  the PLE tensors but never applied them, had no Laurel, ignored the AltUp router, and
  its `E2B_DEFAULT` config claimed AltUp/sparsity were E4B-only — the real E2B GGUF has
  `altup.num_inputs=4` and first-10-layer sparsity. The GGUF CLI paths (kgemma, unified
  skainet-cli) now route gemma3n through the DSL lane; SafeTensors stays on the legacy
  runtime until the DSL grows that leg.
- **`Gemma3nGoldenTokenParityTest`** (#346 gate, the last ungated generative family):
  full 32-step greedy text equality vs mainline llama.cpp b10621 on
  `gemma-3n-E2B-it-Q4_K_M.gguf`, on the exact CLI path — engine loading stays
  packed/MAPPED (the PLE table row-dequants on demand). Wired into the smoke-reference
  tier (`gemma3n_gguf_url` + 20g heap arg); `smoke-models.json` gains a Gemma3n-E2B row.
  Metadata parsing now reads the real llama.cpp GGUF keys (`sliding_window_pattern`
  booleans, per-layer `activation_sparsity_scale`, `rope.freq_base` fallback,
  `rms_norm_eps`, per-layer `feed_forward_length`).

### Fixed — Qwen tool calling follows the official Qwen3 chat template

- **`QwenChatTemplate` rewritten against the official Qwen3 `chat_template`** (verified
  against `Qwen/Qwen3-0.6B`), fixing the drift that made small checkpoints unreliable in
  agent loops: tool results now render as **`user` turns wrapped in `<tool_response>`**
  (consecutive results merged into one turn) instead of a literal `tool` role Qwen was
  never trained on; tools are listed one JSON object per line inside `<tools>`; the
  hardcoded "You are Qwen…" persona is gone (the caller's own system message leads the
  tools block); past assistant tool calls replay as `<tool_call>` blocks rebuilt from the
  structured `toolCalls` (raw XML in content is de-duplicated). **Thinking mode** is now
  handled: `<think>…</think>` blocks are surfaced via `AgentListener.onThinking` and
  stripped from the visible answer and the history (unterminated blocks included), and
  `QwenChatTemplate(enableThinking = false)` reproduces the official
  `enable_thinking=false` empty-`<think>`-prefill. Verified end-to-end on Qwen3-0.6B Q8_0
  through kllama-cli `--demo`: calculator and file-listing round-trips both produce
  correct, thinking-free final answers. New antora tutorial
  `tutorials/qwen-tool-calling.adoc` shows the whole flow embedded in your own app.

### Fixed — Apertus GGUF decode produced garbage; maturity gate retrofit caught it

- **The gate retrofit found the family broken in production** — the CLI decoded real
  Apertus-8B-Instruct GGUFs to `<unk>` noise. Two defects, both fixed:
  **(1) `XIELUActivation` used `exp()` as a "simplified softplus approx"** — with the real
  model's per-layer `alpha_p` values (up to 174), `exp(alpha_p)` is `Inf` and the branch-mask
  multiply turned every logit into `NaN`; even for small alphas the math was never faithful.
  The op now computes the exact guarded `softplus` host-side (the params are frozen scalars)
  and mirrors the reference formula, including the `min(x, eps)` clamp.
  **(2) `apertusNetwork()` built RoPE on the DSL defaults** (INTERLEAVED pairing, base
  10_000) — Apertus is an HF rotate-half model that llama.cpp runs as NEOX with
  `rope_theta = 12M`; the metadata already carried `ropeTheta` but the builder never passed
  it. Now `RoPEMode.SPLIT_HALF` + `metadata.ropeTheta`.
- **`ApertusGoldenTokenParityTest`** closes the last "no parity probe" row among the shipped
  generative families: full 32-step greedy text equality vs mainline llama.cpp on
  Apertus-8B-Instruct-2509 Q4_K_S, on the DSL path the CLI ships (`ApertusWeightLoader` →
  `ApertusNetworkLoader.fromWeights` → `OptimizedLLMRuntime`), exercising QK-norm, the
  per-layer xIELU activation parameters and the ungated FFN end-to-end. Model-gated on
  `APERTUS_GGUF_PATH` (+ ≥8 GB test heap), tagged into the smoke-reference tier
  (`apertus_gguf_url` staging input), and `smoke-models.json` gains an Apertus row on the
  skainet-cli runner. README and the antora index now carry a per-family **verified-against**
  matrix reflecting the actual gates instead of the pre-0.52.0 "early / not verified" wording,
  and `reference/architecture.adoc` is rewritten around the DSL-centric decoder core and the
  real module inventory (#346 template, `sk.ainet.lang.nn.dsl.decoder`).

### Changed — Qwen family #346 conformance rows

- **`QwenWeightLoader`** joins the family (`<F>WeightLoader` row): the thin wrapper over
  `llm-core`'s `DecoderGgufWeightLoader` pinned to the public `QWEN_ARCHITECTURES`
  (`qwen2`/`qwen3`/`qwen35`), same shape as `LlamaWeightLoader`/`BitNetWeightLoader`.
  `QwenNetworkLoader`'s GGUF paths now delegate to it. **`QwenGgufTensorNames` →
  `QwenTensorNames`** (the `QwenGgufWeightSource.kt` naming drift #346 called out);
  `@Deprecated` typealias remains for one release. The Qwen golden-token parity gates are
  tagged `smoke-reference` and wired into the reference workflow (`qwen25_gguf_url` input
  stages the 0.5B model; the existing qwen3 stage also feeds `QWEN3_17B_GGUF`), and
  `tests/smoke/smoke-models.json` gains a Qwen2.5-0.5B-Instruct row certifying the #352 fix
  on the CLI path.

### Fixed — Qwen2/Qwen2.5 GGUF decode produced garbage (#352)

- **Attention projection biases now load and bind**
  ([#352](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/352)): Qwen2/2.5
  GGUFs carry `blk.N.attn_{q,k,v}.bias` tensors — and they are enormous (blk.0's K bias moves
  the channel sum from ~11 to ~507 on Qwen2.5-0.5B), so losing them turns the output into
  noise. They were lost twice over: `DecoderGgufWeightLoader` filtered every tensor outside
  its `.weight`-only wanted-set, and the llama name resolver had no `.bias` rules, so
  zero-initialized DSL params silently stood in. The loader now carries the attention biases
  as optional tensors, the new `QwenGGUFNameResolver` binds them, and `QwenNetworkLoader`
  fails loudly if a file bias ever goes unbound again. Verified token-for-token against
  mainline llama.cpp: the new `QwenGoldenTokenParityTest` asserts full 32-step greedy text
  equality for both Qwen2.5-0.5B-Instruct Q8_0 (bias + no QK-norm) and Qwen3-1.7B Q8_0
  (QK-norm + no bias), model-gated on `QWEN25_05B_GGUF` / `QWEN3_17B_GGUF`.

### Changed — the shared decoder machinery moves to `llm-core` (breaking)

- **`sk.ainet.models.llama` no longer owns the shared decoder loader half**
  ([#372](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/372)):
  `DecoderGgufWeightLoader`, `DecoderGgufWeights`, `DECODER_DEQUANTIZE_ALL`,
  `decoderMetadataFromGguf`, `DECODER_NARROW_KEEP_NATIVE` and the family-neutral half of
  `DecoderSafeTensorsLoader` now live in `llm-core` under `sk.ainet.lang.nn.dsl.decoder`,
  joining the architecture half (`DecoderModelMetadata`, `decoderTransformerNetwork`) that was
  already there. Renamed on arrival: `LlamaModelMetadata` → **`GgufDecoderMetadata`**,
  `LlamaTensorNames` → `DecoderTensorNames`, `LlamaGgufTensorNames` → `DecoderGgufTensorNames` —
  the shared decoder types no longer carry a family's name. `@Deprecated` typealiases remain in
  `sk.ainet.models.llama` for one release; the llama-typed `DecoderSafeTensorsLoader.load()`
  stays llama-side as an extension (`import sk.ainet.models.llama.load`).


Targets **SKaiNET engine 0.51.0** (developed against `0.51.0-SNAPSHOT`; the pin
flips to the release when the engine cuts it). The headline is the completed
engine-adoption arc (#338–#346): this repository no longer carries any weight
quantization, packing, or memory-staging machinery of its own — every family
loads through the engine's `StreamingGgufParametersLoader` with a declared
`WeightForm`, and **MAPPED residency is the default** everywhere.

### Changed — the engine-loader migration (breaking)

- **Every GGUF weight loader is a thin engine wrapper** (#338–#341):
  `DecoderGgufWeightLoader` (llama/qwen/mistral/smollm2), `ApertusWeightLoader`,
  `Gemma4WeightLoader`, `Gemma3nWeightLoader` rewritten around
  `StreamingGgufParametersLoader`. The vendored `QuantPolicy` enum is deleted
  (#342); loaders take an optional `WeightForm` instead (`null` = keep-packed
  `[out, in]` MAPPED; `DECODER_DEQUANTIZE_ALL` / `GEMMA_DEQUANTIZE_ALL` for the
  dense-FP32 export lane).
- **MAPPED residency by default**: quantized weights are served zero-copy from
  file-backed pages by the engine's row-major kernel packs
  (`FfmRowMajorKernelPack` on JVM, `JniMappedKernelPack` on Android) and are not
  charged against the managed heap. Measured: qwen2.5-1.5B (1.0 GB) runs under
  `-Xmx512m` with ~176 MB of planned heap.
- **Token embeddings stay packed**: a packed `token_embd` is rewrapped as
  `PackedRowDequantTensorData` (new, transformer-core) — `Embedding` dequantizes
  only the rows a step gathers, and a tied lm_head still rides the packed
  matmul chain (SmolLM2 CLI: ~3.6 → ~50 tok/s).
- **`linearProject` is one expression** — `ops.matmulWeightTransposed(input,
  weight)`; the `PreTransposedWeight` marker and its branch are gone.
- **Per-step forward scope** (#343): `OptimizedLLMRuntime` runs DIRECT decode
  inside an engine `ForwardScope` — steady-state decode allocates zero new heap
  bytes per token; KV caches detach their kept history to ambient storage.
  Bit-identity with the unscoped path is pinned by `ForwardScopeSteadyStateTest`.
- **Memory plan in the CLI**: skainet-cli prints `MemoryPlans.plan(...)` from
  the GGUF header before loading (warns when the plan exceeds the heap cap) and
  gained `--explain-load` for per-weight placement decisions. The hand-managed
  `Arena` + `MemorySegmentTensorDataFactory` context setup is gone.
- **Qwen2/2.5 attention biases**: the decoder lane now resolves
  `attn_{q,k,v}.bias` tensors and `qwenNetwork` grows `attnBias` (auto-detected
  from the checkpoint). Qwen2.5 end-to-end quality is still tracked in #352.
- **Family template** (#346): shared `decoderMetadataFromGguf` parser; the
  deprecated `GraphAccelerator`/`FusedQKVAccelerator` seam is deleted.

### Added

- **BitNet b1.58 family** (#336, #337): `llm-inference/bitnet` —
  `bitnetNetwork()` (squared-ReLU FFN + `ffn_sub_norm`/`attn_sub_norm` via new
  DSL extension points), `BitNetPackedGgufLoader` (packed I2_S through the
  engine loader: ternary projections as 2-bit `BITNET_B1_58`, lm_head
  requantized to `BITNET_PLANES`, two-stage exact decode), CLI auto-detection.
  BitNet-2B4T decodes coherently through the unified CLI.

### Removed

- `QuantPolicy`, `PreTransposedWeight` + wrappers, `BlockQuantPacking`,
  `GgmlQuantEncodings` (expect/actual), `GemmaMemSegConverter`,
  `GemmaQuantLayout`, `GemmaPackedWeights`, `DecoderGgufMemSegConverter`,
  `MemSegWeightConverter`, `MmapLlamaLoader`, `QuantizedTensorFactory`,
  `LlamaPackedWeights`, `LlamaQuantLayout`, `ApertusMemSegConverter`,
  `QuantizedTensor`, `GraphAccelerator`, `FusedQKVAccelerator`, `GcHint` —
  the entire pre-engine quant/packing/staging layer (net ≈ −7,000 lines).

## [0.40.2] — 2026-08-13

Republishes 0.40.1's content — ships against the same **SKaiNET engine 0.40.1** — after
the 0.40.1 Maven Central publish broke partway through a multi-module release. No
functional changes beyond the fix below.

### Fixed

- **Broken 0.40.1 release-workflow publish** (#313): `:llm-inference:smollm2` declared
  `linuxX64()`/`linuxArm64()` Kotlin/Native targets with no source to back them
  (`jvmMain`-only export tooling, no `commonMain`), so `compileKotlinLinuxArm64` reported
  `NO-SOURCE` and produced no `.klib` — but the maven-publish plugin still registered a
  publication for the target, and `generateMetadataFileForLinuxArm64Publication`
  unconditionally tried to hash the (nonexistent) klib file, throwing
  `FileNotFoundException` and aborting the tag-triggered `./gradlew publish` partway
  through the module graph. By that point `llm-api`, `llm-agent`, `llm-core`,
  `transformer-core`, `llm-bom`, `llm-performance`, `llm-providers`,
  `llm-inference:{apertus,bert,functiongemma,gemma,llama,moonshine,qwen}`, and smollm2's
  own JVM publication had already published; `llm-inference:{t5,vec2text,voxtral,whisper}`
  and all of `llm-runtime:*` never got attempted. Fixed by dropping the two unused target
  declarations — every other multiplatform module was audited for the same
  declared-target-vs-actual-source mismatch and none had it. **0.40.1 is superseded —
  use 0.40.2.**

## [0.40.1] — 2026-08-12 — superseded by 0.40.2, Maven Central publish broke partway through, do not use

Ships against **SKaiNET engine 0.40.1**. The headline is architectural rather than a
single feature: the tool-calling epic's shared substrate lands in three stacked PRs,
every packed-quant format gets a single hoisted packer with a pre-transposed-by-default
fast path now that native Q5 kernels shipped, FunctionGemma and SmolLM2 each get a
standalone DSL→StableHLO→IREE export module, and a generic Android JNI runtime serves
the compiled path the way `skainet-backend-jni-cpu` already serves the eager one. Also
fixes a real packed-quant matmul-corruption regression that the 0.40.0→0.40.1 engine
pin exposed on the classic (non-pre-transposed) path.

### Added

- **Tool-calling epic substrate (#35), landed in three stacked PRs**: `generateUntilStop`
  promoted to `llm-core`, demo/agent CLI extracted out of `kllama` into `llm-agent`
  (#296, closes #37/#49-P1); HF-side chat-template auto-detection from
  `tokenizer_config.json` / `chat_template.json` / `config.json` plus registerable
  parser strategies (#297, closes #38/#40); `AgentCli` resolution diagnostics,
  detection/diagnostics test coverage, and validation against a real Qwen instruct
  GGUF (#299, closes #41/#42/#43/#44).
- **Packed Q5_0/Q5_1 converter path + shared block packer** (#294, closes #170,
  implements #184 items 2–3): `GemmaMemSegConverter` keeps Q5_1/Q5_0 weights packed
  instead of falling back to FP32 dequant, gated on `hasPackedMatmulKernel()` rather
  than engine version (81 of FunctionGemma-270M's 236 tensors are Q5_1). The
  GGUF-block → engine-tensor packing that gemma/llama/apertus each carried privately
  is hoisted into `sk.ainet.lang.nn.quant.BlockQuantPacking` (transformer-core), and
  `PreTransposedWeight` marks weights already in kernel-feed layout so
  `linearProject` can skip `ops.transpose` entirely.
- **FunctionGemma extracted into a standalone module** (#302): `:llm-inference:functiongemma`
  owns the function-calling export/contract (`FunctionGemmaSpec`, `FunctionGemmaContract`,
  `FunctionGemmaExportHarness`), moved verbatim (byte-identical, sha256-verified) from
  `:llm-runtime:kgemma`, which keeps `@Deprecated` delegating shims. `:llm-runtime:gemma-iree`
  gains manifest-driven support (`GemmaManifest`, `GemmaKvDecoder.fromManifest`,
  `CompactToolCodec.fromManifest`).
- **SmolLM2 compiled-export path** (#305 epic): host-side StableHLO export for
  SmolLM2-135M-Instruct following the gemma export pattern — no export existed for the
  llama architecture before this (#306); a standalone `:llm-inference:smollm2` module
  with the redecode-graph + DSL argMax tail, numerically verified end-to-end via
  `iree-compile`/`iree-run-module` (#308).
- **Generic Android JNI runtime for the compiled path** (#309): `:llm-runtime:iree-android`,
  the compiled-path counterpart to the engine's `skainet-backend-jni-cpu` — binds
  external weights from a `.irpa`, invokes a named compiled function, model-agnostic.
  Both `arm64-v8a`/`armeabi-v7a` ABIs, both CPU and Vulkan HAL drivers built in.
- **Android Antora docs** (#310): a getting-started tutorial for the eager path and an
  eager-vs-compiled explanation page, tying together the JNI eager backend and the new
  compiled runtime for a reader deciding which to use.

### Changed

- **SKaiNET engine 0.39.1 → 0.40.0 → 0.40.1** (#307, #311). 0.40.0 brings native
  Q5_0/Q5_1 kernels, so the gemma/llama packed-weight converters flip to
  `packPreTransposed` by default wherever a packed kernel is confirmed available
  (Q4_K/Q5_K/Q6_K/Q8_0 unconditionally; Q4_0/Q5_0/Q5_1 kernel-gated as before) —
  verified byte/token-identical greedy decode across the FP32 baseline, the JVM
  MemSeg path, and the Kotlin/Native board path on a real FunctionGemma-270M
  checkpoint. 0.40.1 is the packed-quant regression fix below.

### Fixed

- **kllama native kernels now actually register on Linux Kotlin/Native** (#301,
  closes #300): `linuxX64`/`linuxArm64` publish the cinterop-embedded native kernels,
  but nothing ever called the engine's `installNativeKernels()` on those targets (K/N
  has no `ServiceLoader`) — measured 0.6 → 2.06 tok/s (3.4×) on SmolLM2-135M Q8_0 once
  fixed.
- **Packed-quant classic-path matmul corruption under engine 0.40.1** (#311): engine
  0.40.1's `ops.transpose` became a *physical* canonical→kernel-native block-grid
  permutation (closing engine #968), but `BlockQuantPacking.pack()`'s classic path was
  already eagerly relayouting bytes to kernel-native order at load time — so the
  weight got double-permuted at forward time, silently producing wrong matmul output
  on Q4_K/Q5_0/Q5_1 (not a crash). `pack()` now stores checkpoint bytes verbatim; the
  Apertus Q4_K/Q6_K converter (which carried its own inlined, un-migrated relayout) is
  switched onto the shared `packPreTransposed` path. New parity-matrix,
  synthetic-Apertus, and llama quant-layout tests close the coverage gap that let this
  ship undetected. The pre-transposed production path — what gemma/llama/kgemma
  actually serve — was never affected. Root cause tracked upstream at
  [SKaiNET#973](https://github.com/SKaiNET-developers/SKaiNET/issues/973): packed-quant
  byte order is an unwritten, contradictory contract across the engine and its
  converters.

## [0.39.1] — 2026-08-11

Patch release against **SKaiNET engine 0.39.1** — the gemma function-calling day:
the compiled FunctionGemma path gets materially smaller, faster, and board-verified.

### Added

- **FunctionGemmaToolCallingSupport** (#292): the compact functional-token format
  (`<tool_N>(…)`, `CompactCodec`) joins the `ToolCallingSupport` architecture — parser
  strategy, byte-exact chat template, NATIVE-mode detection; the tool map is now
  injectable (`CompactToolCodec`), so consumers can extend the tool set without a
  library change. First concrete slice of the #35 generalization.
- **Board-verified KV decode** (#291): `GemmaKvDecoder` is no longer a draft — K-first
  outputs, raw `.bin` I/O, per-graph parameter archives (`gemma-prefill.irpa` /
  `gemma-with-past.irpa`; the shared-irpa contract was invalid due to per-trace
  external numbering), runbook shipped in `llm-runtime/gemma-iree/docs/`. SL2610:
  steady-state ~1740 ms/token, 2.1× the same-day re-decode baseline.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **Engine pin `skainet 0.39.0 → 0.39.1`**: picks up the engine's primitive FP32
  fast paths for the eager CPU ops and the cached `DirectCpuExecutionContext.ops`
  (engine [#949](https://github.com/SKaiNET-developers/SKaiNET/issues/949)) — the
  per-element overhead that dominated on-device decode (83% of SmolLM2-135M
  end-to-end on a Pixel 8a even with NEON matmul) is gone for every non-JVM target.
- **Tied embedding exported once** (#290, closes #260): `Gemma4WeightLoader` aliases
  `token_embd` into `output.weight`; the FunctionGemma weight archive drops
  ~832 → ~512 MiB bf16 with a single `262153x640` global.
- **True-dynamic `with_past` export is the default** (#290, refs #248): engine
  `Dim.DYNAMIC` tracing replaces the `SENTINEL_PAST=7919` text rewrite
  (`GEMMA_SENTINEL_PAST=1` is the rollback); the g165 Torq-fork compiler accepts the
  dynamic-dim MLIR on-board.
- **Token embedding stays packed on the JVM eager path** (#289, closes #178/#234):
  the transformers-local `RowDequantSource` became a deprecated typealias to the
  engine type (fixing a latent gather mismatch), and `GemmaMemSegConverter` keeps
  row-sliceable `token_embd` layouts packed — ~0.49 GB less FP32 on Q8_0, decode
  byte-identical.
  

### Added 

- **Tool-calling architecture completion** ([#35](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/35) epic,
  [#49](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/49) Phase 1; stacked PRs #296/#297/W2c):
  `generateUntilStop`/`GenerateResult` promoted from `llm-agent` to `llm-core` (typealias
  re-exports keep old imports working); `ToolCallingDemo`/`AgentCli`/`ListFilesTool`/
  `CalculatorTool` moved from `:llm-runtime:kllama` to `:llm-agent` jvmMain (packages
  unchanged) so any runner gets chat/agent/demo modes without depending on kllama; new
  shared `ModelMetadataExtraction` (best-effort GGUF fields + HF `tokenizer_config.json`/
  `chat_template.json`/`config.json` parsing) drives provider auto-detection on both the
  GGUF and safetensors CLI paths (explicit `--template` still wins);
  `ToolCallParser.registerStrategy(...)` lets model families plug custom tool-call output
  formats into the default parser chain; demo *and* agent CLI now print
  provider/mode/reason resolution diagnostics; env-gated real-checkpoint validation for
  Qwen (`QWEN_MODEL_PATH`); README gains a native-vs-generic tool-calling compatibility
  matrix.
  

### Fixed

- **Shared-KV cache variants trace correctly** (#290, closes #194):
  `SharedPositionalKVCache` / `PaddedSharedPositionalKVCache` / `OwnerReadOnlyKVCache`
  no longer bake K=V=0 constants under `embedConstants` tracing (kvSharedLayers > 0,
  e.g. Gemma 4 E2B).
- **`llm-runtime/kllama` now registers the native-cinterop kernel provider on linuxX64/
  linuxArm64.** `DirectCpuExecutionContext` on Kotlin/Native registers only the scalar
  provider by default (no `ServiceLoader` on K/N, unlike JVM/Android), so every native
  target's packed-quant matmul ran scalar even though the engine's
  `skainet-backend-native-cpu` kernels were on the classpath. `CpuBackendProvider` and the
  cross-target `SmolLm2InferenceSpike` now call the engine's `installNativeKernels()` once
  per context via a small per-target hook ([#300](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/300)).
  Measured: the linuxX64 spike goes from ~0.6 to **2.06 tok/s (3.4×)** on SmolLM2-135M Q8_0,
  44 tokens, identical output. `macosArm64`/`iosArm64`/`iosSimulatorArm64` stay no-op until
  the engine publishes those klibs ([#298](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/298)).

## [0.39.0] — 2026-08-11

Ships against **SKaiNET engine 0.39.0** — the engine release that answers the mobile
field report behind engine issue [#920](https://github.com/SKaiNET-developers/SKaiNET/issues/920):
a JNI NEON kernel backend for Android, real random-access GGUF loading on Android, and
fail-fast on unsupported quantization types. The transformers headline follows directly:
**Android apps using the runtime facades now decode with native NEON kernels out of the
box** (measured ~6.4× on SmolLM2-135M Q8_0, Pixel 8a) instead of silently falling back to
scalar Kotlin. Also new: **whisper-tiny authored end-to-end in the NN DSL**, iOS artifacts
for the runtime facades, and SmolLM2 tool-calling support.

### Added

- **Native NEON kernels on Android, out of the box.** The `llm-runtime/kllama` and
  `llm-runtime/kgemma` Android artifacts now carry engine 0.39.0's
  `sk.ainet.core:skainet-backend-jni-cpu` AAR as a `runtimeOnly` dependency. The backend
  self-registers via ServiceLoader on ART and provides NEON kernels (with runtime dotprod
  dispatch) for Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K — measured ~6.4× decode-kernel throughput
  on SmolLM2-135M Q8_0 (Pixel 8a: ~24 tok/s vs ~3.8 scalar). Apps using the inference
  modules directly add the AAR themselves; excluding it opts back into pure Kotlin
  ([#285](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/285)).
- **whisper-tiny — the full pipeline authored in the NN DSL**
  (`llm-inference/whisper`, artifact `skainet-transformers-inference-whisper`): encoder at a
  configurable short audio context, decoder with the fixed-masked-KV prefill/step split (KV cache
  as explicit graph I/O, host-computed additive f32 masks — SPIR-V-safe, no `i1`/`select`), weights
  streamed by HF name directly from the safetensors checkpoint (`SafeTensorsWeightSource`, tied
  embedding, no Python anywhere), and a jvmTest export harness emitting MLIR + merged `params.irpa`
  + `manifest.json` for IREE compilation. Verified: encoder cosine 0.9999921 vs the ONNX-pipeline
  golden, greedy tokens reproduce the reference German transcript exactly, and the compiled vmfbs
  decode correctly on-device (Pixel Tensor G3, Vulkan). Replaces the PyTorch→ONNX export scripts
  that previously fed skainet-whisper-android (PR
  [#279](https://github.com/SKaiNET-developers/SKaiNET-transformers/pull/279)).
- **SmolLM2 tool-calling support** (`llm-agent` / kllama): `SmolLMChatTemplate`, the SmolLM
  tool-call parser strategy, and `ToolCallingSupport` resolver registration, so
  SmolLM2-Instruct models drive the agent loop like the other supported families. Includes a
  7-case parser test and a gated end-to-end smoke test
  ([#272](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/272)).
- **Cross-target SmolLM2-135M inference spike** (`llm-runtime/kllama`, commonTest): one
  env-gated test (`SMOLLM2_MODEL`) that loads the Q8_0 GGUF via
  `LlamaNetworkLoader.fromGguf(NATIVE_OPTIMIZED)` + `OptimizedLLMRuntime(DIRECT)` and prints
  load time, decode tok/s, and the generated text — identical source on JVM, linuxX64, and
  iOS simulator, so per-target numbers are directly comparable (the reproducer half of
  [#272](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/272); measured
  JVM ~7.2 tok/s FFM, linuxX64 ~0.6 tok/s scalar K/N).

- **iOS artifacts for the runtime facades.** `llm-runtime/kllama` and `llm-runtime/kgemma` now
  declare `iosArm64` + `iosSimulatorArm64` and publish the corresponding klibs. kllama's
  `src/iosMain` (the `registerPlatformBackends` actual) predated the targets and was silently dead —
  these modules set `kotlin.mpp.applyDefaultHierarchyTemplate=false`, so the `iosMain` source set is
  now wired by hand (`iosMain → nativeMain`, mirroring `llm-core`). All commonMain dependencies of
  both modules already published iOS. No CLI executables are declared for the Apple targets —
  consumers link the klib into their app. Closes
  [#271](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/271).
- **Supported-targets matrix in the README.** A module-vs-target table (derived from each module's
  `build.gradle.kts`) replaces the "where applicable" hand-wave, so which artifact runs on iOS /
  Android / Wasm is now documented rather than discoverable only by browsing Maven Central
  ([#271](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/271)).

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **SKaiNET engine 0.38.0 → 0.39.0** ([#282](https://github.com/SKaiNET-developers/SKaiNET-transformers/pull/282)).
  Besides publishing the Android JNI backend above, the engine release brings the rest of the
  mobile-field-report fixes to every transformers consumer: `createRandomAccessSource` is now real
  on Android (streaming GGUF load instead of materializing the whole file on the ART heap — the
  hard-OOM path is gone, engine [#922](https://github.com/SKaiNET-developers/SKaiNET/issues/922)),
  the streaming GGUF loader fails fast on unsupported tensor types instead of silently skipping
  them and loads Q4_0/Q5_0/Q5_1 packed (engine
  [#919](https://github.com/SKaiNET-developers/SKaiNET/issues/919)), a NEON Q4_0 kernel and
  cinterop-embedded kernel archives for Kotlin/Native consumers, and a round of tensor-storage
  API hygiene fixes.

### Fixed

- **Gemma integration tests skip properly under JUnit 5**: `org.junit.Assume` (JUnit 4) swapped
  for Jupiter `Assumptions` in the three `-PincludeIntegration` gemma tests, so a missing model
  now reports as *skipped* instead of failing the run; the stray JUnit 4 dependency is gone from
  gemma's jvmTest ([#261](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/261)).
- **`apiCheck` green again on clean checkouts**: refreshed the stale jvm binary-compatibility
  dumps for `llm-agent`, `kllama`, and `transformer-core`
  ([#275](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/275)).

## [0.38.0] — 2026-07-31

Ships against **SKaiNET engine 0.38.0**, which adds first-class dynamic tensor shapes (`Dim`) plus
the narrow-float codec (`Fp16DenseTensorData`, FP16 matmul kernels, codec-driven dispatch — engine
PR #886). Two headlines: **Moonshine v2 streaming ASR authored end-to-end in the SKaiNET NN DSL**
(the last vendor-ONNX graph is gone) and **narrow-float `KEEP_NATIVE` weights** across the LLM loaders.

### Added

- **Moonshine v2 — the complete streaming pipeline in the NN DSL**, self-compiled DSL → StableHLO →
  IREE with no vendor neural binaries (`skainet-transformers-inference-moonshine`):
  - **Audio frontend** (`MoonshineV2Frontend`): CMVN → `asinh` compression → filterbank matmul →
    SiLU → two causal `Conv1d(k5,s2)` — the last vendor-ONNX graph, now DSL-authored (bit-exact vs
    `frontend.onnx`, cos > 0.999).
  - **Encoder** (position-free sliding-window local attention) and **adapter** (learned absolute
    positional embedding, pos-embed add only) bridging the position-free memory to the decoder.
  - **Decoder** authored in the DSL, reusing the shared KV-cache decoder.
- **True-dynamic KV-cache decode graphs.** `MOONSHINE_V2_TRUE_DYNAMIC` / `GEMMA_TRUE_DYNAMIC` trace
  the cache seq dim as a real dynamic extent (`Dim.DYNAMIC`), so one compiled vmfb serves every
  autoregressive position instead of a fixed-shape re-decode. Requires engine 0.38.0's `Dim`.
- **Fixed-max-pad cross-attention mask** for streaming decode: pad the encoder memory to a fixed MAX
  and mask the padding, so one prefill + one `with_past` pair serve any encoder length ≤ MAX while the
  self-cache stays dynamic (growing). `transformer-core`'s `MultiHeadAttention` gains an optional
  trailing `crossMask` (default `null` → byte-identical for existing callers).
- **Gemma row-dequant of the packed `token_embd`** in the shared `Embedding`, cutting host memory at
  load.
- **FP16 KEEP_NATIVE on the SafeTensors path.** `DecoderSafeTensorsLoader` gains the F16 arm
  that BF16 has had since 0.25.0: with a `DTypePolicy` admitting FP16 (`Require(FP16)`,
  `Prefer(FP16)`, or `OneOf` containing FP16) it stops widening F16 tensors and wraps the
  on-disk 2-bytes-per-element buffer in `Fp16DenseTensorData`. The arm was missing only
  because no such storage type existed. `DefaultCpuOpsJvm` matches `NarrowFloatTensorData`
  and picks the kernel by codec, so an F16 checkpoint now stays near its on-disk footprint
  instead of inflating ~2× as FP32. Covers LLaMA, Qwen, and Voxtral, which share this loader.
- **Narrow-float KEEP_NATIVE on the GGUF path — `DTypePolicy` is honored there at all now.**
  `DecoderGgufWeightLoader` accepts a `dtypePolicy` and keeps F16 / BF16 source tensors packed
  instead of widening every one to FP32. `LlamaNetworkLoader`, `QwenNetworkLoader`, and
  `VoxtralNetworkLoader` plumb the policy attached via `withDtypePolicy` down into it; before
  this the GGUF branches constructed the loader without the policy and silently ignored it.
  This is the KEEP_NATIVE GGUF path the 0.25.0 notes parked, and it is what makes
  `Require(BF16)` real on GGUF.

  The packed path mirrors the FP32 path's layout handling exactly: for rank 2 it swaps the
  shape to `[cols, rows]` and **moves no bytes**. GGUF header dims are reversed relative to the
  logical row-major shape, so the "column-major → row-major" step is a reinterpretation, not a
  permutation (`DequantOps.transposeColumnMajorToRowMajor` returns its input unchanged). An
  actual element transpose here would have handed the matmul kernel a silently transposed
  weight matrix. The result is genuinely zero-copy — the on-disk buffer becomes the storage.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`DTypePolicyValidation` capability model is per-format.** `validate(policy, loaderName,
  keepNative: Set<DType>)` replaces the BF16-only `allowBf16Require: Boolean` (kept as a
  `@Deprecated` overload). A caller declares which narrow-float formats its chain actually
  hands through packed, and a `Require` naming one is accepted only by a chain that can honor
  it. The boolean could express neither "keeps FP16 but not BF16" nor the empty case.

  The two formats are tracked separately and never interchangeably: `Require(BF16)` still
  widens F16 sources, and vice versa. Both are 2 bytes per element, so mis-tagging F16 bytes as
  BF16 decodes to plausible-looking garbage rather than throwing. `DTypePolicyValidation
  .keepsNative(policy, native)` is the single decision point both loader chains share, mirroring
  the engine's `mapPolicyToNarrow` / `keepsNative`.
- **`Require(FP16)` is now accepted** by `LlamaNetworkLoader`, `QwenNetworkLoader`, and
  `VoxtralNetworkLoader` (both GGUF and SafeTensors), and **`Require(BF16)` is now accepted on
  their GGUF paths**. Both previously threw.
- **Binary-breaking (source-compatible): `DecoderGgufWeightLoader` constructors** gain a
  trailing `dtypePolicy: DTypePolicy = DTypePolicy.Any`, which changes their JVM descriptors.
  Kotlin and Java callers compile unchanged; already-compiled callers must be rebuilt.
  Behaviour with the default is identical to before.

### Fixed

- **`GemmaNetworkLoader` and `ApertusNetworkLoader` no longer accept a `Require(BF16)` they
  ignore.** Both have their own weight chains (`Gemma4WeightLoader` /
  `Gemma4SafeTensorsWeightLoader`, `ApertusWeightLoader` / `ApertusSingleSafeTensorsLoader`)
  which widen every narrow float to FP32 and have no KEEP_NATIVE path. Their SafeTensors
  entrypoints nevertheless passed `allowBf16Require = true`, so `Require(BF16)` validated and
  was then silently disregarded at load — the exact failure the eager validator exists to
  prevent. They now declare `keepNative = emptySet()` and reject it. **Callers relying on the
  old acceptance must switch to `Prefer(BF16)`** (a soft constraint, which still passes) until
  those chains grow a KEEP_NATIVE path.
- Moonshine v2 encoder sliding-window off-by-one (was cos 0.991 vs ONNX); the v2 config is set to the
  real tiny-streaming dims; the adapter is pos-embed add only (no LayerNorm).
- kgemma heavy-trace test heap raised to 12 g, with honest skips.

## [0.36.1] — 2026-07-17

Patch on **0.36.0** (same SKaiNET engine 0.36.0). Two additions: **BGE embedding models** on the
BERT DSL path (CLS pooling + retrieval prefixes), and **beam search** for the T5 decoder and the
vec2text inversion loop. Both are additive — existing consumers are untouched, and the vec2text
greedy path is unchanged when both beam widths are 1.

### Added

- **BGE embedding models** (`BAAI/bge-small-en-v1.5` and siblings) run on the BERT DSL path:
  - **CLS pooling.** `BertPooling { MEAN, CLS }` on `BertEncoderRuntime` /
    `createBertEncoderRuntime`; auto-detected from the sentence-transformers
    `1_Pooling/config.json` (absent file → `MEAN`, unsupported max/sqrt-len modes rejected
    loudly). Pooling stays outside the traced graph — OPTIMIZED mode and StableHLO export
    are unaffected.
  - **Query/document asymmetry.** `EmbeddingModel` gains `embedQuery` / `embedDocument` /
    `embedDocuments` (defaults delegate to `embed` — additive, existing consumers untouched).
    `PrefixedEmbeddingModel` + `EmbeddingModelProfiles` apply retrieval instruction prefixes
    per repo id (E5 `query: `/`passage: `, BGE query instruction); `fromHuggingFace` wires
    them automatically, `fromSafeTensors` accepts explicit `prefixes`.
  - **Integer checkpoint buffers no longer break loads.** BGE-style snapshots persist an
    I64 `embeddings.position_ids` buffer; the interim `FloatSafeTensorsLoader` skips
    non-float buffers (the index-free encoder never needs them). Drop when the engine's
    loader gains a tensor filter ([SKaiNET#822](https://github.com/SKaiNET-developers/SKaiNET/issues/822)).
  - Design + traceable plan: `docs/specs/embedding-model-coverage.md` (E5 multilingual
    follows in Phase 2 — Unigram tokenizer).
- **Token-level beam search on the T5 decoder.** `T5Runtime.generateBeam(memory, numBeams,
  maxLength, lengthPenalty)` returns up to `numBeams` sequences, best-first by length-normalized
  log-probability. It shares a new `decoderLastLogits()` step with greedy `generate`, and adds
  `logSoftmax` plus linear top-k helpers. There is still no KV cache, so decode cost scales
  roughly linearly with `numBeams`.
- **Sequence-level beam search across correction rounds.** `Vec2TextInverter.invert(...,
  sequenceBeamWidth, tokenBeams)` and `invertEmbedding()` keep `beamWidth` hypotheses between
  correction steps, ranked by cosine similarity to the target embedding — the oracle the beam
  exploits. `InversionModel.invertBeam` / `CorrectorModel.correctBeam` expose the top-N candidates
  from each stage.
- Verified end-to-end on real gtr-base weights: at one correction step, beam (sequence width 3,
  token beams 3) improves cosine **0.765 → 0.818** over greedy on the round-trip test's example
  sentence, with a visibly closer reconstruction. Covered by `Vec2TextRoundTripTest`
  (`invert_beamBeatsGreedy`), which skips unless `VEC2TEXT_MODELS_DIR` is set.

## [0.36.0] — 2026-07-12

Ships against **SKaiNET engine 0.36.0**. Headline: **BERT is now completely defined on the DSL
path** — the legacy hand-coded eager stack is removed (**BREAKING**, see *Removed*), and sentence
embeddings get a one-call factory with built-in Hugging Face Hub download. Also new: a **T5
encoder-decoder** runtime and a **vec2text embedding-inversion** pipeline (invert GTR embeddings
back to text). Downstream impact:
indexing the leaf-cli reference corpus (56 chunks) drops from 676.9 s to 44.5 s (~15×) with
identical embeddings.

### Added

- **BERT sentence embeddings completed on the DSL path.** `bertNetwork()` is now a numerically
  complete `tokens → hidden-states` encoder: the new `BertEmbeddings` module adds absolute-position
  and token-type embeddings (index-free `narrow`-based lookups, single-segment) that the DSL
  definition previously omitted. New `BertEncoderRuntime` executes it eagerly (**DIRECT**, default)
  or as a traced, optimized **ComputeGraph** (**OPTIMIZED**, shape-specialized per sequence length
  with an LRU cache) and adds masked mean pooling, the optional sentence-transformers `2_Dense`
  projection, and L2 normalization on top of the pure encoder graph. The encoder trace lowers to
  StableHLO (gather / dot_general / SDPA preserved) — export is gate-tested; IREE *execution* of the
  exported module stays out of scope for now. Verified against the PyTorch-validated legacy runtime
  on real MongoDB/mdbr-leaf-mt (hidden-state parity ≤ 2.2e-6) and DIRECT-vs-OPTIMIZED bit-exact.
- **One-call embedding factory with built-in Hugging Face download.**
  `BertEmbeddingModel.fromHuggingFace("MongoDB/mdbr-leaf-mt")` (llm-providers) downloads the
  snapshot via the engine's `skainet-data-source` (`hf://` URIs, `HF_TOKEN`-aware) into
  `~/.cache/skainet/models/`, streamed with `.part` + atomic rename, offline-safe after the first
  run; `fromSafeTensors(dir)` loads a local snapshot, auto-detecting weights, config, tokenizer
  (`vocab.txt` → `tokenizer.json`), and the `2_Dense/` head. `kbert-cli` accepts an HF repo id
  directly: `kbert MongoDB/mdbr-leaf-mt "query" "doc"`.
- `BertConfigParser` — shared `config.json` (+ `2_Dense/config.json` → `projectionDim`) parser,
  consolidating the copies previously living in `KBertJava` and downstream apps.
- **T5 encoder-decoder runtime** (`llm-inference/t5`, `sk.ainet.models.t5`). Hand-coded in the
  direct tensor-ops style (per-head attention via narrow/matmul/softmax, batch 1, no KV cache —
  the greedy decoder recomputes the stack per step), handling T5's specifics: no 1/√d attention
  scaling, learned relative-position bias (`T5RelativeBias`, block-0 table shared per stack,
  none in cross-attention), RMSNorm-style T5LayerNorm, un-gated ReLU FFN, tied embeddings with
  `d_model^-0.5` logit scaling. Includes `GtrEmbedder` — GTR sentence embeddings exactly as
  vec2text consumes them (raw T5 encoder + mean pooling; deliberately no Dense projection and no
  L2 normalization) — with a parity test against real `sentence-transformers/gtr-t5-base` weights.
- **vec2text embedding inversion** (`llm-inference/vec2text`, `sk.ainet.models.vec2text`).
  Port of vec2text's greedy corrector loop (`sequence_beam_width = 1`): `InversionModel`
  produces an initial hypothesis from a target GTR embedding, then `CorrectorModel` iteratively
  re-embeds and corrects it, early-stopping when the cosine score plateaus — `Vec2TextInverter`
  returns the best reconstruction plus the full step trace. Verified with an end-to-end
  round-trip test on real gtr-base weights.

### Fixed

- **BERT post-norm residual wiring.** The single-block-per-layer `bertNetwork()` definition wired the
  FFN residual to the pre-LayerNorm value — the transformer blocks' residual rule fits pre-norm
  decoder stacks, but BERT is post-norm. Each encoder layer is now two blocks (`attn` / `ffn`) so
  every residual segment starts at the correct value.
- **Bias-free `2_Dense` projection heads were silently dropped.** The legacy eager runtime required
  projection weight *and* bias; LEAF models ship `bias=false`, so it skipped the projection entirely
  (returning 384-dim vectors while advertising 1024). `BertEncoderRuntime` applies bias-free
  projections; `KBertJava` now picks up `2_Dense/` heads it previously ignored.
- **Graph replay dropped `permute` axes.** The ComputeGraph executor's builtin dispatch replayed
  `permute` as a plain last-two-dims transpose, breaking every multi-token attention trace —
  single-token decode never hit it. Fixed upstream in engine 0.36.0
  ([SKaiNET#803](https://github.com/SKaiNET-developers/SKaiNET/pull/803)), which this release
  consumes; the interim axes-aware `permute` handler in `LLMFusedOpHandlers` (never in a published
  release) is removed again.

### Removed

- **BREAKING: the deprecated hand-coded BERT stack is gone** — `BertRuntime`, `BertRuntimeWeights`,
  `BertLayerWeights`, `loadBertWeights`, `BertWeightMapper`, `BertTensorNames`, `BertIngestion`, and
  `BertNetworkLoader.fromRuntimeWeights`. Migrate to `createBertEncoderRuntime(config, tensors, ctx)`
  (tensors from `BertNetworkLoader.loadWeightTensors`) or, one level up, to
  `BertEmbeddingModel.fromSafeTensors(...)` / `fromHuggingFace(...)`. `SkaiNetEmbeddingModel`'s
  constructor now takes `BertEncoderRuntime`; `KBertJava` / `KBertSession` keep their method surface
  (`loadSafeTensors` / `encode` / `similarity`) with the constructor type changing. `BertModelConfig`
  and `MDBR_LEAF_IR_CONFIG` moved to `BertConfig.kt` (same package — imports unaffected). The
  `docs/optimizable-LLM-NNs-DAG.md` reference in the old deprecation pointed at a document that never
  existed; the real migration guide is `explanation/dsl-vs-handcoded.adoc`.

## [0.35.0] — 2026-07-09

Ships against **SKaiNET engine 0.35.0**, whose new `argMax` op this release uses to fold the LLM
`logits → token-ids` tail into the DSL trace.

### Added

- **FunctionGemma self-compile from the SKaiNET DSL** (`sk.ainet.transformers:…-kgemma`). One reusable
  dependency for the FunctionGemma-270M function-calling sLLM, in **both** SKaiNET execution modes:
  - `FunctionGemma.fromGguf(gguf).call("turn the light on")` → `ToolCall(set_lights, {state="on"})` —
    **eager** (DirectCpu + `OptimizedLLMRuntime(DIRECT)` + Octopus-v2 template + `CompactCodec`), runs
    anywhere on CPU, no iree. (The `partialRotary = 1.0` gemma3 rotary fix is applied.)
  - `FunctionGemma.exportCompiled(outDir)` / `FunctionGemmaExport.export(…)` — **compiled** edge path:
    traces `gemmaNetwork()` ending in `ops.argMax(logits, -1)` (the engine op), emits StableHLO with
    **bf16 external params** (bf16 globals + convert-on-load + bf16 safetensors). Promotes the former
    `RealGemmaBakeIrpaTest` and retires the Python argmax/f16 MLIR rewrites. Verified token-for-token
    against llama.cpp on the SL2610 board.
  - `exportFunctionGemma` Gradle task (for `scripts/compile-gemma.sh`); `kgemma` jvm deps gain
    `skainet-compile-hlo`/`-dag` + `gemma-iree` (`CompactCodec`).

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **Engine → 0.35.0.** Adopts the new engine line; the compiled FunctionGemma export depends on the
  engine's new `argMax` op. (engine 0.35.0)

## [0.34.1] — 2026-07-05

Patch on **0.34.0** (same SKaiNET engine 0.34.0). Fixes Moonshine encoder parameter naming.

### Fixed

- **Layer-qualified Moonshine encoder parameter names.** The encoder's attention and LayerNorm
  parameters were not prefixed with the layer (`attn.q_proj.weight`, `attn_norm.weight` repeated
  identically every layer), while the FFN parameters were (`enc.$layer.ffn_*`). By-name weight
  loading could therefore not distinguish the layers. All parameter names are now unique and
  layer-qualified (`enc.$layer.attn.*`, `enc.$layer.attn_norm.*`, `enc.$layer.ffn_norm.*`),
  matching the FFN convention. No public API change — `moonshineEncoder()` is unchanged.

## [0.34.0] — 2026-07-05

Ships against **SKaiNET engine 0.34.0**. Headline: the first **Moonshine** speech-to-text encoder
authored entirely in the SKaiNET NN DSL, plus the RoPE work that makes transformer exports
bit-exact on a real NPU.

### Added

- **`skainet-transformers-inference-moonshine`** (new, first published module) — the Moonshine-tiny
  audio **encoder** built in the NN DSL, bf16-native, emitting portable (hardware-agnostic) StableHLO.
  It compiles through the SKaiNET pipeline and transcribes correctly on both CPU and the Synaptics
  Torq NPU. The exported IR carries no target-specific ops — backend optimizations plug in from
  outside core (see the vendor-plugin pattern).
- **Partial rotary embeddings** in `transformer-core`: `RoPE` gains `partialRotaryFactor` (rotate only
  the leading fraction of each head, the rest passes through) and `freqDenomRotaryDim` (compute
  `inv_freq` over the rotary dim rather than the full head dim). `TransformerDsl.rope()` threads both.
  Matches models like Moonshine (rotate 32 of 36 head dims), verified against the reference ONNX.
- **`VoidDense(addBias = true)`** — a projection can now add its `$name.bias` term, keeping traced
  FFNs faithful to reference checkpoints that carry `fc1.bias` / `fc2.bias`.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **RoPE precision & form.** The interleaved rotation and its `cos`/`sin` tables are computed in
  **f32** (upcast, then back to model dtype), and the interleaved path uses the **full-head (ONNX)
  form** — numerically identical to the split-recombine form but bit-exact once accelerator layout
  passes sit between the split and merge. Fixes low-precision RoPE drift on NPU targets.
- **Engine → 0.34.0.** Transformer models inherit the engine's 0.34.0 work (f32 LayerNorm
  decomposition, the pluggable target-optimizer / op-granularity seam that keeps exported StableHLO
  portable).

## [0.33.0] — 2026-06-29

Ships against **SKaiNET engine 0.33.0**. No transformers API changes — this release adopts the new
engine line and routine dependency updates.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **Engine → 0.33.0.** Transformer models authored with this layer inherit the engine's 0.33.0 work;
  most relevant here, `layerNorm` / `rmsNorm` now lower to real `stablehlo.reduce`, so transformer
  exports compile and run on stock IREE (engine #769). The engine also fixes a silent autodiff
  gradient-drop (`elu`/`leakyRelu`/`permute`) and adds new differentiable ops (`cos`/`sin`/`gather`/…),
  available to model authors. (engine 0.33.0)
- **Dependencies:** Ktor client `3.5.1` (#198), Logback `1.5.36` (#199).

## [0.32.1] — 2026-06-26

Fixes streaming detokenization — generated text no longer runs words together
(`"the process"` → `"theprocess"`). Ships against engine **0.32.4**.

### Fixed

- **Per-token streaming decode preserves word-boundary spaces.** `SentencePieceSpecialTokens.decode(Int)`
  and `UpstreamTokenizerAdapter.decode(Int)` now route through the engine's new `Tokenizer.decodeToken(id)`
  (engine 0.32.4), which keeps each SentencePiece piece's leading space instead of stripping it per token
  (the sequence-level `addSpacePrefix` strip is only correct once per sequence). Fixes correct-but-spaceless
  output in streaming generation (kllama, agent loops). Adds `SentencePieceSpecialTokensStreamingTest`.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **Engine pin `skainet 0.32.2 → 0.32.4`** (adds `Tokenizer.decodeToken`).

## [0.32.0] — 2026-06-25

Brings the real-GGUF **Llama** eager path up to the Gemma standard (packed
`NATIVE_OPTIMIZED`) and **unblocks StableHLO/IREE export for Llama-family models**
(traceable interleaved RoPE). Ships against engine **0.32.2**.

### Added

- **Eager `NATIVE_OPTIMIZED` packed path for Llama.** `LlamaNetworkLoader.fromGguf(NATIVE_OPTIMIZED)`
  keeps `Q4_K`/`Q6_K` weights packed and runs them through `OptimizedLLMRuntime` — new `LlamaQuantLayout`
  + `LlamaPackedWeights.convertLlamaWeightsPacked`, mirroring `convertGemmaWeightsPacked`. Coherent
  output matching llama.cpp; the low-footprint path real-GGUF Llama inference on constrained ARM was
  missing. (ccbd87e)

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **Fused decode-attention fast path.** `MultiHeadAttention`'s decode step (`seqQ == 1`) now computes
  scores → softmax → GQA-weighted-V directly from the cached K/V, bypassing the `repeatKVHeads` concat
  and the `unsqueeze → SDPA → squeeze → permute` chain — ~1.5× decode throughput, bit-identical output.
  Prefill (`seqLen > 1`) keeps the general SDPA path. (3791f88)
- **Engine pin `skainet 0.31.0 → 0.32.2`** (0.32.2 is the first engine release exposing
  `ExecutionContext.isRecording`, required by the trace-faithful KV-cache path).

### Fixed

- **Packed token-embedding gather for Llama** — `fromGguf(NATIVE_OPTIMIZED)` no longer fails with
  `gather: unsupported input rank 1`; the packed embedding is wired through the canonical loader. (ccbd87e)
- **Interleaved RoPE is now traceable.** In `INTERLEAVED` mode (Llama / Mistral / most GGUF) the rotation
  used a raw float-array path (`copyToFloatArray` / `fromFloatArray`) that, under graph tracing, baked the
  rotated Q/K as a *disconnected constant* — severing them from the projection weights and crashing
  `iree-compile` (null-deref in constant folding) on the exported graph. `RoPE` now records the rotation
  as tensor ops when running under the tracing wrapper; eager execution keeps the byte-identical raw-array
  fast path. Unblocks Llama/Mistral/GGUF StableHLO/IREE export. (019b049)

## [0.31.1] — 2026-06-17

Adds **`transformer-core`** — the framework NN primitives (attention, the KV-cache family, embedding,
norms, RoPE, SwiGLU/GeGLU FFN, residual, linear projection) extracted from `llm-core` so they build on the
**full Kotlin target matrix including `androidNative`** (32-bit + 64-bit ARM). `llm-core` re-exports it, so
existing consumers are unaffected; ARM-native downstreams (e.g. on-device whisper) can now reuse the
primitives instead of reimplementing them.

### Added

- **`transformer-core` module** (`sk.ainet.transformers:skainet-transformers-transformer-core`) — the
  lang-core-only NN primitives, reusable on every target incl. `androidNativeArm32`/`androidNativeArm64`.
  Depends only on `skainet-lang-core`. Added to the BOM. (#183)

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`llm-core` now `api`-depends on `transformer-core` and re-exports it** (no behaviour change). The NN
  primitive sources moved out of `llm-core` into `transformer-core`; `dsl/decoder/*` stayed (it needs the
  compile-opt-coupled `HybridTransformerBlock`). `MultiHeadAttention`'s diagnostic `dumpStats` is decoupled
  via a settable `mhaStatSink` that `HybridTransformerBlock` wires to llm-core's platform `dumpStats`.

### Notes

- **Engine pin unchanged (`skainet = 0.31.0`).** `transformer-core` needs nothing new from the engine (only
  `skainet-lang-core`, already in 0.31.0), so this patch ships against engine **0.31.0** — the one case the
  transformers-`X.Y.Z` ↔ engine-`X.Y.Z` alignment is intentionally relaxed (additive + engine-independent).

## [0.31.0] — 2026-06-15

Version-aligned with **SKaiNET 0.31.0**. Completes the eager board-decode path
for FunctionGemma: the tied **Q8_0 lm_head now stays packed** (paired with the
engine's `ops.transpose` fix for all packed dtypes), and `load()` can cap the
context to fit constrained devices.

### Added

- **`maxInferenceLen` on `GemmaNetworkLoader.load()`** — an optional cap on the
  context length the eager network sizes its KV cache + RoPE tables for (default
  `min(contextLength, 4096)`, threaded through `applyWeightsToNetwork` →
  `gemmaNetwork`). A constrained-device consumer (e.g. the 1.9 GB SL2610 board)
  can pass a small value (e.g. `32` for a short tool-call prompt) to shrink the
  KV cache ~100×, which otherwise allocates ~0.4 GB at the first forward and OOMs
  the board after the weights load. Default `null` preserves existing behaviour. (#180)

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`gradle/libs.versions.toml` `skainet` pin: 0.30.0 → 0.31.0.** Picks up the
  engine's `ops.transpose` lazy-rewrap fix for **all** packed matmul dtypes
  (Q8_0/Q4_0 added) — required so the packed Q8_0 lm_head below transposes
  through `linearProject` instead of throwing `ClassCastException`. Downstream
  consumers get the upstream SKaiNET BOM transparently via `:llm-bom`.
- **`gradle.properties` `VERSION_NAME=0.31.0`.** Lock-step with the engine.
- **`com.networknt:json-schema-validator` → 3.0.4.** (#175)

### Fixed

- **Tied Q8_0 lm_head stays packed in the eager `NATIVE_OPTIMIZED` Gemma path.**
  FunctionGemma's `token_embd` is Q8_0 and tied, so `convertGemmaWeightsPacked`
  was dequantizing **both** `token_embd` and `output` to FP32 (2×~0.67 GB) —
  OOM on the 1.9 GB SL2610. `output`/lm_head now packs as Q8_0
  (`packGemmaKQuant` gained a Q8_0 case; the row-major→block-major relayout is
  generalized with a `blockSize` param) and runs on the (NEON) Q8_0 kernel;
  `token_embd` stays FP32 (it is gathered, not matmul'd) but is wrapped no-copy
  via `DenseFloatArrayTensorData` instead of `ctx.fromFloatArray` (which
  allocated a second ~0.67 GB buffer). Tied embed/lm_head footprint
  ~1.34 GB → ~0.76 GB. Verified byte-identical decode parity
  (`GemmaQ5KPackedParityTest`) and a stable ~1.06 GB load on the SL2610. (#179)

## [0.30.0] — 2026-06-14

Version-aligned with **SKaiNET 0.30.0**. Skips 0.29.x — SKaiNET-transformers
tracked the engine internally across that window (the in-progress Q5_K kernel
shipped as a local `0.29.1`) without a tagged release. The headline is
**Q5_K stays packed in the eager Gemma runtime** and the **Gemma
`NATIVE_OPTIMIZED` packed-weight path is now Kotlin/Native–ready** — the board
binary can keep K-quant weights packed without the JVM's `java.lang.foreign`
MemSeg path.

### Added

- **Q5_K packed in-kernel dequant in the eager Gemma runtime.** FunctionGemma-270M
  ships as `Q5_K_M`, but `GemmaMemSegConverter` previously dequantized Q5_K
  weights to FP32 on load ("no native matmul kernel yet for Q5_K"), giving up
  both the memory saving and the in-kernel dequant. SKaiNET 0.30.0 provides a
  first-class Q5_K packed matmul (`Q5_KBlockTensorData` + `Q5KMatmulKernel`:
  scalar / Panama / native), so the converter now relayouts the GGUF bytes to
  block-major and wraps them as `Q5_KBlockTensorData` (176 B/block). Dispatch and
  the lazy transpose reach the kernel through `DefaultCpuOps`. Verified by
  `GemmaQ5KPackedParityTest` (`-PincludeIntegration`): the Q5_K packed path
  decodes FunctionGemma byte-identically to the FP32 baseline —
  `[262146, 236769, 3255, 718, 498, 1373, 262152, 106]` →
  `<tool_0>(state="on")<end>` for *"Turn the light on."*
- **Kotlin/Native–ready Gemma packed-weight path.** The `NATIVE_OPTIMIZED`
  packed conversion was `jvmMain`-only (it built `MemSeg`/`Arena`-backed tensors
  via `java.lang.foreign`), so the Kotlin/Native board binary couldn't keep
  K-quant weights packed. The platform-neutral pieces now live in `commonMain`:
  - **`GemmaQuantLayout.kt`** (`commonMain`) — `logicalShapeFor`,
    `relayoutKSeriesRowMajorToBlockMajor` (KMP-safe `copyInto`), and
    `packGemmaKQuant<T>()`, which builds heap-packed Q4_K/Q5_K/Q6_K
    `BlockTensorData` directly with no `MemSeg`/`Arena`.
  - **`GemmaPackedWeights.kt`** (`commonMain`) — `convertGemmaWeightsPacked`
    packs Q4/Q5/Q6_K matmul weights to heap `Q*_KBlockTensorData`, dequants
    `token_embd`/`output` to FP32 (gathered, no transpose) and any other quant
    type to FP32 `[out, in]`. `extractRawBytes` reads the loader's bytes back
    across both backings (JVM `IntArrayTensorData` / native `Byte`-typed).
  - **`GemmaNetworkLoader.load()`** now runs `convertGemmaWeightsPacked` before
    `applyWeightsToNetwork` under `NATIVE_OPTIMIZED`, so `load(NATIVE_OPTIMIZED)`
    yields a runnable network on the board *and* the JVM (previously it could not
    be built from raw-byte weights at all). `GemmaMemSegConverter` (`jvmMain`)
    now shares the `commonMain` helpers; only the `MemSeg`/FFM conversion and the
    FP32 fallbacks stay JVM-only.
  Verified on JVM and `linuxX64` (`GemmaQuantLayoutTest`): relayout, packing, and
  the native byte-extraction round-trip run on every target, and
  `GemmaQ5KPackedParityTest` confirms all three paths (FP32 baseline, `jvmMain`
  MemSeg-packed, `load()` packed) produce the identical token sequence.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`gradle/libs.versions.toml` `skainet` pin: 0.28.1 → 0.30.0.** Picks up the
  released Q5_K packed matmul, the NEON native kernels, and the Kotlin/Native
  cinterop. Downstream consumers get the upstream SKaiNET BOM transparently via
  `:llm-bom`, so no per-consumer migration is needed.
- **`gradle.properties` `VERSION_NAME=0.30.0`.** Lock-step with the engine.
- **`settings.gradle.kts` reverts the `mavenLocal()`-first dev shim.** The
  ordering added while consuming the in-progress local SKaiNET `0.29.1` is no
  longer needed now that 0.30.0 is on Maven Central; the release resolves the
  engine purely from Central. The opt-in `-PuseLocalSkainet` composite build is
  unchanged for local engine work.

### Fixed

- **`fix(gemma): dequant kernel-less quant types in `NATIVE_OPTIMIZED` instead of
  leaving raw bytes`.** Loading a Gemma GGUF whose attention/FFN weights used a
  quant type with no packed SIMD kernel (e.g. Q5_1) under
  `QuantPolicy.NATIVE_OPTIMIZED` crashed at the first decode step
  (`Transpose requires at least 2 dimensions` in `MultiHeadAttention` →
  `linearProject`): `GemmaMemSegConverter.convertOne` left every unhandled quant
  type as raw 1-D bytes. Kernel-less types now dequantize to a correct FP32
  `[out, in]` weight via a new `dequantPackedToFp32` helper (mirroring the proven
  `Gemma4WeightLoader.createTensor` column-major → row-major transpose). The
  supported packed types (Q4_0/Q8_0/Q4_K/Q6_K) keep their fast SIMD form; only
  kernel-less types pay the FP32 dequant.
- **`fix(llama): dequantize Q4_1 (and all non-packed quant types) in
  `DecoderGgufMemSegConverter``.** The converter handled only Q4_0/Q8_0 (packed)
  and Q4_K/Q5_K/Q6_K (dequant); every other quant type fell through an `else`
  branch that logged a warning and passed the raw quant bytes through unchanged,
  crashing deep inside matmul (e.g. `unsupported quant type Q4_1 for
  blk.0.ffn_down.weight` on Q4_1 Qwen3 models). The `else` branch now routes
  through `DequantOps.dequantFromBytes` to FP32, covering Q4_1, Q5_0, Q5_1, Q8_1,
  IQ4_NL/XS, TQ1/2_0, etc.; genuinely unknown types now fail explicitly at load
  time instead of crashing later inside matmul. Closes
  [#654](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/654).

### Tests / CI

- **`GemmaQ5KPackedParityTest`** — byte-identical decode parity across the FP32
  baseline, the `jvmMain` MemSeg-packed path, and the `load(NATIVE_OPTIMIZED)`
  `commonMain` packed path.
- **`GemmaQuantLayoutTest`** (`commonTest`) — block-transpose relayout, packing,
  and the byte-extraction round-trip; runs on JVM and `linuxX64`.
- **`DecoderGgufMemSegConverterTest`** — regression that a Q4_1 weight is
  dequantized to its logical 2-D FP32 shape rather than passed through as 1-D
  bytes.
- **`fix(gemma): macosArm64 target for `gemma-iree``** and CI parity fixes:
  MLIR-dump tests write to a portable build dir instead of a hardcoded local
  path; browser Mocha gets a 60 s timeout (parity with the engine repo).
- **`test(gemma): repoint stale FunctionGemma GGUF path`** — six real-model
  integration tests now point at the in-repo
  `sl2610-function-calling/models/` location, matching
  `GemmaQ5KPackedParityTest`; all pass against the published SKaiNET 0.30.0
  (`-PincludeIntegration`).

## [0.28.1] — 2026-06-06

Version-aligned with **SKaiNET 0.28.1**. Skips 0.26.x / 0.27.x —
SKaiNET-transformers tracked the engine internally across that window without a
tagged release.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`gradle/libs.versions.toml` `skainet` pin: 0.27.0 → 0.28.1.** Picks up the
  completed Kotlin DSL → StableHLO → IREE export path. SKaiNET 0.28.0/0.28.1
  closed the remaining DAG-DSL export bugs: shape-changing ops now declare their
  inferred output type instead of echoing operand-0 — `reshape`/`matmul`/`concatenate`
  ([SKaiNET #673](https://github.com/SKaiNET-developers/SKaiNET/issues/673)) and
  `conv1d`/`gather`/`maxpool2d`/`avgpool2d`/`flatten`
  ([SKaiNET #675](https://github.com/SKaiNET-developers/SKaiNET/issues/675)) — and
  `reduce_window` is emitted in IREE's generic region form. A full gemma3 graph
  traced through `GemmaMlirDumpTest` / `GemmaTraceTest` now lowers to StableHLO
  that `iree-compile`s to a `vmfb`. No transformers-side API changes; existing
  callers compile unchanged.

### Verified

- `:llm-inference:gemma:jvmTest` green against the published SKaiNET 0.28.1
  (`GemmaMlirDumpTest` 1/1, `GemmaTraceTest` 1/1).

## [0.25.0] — 2026-05-25

Version-aligned with **SKaiNET 0.25.0**. Skips 0.24.x — SKaiNET-transformers has
been on 0.23.4 since 2026-05-08; the engine bumped 0.23.1 → 0.25.0 in the same
window without a tagged 0.24.x release on either side.

### Added

- **`DTypePolicy` accepted on every `*NetworkLoader.fromGguf` / `.fromSafeTensors`
  entrypoint.** SKaiNET 0.25.0 introduced the
  [hybrid adaptive DSL with optional dtype constraints RFC](https://github.com/SKaiNET-developers/SKaiNET/pull/616)
  — a sealed `DTypePolicy` type (`Any | Require | Prefer | OneOf`) carrying
  execution-side dtype intent through the loader / DAG / resolution pipeline.
  `LlamaNetworkLoader`, `QwenNetworkLoader`, `GemmaNetworkLoader`,
  `ApertusNetworkLoader`, and `VoxtralNetworkLoader` now each accept
  `dtypePolicy: DTypePolicy = DTypePolicy.Any` on every public companion
  factory. The policy is eagerly validated against the loader's actual
  output dtypes at construction time (via the new
  `sk.ainet.apps.llm.DTypePolicyValidation` helper), matching the SKaiNET
  0.25.0 `StreamingGgufParametersLoader.validatePolicy()` /
  `SafeTensorsParametersLoader.mapPolicyToBf16()` semantics:
  - GGUF entrypoints accept `Any` / `Prefer` / `OneOf` / `Require(FP32)` and
    reject `Require(BF16)` / `Require(FP16)` / `Require(other)` with the same
    error messages as SKaiNET's own GGUF loader.
  - SafeTensors entrypoints additionally accept `Require(BF16)` (matching the
    `KEEP_NATIVE` precedent that `Bf16LoadPolicy.toDTypePolicy()` is built on
    upstream).
  - All entrypoints fall through with no behavioural change on the default
    `Any` value, so the bump is fully back-compat.
- **`decoderTransformerNetwork(dtypePolicy = …)`** parameter on the shared
  decoder-only builder in `llm-core` — declarative slot for the top-level
  block policy. Forward-compat surface; not yet propagated into the underlying
  `DagBuilder.op(..., dtypePolicy = …)` slot SKaiNET 0.25.0 introduced
  (`HybridTransformerBlock.compile()` will read this in a follow-up). Setting
  a non-`Any` value compiles today and starts taking effect when the
  compile-step plumbing lands — no API change at consumers.
- **SafeTensors BF16 KEEP_NATIVE** in `DecoderSafeTensorsLoader`. When the
  consumer attaches a `DTypePolicy` that admits BF16 (`Require(BF16)`,
  `Prefer(BF16)`, or `OneOf` containing BF16), the loader stops dequanting
  BF16 tensors and instead wraps the packed 2-bytes-per-element buffer in
  `Bf16DenseTensorData`. The matmul dispatch in `DefaultCpuOpsJvm` (SKaiNET
  0.25.0) detects `Bf16TensorData` at runtime and routes to the SIMD BF16
  kernel — so a BF16 SafeTensors checkpoint now stays near its on-disk
  footprint in RAM instead of inflating ~2× to FP32. Threaded through
  `LlamaNetworkLoader` / `QwenNetworkLoader` / `VoxtralNetworkLoader`
  (each forwards `loader.dtypePolicy` into the
  `DecoderSafeTensorsLoader<T>(ctx, T::class, metadata, tied, dtypePolicy)`
  constructor). The default value remains `DTypePolicy.Any` — adaptive
  FP32 dequant, no behavioural change for existing callers. Validation
  errors still fire at the `LlamaNetworkLoader.withDtypePolicy(...)`
  boundary: `LlamaNetworkLoaderDTypePolicyTest` pins each policy arm.
- **Three reference smoke tests with `@Tag("smoke-reference")`.** The new
  smoke tier exists alongside the existing `@Tag("integration")` filter and
  pins the three architectures we always want to run end-to-end:
  - `llm-runtime/kllama` — `Qwen3ReferenceSmokeTest` (Qwen3-1.7B Q8_0 GGUF;
    exercises the new SKaiNET 0.25.0 `Q8_0MatmulKernel` end-to-end +
    Qwen's `RoPEMode.SPLIT_HALF` + QK-Norm).
  - `llm-runtime/kgemma` — `Gemma4ReferenceSmokeTest` (Gemma-4 E2B SafeTensors;
    sliding-window attention + per-layer KV sharing).
  - `llm-test/llm-test-java` — `BertLeafReferenceSmokeTest` (MongoDB
    `mdbr-leaf-ir` SafeTensors via the Java `KBertJava` consumer surface,
    with a cosine-similarity sanity check on paraphrase embeddings).
  Run with `./gradlew test -PsmokeReference -PincludeIntegration`. Each test
  self-skips via JUnit `Assumptions.assumeTrue` when the model artifact isn't
  resolvable through the standard `~/.lmstudio/models/` /
  `~/.cache/huggingface/hub/` / env-var fallback chain, so CI without model
  files stays green.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`gradle/libs.versions.toml` `skainet → 0.25.0`.** Downstream consumers
  already get the upstream SKaiNET BOM transparently via `:llm-bom`
  (`api(platform("sk.ainet:skainet-bom:${libs.versions.skainet.get()}"))`,
  unchanged since 0.23.4 when the BOM auto-discovery convention plugin
  landed) — no per-consumer migration needed.
- **`gradle.properties` `VERSION_NAME=0.25.0`.** Lock-step with the engine.
- **`tasks.withType<Test>().configureEach { ... }`** at the root build now
  honors a `-PsmokeReference` project property — symmetric to the existing
  `-PincludeIntegration`. When set, JUnit Platform is filtered to
  `@Tag("smoke-reference")` so the smoke tier runs in isolation
  (`./gradlew test -PsmokeReference -PincludeIntegration`).
- **`tests/smoke/smoke-models.json`** gains a `"reference": true` flag on
  the three reference entries (`Qwen3-1.7B-Q8`, `Gemma4-E4B-GGUF`,
  `MongoDB-mdbr-leaf-ir`) so the shell smoke harness and the JVM smoke
  tier point at the same artifacts. The `smoke-test.sh` script does not
  yet consume the flag — follow-up.
- **`smoke-reference` GitHub Actions workflow.** New
  `.github/workflows/smoke-reference.yml` triggers the three
  `@Tag("smoke-reference")` tests via `./gradlew test -PsmokeReference
  -PincludeIntegration`. `workflow_dispatch`-only (manual) with three
  optional URL inputs — supply each artifact URL via the dispatch form
  and the staging steps download it into `RUNNER_TEMP`, set the env var
  the test reads (`QWEN3_1B7_MODEL_PATH` / `GEMMA4_E2B_SAFETENSORS_PATH`
  / `LEAF_MODEL_DIR`), and the smoke tier actually exercises the models.
  Run with empty inputs and every test self-skips via JUnit
  `Assumptions` — the workflow is green either way, so it's safe to
  promote to `push: branches: [develop]` later once a self-hosted
  runner with pre-cached checkpoints is available.
- **Catalog goes BOM-only.** Every `skainet-*` alias in
  `gradle/libs.versions.toml` is now coordinate-only (no `version.ref`);
  versions are supplied by the `sk.ainet:skainet-bom` platform
  constraint re-exported by `:llm-bom`. Every consumer module gains
  `implementation(project.dependencies.platform(project(":llm-bom")))`
  in each source set that pulls a `skainet-*` artifact. Bumping the
  engine is still a one-line change at the top of the catalog (the
  `[versions] skainet = "X.Y.Z"` line drives the BOM platform
  reference in `llm-bom/build.gradle.kts`), but every internal build
  now exercises the BOM — so a BOM-coverage regression fails locally
  instead of leaking into a published artifact. Mirrors the
  `llm-test/llm-test-java` reference pattern that landed in 0.23.4.

### Deferred

These pieces of the dtype-policy RFC integration are intentionally not in
this release. The threading surface accepts the API so consumers can
compile against the eventual implementation; the actual behavioural
changes land in follow-up PRs.

- **Per-DSL-layer dtype-policy parameters** on `TransformerDsl.kt` factories
  (`embedding` / `rmsNorm` / `multiHeadAttention` / `swiGluFFN` / `geGluFFN`
  / `xielu`). The DSL is module-based and would need a `Module`-level
  metadata side-map to carry the policy down to compile time; landing
  that without a consumer that reads it would add maintenance surface
  for no behavioural value today.
- **`HybridTransformerBlock.compile()` honoring the policy on
  `DagBuilder.op(..., dtypePolicy = …)` per the W6 SKaiNET PR.** Blocked
  on the side-map above.
- **`DecoderGgufWeightLoader` per-tensor policy enforcement.** The GGUF
  loader still dequants BF16 → FP32 unconditionally — SKaiNET 0.25.0's
  `StreamingGgufParametersLoader.validatePolicy()` itself rejects
  `Require(BF16)` for GGUF today (no KEEP_NATIVE GGUF backing yet), so
  this is parked until the engine grows that path. *(SafeTensors BF16
  KEEP_NATIVE shipped in this release — see Added.)*

## [0.23.4] — 2026-05-08

Transformers-only release; no SKaiNET engine bump in this version. The
focus is the BOM and the consumer-facing docs.

### Fixed

- **BOM coverage gap.** `:llm-inference:apertus` and `:llm-inference:voxtral`
  ship to Maven Central but were missing from `skainet-transformers-bom`'s
  constraints. Consumers who imported the BOM and pulled either of these
  artifacts got no version alignment for them.
- **Wrong artifact IDs in the README and tutorials.** The "Current release"
  snippet in `README.md` and the two tutorial pages
  (`getting-started-java.adoc`, `llama3-tool-calling.adoc`) showed
  `sk.ainet.transformers:llm-core` / `llm-runtime-kllama` / `llm-agent` —
  those are project paths, not published artifact IDs. The real
  coordinates are `skainet-transformers-core`,
  `skainet-transformers-runtime-kllama`, `skainet-transformers-agent`;
  anyone copy-pasting hit a "module not found" error. Fixed and switched
  the snippets to the BOM pattern so future version bumps only need to
  touch one line.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **BOM internals: auto-discovery.** The constraint list in
  `llm-bom/build.gradle.kts` is no longer hand-maintained. A new
  convention plugin in `buildSrc/` (`sk.ainet.transformers.bom-coverage`)
  auto-discovers every sibling subproject that applies
  `com.vanniktech.maven.publish` and adds it as an `api` constraint on
  the BOM. The only manual input left is the exclusion list (currently
  just `:llm-performance`); the BOM is coherent by construction —
  missing or drifting modules can no longer happen.
- **`llm-test-java` consumes SKaiNET through the BOM** so the BOM is
  exercised during the build itself; a regression in BOM constraints
  fails locally instead of leaking into a published artifact.
- **Removed dead `group = "sk.ainet.llm"` override** from the root build.
  The published group has always been `sk.ainet.transformers` (sourced
  from `gradle.properties`); the override was being overridden in turn
  by vanniktech at publish time. The in-memory project group now matches
  the published group, which removes a footgun for anyone trying to
  resolve internal modules by GAV.

## [0.23.3] — 2026-05-06

Version-aligned with **SKaiNET 0.23.3**.

### Added

- **Prefill progress callback.** `generateUntilStop` gains an optional
  `onPrefill: ((Int, Int) -> Unit)?` parameter that fires once per prompt
  token during the autoregressive prefill loop, with `(done, total)` —
  `done` is 1-based, `total` is `prompt.size`. Plumbed through both
  `AgentLoop.run` and `AgentLoop.runWithEncoder` as a new
  default-no-op `AgentListener.onPrefillProgress(done, total)` method.

  Why this matters: prefill is autoregressive in 0.23.x (the comment on
  `generateUntilStop` documents the `forwardBatched` correctness
  regression we reverted), so on a CPU-only runtime with a 300-token
  prompt the first `onToken` lands tens of seconds to minutes after the
  agent loop starts — UIs previously had no way to show the loop was
  alive. The new callback closes that gap (e.g. `prefill: 32/282 (11%)`).

  Backwards compatible — the new parameter and interface method default
  to null/no-op, so existing `AgentListener` implementations and callers
  compile and behave unchanged.

### Tests

- New tests for the prefill callback in `GenerateExtensionsTest`:
  - `generateUntilStopReportsPrefillProgressForEachPromptToken` —
    one `(done, total)` pair per prompt token, in order, with `done`
    1-based and `total = prompt.size`.
  - `generateUntilStopWithEmptyPromptDoesNotInvokePrefillCallback` —
    callback never fires for an empty prompt.

## [0.23.2] — 2026-05-05

Version-aligned with **SKaiNET 0.23.2**.

### Added

- **Llama 3 tool-calling walkthrough** — end-to-end docs for app integrators,
  covering chat template, JSON tool-call format, and `JavaAgentLoop` wiring.
- **Llama-3.2-1B-Instruct smoke test** with a tool-calling assertion.
- **MongoDB / mdbr-leaf-ir embedding entry** in the smoke runner catalogue.
- **`kllama-cli`**: prompts, raw responses, and tools list now logged by
  `ToolCallingDemo`.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- **`kllama-cli`, `kllama-native`, and `kllama-wasm` swapped to the DSL
  path** (`OptimizedLLMRuntime` + `llamaNetwork()`); placeholder GPU
  attention/tensor stubs deleted; native benchmark scenario renamed to
  `native-cpu-throughput`.
- **`KLlamaJava` facade swapped to the DSL path.**
- **`llm-core`**: SentencePiece decorator + GGUF tokenizer now route
  through upstream `sk.ainet.io.tokenizer` instead of a local fork; fixes
  Qwen / GPT-2 BPE GGUF tokenization.

### Fixed

- `fix(tool-calling): tolerate markdown code fences around Llama 3 JSON
  tool calls` — the parser previously skipped fenced JSON, causing the
  agent loop to keep generating until `maxTokensPerRound` instead of
  executing the call.
- `fix(qwen): NEOX (SPLIT_HALF) RoPE pairing for Qwen3 GGUFs.`
- `fix(transformer): thread metadata RMSNorm eps through QK-norm.`
- `fix(llama): inject logical 2D shape and dequant token_embd in DSL
  converter.`
- `fix(kllama-cli): route Llama GGUF/SafeTensors back to eager
  `LlamaRuntime`` — the DSL Q4/Q8 path is functionally correct but needs
  first-class Q4/Q8 DTypes to match the SIMD perf of the legacy path.
  Tracked as a followup.
- `fix(kllama-cli): apply application plugin so :run task is wired.`
- `fix(smoke): tolerate runners that don't emit tok/s (embedding models).`

### Removed

- `:llm-runtime:kqwen` module and `LlamaIngestionBlocking.kt` deleted.

### Docs

- API dumps refreshed for 0.23.2 (`api/` directory).

## [0.23.1] — 2026-05-04

Version-aligned with **SKaiNET 0.23.1**.

### Added

- **Apertus end-to-end.** Real-GGUF loading now works on top of skainet 0.23.x's
  block-major Q4_K `TensorData` wiring. Routing fix to go through
  `OptimizedLLMRuntime` + `apertusNetwork()`, plus chat template, tool calling,
  and integration tests against `Apertus-8B-Q4_K_S`. See
  [`APERTUS_ROLLOUT.md`](APERTUS_ROLLOUT.md).
- **Gemma 4 chat-model JVM facade** (`Gemma4ChatModel`) for embedded text-only
  deployments. `close()` now propagates to the mmap arena. The PLE mmap path
  consumes upstream `loadTensorStorageMapped` rather than maintaining a fork.
- **Multi-id EOS / stop-token support** in the chat layer — needed for templates
  that emit several end-of-sequence markers (e.g. ChatML / Apertus).
- **End-to-end smoke test** in `llm-test/llm-test-java`
  (`Llama3LeafSmokeTest`) that wires LEAF (`mdbr-leaf-mt`, via `KBertJava`) and
  Llama 3.2-1B (`KLlamaJava`) in one JVM, gated on env vars / cache fallbacks
  so CI without the checkpoints cleanly skips.
- **Apertus tool calling** as a first-class family alongside Llama 3, Gemma 4,
  Qwen, and ChatML/Hermes.

- On-device Android E2E SmolLM2 generation spike for the runtime facades (#288, refs #272).

### Changed

- `gradle/libs.versions.toml` `skainet` pin: 0.22.1 → **0.23.1**.
- `VERSION_NAME`: 0.21.1 → **0.23.1** (no 0.22.x transformers release was tagged;
  the version line jumps to keep the engine and consumer artifacts in sync).
- `kllama-cli` and `skainet-cli` shadow-jar builds now apply the
  `ServiceLoader` `META-INF/services` merge fix-up so the priority-100
  `skainet-backend-native-cpu` provider is picked up at runtime.
- `llm-test/llm-test-java` `maxHeapSize` 8g → 16g — the previous cap OOM'd
  while loading both Llama 3.2-1B + LEAF in a single JVM.

### Fixed

- `fix(apertus): force-dequant token_embd under NATIVE_OPTIMIZED` — Apertus
  was producing garbage on quantized embeddings; we now dequant the token
  embedding tensor regardless of policy, matching upstream behaviour.
- `fix(tokenizer): auto-detect SentencePiece marker in fromTokenizerJson` —
  models that ship a `tokenizer.json` without the explicit
  `pre_tokenizer.type = SentencePiece` marker now decode correctly.
- `fix(gemma4): produce coherent text on real SafeTensors checkpoint` — the
  loader path for full HF-format Gemma 4 checkpoints (not just the GGUF
  variant) now produces coherent generations end-to-end.
- `fix(apertus): route through OptimizedLLMRuntime + apertusNetwork()` —
  the legacy direct-runtime path was bypassed; Apertus now flows through the
  optimized DAG runtime like every other family.

### Tests / CI

- `test(apertus): real-GGUF loader integration test against Apertus-8B-Q4_K_S`.
- `test(apertus): pin weight-loader fixes with regression tests`.
- `test(kgemma): fast tokenizer parity guard against HF reference`.
- `test(kgemma): tighten tool-call probe budget + add env override`.
- Native-cpu provider now wired into the `qwen` and `llama` JVM test runs so
  the priority-100 FFM kernels are exercised during CI.

### Docs

- `docs(apertus): document chat-template format` plus the staged-rollout plan
  at the repo root (`APERTUS_ROLLOUT.md`).
- README refreshed: lead with native FFM CPU performance numbers, current
  release coordinates at 0.23.1, "What's new" section in place of the previous
  "In develop, not in X yet" callout.

### Removed

- `chore(apertus): close out rollout — remove deprecated runtimes`. The
  pre-rollout direct-runtime entry points for Apertus are gone.

## [0.21.1] — 2026-04-30

Hotfix release: add missing `POM_NAME` for the `apertus`, `voxtral`, and
`llm-performance` modules so Maven Central publishing succeeds.

## [0.21.0] — 2026-04-29

Version-aligned with **SKaiNET 0.21.0**.

- `chore(release): bump SKaiNET to 0.21.0, prepare transformers 0.21.0` —
  mirror the engine version in the transformers line so the coupling is
  explicit for Maven Central consumers. Engine highlights (delivered via
  the bump): Panama Vector FP32 matmul kernel auto-discovered via
  `ServiceLoader`, `ScratchPool` SPI, Q4_K SIMD-fused matmul kernel,
  Q6_K dequant via `ByteVector ql` + `qh` extraction, canonical ggml
  layout for Q4_K + Q5_K, FP32 `MemSeg` arena leak fix.
- `VERSION_NAME` jumps 0.18.0 → 0.21.0 to align tags with the engine; no
  0.17.0 / 0.19.x / 0.20.0 transformers releases were ever tagged.

## [0.18.0] — earlier

Last published transformers release before the engine-aligned version line.
See `git log v0.16.0..0.18.0` for details.

[0.38.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.38.0
[0.36.1]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.36.1
[0.36.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.36.0
[0.31.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.31.0
[0.30.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.30.0
[0.28.1]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.28.1
[0.23.1]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.23.1
[0.21.1]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.21.1
[0.21.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.21.0
[0.18.0]: https://github.com/SKaiNET-developers/SKaiNET-transformers/releases/tag/0.18.0
