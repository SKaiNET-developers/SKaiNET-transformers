# Hugging Face tokenizer encode fixtures

These are the expected inputs and outputs for [#476](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/476).
Kotlin replay through both entry points is tracked in [#477](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/477).

Run from the repository root in an isolated Python 3.12 environment.

```sh
python -m pip install tokenizers==0.23.3 huggingface_hub==2.8.0 transformers==5.19.0 Jinja2==3.1.6
python scripts/tokenizer_goldens.py
python scripts/tokenizer_goldens.py --offline --check
```

The [source manifest](../../scripts/tokenizer_sources.json) pins each Hub revision, tokenizer path and optional chat template.
The first command after installation fills the Hub cache and generates the JSON files.
Use `--check` alone to verify a fresh checkout without rewriting it.
Only tokenizer data and chat templates are needed. Keep downloaded files in the Hub cache.

Each file records the SHA-256 of the original tokenizer bytes. Use the same revision and path
when replaying the cases. The expected IDs and token strings come directly from
`Tokenizer.from_file(...).encode(text, add_special_tokens=False)`. A loader failure is recorded
as a note instead of an invented encoding.

The first five inputs follow [#471](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/471)
including a single skin-tone modifier, a decomposed final accent and three leading spaces.
The next fourteen cover special tokens, whitespace, multilingual text, Unicode and digits.
Six chat tokenizers add a rendered user turn with the assistant generation prompt.

## Replay details

- Laya uses both paths in the same pinned snapshot. Preserve the exact input code points.
- LFM2.5 uses the original HF file before any Kotlin regex adaptation.
- MiniLM's stored padding policy produces 128 IDs even for empty input. Preserve that policy.
- Llama 3.2 uses the public ONNX Community snapshot. Its tokenizer matches
  [Meta's tokenizer](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/9213176726f574b556790deb65791e0c5aa438b6/tokenizer.json)
  by Git blob ID `5cc5f00a5b203e90a27a3bd60d1ec393b07971e8`.
  Its chat configuration differs. The final case uses the public snapshot's template
  with a fixed date to keep regeneration deterministic.
- Qwen2.5 and Qwen3 have separate files. Moonshine and Vec2Text are outside this round.

## Kotlin parity (#477)

From the repository root, run

```sh
./gradlew :llm-core:downloadTokenizerGoldenFixtures :llm-core:jvmTest --tests '*TokenizerJsonGoldenParityTest*'
```

The download task verifies SHA-256 and reuses matching files. Set HF_TOKEN for gated
repositories. To use a separate cache, set TOKENIZER_GOLDEN_FIXTURES_DIR to the
absolute path containing `<family>/tokenizer.json` and run the test without the
download task. Without a configured directory or the default cache the test prints
a skip notice. Partial caches and incorrect hashes fail.

After an interrupted download, rerun the command above to complete the default
cache. For a custom directory, restore the missing files there or unset
`TOKENIZER_GOLDEN_FIXTURES_DIR` before rerunning the command.

### GitHub Actions

The **Tokenizer Goldens** workflow runs this replay on a push to `main` or a release
branch, and on a pull request that changes the tokenizer code in `llm-core`, these
golden files or the workflow. It caches the downloaded tokenizer files.

To run it inside the model smoke run instead: under **Actions → Smoke Reference → Run workflow**, enable `tokenizer_goldens`.
Leave all model URLs blank for tokenizer-only downloads. The job verifies the
pinned files and runs the same JVM test before the tagged smoke suite. The
`smoke-reference-reports` artifact includes the replay XML in
`llm-core/build/test-results/tokenizer-goldens`. The option defaults to off.

### Measurements on SKaiNET 1.0.0-beta02

Each cell counts exact ID matches before applying expected failures.

| Tokenizer | TokenizerFactory | Legacy GGUFTokenizer |
|---|---:|---:|
| BERT base | 19/19 | 2/19 |
| Gemma 4 | 20/20 | 20/20 |
| Laya mmBERT | 19/19 | 16/19 |
| Laya ModernBERT | 19/19 | 17/19 |
| LFM2.5 | 20/20 | 18/20 |
| Llama 3.2 | 20/20 | 17/20 |
| MiniLM | 0/19 | 0/19 |
| Qwen2.5 | 20/20 | 17/20 |
| Qwen3 | 20/20 | 17/20 |
| SmolLM2 | 20/20 | 19/20 |
| **Total** | **177/196** | **143/196** |

All 19 factory differences were trailing MiniLM padding. Appending zeros to
length 128 reproduced every reference ID sequence. The test still compares
the complete unmodified arrays. The legacy loader identified BERT base as
BPE and also differed on several Unicode, whitespace and numeric inputs.

A case's optional `expectedToFail` object maps the exact Kotlin entry point
to its tracking issue or decision. Legacy cases track [#608](https://github.com/SKaiNET-developers/SKaiNET-transformers/issues/608).
Factory cases follow the [padding decision](https://github.com/SKaiNET-developers/SKaiNET-transformers/pull/606#pullrequestreview-6572457403).
Only mismatches
are marked. A newly matching case fails until its marker is removed.
The generator carries forward annotations from the checked-in JSON only when
the source hash, text, IDs and token strings still match. Edit the markers
in the checked-in JSON directly. Do not change reference IDs to fit Kotlin.

The MiniLM factory markers accept only the observed omission of right padding
(ID 0 to a length of 128). A changed content ID, truncation or partial padding
fails even with a marker. An exact match still triggers marker removal. These
checks describe the current corpus, which has no literal trailing `[PAD]` input.
Padding belongs to model input preparation alongside the attention mask.
The test reads the fixed length and pad ID from the pinned tokenizer. Only
fixed right padding without rounding to a multiple is supported.

All ten families must load. Only a file-level `unsupportedFactoryIssue` with
a GitHub issue URL permits the factory to throw `UnsupportedFrontEndException`.
The legacy loader still runs. Remove the annotation when the factory loads
again or the test fails. The generator preserves it for unchanged source hashes.
