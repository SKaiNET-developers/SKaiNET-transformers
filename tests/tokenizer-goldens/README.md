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
