"""Generate #476 reference encodings from the adjacent pinned source manifest.

Python 3.12, from the repository root:
  python -m pip install tokenizers==0.23.3 huggingface_hub==2.8.0 transformers==5.19.0 Jinja2==3.1.6
  python scripts/tokenizer_goldens.py
  python scripts/tokenizer_goldens.py --offline --check

Only tokenizer data and templates are downloaded. No weights or remote Python.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import tokenizers
from huggingface_hub import hf_hub_download
from transformers.utils.chat_template_utils import render_jinja_template

SCRIPT = Path(__file__).resolve()
OUTPUT = SCRIPT.parents[1] / "tests" / "tokenizer-goldens"

# First five strings from #471. Preserve the three leading spaces, one skin
# modifier and decomposed final accent even in editors that normalize Unicode.
TEXTS = (
    "Bitte die doppelte Rechnung prüfen.",
    "Which department handles this request?",
    "Straße, Übergrößen und Ärger – naïve café façade 😀👍\U0001f3fd e\u0301",
    "false: No duplicate is mentioned",
    "   leading spaces and 12345 numbers, hyphen-ated words don't",
    "<bos>", "<|im_start|>", "a\tb", "a\nb", " " * 24,
    "你好世界", "مرحبا بالعالم", "👍\U0001f3fd", "café", "cafe\u0301",
    "01234567890123456789", "", " ", "Čo robíš dnes?",
)


def chat_turn(chat, download):
    config = json.loads(download("tokenizer_config.json").read_bytes())
    template = (config["chat_template"] if chat == "tokenizer_config.json"
                else download(chat).read_text(encoding="utf-8"))
    # Llama's default system message otherwise includes today's date.
    rendered, _ = render_jinja_template(
        conversations=[[{"role": "user", "content": TEXTS[1]}]],
        chat_template=template, add_generation_prompt=True, date_string="01 Jan 2025",
        bos_token=config.get("bos_token"), eos_token=config.get("eos_token"),
    )
    return rendered[0]


def generate(repo, revision, path, chat=None, *, offline=False):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"{repo} needs a full Hub commit SHA")

    def download(filename):
        return Path(hf_hub_download(repo, filename, revision=revision, local_files_only=offline))

    file = download(path)
    result = dict(repo=repo, revision=revision, path=path,
                  sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  tokenizers_version=tokenizers.__version__)
    try:
        tokenizer = tokenizers.Tokenizer.from_file(str(file))
    except Exception as error:
        # Keep the loader failure visible without publishing machine-specific paths.
        return dict(result, note=f"Tokenizer.from_file failed: {str(error).replace(str(file), path)}")
    texts = list(TEXTS)
    if chat:
        texts.append(chat_turn(chat, download))
    cases = []
    for text in texts:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        cases.append(dict(text=text, ids=encoded.ids, tokens=encoded.tokens))
    return dict(result, vocab_size_with_added=tokenizer.get_vocab_size(with_added_tokens=True),
                cases=cases)


def preserve_markers(reference, result):
    """Keep reviewed Kotlin annotations only for unchanged reference cases."""
    if not reference.is_file():
        return
    original = json.loads(reference.read_bytes())
    if original["sha256"] != result["sha256"]:
        return
    if "unsupportedFactoryIssue" in original:
        result["unsupportedFactoryIssue"] = original["unsupportedFactoryIssue"]
    rows = {case["text"]: case for case in original.get("cases", [])}
    for case in result.get("cases", []):
        old = rows.get(case["text"], {})
        if "expectedToFail" in old and all(old.get(k) == v for k, v in case.items()):
            case["expectedToFail"] = old["expectedToFail"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use only cached Hub files")
    parser.add_argument("--check", action="store_true", help="compare bytes without writing")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    sources = json.loads(SCRIPT.with_name("tokenizer_sources.json").read_bytes())
    if args.check:
        extra = {p.stem for p in args.output.glob("*.json")} - sources.keys()
        if extra:
            raise SystemExit("Unlisted fixtures: " + ", ".join(sorted(extra)))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, source in sources.items():
        result = generate(**source, offline=args.offline)
        preserve_markers(OUTPUT / f"{name}.json", result)
        data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
        target = args.output / f"{name}.json"
        if args.check:
            if not target.is_file() or target.read_bytes() != data:
                failed.append(name)
        else:
            target.write_bytes(data)
        print(name, result.get("note", f"{len(result.get('cases', []))} cases"))
    if failed:
        raise SystemExit("Missing or different fixtures: " + ", ".join(failed))


if __name__ == "__main__":
    main()
