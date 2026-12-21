"""Shared helpers for the data preparation scripts.

The cleaning and language rules come from Assignment 1 (normalize.py and
textclean.py) so the project text follows the same conventions as the corpus
the BPE tokenizer was trained on.
"""
import hashlib
import json

import regex

from corpus_stats import WORD_RE, iter_docs
from normalize import normalize
from textclean import is_urdu_document, scrub_personal, strip_markup, urdu_letter_ratio
from tools.datapaths import ROOT

CONFIG_PATH = ROOT / "final_project" / "configs" / "data.json"
BPE_PATH = ROOT / "tokenizer" / "urdu_bpe.json"
EVAL_PROMPTS_PATH = ROOT / "final_project" / "eval_prompts" / "bilingual_prompts.jsonl"

_SPACES = regex.compile(r"\s+")

__all__ = ["iter_docs", "is_urdu_document", "WORD_RE"]


def load_config(path=None):
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def out_dir(cfg, *parts):
    path = ROOT / cfg["output_dir"]
    for part in parts:
        path = path / part
    path.mkdir(parents=True, exist_ok=True)
    return path


def reports_dir(cfg):
    path = ROOT / cfg["reports_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def clean_urdu(text):
    """The Assignment 1 order: strip markup, normalise, remove personal data."""
    text = normalize(strip_markup(text))
    text, removed = scrub_personal(text)
    return text, sum(removed.values())


def urdu_share(text):
    urdu, total = urdu_letter_ratio(text)
    return urdu / total if total else 0.0


def language_of(text):
    """Return "ur" or "en" by the majority script of the letters, or None without letters."""
    urdu, total = urdu_letter_ratio(text)
    if not total:
        return None
    return "ur" if urdu / total >= 0.5 else "en"


def text_key(text):
    return hashlib.sha1(_SPACES.sub(" ", text).strip().lower().encode("utf-8")).hexdigest()


def word_ngrams(text, n):
    words = WORD_RE.findall(text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def count_words(text):
    return len(WORD_RE.findall(text))


class TokenCounter:
    def __init__(self, name):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)

    def count(self, texts):
        if not texts:
            return []
        ids = self.tok(list(texts), add_special_tokens=False)["input_ids"]
        return [len(x) for x in ids]


def load_urdu_bpe():
    from bpe import BPETokenizer

    return BPETokenizer.load(BPE_PATH)


def batched(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
