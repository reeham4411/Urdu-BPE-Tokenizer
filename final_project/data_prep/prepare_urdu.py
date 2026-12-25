"""Turn the Assignment 1 splits into JSONL files for continual pre-training.

The splits were already cleaned by clean_corpus.py, so this pass runs the same
Assignment 1 rules again as a check (strip_markup, normalize, scrub_personal,
is_urdu_document) and adds one rule that matters for a pretrained model:
documents with broken encoding are dropped. Each document keeps its source
from assignment1/data/doc_index.tsv and gets its length in Qwen tokens for the mixing step.

The Assignment 1 splits map to the project like this:
    train.txt  ->  urdu/train.jsonl    pool for the CPT mixes
    val.txt    ->  urdu/val.jsonl      Urdu part of the CPT validation set
    test.txt   ->  urdu/heldout.jsonl  Urdu perplexity set, never trained on

    python -m final_project.data_prep.prepare_urdu
    python -m final_project.data_prep.prepare_urdu --limit 2000
"""
import argparse
import time
from collections import Counter

import regex
from tqdm import tqdm

from assignment1.corpus.corpus_stats import read_index
from assignment1.tools import datapaths
from final_project.data_prep.common import (
    TokenCounter, batched, clean_urdu, is_urdu_document, iter_docs,
    load_config, out_dir, reports_dir, text_key, urdu_share, write_json,
    write_jsonl,
)

# UTF-8 read as Latin-1 or Windows-1252.
MOJIBAKE = regex.compile(r"[\u00d8\u00d9\u00da\u00db\u00c3\u00c2]"
                         r"[\u0080-\u00bf\u0152-\u0192\u02c6\u02dc\u2018-\u203a]")


def check(text, cfg):
    bad = text.count("\ufffd") + len(MOJIBAKE.findall(text))
    if bad / max(len(text), 1) > cfg["max_bad_char_rate"]:
        return "malformed_unicode"
    if len(text) < cfg["min_chars"]:
        return "too_short"
    if urdu_share(text) < cfg["min_urdu_share"]:
        return "not_mostly_urdu"
    if not is_urdu_document(text):
        return "not_urdu_language"
    return None


def process_split(split, sources, cfg_all, counter, seen, limit, token_cap=None):
    cfg = cfg_all["urdu"]
    stats = {
        "docs_in": 0, "chars_in": 0, "docs_out": 0, "chars_out": 0, "tokens_out": 0,
        "changed_by_cleaning": 0, "personal_data_removed": 0,
        "dropped": Counter(), "tokens_by_source": Counter(),
    }

    def documents():
        for pos, raw in enumerate(iter_docs(datapaths.split_path(split))):
            if limit and pos >= limit:
                return
            stats["docs_in"] += 1
            stats["chars_in"] += len(raw)
            text, removed = clean_urdu(raw)
            stats["changed_by_cleaning"] += text != raw
            stats["personal_data_removed"] += removed
            reason = check(text, cfg)
            if reason is None:
                key = text_key(text)
                if key in seen:
                    reason = "duplicate"
                seen.add(key)
            if reason:
                stats["dropped"][reason] += 1
                continue
            source = sources[split][pos] if pos < len(sources[split]) else "unknown"
            yield {"id": f"ur-{split}-{pos}", "source": source, "text": text}

    def counted():
        for batch in batched(documents(), 64):
            for doc, n in zip(batch, counter.count([d["text"] for d in batch])):
                if token_cap and stats["tokens_out"] >= token_cap:
                    return
                doc["tokens"] = n
                stats["docs_out"] += 1
                stats["chars_out"] += len(doc["text"])
                stats["tokens_out"] += n
                stats["tokens_by_source"][doc["source"]] += n
                yield doc

    name = "heldout" if split == "test" else split
    write_jsonl(out_dir(cfg_all, "urdu") / f"{name}.jsonl", tqdm(counted(), desc=f"urdu {split}", unit="doc"))
    stats["dropped"] = dict(stats["dropped"])
    stats["tokens_by_source"] = dict(stats["tokens_by_source"])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--limit", type=int, default=0, help="read only this many documents per split")
    args = parser.parse_args()

    cfg_all = load_config(args.config)
    for split in ("train", "val", "test"):
        if not datapaths.split_path(split).exists():
            raise SystemExit(f"{datapaths.split_path(split)} not found. Set URDU_CLEAN_DIR to the folder with train.txt, val.txt and test.txt.")

    index = read_index(datapaths.ROOT / "data" / "doc_index.tsv")
    sources = {split: [row[0] for row in rows] for split, rows in index.items()}
    counter = TokenCounter(cfg_all["tokenizer"])
    seen = set()
    start = time.time()

    report = {
        "heldout": process_split("test", sources, cfg_all, counter, seen, args.limit, cfg_all["urdu"]["heldout_tokens"]),
        "val": process_split("val", sources, cfg_all, counter, seen, args.limit),
        "train": process_split("train", sources, cfg_all, counter, seen, args.limit),
        "seconds": round(time.time() - start, 1),
        "limit": args.limit,
    }
    write_json(reports_dir(cfg_all) / "urdu_prep.json", report)
    for name in ("train", "val", "heldout"):
        r = report[name]
        print(f"{name}: kept {r['docs_out']:,} of {r['docs_in']:,} docs, {r['tokens_out']:,} tokens, dropped {r['dropped']}")


if __name__ == "__main__":
    main()
