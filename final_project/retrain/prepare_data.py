"""Urdu data for the retrain: a random sample of whole clean_v2 documents.

prepare_urdu.py reads every split in order and tokenises all of it. The retrain
needs only about 23M Urdu tokens, so this script draws documents in a random
order (seed 417) and stops once each split has its token budget. Each document
goes through the same cleaning, checks and duplicate filter as prepare_urdu.py
(the helpers are imported, not copied) and is written in the same format:

    urdu/heldout.jsonl  from test.txt   (~500k tokens)
    urdu/val.jsonl      from val.txt    (~300k tokens)
    urdu/train.jsonl    from train.txt  (~23M tokens, the pool for the 90/10 mix)

Then it checks that no document hash is shared between any two sets, Urdu or
English, and writes the result to reports/overlap.json.

    set URDU_CLEAN_DIR=...\\clean_v2
    python -m final_project.retrain.prepare_data
"""
import argparse
import itertools
import random
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from assignment1.corpus.corpus_stats import read_index
from assignment1.tools import datapaths
from final_project.data_prep.common import (
    TokenCounter, batched, clean_urdu, iter_docs, load_config, out_dir, read_jsonl,
    reports_dir, text_key, write_json, write_jsonl,
)
from final_project.data_prep.prepare_urdu import check

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "data_config.json"


def read_positions(split, wanted):
    """Documents of a split at the wanted positions, in one pass over the file."""
    found = {}
    for pos, raw in enumerate(iter_docs(datapaths.split_path(split))):
        if pos in wanted:
            found[pos] = raw
            if len(found) == len(wanted):
                break
    return found


def sample_split(split, rows, target, cfg_all, counter, seen, rng_seed):
    """Random whole documents from one split until target Qwen tokens are kept."""
    cfg = cfg_all["urdu"]
    order = list(range(len(rows)))
    random.Random(rng_seed).shuffle(order)
    stats = {"docs_in_split": len(rows), "docs_read": 0, "docs_out": 0, "tokens_out": 0,
             "personal_data_removed": 0, "dropped": Counter(), "tokens_by_source": Counter()}
    kept, cursor = [], 0
    bytes_per_token = 4.0  # first guess, refined after each round
    bar = tqdm(total=target, desc=f"urdu {split}", unit="tok")
    while stats["tokens_out"] < target and cursor < len(order):
        # Take enough positions for the missing tokens plus a margin for drops.
        need_bytes = (target - stats["tokens_out"]) * bytes_per_token * 1.25
        chunk, total_bytes = [], 0
        while cursor < len(order) and total_bytes < need_bytes:
            pos = order[cursor]
            chunk.append(pos)
            total_bytes += rows[pos][1]
            cursor += 1
        texts = read_positions(split, set(chunk))
        round_bytes, round_tokens = 0, 0
        for batch in batched(chunk, 256):
            docs = []
            for pos in batch:
                raw = texts[pos]
                stats["docs_read"] += 1
                text, removed = clean_urdu(raw)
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
                docs.append({"id": f"ur-{split}-{pos}", "source": rows[pos][0], "text": text})
            for doc, n in zip(docs, counter.count([d["text"] for d in docs])):
                if stats["tokens_out"] >= target:
                    break
                doc["tokens"] = n
                kept.append(doc)
                stats["docs_out"] += 1
                stats["tokens_out"] += n
                stats["tokens_by_source"][doc["source"]] += n
                round_bytes += len(doc["text"].encode("utf-8"))
                round_tokens += n
                bar.update(n)
            if stats["tokens_out"] >= target:
                break
        if round_tokens:
            bytes_per_token = round_bytes / round_tokens
    bar.close()
    stats["dropped"] = dict(stats["dropped"])
    stats["tokens_by_source"] = dict(stats["tokens_by_source"])
    stats["target_tokens"] = target
    return kept, stats


def overlap_report(base):
    """Pairs of sets that share a document hash (should all be zero)."""
    sets = {}
    for lang in ("urdu", "english"):
        for split in ("train", "val", "heldout"):
            path = base / lang / f"{split}.jsonl"
            if path.exists():
                sets[f"{lang}/{split}"] = {text_key(r["text"]) for r in read_jsonl(path)}
    mix_dir = base / "cpt" / "ur90_en10"
    for split in ("train", "val"):
        path = mix_dir / f"{split}.jsonl"
        if path.exists():
            sets[f"cpt_ur90_en10/{split}"] = {text_key(r["text"]) for r in read_jsonl(path)}
    pairs = {}
    for a, b in itertools.combinations(sorted(sets), 2):
        # A mix is drawn from its own pools, so only cross-split pairs matter for it.
        if a.startswith("cpt_") or b.startswith("cpt_"):
            mix, other = (a, b) if a.startswith("cpt_") else (b, a)
            if other.endswith(mix.rsplit("/", 1)[1]) and not other.startswith("cpt_"):
                continue
        pairs[f"{a} & {b}"] = len(sets[a] & sets[b])
    return {"method": "sha1 of the lowercased, whitespace-collapsed text (data_prep.common.text_key)",
            "docs_per_set": {k: len(v) for k, v in sets.items()},
            "shared_hashes": pairs,
            "all_zero": all(v == 0 for v in pairs.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--overlap-only", action="store_true")
    parser.add_argument("--scale", type=float, default=1.0, help="shrink every budget, for a quick test")
    args = parser.parse_args()

    cfg_all = load_config(args.config)
    base = out_dir(cfg_all)
    if args.overlap_only:
        report = overlap_report(base)
        write_json(reports_dir(cfg_all) / "overlap.json", report)
        print("overlap all zero:", report["all_zero"])
        return

    rt = cfg_all["retrain"]
    # The Urdu train pool is a little larger than the mix needs so the mix
    # builder can reach its 22.5M Urdu tokens after its own shuffle.
    urdu_train = int(rt["train_tokens"] * rt["urdu_ratio"] * 1.02)
    budgets = [("test", "heldout", rt["urdu_heldout_tokens"]),
               ("val", "val", rt["urdu_val_tokens"]),
               ("train", "train", urdu_train)]

    index = read_index(datapaths.index_path())
    counter = TokenCounter(cfg_all["tokenizer"])
    seen = set()
    report = {"seed": cfg_all["seed"], "clean_dir": str(datapaths.clean_dir()), "splits": {}}
    start = time.time()
    for split, name, target in budgets:
        target = int(target * args.scale)
        kept, stats = sample_split(split, index[split], target, cfg_all, counter, seen,
                                   f"{cfg_all['seed']}:{split}")
        write_jsonl(out_dir(cfg_all, "urdu") / f"{name}.jsonl", kept)
        report["splits"][name] = stats
        print(f"{name}: {stats['docs_out']:,} docs, {stats['tokens_out']:,} tokens "
              f"(read {stats['docs_read']:,} of {stats['docs_in_split']:,}), dropped {stats['dropped']}")
    report["seconds"] = round(time.time() - start, 1)
    write_json(reports_dir(cfg_all) / "urdu_sample.json", report)


if __name__ == "__main__":
    main()
