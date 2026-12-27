"""Download the English replay text from FineWeb-Edu.

The dataset is streamed, so only the documents we keep are downloaded. The
first documents fill the English held-out set, the next ones the English part
of the CPT validation set, and the rest form the pool the mixes draw from.

    python -m final_project.data_prep.fetch_english
"""
import argparse
import json
import time
from collections import Counter

from datasets import load_dataset
from tqdm import tqdm

from final_project.data_prep.common import (
    TokenCounter, load_config, out_dir, reports_dir, text_key, urdu_share,
    write_json,
)


def keep(row, cfg):
    text = row["text"].strip()
    if row.get("language_score", 1.0) < cfg["min_language_score"]:
        return None, "low_language_score"
    if len(text) < cfg["min_chars"]:
        return None, "too_short"
    if len(text) > cfg["max_chars"]:
        return None, "too_long"
    if urdu_share(text) > 0.01:
        return None, "non_latin_script"
    return text, None


def file_rows(cfg):
    """Rows of one data file, read in small batches. Needs far less memory than streaming."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    names = sorted(name for name in HfApi().list_repo_files(cfg["dataset"], repo_type="dataset")
                   if name.endswith(".parquet"))
    path = hf_hub_download(cfg["dataset"], names[0], repo_type="dataset")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--pool-tokens", type=int, help="override english.pool_tokens")
    args = parser.parse_args()

    cfg_all = load_config(args.config)
    cfg = cfg_all["english"]
    if args.pool_tokens:
        cfg["pool_tokens"] = args.pool_tokens
    val_tokens = int(cfg_all["cpt"]["val_tokens"] * (1 - min(cfg_all["cpt"]["urdu_ratios"])))
    targets = [("heldout", cfg["heldout_tokens"]), ("val", val_tokens), ("train", cfg["pool_tokens"])]

    if cfg.get("single_file"):
        rows = file_rows(cfg)
    else:
        stream = load_dataset(cfg["dataset"], cfg["config"], split=cfg["split"], streaming=True)
        stream = stream.shuffle(seed=cfg_all["seed"], buffer_size=cfg["shuffle_buffer"])
        rows = iter(stream)
    counter = TokenCounter(cfg_all["tokenizer"])
    folder = out_dir(cfg_all, "english")

    seen = set()
    dropped = Counter()
    stats = {}
    start = time.time()
    scanned = 0
    for name, target in targets:
        got = {"docs": 0, "chars": 0, "tokens": 0}
        with open(folder / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            bar = tqdm(total=target, desc=f"english {name}", unit="tok")
            while got["tokens"] < target:
                row = next(rows, None)
                if row is None:
                    raise SystemExit("ran out of English documents before reaching the target")
                scanned += 1
                text, reason = keep(row, cfg)
                if reason is None:
                    key = text_key(text)
                    if key in seen:
                        reason = "duplicate"
                    seen.add(key)
                if reason:
                    dropped[reason] += 1
                    continue
                n = counter.count([text])[0]
                record = {"id": f"en-{row['id']}", "source": "fineweb_edu", "url": row.get("url"), "text": text, "tokens": n}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                got["docs"] += 1
                got["chars"] += len(text)
                got["tokens"] += n
                bar.update(n)
            bar.close()
        stats[name] = got

    report = {
        "dataset": cfg["dataset"], "config": cfg["config"], "license": cfg["license"],
        "scanned": scanned, "dropped": dict(dropped), "splits": stats,
        "seconds": round(time.time() - start, 1),
    }
    write_json(reports_dir(cfg_all) / "english_prep.json", report)
    for name, got in stats.items():
        print(f"{name}: {got['docs']:,} docs, {got['tokens']:,} tokens")


if __name__ == "__main__":
    main()
