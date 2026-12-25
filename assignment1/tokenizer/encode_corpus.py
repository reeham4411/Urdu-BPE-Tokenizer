r"""Encode train.txt and val.txt with the trained tokenizer into train.bin and val.bin.

    python -m assignment1.tokenizer.encode_corpus
    python -m assignment1.tokenizer.encode_corpus --splits train val --workers 4

Each .bin is a flat little-endian uint16 array with no header, read with
numpy.memmap(path, dtype=numpy.uint16). The files go to the work folder
(tools.datapaths.work_dir) and are shared by link, not committed.

The text is  doc \n <|endoftext|> \n doc \n <|endoftext|> \n ...  and --layout
says what happens to the newlines around the marker:
    drop-after (default)  encode(doc + "\n"), then 256
    drop-both             encode(doc), then 256
    exact                 the IDs decode back to the file byte for byte

IDs are appended to disk every few million, so memory stays flat, and the
output is renamed into place only when it is complete.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from assignment1.corpus.corpus_stats import WORD_RE, iter_docs
from assignment1.tokenizer.bpe import SPECIAL_ID, VOCAB_SIZE, BPETokenizer
from assignment1.tools.datapaths import ROOT, split_path, work_dir
from assignment1.tools.machine import describe, peak_memory_mb

_TOK = None
_LAYOUT = None


def _init_worker(tokenizer_path, layout):
    global _TOK, _LAYOUT
    _TOK = BPETokenizer.load(tokenizer_path)
    _LAYOUT = layout


def encode_document(item):
    """IDs of one (position, document) pair, ending in 256, and its word count."""
    k, doc = item
    if _LAYOUT == "drop-both":
        text = doc
    elif _LAYOUT == "exact":
        text = ("\n" if k else "") + doc + "\n"
    else:
        text = doc + "\n"
    ids = _TOK.encode(text)
    ids.append(SPECIAL_ID)
    return ids, len(WORD_RE.findall(doc))


def encode_split(tokenizer_path, src, dst, layout="drop-after", workers=1,
                 flush_every=4_000_000):
    """Encode one split file into a .bin file and return its statistics."""
    started = time.perf_counter()
    tmp = dst.with_name(dst.name + ".tmp")
    stats = {"split_file": str(src), "bin": str(dst), "layout": layout, "documents": 0,
             "tokens": 0, "words": 0, "text_bytes": src.stat().st_size, "max_id": 0}
    buf = []

    def flush(out):
        if not buf:
            return
        arr = np.asarray(buf, dtype=np.int64)
        top = int(arr.max())
        if top >= VOCAB_SIZE or arr.min() < 0:
            raise ValueError(f"ID {top} does not fit the 50,000 vocabulary")
        stats["max_id"] = max(stats["max_id"], top)
        out.write(arr.astype("<u2").tobytes())
        buf.clear()

    def progress():
        if stats["documents"] % 10_000 == 0:
            print(f"  {stats['documents']:,} documents, {stats['tokens']:,} tokens, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)

    def consume(results, out):
        for ids, words in results:
            buf.extend(ids)
            stats["documents"] += 1
            stats["tokens"] += len(ids)
            stats["words"] += words
            if len(buf) >= flush_every:
                flush(out)
            progress()

    items = enumerate(iter_docs(src))
    with tmp.open("wb") as out:
        if workers > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, _init_worker, (str(tokenizer_path), layout)) as pool:
                consume(pool.imap(encode_document, items, chunksize=32), out)
        else:
            _init_worker(str(tokenizer_path), layout)
            consume(map(encode_document, items), out)
        if layout == "exact":
            # the file ends with a newline after the last marker
            buf.extend((_TOK or BPETokenizer.load(tokenizer_path)).encode("\n"))
        flush(out)
    tmp.replace(dst)
    seconds = time.perf_counter() - started
    stats.update({
        "seconds": round(seconds, 1),
        "bin_bytes": dst.stat().st_size,
        "bytes_per_token": round(stats["text_bytes"] / stats["tokens"], 3),
        "tokens_per_word": round((stats["tokens"] - stats["documents"]) / stats["words"], 3),
    })
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "urdu_bpe.json")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the work folder")
    ap.add_argument("--layout", choices=["drop-after", "drop-both", "exact"], default="drop-after")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if not args.tokenizer.exists():
        sys.exit(f"{args.tokenizer} not found; run assignment1.tokenizer.train_tokenizer first")
    out_dir = args.out_dir or work_dir(create=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() == split_path("train").parent.resolve():
        sys.exit("refusing to write into the cleaned corpus folder")

    report = {"tokenizer": str(args.tokenizer), "machine": describe(), "splits": {}}
    for split in args.splits:
        print(f"encoding {split}", flush=True)
        stats = encode_split(args.tokenizer, split_path(split), out_dir / f"{split}.bin",
                             args.layout, args.workers)
        report["splits"][split] = stats
        print(json.dumps(stats), flush=True)
    report["peak_memory_mb_main_process"] = peak_memory_mb()
    path = out_dir / "encode_stats.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved {path}; now run: python -m assignment1.tools.check_bins --layout {args.layout}")


if __name__ == "__main__":
    main()
