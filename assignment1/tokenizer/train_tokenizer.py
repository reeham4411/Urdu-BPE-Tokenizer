"""Train the Urdu BPE tokenizer on train.txt and save it.

    python -m assignment1.tokenizer.train_tokenizer
    python -m assignment1.tokenizer.train_tokenizer --limit-mb 5 --vocab-size 2000 --out trial.json
    python -m assignment1.tokenizer.train_tokenizer --method reference --input sample_1mb.txt --vocab-size 757

train.txt is read one document at a time. Next to the tokenizer it writes
<out>.vocab.tsv, one line per token, and <out>_train_log.json with the time,
peak memory and machine.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from assignment1.corpus.corpus_stats import iter_docs
from assignment1.tokenizer.bpe import FIRST_MERGE_ID, SPECIAL_ID, VOCAB_SIZE, BPETokenizer
from assignment1.tools.datapaths import ROOT, split_path
from assignment1.tools.machine import describe, peak_memory_mb


def iter_documents(path, limit_bytes=0):
    """Documents of a split file, without the separator lines.

    With limit_bytes, stop after the document that passes that many bytes.
    """
    used = 0
    for doc in iter_docs(path):
        yield doc
        used += len(doc.encode("utf-8")) + 15
        if limit_bytes and used >= limit_bytes:
            return


def write_vocab(tok, path):
    """One line per token: ID, byte length, bytes in hex and text."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tbytes\thex\ttext\n")
        for i in sorted(tok.vocab):
            b = tok.vocab[i]
            try:
                text = b.decode("utf-8")
            except UnicodeDecodeError:
                text = "<partial UTF-8> " + b.decode("utf-8", "replace")
            fh.write(f"{i}\t{len(b)}\t{b.hex()}\t{text!r}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=split_path("train"))
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    ap.add_argument("--out", type=Path, default=ROOT / "tokenizer" / "urdu_bpe.json")
    ap.add_argument("--method", choices=["fast", "reference"], default="fast")
    ap.add_argument("--limit-mb", type=float, default=0,
                    help="train on the first documents only (trial runs)")
    ap.add_argument("--log", type=Path, default=None,
                    help="default: <out without suffix>_train_log.json")
    args = ap.parse_args()
    if not args.input.exists():
        sys.exit(f"{args.input} not found; set URDU_CLEAN_DIR or pass --input")
    log_path = args.log or args.out.with_name(args.out.stem + "_train_log.json")

    tok = BPETokenizer()
    started = time.perf_counter()
    limit = int(args.limit_mb * 1e6)
    if args.method == "fast":
        tok.train_fast(iter_documents(args.input, limit), args.vocab_size, verbose=True)
    else:
        text = "<|endoftext|>".join(iter_documents(args.input, limit))
        tok.train_reference(text, args.vocab_size, verbose=True)
    seconds = time.perf_counter() - started

    wanted = args.vocab_size - FIRST_MERGE_ID
    if len(tok.merges) != wanted:
        print(f"warning: learned {len(tok.merges)} merges, asked for {wanted} "
              "(the corpus ran out of pairs?)", file=sys.stderr)
    assert tok.vocab[SPECIAL_ID] == b"<|endoftext|>"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    write_vocab(tok, args.out.with_suffix(".vocab.tsv"))

    log = {
        "input": args.input.name,
        "input_bytes": args.input.stat().st_size if not limit else limit,
        "method": args.method,
        "vocab_size": args.vocab_size,
        "merges": len(tok.merges),
        "seconds": round(seconds, 1),
        "hours": round(seconds / 3600, 2),
        "peak_memory_mb": peak_memory_mb(),
        "machine": describe(),
        "tokenizer_file": args.out.name,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    log_path.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
