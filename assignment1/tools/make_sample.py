"""Cut a reproducible 1 MB sample from train.txt for comparing the two trainers.

    python -m assignment1.tools.make_sample
    python -m assignment1.tools.make_sample --bytes 1000000 --out sample.txt

The sample is the first whole documents of train.txt, separators included, so
it exercises the special token too. train.txt is already shuffled, so these are
a random draw from all sources. The sample and a JSON description (size,
documents, SHA-256, source mix) go to the work folder.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

from assignment1.corpus.corpus_stats import read_index
from assignment1.tools.datapaths import END_OF_TEXT, index_path, sample_path, split_path

MARKER_LINE = (END_OF_TEXT + "\n").encode("utf-8")


def first_documents(path, target):
    """Leading bytes of path up to the first document end at or after target."""
    out = bytearray()
    docs = 0
    with path.open("rb") as fh:
        for line in fh:
            out += line
            if line == MARKER_LINE:
                docs += 1
                if len(out) >= target:
                    break
    if not out.endswith(MARKER_LINE):
        sys.exit(f"{path} ended before {target} bytes")
    return bytes(out), docs


def source_mix(docs):
    index = index_path()
    if not index.exists():
        return {}
    return dict(collections.Counter(source for source, _, _ in read_index(index)["train"][:docs]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=split_path("train"))
    ap.add_argument("--bytes", type=int, default=1_000_000)
    ap.add_argument("--out", type=Path, default=sample_path())
    args = ap.parse_args()

    if args.out.resolve().parent == args.input.resolve().parent:
        sys.exit("refusing to write next to the cleaned corpus; choose another --out")
    data, docs = first_documents(args.input, args.bytes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    info = {
        "source": str(args.input),
        "bytes": len(data),
        "documents": docs,
        "sha256": hashlib.sha256(data).hexdigest(),
        "source_mix": source_mix(docs),
    }
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
