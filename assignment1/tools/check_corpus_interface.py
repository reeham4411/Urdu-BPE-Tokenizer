r"""Check, from the cleaned files themselves, the facts the tokenizer relies on.

    python -m assignment1.tools.check_corpus_interface
    python -m assignment1.tools.check_corpus_interface --splits val test

    1. Layout: every document is followed by "\n<|endoftext|>\n" and the byte
       lengths match doc_index.tsv.
    2. The text is already normalised, so the tokenizer must not normalise.
    3. ZWNJ: which characters sit on either side of it.
    4. Share of each source, and whether UFAL's lines look shuffled.
    5. How many Urdu words GPT-2's pattern cuts into pieces.

The corpus is only read. The findings are saved in the work folder.
"""
import argparse
import collections
import json
import time
import unicodedata

import regex

from assignment1.corpus import normalize as N
from assignment1.corpus.corpus_stats import WORD_RE, iter_docs, read_index
from assignment1.tools.datapaths import END_OF_TEXT, clean_dir, index_path, work_dir

ZWNJ = "\u200c"
SPLITS = ("train", "val", "test")
# The handout's pattern, used only to measure how it fails.
GPT2_PATTERN = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
ARABIC_SCRIPT = regex.compile(r"\p{Arabic}")
MARK = regex.compile(r"\p{M}")


def layout(path):
    """Byte-level checks on the separator."""
    data = path.read_bytes()
    marker = END_OF_TEXT.encode()
    sep = b"\n" + marker + b"\n"
    first = data.find(sep)
    return {
        "bytes": len(data),
        "marker_anywhere": data.count(marker),
        "marker_as_separator": data.count(sep),
        "ends_with_separator": data.endswith(sep),
        "carriage_returns": data.count(b"\r"),
        "tabs": data.count(b"\t"),
        "blank_lines": data.count(b"\n\n"),
        "around_first_marker": repr(data[first - 6:first + len(sep) + 6].decode("utf-8", "replace")),
    }


def adjacent_overlap(doc):
    """Mean Jaccard overlap of the word sets of neighbouring lines."""
    lines = [set(WORD_RE.findall(line)) for line in doc.split("\n")]
    scores = [len(a & b) / len(a | b) for a, b in zip(lines, lines[1:]) if a and b]
    return sum(scores) / len(scores) if scores else None


def audit_split(split, index_rows, every):
    path = clean_dir() / f"{split}.txt"
    out = {"layout": layout(path)}
    docs = 0
    index_mismatch = []
    not_normalised = []
    not_normalised_count = 0
    sampled = 0
    bytes_by_source = collections.Counter()
    zwnj = collections.Counter()
    zwnj_examples = []
    marks = collections.Counter()
    words_with_marks = words_checked = gpt2_split = 0
    gpt2_examples = collections.Counter()
    overlap = collections.defaultdict(list)
    edge_space = 0

    for pos, doc in enumerate(iter_docs(path)):
        docs += 1
        source, nbytes, _ = index_rows[pos] if pos < len(index_rows) else ("?", -1, 0)
        size = len(doc.encode("utf-8"))
        if size != nbytes and len(index_mismatch) < 5:
            index_mismatch.append((pos, size, nbytes))
        bytes_by_source[source] += size + len(END_OF_TEXT) + 2
        if doc != doc.strip():
            edge_space += 1
        if ZWNJ in doc:
            for i, ch in enumerate(doc):
                if ch != ZWNJ:
                    continue
                before = unicodedata.category(doc[i - 1]) if i else "start"
                after = unicodedata.category(doc[i + 1]) if i + 1 < len(doc) else "end"
                zwnj[f"{before}|{after}"] += 1
                if len(zwnj_examples) < 6:
                    lo = doc.rfind(" ", 0, i) + 1
                    hi = doc.find(" ", i)
                    zwnj_examples.append(doc[lo:hi if hi > 0 else len(doc)])
        if pos % every:
            continue
        sampled += 1
        fixed = N.normalize(doc)
        if fixed != doc:
            not_normalised_count += 1
            if len(not_normalised) < 5:
                i = next((k for k, (a, b) in enumerate(zip(doc, fixed)) if a != b),
                         min(len(doc), len(fixed)))
                not_normalised.append({"position": pos, "source": source,
                                       "file": repr(doc[max(0, i - 15):i + 15]),
                                       "normalised": repr(fixed[max(0, i - 15):i + 15])})
        ov = adjacent_overlap(doc)
        if ov is not None:
            overlap[source].append(ov)
        for word in WORD_RE.findall(doc):
            if not ARABIC_SCRIPT.search(word):
                continue
            words_checked += 1
            found = MARK.findall(word)
            if found:
                words_with_marks += 1
                marks.update(found)
            if len(GPT2_PATTERN.findall(word)) > 1:
                gpt2_split += 1
                gpt2_examples[word] += 1

    out.update({
        "documents": docs,
        "doc_index_rows": len(index_rows),
        "doc_index_byte_mismatches": index_mismatch,
        "docs_with_edge_whitespace": edge_space,
        "docs_normalise_checked": sampled,
        "docs_not_normalised": not_normalised_count,
        "not_normalised_examples": not_normalised,
        "bytes_by_source": dict(bytes_by_source),
        "zwnj_total": sum(zwnj.values()),
        "zwnj_neighbours": dict(zwnj.most_common()),
        "zwnj_examples": zwnj_examples,
        "urdu_words_checked": words_checked,
        "urdu_words_with_marks": words_with_marks,
        "marks": {f"U+{ord(c):04X} {unicodedata.name(c, '?')}": n
                  for c, n in marks.most_common(10)},
        "urdu_words_gpt2_cuts": gpt2_split,
        "gpt2_cut_examples": [w for w, _ in gpt2_examples.most_common(8)],
        "adjacent_line_overlap": {s: round(sum(v) / len(v), 4) for s, v in overlap.items()},
    })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--every", type=int, default=1,
                    help="run the slower per-word checks on every n-th document only")
    args = ap.parse_args()
    started = time.time()
    index = read_index(index_path())
    report = {"clean_dir": str(clean_dir()), "doc_index": str(index_path()), "splits": {}}
    for split in args.splits:
        t = time.time()
        report["splits"][split] = audit_split(split, index[split], args.every)
        print(f"{split}: {time.time() - t:.0f} s", flush=True)
    total = collections.Counter()
    for s in report["splits"].values():
        total.update(s["bytes_by_source"])
    report["share_of_bytes"] = {k: round(v / sum(total.values()), 4) for k, v in total.items()}
    report["seconds"] = round(time.time() - started, 1)
    out = work_dir(create=True) / f"corpus_interface_{'_'.join(args.splits)}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
