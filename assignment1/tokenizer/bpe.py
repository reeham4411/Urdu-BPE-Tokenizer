"""Byte-level BPE tokenizer for Urdu, written from scratch (CS 417, Assignment 1).

Vocabulary
    0 to 255         the bytes: ID i is bytes([i])
    256              <|endoftext|>, never split and never merged
    257 to 49,999    the merges, in the order learned

A regular expression first splits text into words, so a merge never crosses a
word boundary. A leading space belongs to the word after it, as in GPT-2, and
combining marks and ZWNJ stay inside Urdu words. When two pairs have the same
count the greater pair wins, comparing their byte strings rather than their IDs.

decode(encode(text)) == text for every string. The corpus is normalised before
training, so the tokenizer itself never calls normalize().

merges[i] is the ID pair that created ID 257 + i, and vocab maps every ID to its
bytes. Pairs are counted at every position of a word, and a merge replaces them
left to right without overlap. train_fast learns exactly the merges that
train_reference learns.
"""
import heapq
import json
import time
from collections import Counter, defaultdict

import regex

SPECIAL_TOKEN = "<|endoftext|>"
SPECIAL_ID = 256
N_BYTES = 256
FIRST_MERGE_ID = 257
VOCAB_SIZE = 50_000
N_MERGES = VOCAB_SIZE - FIRST_MERGE_ID  # 49,743

# One alternative per kind of piece; every character matches exactly one:
#   1. a word (letters, marks, ZWNJ), with an optional leading space
#   2. a single digit, so numbers are always cut the same way (1947 -> 1 9 4 7)
#   3. punctuation and symbols, with an optional leading space
#   4. whitespace; the last space of a run is left to join the next word
PATTERN = (r" ?[\p{L}\p{M}\u200c]+"
           r"| ?\p{N}"
           r"| ?[^\s\p{L}\p{M}\p{N}\u200c]+"
           r"|\s+(?!\S)"
           r"|\s+")


def _merge(ids, pair, new_id):
    """Replace every occurrence of pair in ids, left to right without overlap."""
    a, b = pair
    out = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _inverted(b):
    """A key that sorts byte strings in reverse order, for a min-heap:
    each byte x becomes 255 - x and a final 256 makes a prefix sort after
    the longer strings that start with it."""
    return tuple(255 - x for x in b) + (256,)


class BPETokenizer:
    """Byte-level BPE with one special token."""

    def __init__(self, pattern=PATTERN):
        self.pattern = pattern if pattern is not None else PATTERN
        self._regex = regex.compile(self.pattern)
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(N_BYTES)}
        self.vocab[SPECIAL_ID] = SPECIAL_TOKEN.encode("utf-8")
        self.ranks = {}
        self._cache = {}

    def _add_merge(self, pair):
        new_id = FIRST_MERGE_ID + len(self.merges)
        self.merges.append(pair)
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        self.ranks[pair] = new_id
        return new_id

    def _reset(self):
        self.merges = []
        self.vocab = {i: self.vocab[i] for i in range(FIRST_MERGE_ID)}
        self.ranks = {}
        self._cache = {}

    # Pre-tokenisation
    def pretokenize(self, text):
        """Split text that has no special token into words. The pieces join back to text."""
        return self._regex.findall(text)

    def split_special(self, text):
        """The pieces of text between <|endoftext|> markers, some possibly empty."""
        return text.split(SPECIAL_TOKEN)

    def _iter_words(self, text):
        """Words of a string or of an iterable of documents, never crossing a marker."""
        docs = [text] if isinstance(text, str) else text
        for doc in docs:
            for piece in self.split_special(doc):
                yield from self._regex.findall(piece)

    # Training
    def train_reference(self, text, vocab_size=VOCAB_SIZE, verbose=False):
        """Plain BPE that recounts every pair after each merge.

        Slow, but simple enough to check train_fast against. Stops early if the
        corpus runs out of pairs.
        """
        self._reset()
        words = [list(w.encode("utf-8")) for w in self._iter_words(text)]
        n_merges = vocab_size - FIRST_MERGE_ID
        started = time.perf_counter()
        while len(self.merges) < n_merges:
            counts = Counter()
            for w in words:
                counts.update(zip(w, w[1:]))
            if not counts:
                break
            v = self.vocab
            # highest count; ties to the greater (bytes, bytes); two different
            # ID pairs can spell the same bytes, so the IDs decide last
            pair = max(counts, key=lambda p: (counts[p], v[p[0]], v[p[1]], p))
            new_id = self._add_merge(pair)
            words = [_merge(w, pair, new_id) if len(w) > 1 else w for w in words]
            if verbose and len(self.merges) % 100 == 0:
                print(f"merge {len(self.merges)}: {v[new_id]!r} count {counts[pair]} "
                      f"{time.perf_counter() - started:.0f} s", flush=True)

    def train_fast(self, text, vocab_size=VOCAB_SIZE, verbose=False):
        """Learns the same merges as train_reference, fast enough for train.txt.

        text is a string or an iterable of documents, so a large file never has to
        be one string. Each distinct word is counted once and weighted by its
        frequency, and a merge only updates the words that contain the pair.

        The best pair comes from a heap with lazy deletion: a changed count is pushed
        as a new entry, and an entry whose count is out of date is skipped when it is
        popped. Entries sort by count, then byte pair, then IDs, all descending.
        """
        self._reset()
        started = time.perf_counter()
        word_freq = Counter(self._iter_words(text))
        words = [list(w.encode("utf-8")) for w in word_freq]
        freqs = list(word_freq.values())
        del word_freq
        if verbose:
            print(f"{len(words):,} distinct words, {sum(freqs):,} occurrences, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)

        counts = defaultdict(int)
        index = defaultdict(set)  # pair -> indices of the words that contain it
        for i, w in enumerate(words):
            f = freqs[i]
            for p in zip(w, w[1:]):
                counts[p] += f
                index[p].add(i)

        inv = {i: _inverted(b) for i, b in self.vocab.items()}

        def entry(p):
            a, b = p
            return (-counts[p], inv[a], inv[b], -a, -b, a, b)

        heap = [entry(p) for p in counts]
        heapq.heapify(heap)

        n_merges = vocab_size - FIRST_MERGE_ID
        while len(self.merges) < n_merges and heap:
            item = heapq.heappop(heap)
            pair = (item[-2], item[-1])
            if counts.get(pair, 0) != -item[0]:
                continue  # stale entry
            count = -item[0]
            new_id = self._add_merge(pair)
            inv[new_id] = _inverted(self.vocab[new_id])

            delta = defaultdict(int)
            for i in index.pop(pair):
                old = words[i]
                new = _merge(old, pair, new_id)
                f = freqs[i]
                for p in zip(old, old[1:]):
                    delta[p] -= f
                for p in zip(new, new[1:]):
                    delta[p] += f
                old_pairs, new_pairs = set(zip(old, old[1:])), set(zip(new, new[1:]))
                for p in old_pairs - new_pairs:
                    if p != pair:
                        index[p].discard(i)
                for p in new_pairs - old_pairs:
                    index[p].add(i)
                words[i] = new

            for p, d in delta.items():
                if not d:
                    continue
                counts[p] += d
                if counts[p] > 0:
                    heapq.heappush(heap, entry(p))
                else:
                    del counts[p]
                    index.pop(p, None)

            if verbose and (len(self.merges) % 1000 == 0 or len(self.merges) <= 10):
                print(f"merge {len(self.merges):,}: {self.vocab[new_id]!r} count {count:,} "
                      f"heap {len(heap):,} {time.perf_counter() - started:.0f} s", flush=True)

    # Encoding and decoding
    def encode(self, text):
        """Token IDs for text.

        Merges are applied in the order learned, with a cache for words already seen.
        """
        out = []
        for k, piece in enumerate(self.split_special(text)):
            if k:
                out.append(SPECIAL_ID)
            for word in self._regex.findall(piece):
                out.extend(self._encode_word(word))
        return out

    def _encode_word(self, word):
        ids = self._cache.get(word)
        if ids is None:
            ranks = self.ranks
            ids = list(word.encode("utf-8"))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: ranks.get(p, VOCAB_SIZE * 2))
                if pair not in ranks:
                    break
                ids = _merge(ids, pair, ranks[pair])
            ids = tuple(ids)
            self._cache[word] = ids
        return ids

    def decode(self, ids):
        """Text for a list of IDs.

        The bytes are joined before decoding because one token can hold half a
        character. Invalid UTF-8 (only possible with hand-made IDs) is replaced.
        """
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # Persistence
    def save(self, path):
        """Write the pattern, the special token and the merges, one per line, as JSON."""
        head = json.dumps({"type": "byte-level BPE", "pattern": self.pattern,
                           "special_token": SPECIAL_TOKEN, "special_id": SPECIAL_ID,
                           "first_merge_id": FIRST_MERGE_ID, "n_merges": len(self.merges)},
                          ensure_ascii=False, indent=1)
        merges = ",\n".join(f"  [{a}, {b}]" for a, b in self.merges)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(head[:-2] + ',\n "merges": [\n' + merges + "\n ]\n}\n")

    @classmethod
    def load(cls, path):
        """Rebuild a tokenizer from a file written by save()."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data["special_token"] != SPECIAL_TOKEN or data["special_id"] != SPECIAL_ID:
            raise ValueError(f"{path}: unexpected special token")
        tok = cls(data["pattern"])
        for a, b in data["merges"]:
            tok._add_merge((a, b))
        return tok
