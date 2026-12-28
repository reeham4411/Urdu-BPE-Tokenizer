"""Clean stop: end the v2 models' answers at a sentence instead of in junk.

The rule
--------
The retrained v2 models (Run A v2, Run B v2) almost never produce <|im_end|>,
so after a sentence or two they fill the rest of the budget with junk. This
layer only decides WHERE to stop and trims; every word shown is a word our
model generated. No other model writes or rewrites anything.

1. Stop generating (checked every few tokens on the decoded text so far) when:
   - <|im_end|> or <|endoftext|> is produced (the normal eos ids);
   - junk appears: runs of quotes (4 double or single quotes), runs of ellipses (... ...),
     code-like tokens (camelCase such as FilterWhere or removeFrom, words joined
     by dots or underscores such as www.pak or wsj.com), any CJK character, or
     markup such as <message> or <|...|>;
   - a loop starts: the same 4-word sequence for the 3rd time, or the same
     sentence a 2nd time;
   - the answer switches to the wrong script for more than 3 words in a row
     (Latin in an Urdu answer, Urdu in an English answer), when the language
     hint or the question says which language is expected;
   - 4 complete sentences are written (3 sentences, then stop at the next
     sentence end); hard limit HARD_LIMIT new tokens.
2. On stop the text is cut before the junk and trimmed to the last complete
   sentence (ending in ۔ . ? !). If no sentence is complete yet, the text up to
   the junk is kept, trailing spaces and broken fragments are stripped, and a
   full stop is added (۔ for Urdu, . for English). That mark is the only thing
   ever added.
3. While streaming, the last HOLD_BACK pieces are held back and only text that
   has passed the checks is released; once a sentence is complete, text is
   released one sentence at a time, so nothing shown is later taken away.
"""
import re

HARD_LIMIT = 160          # new tokens
SOFT_SENTENCES = 4        # stop at the end of this sentence (3 complete + the next)
CHECK_EVERY = 3           # tokens between checks in the stopping criteria
HOLD_BACK = 12            # streamed pieces held back before release
WRONG_SCRIPT_WORDS = 3    # more than this many wrong-script words in a row is a switch

URDU = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN = re.compile(r"[A-Za-z]")
JUNK = [
    re.compile(r'"{3,}|\'{3,}|[“”]{2,}|"\s*"\s*"'),                 # runs of quotes
    re.compile(r"(?:\.{3}|…)\s*(?:\.{3}|…)"),                       # runs of ellipses
    re.compile(r"\b[a-z]{2,}[A-Z][A-Za-z]*\b"),                     # lower camelCase: removeFrom
    re.compile(r"\b[A-Z][a-z]{2,}[A-Z][A-Za-z]*\b"),                # upper CamelCase: FilterWhere
    re.compile(r"[A-Za-z]{2,}_[A-Za-z]{2,}|[A-Za-z]{2,}\.[a-z]{2,}"),   # underscored / dotted: www.pak, wsj.com
    re.compile(r"[\u2E80-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\u3040-\u30FF]"),   # CJK, kana, hangul
    re.compile(r"<\|?\s*/?\s*[A-Za-z_][\w|-]*\s*\|?>|<\|"),         # markup: <message>, <|im_end|>
]
# a sentence ends at ۔ ? ! or at a single . (not part of ... and not inside 1.3)
SENT_END = re.compile(r"[۔?!]|(?<!\.)\.(?!\.)(?![0-9A-Za-z])")
WORD = re.compile(r"\S+")
FRAGMENT_TAIL = " \t\n,،;:؛-–—(\"'“”‘’«»*•/\\[{"


def expected_lang(question, hint="auto"):
    """'ur', 'en' or None: the language the reply should be in."""
    if hint in ("ur", "en"):
        return hint
    q = question or ""
    low = q.lower()
    if "اردو میں" in q or "into urdu" in low or "in urdu" in low:
        return "ur"
    if "انگریزی میں" in q or "into english" in low or "in english" in low:
        return "en"
    ur, en = len(URDU.findall(q)), len(LATIN.findall(q))
    if ur > en:
        return "ur"
    if en > ur:
        return "en"
    return None


def _script(word):
    ur, en = len(URDU.findall(word)), len(LATIN.findall(word))
    return "ur" if ur > en else "en" if en > ur else None


def _junk_cut(text):
    hits = [m.start() for p in JUNK for m in [p.search(text)] if m]
    return min(hits) if hits else None


def _ngram_cut(text, n=4, times=3):
    """Start of the 3rd occurrence of any repeated 4-word sequence."""
    words = list(WORD.finditer(text))
    seen = {}
    for i in range(len(words) - n + 1):
        key = tuple(w.group().strip(".,،۔!?\"'") for w in words[i:i + n])
        seen.setdefault(key, []).append(words[i].start())
        if len(seen[key]) >= times:
            return seen[key][times - 1]
    return None


def _sentences(text):
    """[(start, end)] of complete sentences; end is just past the closing mark."""
    out, start = [], 0
    for m in SENT_END.finditer(text):
        out.append((start, m.end()))
        start = m.end()
    return out


def _sentence_cut(text):
    """Start of the second copy of a sentence already written."""
    seen = set()
    for s, e in _sentences(text):
        key = " ".join(text[s:e].split()).strip(".۔!? ")
        if len(key.split()) >= 2 and key in seen:
            return s + (len(text[s:e]) - len(text[s:e].lstrip()))
        seen.add(key)
    return None


def _script_cut(text, lang):
    """Start of a run of more than WRONG_SCRIPT_WORDS words in the wrong script."""
    if lang not in ("ur", "en"):
        return None
    run_start, run = None, 0
    for w in WORD.finditer(text):
        s = _script(w.group())
        if s is None:
            continue                       # numbers and punctuation neither start nor break a run
        if s != lang:
            run_start = w.start() if run == 0 else run_start
            run += 1
            if run > WRONG_SCRIPT_WORDS:
                return run_start
        else:
            run = 0
    return None


def find_cut(text, lang=None):
    """Index where unwanted text starts, or None if all of it passes the checks."""
    cuts = [c for c in (_junk_cut(text), _ngram_cut(text), _sentence_cut(text), _script_cut(text, lang))
            if c is not None]
    return min(cuts) if cuts else None


def sentence_count(text):
    return len(_sentences(text))


def should_stop(text, lang=None):
    """True once generation can end: junk, a loop, a script switch or enough sentences."""
    return find_cut(text, lang) is not None or sentence_count(text) >= SOFT_SENTENCES


def _lang_of(text, lang):
    if lang in ("ur", "en"):
        return lang
    return "ur" if len(URDU.findall(text)) > len(LATIN.findall(text)) else "en"


def finish(text, lang=None):
    """The final answer: cut before junk, trimmed to the last complete sentence."""
    cut = find_cut(text, lang)
    kept = text if cut is None else text[:cut]
    sents = _sentences(kept)
    if sents:
        sents = sents[:SOFT_SENTENCES]
        return kept[:sents[-1][1]].strip()
    kept = kept.rstrip(FRAGMENT_TAIL).rstrip(".…")
    if not kept.strip():
        return ""
    return kept.strip() + ("۔" if _lang_of(kept, lang) == "ur" else ".")


def visible(text, held_chars, lang=None):
    """Text that may be shown now: checked, without the held-back tail, cut at sentence ends."""
    safe = text[:max(0, len(text) - held_chars)]
    cut = find_cut(text, lang)
    if cut is not None:
        safe = safe[:cut]
    sents = _sentences(safe)
    if sents:
        return safe[:sents[:SOFT_SENTENCES][-1][1]].strip()
    return safe.rstrip(FRAGMENT_TAIL).rstrip(".…").strip()


class CleanStream:
    """Feed streamed pieces in, get back the text that is safe to show."""

    def __init__(self, lang=None, hold=HOLD_BACK):
        self.lang, self.hold = lang, hold
        self.pieces, self.text, self.shown = [], "", ""

    def push(self, piece):
        self.pieces.append(piece)
        self.text += piece
        held = sum(len(p) for p in self.pieces[-self.hold:])
        new = visible(self.text, held, self.lang)
        if new.startswith(self.shown) and len(new) > len(self.shown):
            self.shown = new
        return self.shown

    def final(self):
        return finish(self.text, self.lang)


def stopping_criteria(tokenizer, prompt_len, lang=None):
    """A transformers StoppingCriteria that ends generation as soon as should_stop() is true."""
    from transformers import StoppingCriteria

    class CleanStop(StoppingCriteria):
        def __init__(self):
            self.calls = 0

        def __call__(self, input_ids, scores, **kwargs):
            import torch
            self.calls += 1
            done = False
            if self.calls % CHECK_EVERY == 0:
                text = tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
                done = should_stop(text, lang)
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    return CleanStop()
