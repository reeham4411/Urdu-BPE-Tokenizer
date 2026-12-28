"""Clean stop on real Run A v2 answers from the evaluation (no model needed).

    python -m pytest final_project/demo/test_clean_stop.py -q
"""
import json
import re
from pathlib import Path

import pytest

from final_project.demo import clean_stop as cs

ANSWERS = Path(__file__).resolve().parents[1] / "eval" / "results" / "generation" / "responses" / "run_a_v2.jsonl"
ROWS = [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines() if line.strip()]
BY_ID = {r["id"]: r for r in ROWS}
ENDS = ("۔", ".", "?", "!")


def clean(row):
    return cs.finish(row["answer"], cs.expected_lang(row["prompt"]))


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_every_answer_ends_cleanly_with_its_own_words(row):
    out = clean(row)
    assert out, "nothing left"
    assert out.endswith(ENDS)
    assert cs.find_cut(out, cs.expected_lang(row["prompt"])) is None, "junk or a loop survived"
    assert cs.sentence_count(out) <= cs.SOFT_SENTENCES
    body = out[:-1].rstrip()
    assert row["answer"].strip().startswith(body), "words were added or changed"


@pytest.mark.parametrize("rid, junk, expected", [
    ("ur-qa-01", '""""', "پاکستان کا دارالحکومت بھارت ہے۔"),
    ("ur-tr-01", "FilterWhere", "دن بھر چائے پانی سکون دل کو خوشگوار بناتی ہے۔"),
    ("en-tr-02", "FilterWhere", "The market is very busy today."),
    ("ur-qa-04", "... ...", "قائداعظم محمد علی جناح ایران کے شہر بصرہ میں پیدا ہوئے تھے۔"),
])
def test_known_junk_is_cut(rid, junk, expected):
    assert junk in BY_ID[rid]["answer"]
    out = clean(BY_ID[rid])
    assert junk not in out
    assert out == expected


def test_cjk_and_wsj_and_camelcase_are_cut():
    out = clean(BY_ID["ur-sum-06"])
    assert "FilterWhere" not in out and "wsj" not in out
    assert out.endswith("۔")
    assert not re.search(r"[\u4e00-\u9fff]", clean(BY_ID["ur-qa-01"]))


def test_soft_limit_keeps_at_most_four_sentences():
    out = clean(BY_ID["en-qa-01"])
    assert out.startswith("The capital city of Pakistan is Islamabad")
    assert cs.sentence_count(out) <= 4 and out.endswith(ENDS)


def test_no_complete_sentence_gets_a_full_stop_only():
    assert cs.finish("پاکستان کا دارالحکومت اسلام آباد FilterWhere x", "ur") == "پاکستان کا دارالحکومت اسلام آباد۔"
    assert cs.finish("Jupiter is the largest, removeFrom", "en") == "Jupiter is the largest."


def test_repeated_ngram_and_sentence_are_cut():
    loop = "Answer: The market was busy. " * 5
    assert cs.finish(loop, "en") == "Answer: The market was busy."
    assert cs.find_cut("a b c d x a b c d y a b c d z") is not None


def test_wrong_script_switch_is_cut():
    text = "اسلام آباد پاکستان کا دارالحکومت ہے۔ This is a long English tail here"
    assert cs.finish(text, "ur") == "اسلام آباد پاکستان کا دارالحکومت ہے۔"


def test_expected_lang():
    assert cs.expected_lang('اس جملے کا اردو میں ترجمہ کریں: "The weather is nice."') == "ur"
    assert cs.expected_lang('Translate this Urdu sentence into English: "بازار میں آج بہت رش تھا۔"') == "en"
    assert cs.expected_lang("What is the capital of Pakistan?") == "en"
    assert cs.expected_lang("anything", hint="ur") == "ur"


@pytest.mark.parametrize("rid", ["ur-qa-01", "ur-sum-06", "en-qa-01", "en-tr-02", "en-qa-05"])
def test_stream_never_shows_junk_or_takes_text_back(rid):
    row = BY_ID[rid]
    guard = cs.CleanStream(cs.expected_lang(row["prompt"]))
    pieces = re.findall(r"\S+\s*|\s+", row["answer"])
    shown = []
    for p in pieces:
        shown.append(guard.push(p))
    final = guard.final()
    for a, b in zip(shown, shown[1:]):
        assert b.startswith(a)
    assert final.startswith(shown[-1])
    for s in shown + [final]:
        assert cs.find_cut(s, guard.lang) is None
