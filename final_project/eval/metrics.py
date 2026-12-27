"""Automatic checks of every answer, without a judge.

    python -m final_project.eval.metrics

Per answer: reply language (by script), code-switching, stray CJK characters,
whether the model stopped, repetition and loops, length, and chrF against the
reference for translation and summarisation. Writes
results/metrics/per_answer.csv, summary.csv and summary.json.

Script rules (also in DECISIONS.md):
* Letters are counted per Unicode script. The reply language is the script
  with at least half of the letters: Arabic script -> "ur", Latin -> "en",
  Han/Kana/Hangul -> "cjk". No majority -> "mixed"; no letters -> "none".
  Urdu with some English words ("میں نے laptop پر email بھیجی") stays "ur".
* Code-switching is the share of words in the other script: Latin words in an
  answer that should be Urdu, Arabic-script words in one that should be English.
* Stray scripts: any CJK letter, any letter of a third script (Cyrillic, Greek,
  Devanagari, ...) or a U+FFFD replacement character.
* A loop is a repeated word-trigram share of at least 0.3, or one word 4-gram
  seen at least 8 times (calibrated by reading flagged answers; see DECISIONS.md).
* chrF uses sacrebleu's default chrF (character 6-grams, beta 2). Urdu answers
  are first passed through the Assignment 1 normalize(), because the references
  were normalised with it and Qwen often writes Arabic yeh and kaf.
"""
import csv
from collections import Counter, defaultdict

import regex

from final_project.eval import common, loader

ARABIC = regex.compile(r"\p{Arabic}")
LATIN = regex.compile(r"\p{Latin}")
CJK = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]")
# letters of any other script (Cyrillic, Greek, Devanagari, ...) and broken bytes
OTHER_SCRIPT = regex.compile(r"[^\P{L}\p{Arabic}\p{Latin}\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]")
REPLACEMENT = "\ufffd"
LETTER = regex.compile(r"\p{L}")
WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")
LETTER_WORD = regex.compile(r"[\p{L}\p{M}]+")

CHRF_TASKS = ("translation", "summarization")
LOOP_NGRAM = 4
LOOP_MIN_COUNT = 8
LOOP_REP3 = 0.3


def script_counts(text):
    return {"arabic": len(ARABIC.findall(text)), "latin": len(LATIN.findall(text)),
            "cjk": len(CJK.findall(text)), "letters": len(LETTER.findall(text))}


def reply_language(text):
    c = script_counts(text)
    if not c["letters"]:
        return "none"
    for script, lang in (("arabic", "ur"), ("latin", "en"), ("cjk", "cjk")):
        if c[script] / c["letters"] >= 0.5:
            return lang
    return "mixed"


def word_script(word):
    if ARABIC.search(word):
        return "arabic"
    if LATIN.search(word):
        return "latin"
    if CJK.search(word):
        return "cjk"
    return "other"


def code_switch_rate(text, expected_lang):
    """Share of letter words written in the other language's script."""
    words = LETTER_WORD.findall(text)
    if not words:
        return 0.0
    other = "latin" if expected_lang == "ur" else "arabic"
    return sum(word_script(w) == other for w in words) / len(words)


def repetition(text):
    """Repeated word-trigram share, the count of the most common 4-gram and a loop flag."""
    words = [w.lower() for w in WORD.findall(text)]
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    rep3 = 1 - len(set(tri)) / len(tri) if tri else 0.0
    grams = Counter(tuple(words[i:i + LOOP_NGRAM]) for i in range(len(words) - LOOP_NGRAM + 1))
    top = max(grams.values()) if grams else 0
    # Text without spaces (CJK, or one long run of letters) is checked on characters.
    chars = regex.sub(r"\s+", "", text)
    char_grams = Counter(chars[i:i + 10] for i in range(0, max(len(chars) - 9, 0)))
    char_top = max(char_grams.values()) if char_grams else 0
    loop = top >= LOOP_MIN_COUNT or rep3 >= LOOP_REP3 or (len(words) < 20 and char_top >= 8)
    return {"rep3": round(rep3, 4), "top4_count": top, "loop": bool(loop)}


def chrf(answer, reference, expected_lang):
    import sacrebleu

    if expected_lang == "ur":
        from assignment1.corpus.normalize import normalize

        answer = normalize(answer)
    return round(sacrebleu.sentence_chrf(answer, [reference]).score, 2)


def score_answer(row):
    text = row["answer"]
    counts = script_counts(text)
    lang = reply_language(text)
    rep = repetition(text)
    has_ref = bool(row.get("reference"))
    out = {
        "id": row["id"], "lang": row["lang"], "task": row["task"], "expected_lang": row["expected_lang"],
        "reply_lang": lang, "right_language": lang == row["expected_lang"],
        "code_switch": round(code_switch_rate(text, row["expected_lang"]), 4),
        "cjk_chars": counts["cjk"], "cjk_any": counts["cjk"] > 0,
        "cjk_share": round(counts["cjk"] / counts["letters"], 4) if counts["letters"] else 0.0,
        "other_script_chars": len(OTHER_SCRIPT.findall(text)) + text.count(REPLACEMENT),
        "stray_script": counts["cjk"] > 0 or bool(OTHER_SCRIPT.search(text)) or REPLACEMENT in text,
        "stopped": bool(row["stopped"]), "hit_max": not bool(row["stopped"]),
        "answer_tokens": int(row["answer_tokens"]), "words": len(WORD.findall(text)), "chars": len(text),
        "empty": not text.strip(), **rep,
        "has_reference": has_ref,
        "chrf": chrf(text, row["reference"], row["expected_lang"]) if has_ref and row["task"] in CHRF_TASKS else None,
        # Laiba's detector (Urdu letters >= half of all letters), kept for comparison.
        "right_language_sft_check": row.get("right_language"),
    }
    return out


NUMERIC = ("right_language", "code_switch", "cjk_any", "cjk_share", "stray_script", "stopped", "rep3", "loop",
           "answer_tokens", "words", "chrf")


def summarise(rows):
    out = {"n": len(rows)}
    for key in NUMERIC:
        values = [float(r[key]) for r in rows if r[key] is not None]
        out[key] = round(sum(values) / len(values), 4) if values else None
        if key == "chrf":
            out["chrf_n"] = len(values)
    return out


def groups(per_answer):
    """Summaries per model, for all prompts, per prompt language and per language x task."""
    table = []
    by_model = defaultdict(list)
    for r in per_answer:
        by_model[r["model"]].append(r)
    for model, rows in by_model.items():
        parts = [("all", "all", rows)]
        for lang in ("ur", "en"):
            parts.append((lang, "all", [r for r in rows if r["lang"] == lang]))
            for task in ("qa", "summarization", "translation"):
                parts.append((lang, task, [r for r in rows if r["lang"] == lang and r["task"] == task]))
        for task in ("qa", "summarization", "translation"):
            parts.append(("all", task, [r for r in rows if r["task"] == task]))
        for lang, task, items in parts:
            if items:
                table.append({"model": model, "lang": lang, "task": task, **summarise(items)})
    return table


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cfg=None):
    cfg = cfg or common.load_config()
    answers = loader.load_all(cfg)
    per_answer = []
    for key, rows in answers.items():
        meta = loader.load_meta(key)
        for row in rows:
            per_answer.append({"model": key, "revision": meta.get("revision", ""), **score_answer(row)})
    out = common.RESULTS / "metrics"
    write_csv(out / "per_answer.csv", per_answer)
    table = groups(per_answer)
    write_csv(out / "summary.csv", table)
    no_ref = sorted({r["id"] for r in per_answer if not r["has_reference"]})
    common.write_json(out / "summary.json", {
        "models": {k: {"hf_id": loader.load_meta(k).get("hf_id"), "revision": loader.load_meta(k).get("revision")}
                   for k in answers},
        "no_reference": no_ref, "chrf_tasks": list(CHRF_TASKS),
        "loop_rule": {"ngram": LOOP_NGRAM, "min_count": LOOP_MIN_COUNT, "rep3": LOOP_REP3},
        "table": table})
    print(f"metrics: {len(per_answer)} answers from {len(answers)} models; no reference: {no_ref}")
    return per_answer, table


if __name__ == "__main__":
    run()
