"""Check the hand written evaluation prompts.

Every prompt needs an id, a language, a task and an expected reply language.
Urdu text must already be in the form normalize() produces, so the prompts
use the same spelling as the training data. With --fix the Urdu fields are
rewritten in normalised form.

    python -m final_project.data_prep.check_eval_prompts
"""
import argparse
from collections import Counter

from assignment1.corpus.normalize import normalize
from final_project.data_prep.common import EVAL_PROMPTS_PATH, read_jsonl, write_jsonl

FIELDS = ("id", "lang", "task", "expected_lang", "prompt", "reference")
TASKS = {"qa", "summarization", "translation"}
LANGS = {"ur", "en"}


def problems(rows):
    found = []
    ids = Counter(row.get("id") for row in rows)
    for row in rows:
        rid = row.get("id")
        missing = [f for f in FIELDS if f not in row]
        if missing:
            found.append(f"{rid}: missing {missing}")
        if ids[rid] > 1:
            found.append(f"{rid}: duplicate id")
        if row.get("lang") not in LANGS or row.get("expected_lang") not in LANGS:
            found.append(f"{rid}: unknown language")
        if row.get("task") not in TASKS:
            found.append(f"{rid}: unknown task {row.get('task')}")
        for field in ("prompt", "reference"):
            text = row.get(field)
            if text and not text.isascii() and normalize(text) != text:
                found.append(f"{rid}: {field} is not normalised")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true", help="rewrite Urdu fields in normalised form")
    args = parser.parse_args()

    rows = list(read_jsonl(EVAL_PROMPTS_PATH))
    if args.fix:
        for row in rows:
            for field in ("prompt", "reference"):
                if row.get(field) and not row[field].isascii():
                    row[field] = normalize(row[field])
        write_jsonl(EVAL_PROMPTS_PATH, rows)

    counts = Counter((row["lang"], row["task"]) for row in rows)
    for (lang, task), n in sorted(counts.items()):
        print(f"{lang} {task}: {n}")
    print(f"total: {len(rows)}")
    found = problems(rows)
    for line in found:
        print(line)
    if found:
        raise SystemExit(1)
    print("all prompts are valid")


if __name__ == "__main__":
    main()
