"""Build the bilingual instruction dataset for supervised fine-tuning.

Urdu examples go through the Assignment 1 cleaning (strip_markup, normalize,
scrub_personal) so their spelling matches the CPT text. English examples are
only trimmed, because normalize collapses runs of spaces and would break the
indentation of code answers.

Examples are dropped when they are empty, too long, in the wrong language,
repeated, or when they overlap the evaluation prompts. The result is written
in the chat "messages" format, which the Qwen tokenizer turns into ChatML.

    python -m final_project.data_prep.build_sft
"""
import argparse
import random
from collections import Counter, defaultdict

from datasets import load_dataset
from tqdm import tqdm

from final_project.data_prep.common import (
    EVAL_PROMPTS_PATH, TokenCounter, batched, clean_urdu, language_of, load_config, out_dir, read_jsonl,
    reports_dir, text_key, urdu_share, word_ngrams, write_json, write_jsonl,
)


class Decontaminator:
    def __init__(self, n):
        self.n = n
        self.grams = set()
        self.keys = set()
        for row in read_jsonl(EVAL_PROMPTS_PATH):
            for text in (row["prompt"], row.get("reference") or ""):
                self.grams |= word_ngrams(text, n)
                self.keys.add(text_key(text))

    def hit(self, text):
        return text_key(text) in self.keys or bool(word_ngrams(text, self.n) & self.grams)


def read_source(src):
    ds = load_dataset(src["dataset"], split=src["split"])
    for field, value in src.get("filter", {}).items():
        ds = ds.filter(lambda row: row[field] == value)
    for row in ds:
        prompt = (row[src["prompt"]] or "").strip()
        context = (row.get(src["context"]) or "").strip() if src.get("context") else ""
        if context:
            prompt = f"{prompt}\n\n{context}"
        task = row.get(src["task"]) if src.get("task") else None
        yield prompt, (row[src["response"]] or "").strip(), task or "general"


def check(prompt, response, group, task, cfg):
    if not prompt or len(response) < cfg["min_response_chars"]:
        return "empty"
    if len(prompt) + len(response) > cfg["max_chars"]:
        return "too_long"
    if group == "en":
        if urdu_share(prompt + " " + response) > cfg["max_urdu_share_english"]:
            return "wrong_language"
        return None
    if urdu_share(prompt + " " + response) < cfg["min_urdu_presence"]:
        return "no_urdu_text"
    asked, replied = language_of(prompt), language_of(response)
    if task != "translation" and asked and replied and asked != replied:
        return "reply_language_mismatch"
    return None


def collect(sources, group, cfg, decon, seen, report):
    kept = []
    for src in sources:
        stats = {"license": src["license"], "dataset": src["dataset"], "rows": 0, "kept": 0, "dropped": Counter()}
        for i, (prompt, response, task) in enumerate(tqdm(read_source(src), desc=src["name"], unit="ex")):
            stats["rows"] += 1
            if group == "ur":
                prompt, _ = clean_urdu(prompt)
                response, _ = clean_urdu(response)
            reason = check(prompt, response, group, task, cfg)
            if reason is None:
                key = text_key(prompt)
                if key in seen:
                    reason = "duplicate_prompt"
                elif decon.hit(prompt) or decon.hit(response):
                    reason = "overlaps_eval_prompts"
                seen.add(key)
            if reason:
                stats["dropped"][reason] += 1
                continue
            kept.append({
                "id": f"{src['name']}-{i}",
                "source": src["name"],
                "group": group,
                "lang": language_of(prompt) or group,
                "reply_lang": language_of(response) or group,
                "task": str(task).lower(),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
            })
            stats["kept"] += 1
        stats["dropped"] = dict(stats["dropped"])
        report["sources"][src["name"]] = stats
    return kept


def describe(rows, counter):
    out = {"examples": len(rows), "by_group": Counter(), "by_lang": Counter(), "by_source": Counter(), "by_task": Counter(),
           "prompt_tokens": 0, "response_tokens": 0}
    for row in rows:
        out["by_group"][row["group"]] += 1
        out["by_lang"][row["lang"]] += 1
        out["by_source"][row["source"]] += 1
        out["by_task"][f"{row['lang']}:{row['task']}"] += 1
    for batch in batched(rows, 256):
        out["prompt_tokens"] += sum(counter.count([r["messages"][0]["content"] for r in batch]))
        out["response_tokens"] += sum(counter.count([r["messages"][1]["content"] for r in batch]))
    for key in ("by_group", "by_lang", "by_source", "by_task"):
        out[key] = dict(sorted(out[key].items(), key=lambda kv: -kv[1]))
    return out


def write_preview(rows, tok, path, per_lang=2):
    shown = defaultdict(int)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            if shown[row["lang"]] >= per_lang:
                continue
            shown[row["lang"]] += 1
            fh.write(f"### {row['id']} ({row['lang']}, {row['task']})\n")
            fh.write(tok.apply_chat_template(row["messages"], tokenize=False))
            fh.write("\n\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()

    cfg_all = load_config(args.config)
    cfg = cfg_all["sft"]
    seed = cfg_all["seed"]
    decon = Decontaminator(cfg["decontam_ngram"])
    report = {"seed": seed, "sources": {}}
    seen = set()

    urdu = collect(cfg["urdu_sources"], "ur", cfg, decon, seen, report)
    english = collect(cfg["english_sources"], "en", cfg, decon, seen, report)

    rng = random.Random(seed)
    rng.shuffle(urdu)
    rng.shuffle(english)
    urdu = urdu[:cfg["max_urdu"]]
    want_en = round(len(urdu) * cfg["english_share"] / (1 - cfg["english_share"]))
    if want_en > len(english):
        print(f"warning: only {len(english):,} English examples, wanted {want_en:,}")
    english = english[:want_en]

    rows = urdu + english
    rng.shuffle(rows)
    n_val = max(1, round(len(rows) * cfg["val_fraction"]))
    splits = {"val": rows[:n_val], "train": rows[n_val:]}

    folder = out_dir(cfg_all, "sft")
    counter = TokenCounter(cfg_all["tokenizer"])
    for name, part in splits.items():
        write_jsonl(folder / f"{name}.jsonl", part)
        report[name] = describe(part, counter)
    write_preview(splits["train"], counter.tok, folder / "chatml_preview.txt")
    write_json(reports_dir(cfg_all) / "sft.json", report)
    for name in ("train", "val"):
        r = report[name]
        print(f"{name}: {r['examples']:,} examples, groups {r['by_group']}, prompt languages {r['by_lang']}")


if __name__ == "__main__":
    main()
