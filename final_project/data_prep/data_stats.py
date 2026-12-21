"""Collect the dataset statistics for the report.

Reads the JSON reports written by the other data_prep scripts and writes one
Markdown summary. It also measures tokens per word on the held-out sets for
the Qwen tokenizer and for the Assignment 1 Urdu BPE tokenizer, which shows
how much Qwen fragments Urdu compared with English.

    python -m final_project.data_prep.data_stats
"""
import argparse
import json
from collections import Counter
from itertools import islice

from final_project.data_prep.common import (
    EVAL_PROMPTS_PATH, TokenCounter, count_words, load_config, load_urdu_bpe, out_dir, read_jsonl,
    reports_dir, write_json,
)


def load(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def tokens_per_word(path, counter, bpe, docs):
    rows = list(islice(read_jsonl(path), docs))
    words = sum(count_words(r["text"]) for r in rows)
    qwen = sum(counter.count([r["text"] for r in rows]))
    ours = sum(len(bpe.encode(r["text"])) for r in rows)
    return {"docs": len(rows), "words": words,
            "qwen_per_word": round(qwen / words, 3), "urdu_bpe_per_word": round(ours / words, 3)}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def millions(n):
    return f"{n / 1e6:.1f}M"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--sample-docs", type=int, default=300)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rep = reports_dir(cfg)
    base = out_dir(cfg)
    urdu, english = load(rep / "urdu_prep.json"), load(rep / "english_prep.json")
    mixes, sft = load(rep / "cpt_mixes.json"), load(rep / "sft.json")
    out = ["# Final project data statistics", "", f"Token counts use the `{cfg['tokenizer']}` tokenizer.", ""]
    summary = {}

    if urdu:
        out += ["## Urdu text (from Assignment 1)", ""]
        rows = []
        for name in ("train", "val", "heldout"):
            r = urdu[name]
            rows.append([name, f"{r['docs_in']:,}", f"{r['docs_out']:,}", millions(r["chars_out"]), f"{r['tokens_out']:,}",
                         ", ".join(f"{k} {v:,}" for k, v in r["dropped"].items()) or "none"])
        out += [table(["split", "docs in", "docs kept", "characters", "Qwen tokens", "dropped"], rows), ""]
        src = Counter(urdu["train"]["tokens_by_source"])
        total = sum(src.values()) or 1
        out += [table(["source", "train tokens", "share"],
                      [[k, f"{v:,}", f"{v / total:.1%}"] for k, v in src.most_common()]), ""]

    if english:
        out += ["## English replay text", "", f"{english['dataset']} ({english['config']}), licence {english['license']}. "
                f"Scanned {english['scanned']:,} documents, dropped {english['dropped']}.", ""]
        out += [table(["split", "docs", "Qwen tokens"],
                      [[k, f"{v['docs']:,}", f"{v['tokens']:,}"] for k, v in english["splits"].items()]), ""]

    if mixes:
        out += ["## CPT mixes", "", f"Each mix has a budget of {mixes['train_tokens']:,} training tokens "
                f"and {mixes['val_tokens']:,} validation tokens.", ""]
        rows = []
        for name, m in mixes["mixes"].items():
            t, v = m["train"], m["val"]
            rows.append([name, f"{t['ur']['tokens']:,}", f"{t['en']['tokens']:,}", f"{t['urdu_share']:.1%}",
                         f"{t['ur']['docs']:,} / {t['en']['docs']:,}", f"{v['total_tokens']:,}"])
        out += [table(["mix", "Urdu tokens", "English tokens", "Urdu share", "docs (ur / en)", "val tokens"], rows), ""]

    if sft:
        out += ["## SFT dataset", ""]
        rows = []
        for name, s in sft["sources"].items():
            rows.append([name, s["license"], f"{s['rows']:,}", f"{s['kept']:,}",
                         ", ".join(f"{k} {v:,}" for k, v in s["dropped"].items()) or "none"])
        out += [table(["source", "licence", "rows", "passed filters", "dropped"], rows), ""]
        rows = []
        for name in ("train", "val"):
            s = sft[name]
            rows.append([name, f"{s['examples']:,}", f"{s['by_group'].get('ur', 0):,}", f"{s['by_group'].get('en', 0):,}",
                         f"{s['by_lang'].get('ur', 0):,} / {s['by_lang'].get('en', 0):,}",
                         f"{s['prompt_tokens'] / max(s['examples'], 1):.0f}", f"{s['response_tokens'] / max(s['examples'], 1):.0f}"])
        out += [table(["split", "examples", "Urdu sources", "English sources", "prompts in Urdu / English", "avg prompt tokens", "avg reply tokens"], rows), ""]

    prompts = list(read_jsonl(EVAL_PROMPTS_PATH))
    counts = Counter((p["lang"], p["task"]) for p in prompts)
    out += ["## Evaluation prompts", "", f"{len(prompts)} hand written prompts in `final_project/eval_prompts/`.", ""]
    out += [table(["language", "task", "prompts"], [[l, t, n] for (l, t), n in sorted(counts.items())]), ""]

    held = {"urdu": base / "urdu" / "heldout.jsonl", "english": base / "english" / "heldout.jsonl"}
    if all(p.exists() for p in held.values()):
        counter, bpe = TokenCounter(cfg["tokenizer"]), load_urdu_bpe()
        fertility = {k: tokens_per_word(p, counter, bpe, args.sample_docs) for k, p in held.items()}
        summary["tokens_per_word"] = fertility
        out += ["## Tokens per word on held-out text", "",
                f"First {args.sample_docs} documents of each held-out set.", ""]
        out += [table(["text", "words", "Qwen2.5", "Urdu BPE (Assignment 1)"],
                      [[k, f"{v['words']:,}", v["qwen_per_word"], v["urdu_bpe_per_word"]] for k, v in fertility.items()]), ""]

    (rep / "data_stats.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    write_json(rep / "data_stats.json", summary)
    print(f"wrote {rep / 'data_stats.md'}")


if __name__ == "__main__":
    main()
