"""Build the Urdu and English mixes for continual pre-training.

Every mix has the same total number of Qwen tokens, so the three CPT runs cost
the same and only the share of Urdu changes. Both pools are shuffled once with
the fixed seed and each mix takes a prefix, which makes the mixes nested: the
Urdu documents of the 70/30 mix are also in the 80/20 and 90/10 mixes.

    python -m final_project.data_prep.build_cpt_mixes
    python -m final_project.data_prep.build_cpt_mixes --train-tokens 5000000
"""
import argparse
import random

from final_project.data_prep.common import (
    load_config, out_dir, read_jsonl, reports_dir, write_json, write_jsonl,
)


def mix_name(ratio):
    ur = round(ratio * 100)
    return f"ur{ur}_en{100 - ur}"


def shuffled_index(path, seed):
    index = [(row["id"], row["tokens"]) for row in read_jsonl(path)]
    random.Random(seed).shuffle(index)
    return index


def take(index, target):
    """Ids from the front of the index until target tokens are reached."""
    chosen, total = [], 0
    for doc_id, n in index:
        if total >= target:
            break
        chosen.append(doc_id)
        total += n
    return chosen, total


def load_texts(path, wanted, lang):
    texts = {}
    for row in read_jsonl(path):
        if row["id"] in wanted:
            texts[row["id"]] = {"id": row["id"], "lang": lang, "source": row["source"], "text": row["text"]}
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--train-tokens", type=int, help="override cpt.train_tokens")
    args = parser.parse_args()

    cfg_all = load_config(args.config)
    cfg = cfg_all["cpt"]
    if args.train_tokens:
        cfg["train_tokens"] = args.train_tokens
    seed = cfg_all["seed"]
    base = out_dir(cfg_all)
    paths = {
        ("ur", "train"): base / "urdu" / "train.jsonl",
        ("ur", "val"): base / "urdu" / "val.jsonl",
        ("en", "train"): base / "english" / "train.jsonl",
        ("en", "val"): base / "english" / "val.jsonl",
    }
    for path in paths.values():
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run prepare_urdu and fetch_english first.")

    index = {key: shuffled_index(path, f"{seed}:{key[0]}:{key[1]}") for key, path in paths.items()}
    budgets = {"train": cfg["train_tokens"], "val": cfg["val_tokens"]}

    plan = {}
    for ratio in cfg["urdu_ratios"]:
        for split, budget in budgets.items():
            for lang, share in (("ur", ratio), ("en", 1 - ratio)):
                plan[(ratio, split, lang)] = take(index[(lang, split)], int(budget * share))

    texts = {}
    for (lang, split), path in paths.items():
        wanted = {doc_id for (r, s, l), (ids, _) in plan.items() if s == split and l == lang for doc_id in ids}
        texts[(lang, split)] = load_texts(path, wanted, lang)

    report = {"seed": seed, "train_tokens": cfg["train_tokens"], "val_tokens": cfg["val_tokens"], "mixes": {}}
    for ratio in cfg["urdu_ratios"]:
        name = mix_name(ratio)
        folder = out_dir(cfg_all, "cpt", name)
        summary = {"urdu_ratio": ratio}
        for split, budget in budgets.items():
            rows = []
            counts = {}
            for lang in ("ur", "en"):
                ids, tokens = plan[(ratio, split, lang)]
                rows.extend(texts[(lang, split)][doc_id] for doc_id in ids)
                counts[lang] = {"docs": len(ids), "tokens": tokens}
                if tokens < int(budget * (ratio if lang == "ur" else 1 - ratio)):
                    print(f"warning: {name} {split} {lang} pool ran out at {tokens:,} tokens")
            random.Random(f"{seed}:{name}:{split}").shuffle(rows)
            write_jsonl(folder / f"{split}.jsonl", rows)
            total = counts["ur"]["tokens"] + counts["en"]["tokens"]
            counts["total_tokens"] = total
            counts["urdu_share"] = round(counts["ur"]["tokens"] / total, 4) if total else 0
            summary[split] = counts
        write_json(folder / "manifest.json", summary)
        report["mixes"][name] = summary
        t = summary["train"]
        print(f"{name}: train {t['total_tokens']:,} tokens ({t['urdu_share']:.1%} Urdu), "
              f"{t['ur']['docs']:,} Urdu docs, {t['en']['docs']:,} English docs")

    write_json(reports_dir(cfg_all) / "cpt_mixes.json", report)


if __name__ == "__main__":
    main()
