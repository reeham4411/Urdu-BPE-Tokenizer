"""Urdu and English perplexity of the base model and every CPT checkpoint.

Each document is scored token by token. Documents longer than the window are
cut into pieces, and every piece starts with <|endoftext|> (what precedes a
document in training), so each token is predicted exactly once and all models
see the same windows.

Two groups of sets are scored: "val_*" (used to choose the best checkpoint)
and "heldout_*" (only reported, never used for any choice).

    python -m final_project.cpt.perplexity
    python -m final_project.cpt.perplexity --extra sft=path/or/hub-id     # any other model

The second form writes perplexity_extra.json, so the CPT results stay as they are.
"""
import argparse
import time

from tqdm import tqdm

from final_project.cpt import common, stats
from final_project.data_prep.common import read_jsonl, write_json

SETS = {
    "val_urdu": ("urdu", "val.jsonl"),
    "val_english": ("english", "val.jsonl"),
    "heldout_urdu": ("urdu", "heldout.jsonl"),
    "heldout_english": ("english", "heldout.jsonl"),
}


def windows(ids, eos_id, window):
    """Cut a document into model inputs. The targets are every token after the first."""
    step = window - 1
    return [[eos_id] + ids[i:i + step] for i in range(0, len(ids), step)]


def load_docs(cfg, name):
    folder, filename = SETS[name]
    path = common.data_dir(cfg) / folder / filename
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run the data_prep scripts first.")
    cap = cfg["eval"]["val_max_tokens"] if name.startswith("val_") else 0
    docs, total = [], 0
    for row in read_jsonl(path):
        docs.append({"id": row["id"], "source": row.get("source", "unknown"), "text": row["text"]})
        total += row.get("tokens", 0)
        if (cap and total >= cap) or (cfg["eval"]["max_docs"] and len(docs) >= cfg["eval"]["max_docs"]):
            break
    return docs


def tokenize_docs(docs, tokenizer, window):
    """Model inputs for a set, longest first so that batches need little padding."""
    eos = tokenizer.eos_token_id
    inputs = []
    for start in range(0, len(docs), 256):
        ids = tokenizer([d["text"] for d in docs[start:start + 256]], add_special_tokens=False)["input_ids"]
        for offset, doc_ids in enumerate(ids):
            inputs.extend((start + offset, w) for w in windows(doc_ids, eos, window))
    inputs.sort(key=lambda item: -len(item[1]))
    return inputs


def score(model, inputs, n_docs, pad_id, batch_size, desc=""):
    """Negative log-likelihood and number of predicted tokens of every document."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    nll, tokens = [0.0] * n_docs, [0] * n_docs
    for start in tqdm(range(0, len(inputs), batch_size), desc=desc, unit="batch"):
        batch = inputs[start:start + batch_size]
        width = max(len(w) for _, w in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, (_, w) in enumerate(batch):
            input_ids[row, :len(w)] = torch.tensor(w)
            mask[row, :len(w)] = 1
        input_ids, mask = input_ids.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
            losses = torch.zeros(len(batch), dtype=torch.float64, device=device)
            # A slice at a time: the float copy of all the logits would not fit in memory.
            for i in range(0, width - 1, 128):
                end = min(i + 128, width - 1)
                part = logits[:, i:end].float()
                target = input_ids[:, i + 1:end + 1]
                loss = F.cross_entropy(part.transpose(1, 2), target, reduction="none")
                losses += (loss * mask[:, i + 1:end + 1]).sum(dim=1, dtype=torch.float64)
        for (doc, w), value in zip(batch, losses.tolist()):
            nll[doc] += value
            tokens[doc] += len(w) - 1
    return nll, tokens


def summarise(docs, nll, tokens, samples, seed):
    keep = [i for i, n in enumerate(tokens) if n]
    values, counts = [nll[i] for i in keep], [tokens[i] for i in keep]
    by_source = {}
    for i in keep:
        entry = by_source.setdefault(docs[i]["source"], [0.0, 0, 0])
        entry[0] += nll[i]
        entry[1] += tokens[i]
        entry[2] += 1
    return {
        "docs": len(keep),
        "tokens": sum(counts),
        "ppl": stats.perplexity(values, counts),
        "ci": stats.bootstrap_interval(values, counts, samples, seed),
        "by_source": {k: {"docs": d, "tokens": t, "ppl": stats.perplexity([n], [t])}
                      for k, (n, t, d) in sorted(by_source.items())},
    }


def comparison_pairs(names, mixes):
    """Every run against base, then each mix against the ones with less Urdu."""
    pairs = [(name, "base") for name in names if name != "base" and "base" in names]
    ordered = [m for m in mixes if m in names]
    pairs += [(b, a) for i, a in enumerate(ordered) for b in ordered[i + 1:]]
    return pairs


def evaluate(cfg, specs, set_names=tuple(SETS), per_doc_dir=None):
    tokenizer = common.load_tokenizer(cfg["base_model"])
    pad_id = tokenizer.pad_token_id
    window, batch_size = cfg["eval"]["window"], cfg["eval"]["batch_size"]
    samples, seed = cfg["eval"]["bootstrap_samples"], cfg["seed"]
    docs = {name: load_docs(cfg, name) for name in set_names}
    inputs = {name: tokenize_docs(docs[name], tokenizer, window) for name in set_names}

    raw, models = {}, {}
    for model_name, spec in specs.items():
        start = time.time()
        model = common.load_spec(spec)
        entry = {"model": spec["model"], "adapter": spec["adapter"], "method": spec["method"], "sets": {}}
        for set_name in set_names:
            nll, tokens = score(model, inputs[set_name], len(docs[set_name]), pad_id, batch_size,
                                f"{model_name} {set_name}")
            raw[model_name, set_name] = (nll, tokens)
            entry["sets"][set_name] = summarise(docs[set_name], nll, tokens, samples, seed)
            if per_doc_dir:
                per_doc_dir.mkdir(parents=True, exist_ok=True)
                rows = ["id\tsource\ttokens\tnll"]
                rows += [f"{d['id']}\t{d['source']}\t{t}\t{n:.4f}" for d, n, t in zip(docs[set_name], nll, tokens)]
                (per_doc_dir / f"{model_name}__{set_name}.tsv").write_text(
                    "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
        entry["seconds"] = round(time.time() - start, 1)
        models[model_name] = entry
        del model
        common.free_memory()

    comparisons = {}
    for set_name in set_names:
        comparisons[set_name] = []
        for a, b in comparison_pairs(list(specs), cfg["mixes"]):
            (nll_a, tokens), (nll_b, _) = raw[a, set_name], raw[b, set_name]
            keep = [i for i, n in enumerate(tokens) if n]
            result = stats.paired_ratio([nll_a[i] for i in keep], [nll_b[i] for i in keep],
                                        [tokens[i] for i in keep], samples, seed)
            comparisons[set_name].append({"model": a, "against": b, **result})
    return {"window": window, "bootstrap_samples": samples, "precision": common.precision(),
            "max_docs": cfg["eval"]["max_docs"], "models": models, "comparisons": comparisons}


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=MODEL",
                        help="also score another model (path or Hub id), compared with base")
    parser.add_argument("--output", help="output file name (default: perplexity.json, or perplexity_extra.json)")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    runs = common.finished_runs(cfg)
    specs = common.model_specs(cfg, runs)
    for item in args.extra:
        name, _, model = item.partition("=")
        if not model or name in specs:
            raise SystemExit(f"--extra needs a new NAME=MODEL, got {item!r}")
        specs[name] = {"model": model, "adapter": None, "method": "full"}
    if len(specs) == 1:
        print("no finished CPT run yet, scoring only the base model")

    reports = common.reports_dir(cfg)
    output = args.output or ("perplexity_extra.json" if args.extra else "perplexity.json")
    result = evaluate(cfg, specs, per_doc_dir=None if args.extra else reports / "per_doc")
    write_json(reports / output, result)
    for name, entry in result["models"].items():
        row = ", ".join(f"{s} {v['ppl']:.3f}" for s, v in entry["sets"].items())
        print(f"{name}: {row}")
    print(f"wrote {reports / output}")


if __name__ == "__main__":
    main()
