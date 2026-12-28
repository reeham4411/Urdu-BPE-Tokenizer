"""Held-out perplexity of every model in config.json, with Zaynab's script unchanged.

    python -m final_project.eval.perplexity_run --download-data      # fetch the held-out sets from the Hub
    python -m final_project.eval.perplexity_run                      # score (GPU: about 15-25 minutes)
    python -m final_project.eval.perplexity_run --tiny               # CPU check: 3 documents, short windows
    python -m final_project.eval.perplexity_run --csv-only           # rebuild the CSV from the JSON

final_project/cpt/perplexity.py always scores the base model and takes every
other model with --extra NAME=MODEL (a folder or Hub id of a full model). This
wrapper passes the instruct model, runs A and B and the models in
perplexity_models (all as local snapshots of exact Hub commits; an entry that
names a LoRA adapter instead of a full model is merged into its base first).
Output goes to results/perplexity/, not to the CPT reports folder.

The held-out sets are the full ones from data preparation in the shared
workspace (Urdu: 244 documents of the earlier test.txt, about 500k tokens;
English: about 500k tokens of FineWeb-Edu). The CPT stage's reduced run scored
a 45-document part of the same Urdu file, so its numbers differ from these.

Method (from perplexity.py): every token of a document is predicted once, in
windows of up to 1,024 tokens that start with <|endoftext|>; PPL = exp(total
NLL / total tokens); 95% intervals from 2,000 bootstrap resamples of documents;
each model is compared with base on the same resampled documents. The CSV adds
bits per byte = total NLL / ln 2 / total UTF-8 bytes of the scored documents.
"""
import argparse
import csv
import math
import os
import subprocess
import sys

from final_project import ROOT
from final_project.eval import common

OUT = common.RESULTS / "perplexity"
JSON_NAME = "perplexity_eval.json"
DATA = ROOT / "final_project" / "data"
DATA_FILES = ["urdu/heldout.jsonl", "english/heldout.jsonl", "urdu/val.jsonl", "english/val.jsonl"]
WORKSPACE = "LaibaRiaz56/urdu-llm-workspace"
SET_NAMES = {"heldout_urdu": "Urdu held-out", "heldout_english": "English held-out",
             "val_urdu": "Urdu validation", "val_english": "English validation"}


def download_data():
    from huggingface_hub import hf_hub_download

    sha = common.resolve_revision(WORKSPACE, "main", "dataset")
    for name in DATA_FILES:
        target = DATA / name
        if target.exists():
            continue
        path = hf_hub_download(WORKSPACE, f"data/{name}", repo_type="dataset", revision=sha)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(open(path, "rb").read())
    common.write_json(OUT / "data_source.json", {"repo": WORKSPACE, "revision": sha, "files": DATA_FILES})
    print(f"held-out data from {WORKSPACE}@{sha[:10]} in {DATA}")


def merge_adapter(key, spec, work):
    """Merge a LoRA checkpoint into its base model and save it as a full model folder."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = work / key
    sha = common.resolve_revision(spec["adapter_repo"], spec.get("revision", "main"), spec["adapter_repo_type"])
    stamp = target / "source.txt"
    if (target / "config.json").exists() and stamp.exists() and sha in stamp.read_text():
        return str(target), sha
    folder = snapshot_download(spec["adapter_repo"], repo_type=spec["adapter_repo_type"], revision=sha,
                               allow_patterns=[f"{spec['adapter_subfolder']}/adapter_*"])
    base = AutoModelForCausalLM.from_pretrained(spec["base"], dtype=torch.float32)
    model = PeftModel.from_pretrained(base, os.path.join(folder, spec["adapter_subfolder"])).merge_and_unload()
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    AutoTokenizer.from_pretrained(spec["base"]).save_pretrained(target)
    stamp.write_text(f"{spec['adapter_repo']}@{sha}/{spec['adapter_subfolder']} merged into {spec['base']}\n")
    return str(target), sha


def extras(cfg, work):
    """NAME=PATH arguments for perplexity.py and the provenance of each."""
    args, sources = [], {}
    for key, spec in cfg["models"].items():
        if "hf_id" not in spec:
            continue          # local retrain models: their perplexity comes from the Kaggle run
        if spec["hf_id"] == "Qwen/Qwen2.5-0.5B":
            sources["base"] = {"hf_id": spec["hf_id"], "revision": common.resolve_revision(spec["hf_id"])}
            continue          # perplexity.py scores the base model itself
        sha = common.resolve_revision(spec["hf_id"], spec.get("revision", "main"))
        path = common.snapshot(spec["hf_id"], sha, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
        args += ["--extra", f"{key}={path}"]
        sources[key] = {"hf_id": spec["hf_id"], "revision": sha}
    for key, spec in cfg.get("perplexity_models", {}).items():
        if "hf_id" in spec:   # a full model on the Hub, such as the merged best CPT model
            sha = common.resolve_revision(spec["hf_id"], spec.get("revision", "main"))
            path = common.snapshot(spec["hf_id"], sha, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
            args += ["--extra", f"{key}={path}"]
            sources[key] = {"hf_id": spec["hf_id"], "revision": sha}
            continue
        path, sha = merge_adapter(key, spec, work)   # a LoRA checkpoint: merged into its base first
        args += ["--extra", f"{key}={path}"]
        sources[key] = {"hf_id": f"{spec['adapter_repo']}/{spec['adapter_subfolder']}", "revision": sha,
                        "merged_into": spec["base"]}
    return args, sources


def score(cfg, tiny=False, work=None):
    work = work or (DATA / "merged_models")
    args, sources = extras(cfg, work)
    sets = []
    if tiny:
        sets = ["--set", "eval.max_docs=3", "--set", "eval.window=128", "--set", "eval.bootstrap_samples=50",
                "--set", "eval.batch_size=2"]
    out_rel = OUT.relative_to(ROOT).as_posix() if not tiny else (OUT / "tiny").relative_to(ROOT).as_posix()
    cmd = [sys.executable, "-X", "utf8", "-m", "final_project.cpt.perplexity", *args, "--output", JSON_NAME,
           "--set", f"reports_dir={out_rel}", "--set", f"data_dir={DATA.relative_to(ROOT).as_posix()}", *sets]
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHONUTF8": "1"})
    folder = ROOT / out_rel
    common.write_json(folder / "sources.json", sources)
    return folder


def doc_bytes(set_name, max_docs, cap_tokens):
    """UTF-8 bytes of exactly the documents perplexity.py scores (same reading rule as its load_docs)."""
    from final_project.cpt.perplexity import SETS

    folder, filename = SETS[set_name]
    total_bytes, tokens, n = 0, 0, 0
    with open(DATA / folder / filename, encoding="utf-8") as fh:
        import json
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total_bytes += len(row["text"].encode("utf-8"))
            tokens += row.get("tokens", 0)
            n += 1
            cap = cap_tokens if set_name.startswith("val_") else 0
            if (cap and tokens >= cap) or (max_docs and n >= max_docs):
                break
    return total_bytes


def to_csv(folder=OUT):
    data = common.read_json(folder / JSON_NAME)
    if not data:
        raise SystemExit(f"{folder / JSON_NAME} not found: run the scoring first")
    sources = common.read_json(folder / "sources.json", {})
    from final_project.cpt import common as cpt_common

    cpt_cfg = cpt_common.load_config()
    rows = []
    comps = {(c["model"], s): c for s, items in data["comparisons"].items() for c in items}
    for model, entry in data["models"].items():
        for set_name, s in entry["sets"].items():
            nll_total = math.log(s["ppl"]) * s["tokens"]
            nbytes = doc_bytes(set_name, data.get("max_docs", 0), cpt_cfg["eval"]["val_max_tokens"]) \
                if (DATA / "urdu" / "heldout.jsonl").exists() else None
            c = comps.get((model, set_name))
            src = sources.get(model, {})
            rows.append({
                "model": model, "set": set_name, "docs": s["docs"], "tokens": s["tokens"],
                "ppl": round(s["ppl"], 4), "ppl_lo": round(s["ci"][0], 4), "ppl_hi": round(s["ci"][1], 4),
                "change_vs_base_pct": round((c["ratio"] - 1) * 100, 2) if c else 0.0,
                "change_lo_pct": round((c["ci"][0] - 1) * 100, 2) if c else "",
                "change_hi_pct": round((c["ci"][1] - 1) * 100, 2) if c else "",
                "bits_per_byte": round(nll_total / math.log(2) / nbytes, 4) if nbytes else "",
                "hf_id": src.get("hf_id", ""), "revision": src.get("revision", ""),
                "window": data["window"], "precision": data["precision"],
                "bootstrap_samples": data["bootstrap_samples"]})
    path = folder / "perplexity.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")
    return rows


def heldout_overlap():
    """Which full held-out documents the CPT stage's reduced run also scored (matched by token counts).

    The reduced run took its Urdu validation and held-out sets from the same test.txt, so some full
    held-out documents were used there to pick the best mix (never for training). Saved for the report.
    """
    import json

    per_doc = ROOT / "final_project" / "reports" / "cpt" / "per_doc"
    path = DATA / "urdu" / "heldout.jsonl"
    if not path.exists() or not per_doc.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        full = [json.loads(line)["tokens"] for line in fh if line.strip()]
    out = {"full_heldout_docs": len(full)}
    for name in ("val_urdu", "heldout_urdu"):
        f = per_doc / f"base__{name}.tsv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            tokens = [int(r["tokens"]) for r in csv.DictReader(fh, delimiter="\t")]
        start = next((i for i in range(len(full)) if full[i:i + len(tokens)] == tokens), None)
        out[f"cpt_{name}"] = {"docs": len(tokens), "full_index_start": start, "found": start is not None}
    common.write_json(OUT / "heldout_overlap.json", out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="3 documents per set, for a CPU check")
    parser.add_argument("--csv-only", action="store_true")
    parser.add_argument("--work", help="folder for merged CPT models (default final_project/data/merged_models)")
    args = parser.parse_args()
    cfg = common.load_config()
    common.setup_hf_home(cfg)
    if args.download_data:
        download_data()
        print(heldout_overlap())
        return
    if args.csv_only:
        to_csv()
        return
    from pathlib import Path
    folder = score(cfg, tiny=args.tiny, work=Path(args.work) if args.work else None)
    to_csv(folder)


if __name__ == "__main__":
    main()
