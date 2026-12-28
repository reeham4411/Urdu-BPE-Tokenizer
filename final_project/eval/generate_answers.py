"""Answer the 60 evaluation prompts with every model in config.json.

    python -m final_project.eval.generate_answers
    python -m final_project.eval.generate_answers --only base --force

Each model is answered by Laiba's final_project/sft/generate.py, unchanged, with
the settings she used for runs A and B (configs/sft_mac.json: greedy decoding,
repetition penalty 1.15, at most 384 new tokens, batches of 8, the model's own
chat template). The weights come from an exact Hub commit, and the commit is
written to responses/<model>.meta.json. A model is answered again only when its
commit or the decoding settings change, or with --force.

Output, in the same format as final_project/reports/sft/:
    results/generation/responses/<model>.jsonl and <model>.meta.json
    results/generation/responses.json, responses.md
"""
import argparse
import os
import subprocess
import sys
import time

from final_project import ROOT
from final_project.eval import common

OUT = common.RESULTS / "generation"
WEIGHT_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]


def settings(cfg):
    sft = common.read_json(ROOT / cfg["generation"]["sft_config"])
    gen = sft["generate"]
    return {"sft_config": cfg["generation"]["sft_config"], "max_new_tokens": gen["max_new_tokens"],
            "repetition_penalty": gen.get("repetition_penalty", 1.0), "batch_size": gen["batch_size"],
            "do_sample": False, "template": "each model's own chat template (apply_chat_template)"}


def up_to_date(key, sha, wanted):
    meta = common.read_json(OUT / "responses" / f"{key}.meta.json")
    return bool(meta) and (OUT / "responses" / f"{key}.jsonl").exists() and meta.get("revision") == sha \
        and meta.get("settings") == wanted


def answer(cfg, key, force=False):
    spec = cfg["models"][key]
    sha = common.resolve_revision(spec["hf_id"], spec.get("revision", "main"))
    wanted = settings(cfg)
    if not force and up_to_date(key, sha, wanted):
        print(f"{key}: answers for {spec['hf_id']}@{sha[:10]} exist, skipping")
        return False
    path = common.snapshot(spec["hf_id"], sha, allow_patterns=WEIGHT_FILES)
    cmd = [sys.executable, "-X", "utf8", "-m", "final_project.sft.generate",
           "--config", wanted["sft_config"], "--only-extra", "--force",
           "--extra", f"{key}={path}", "--set", f"reports_dir={OUT.relative_to(ROOT).as_posix()}"]
    print(f"{key}: answering with {spec['hf_id']}@{sha[:10]}", flush=True)
    start = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHONUTF8": "1"})
    common.write_json(OUT / "responses" / f"{key}.meta.json", {
        "model": key, "hf_id": spec["hf_id"], "revision": sha, "requested_revision": spec.get("revision", "main"),
        "settings": wanted, "seconds": round(time.time() - start, 1),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "device": "cpu" if not _cuda() else "cuda"})
    return True


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def tidy_summary(cfg):
    """generate.py stores the local snapshot path of each model; replace it with id@commit."""
    summary = common.read_json(OUT / "responses.json")
    if not summary:
        return
    for key, entry in summary.get("models", {}).items():
        meta = common.read_json(OUT / "responses" / f"{key}.meta.json")
        if meta:
            entry["model"] = f"{meta['hf_id']}@{meta['revision']}"
    common.write_json(OUT / "responses.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", action="append", help="answer only this model key (repeatable)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = common.load_config()
    common.setup_hf_home(cfg)
    for key in args.only or common.model_keys(cfg):
        if "hf_id" not in cfg["models"][key]:
            print(f"{key}: local model, answers come from the Kaggle run; skipped")
            continue
        answer(cfg, key, args.force)
    tidy_summary(cfg)


if __name__ == "__main__":
    main()
