"""Upload the CPT adapters and the merged best checkpoint to the Hugging Face Hub.

Log in first (`hf auth login`, or set HF_TOKEN). Repositories are private
unless --public is given. --dry-run writes the model cards and lists what
would be uploaded, without contacting the Hub.

    python -m final_project.cpt.push_to_hub --dry-run
    python -m final_project.cpt.push_to_hub
"""
import argparse

from final_project.cpt import common
from final_project.cpt.select_best import MERGED
from final_project.data_prep.common import write_json

# Optimizer states and pickled arguments stay on disk.
IGNORE = ["checkpoint-*", "training_args.bin", "*.pt", "*.pth", "run_config.json", "base_eval.json"]


def repo_names(cfg, namespace, runs, best):
    prefix = f"{namespace}/{cfg['hub']['repo_prefix']}-cpt"
    names = {run: f"{prefix}-{run.replace('_', '-')}" for run in runs}
    if best:
        names[MERGED] = prefix
    return names


def model_card(cfg, repo, run, summary, perplexity, merged):
    """The README of one repository. Numbers are copied from the measured files."""
    base = cfg["base_model"]
    lines = ["---", f"license: {cfg['hub']['license']}", f"base_model: {base}",
             "language:", "- ur", "- en", "pipeline_tag: text-generation",
             f"library_name: {'transformers' if merged or summary['method'] == 'full' else 'peft'}",
             "---", "", f"# {repo.split('/')[-1]}", "",
             f"`{base}` continually pre-trained on Urdu and English text (CS 417 semester project). "
             "This is a base language model: it continues text and has not been instruction tuned.", ""]
    if merged:
        lines += [f"This is the best of the CPT runs (`{run}`) with its adapter merged into the base model.", ""]
    if merged or summary["method"] == "full":
        lines += ["```python", "from transformers import AutoModelForCausalLM, AutoTokenizer",
                  f'model = AutoModelForCausalLM.from_pretrained("{repo}")',
                  f'tokenizer = AutoTokenizer.from_pretrained("{repo}")', "```"]
    else:
        lines += ["```python", "from peft import PeftModel",
                  "from transformers import AutoModelForCausalLM, AutoTokenizer",
                  f'model = AutoModelForCausalLM.from_pretrained("{base}")',
                  f'model = PeftModel.from_pretrained(model, "{repo}")',
                  f'tokenizer = AutoTokenizer.from_pretrained("{base}")', "```"]

    share = summary.get("urdu_share")
    lines += ["", "## Training", "",
              f"* Mix: `{summary['mix']}`" + (f" ({share:.1%} Urdu tokens)" if share is not None else ""),
              f"* Method: {summary['method']}"
              + (f", rank {summary['lora']['r']}, alpha {summary['lora']['alpha']}" if summary.get("lora") else ""),
              f"* {summary['tokens_trained']:,} tokens in {summary['steps']:,} steps, "
              f"learning rate {summary['train']['learning_rate']}, {summary['packing']['strategy']} packing of "
              f"{summary['packing']['block_size']} tokens, seed {summary['seed']}"]

    entry = (perplexity or {}).get("models", {}).get(run)
    if entry:
        lines += ["", "## Held-out perplexity (lower is better)", "",
                  "| Model | Urdu | English |", "|---|---|---|"]
        for name, label in (("base", base), (run, "this model")):
            sets = perplexity["models"][name]["sets"]
            lines.append(f"| {label} | {sets['heldout_urdu']['ppl']:.3f} | {sets['heldout_english']['ppl']:.3f} |")

    lines += ["", "## Data and licence", "",
              "* Urdu: UFAL UrMonoCorp (CC BY-NC-SA 3.0), Urdu Wikipedia (CC BY-SA 4.0), Urdu Wikisource",
              "* English: HuggingFaceFW/fineweb-edu (ODC-By 1.0)",
              "",
              "The UFAL licence is non commercial and share alike, so this model is released for non commercial use. "
              "The base model is under the Apache 2.0 licence.", "",
              "## Limits", "",
              "A 0.5B model: it states false things with confidence and can switch language mid text. "
              "Do not rely on it for facts."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--namespace", help="Hub user or organisation (default: the logged in user)")
    parser.add_argument("--public", action="store_true", help="create public repositories")
    parser.add_argument("--dry-run", action="store_true", help="prepare the model cards but upload nothing")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    runs = common.finished_runs(cfg)
    if not runs:
        raise SystemExit("no finished run to upload")
    reports = common.reports_dir(cfg)
    perplexity = common.read_json(reports / "perplexity.json")
    best = common.read_json(reports / "best.json")
    merged_dir = common.output_dir(cfg) / MERGED
    if best and not merged_dir.exists():
        best = None
        print("best_merged is missing, uploading the adapters only")

    api = None
    namespace = args.namespace
    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi()
        namespace = namespace or api.whoami()["name"]
    namespace = namespace or "YOUR-USERNAME"

    repos = repo_names(cfg, namespace, runs, best)
    uploaded = {}
    for name, repo in repos.items():
        merged = name == MERGED
        run = best["best"] if merged else name
        folder = merged_dir if merged else common.run_dir(cfg, run) / (
            "model" if runs[run]["method"] == "full" else "adapter")
        (folder / "README.md").write_text(model_card(cfg, repo, run, runs[run], perplexity, merged),
                                          encoding="utf-8", newline="\n")
        if args.dry_run:
            files = sorted(p.name for p in folder.iterdir() if p.is_file())
            print(f"would upload {folder} to {repo}: {', '.join(files)}")
            continue
        api.create_repo(repo, private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), ignore_patterns=IGNORE,
                          commit_message="Upload CPT checkpoint")
        uploaded[name] = f"https://huggingface.co/{repo}"
        print(f"uploaded {uploaded[name]}")

    if uploaded:
        write_json(reports / "hub.json", {"public": args.public, "repos": uploaded})


if __name__ == "__main__":
    main()
