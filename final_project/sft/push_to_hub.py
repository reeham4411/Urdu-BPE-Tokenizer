"""Upload both fine-tuned models to the Hugging Face Hub, with their loss logs.

    python -m final_project.sft.push_to_hub --dry-run
    python -m final_project.sft.push_to_hub

Log in first (hf auth login, or set HF_TOKEN). Each repository holds the merged
model, its tokenizer, a model card, the training log (training_log.json) and the
loss figure. Repositories are private unless --public is given. --dry-run writes
the model cards and uploads nothing.
"""
import argparse
import shutil

from final_project.data_prep.common import write_json
from final_project.sft import common

SUFFIX = {"sft_cpt": "sft", "sft_base": "sft-no-cpt"}


def repo_names(cfg, namespace, runs):
    prefix = f"{namespace}/{cfg['hub']['repo_prefix']}"
    return {run: f"{prefix}-{SUFFIX.get(run, run.replace('_', '-'))}" for run in runs}


def model_card(cfg, repo, run, summary, responses):
    lines = ["---", f"license: {cfg['hub']['license']}", f"base_model: {cfg['base_model']}",
             "language:", "- ur", "- en", "pipeline_tag: text-generation", "library_name: transformers",
             "tags:", "- chatml", "- urdu", "---", "", f"# {repo.split('/')[-1]}", ""]
    if summary["start"] == "cpt":
        lines += [f"`{cfg['base_model']}` continually pre-trained on Urdu and English text, then instruction tuned "
                  "on Urdu and English instructions (CS 417 semester project). It answers in Urdu when asked in "
                  "Urdu and in English when asked in English.", ""]
    else:
        lines += [f"`{cfg['base_model']}` instruction tuned on Urdu and English instructions, without continual "
                  "pre-training (CS 417 semester project). It is the comparison model for the question whether "
                  "continual pre-training before fine-tuning helps.", ""]
    lines += ["```python", "from transformers import AutoModelForCausalLM, AutoTokenizer",
              f'model = AutoModelForCausalLM.from_pretrained("{repo}")',
              f'tokenizer = AutoTokenizer.from_pretrained("{repo}")',
              'messages = [{"role": "user", "content": "پاکستان کا دارالحکومت کون سا شہر ہے؟"}]',
              "inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors=\"pt\", "
              "return_dict=True)",
              "output = model.generate(**inputs, max_new_tokens=256)",
              'print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))', "```",
              "", "## Training", "",
              f"* Starting model: `{summary['start_model']}`",
              f"* Method: {summary['method']}"
              + (f", rank {summary['lora']['r']}, alpha {summary['lora']['alpha']}, merged into the model"
                 if summary.get("lora") else ""),
              f"* {summary['data']['train']['examples']:,} conversations in ChatML, loss on the replies only, "
              f"{summary['train']['epochs']} epochs, {summary['steps']:,} steps, learning rate "
              f"{summary['train']['learning_rate']}, seed {summary['seed']}",
              f"* Validation loss on the replies: {summary['base_eval']['eval_loss']:.3f} before, "
              f"{summary['final_eval']['eval_loss']:.3f} after",
              "* `training_log.json` has the loss at every logged step, `loss_curves.png` the curves"]
    entry = (responses or {}).get("models", {}).get(run)
    if entry:
        s = entry["summary"]["all"]
        lines += ["", "## On our 60 evaluation prompts", "",
                  f"Replied in the expected language: {s['right_language']:.0%}. "
                  f"Stopped by itself: {s['stopped']:.0%} (greedy decoding)."]
    lines += ["", "## Data and licence", "",
              "* Urdu instructions: large-traversaal/urdu-instruct (CC BY-SA 4.0), CohereLabs/aya_dataset (Apache 2.0)",
              "* English instructions: databricks/databricks-dolly-15k (CC BY-SA 3.0), yahma/alpaca-cleaned (CC BY 4.0)"]
    if summary["start"] == "cpt":
        lines += ["* Continual pre-training: UFAL UrMonoCorp (CC BY-NC-SA 3.0), Urdu Wikipedia, Urdu Wikisource, "
                  "FineWeb-Edu (ODC-By 1.0)"]
    lines += ["", f"Released under {cfg['hub']['license']} for non commercial use. The base model is under the "
              "Apache 2.0 licence.", "", "## Limits", "",
              "A 0.5B model: it states false things with confidence, can switch language mid answer and refuses "
              "some harmless Urdu requests (the Urdu training data has many refusals). Do not rely on it for facts."]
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
    responses = common.read_json(reports / "responses.json")

    api, namespace = None, args.namespace
    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi()
        namespace = namespace or api.whoami()["name"]
    namespace = namespace or "YOUR-USERNAME"

    uploaded = {}
    for run, repo in repo_names(cfg, namespace, runs).items():
        folder = common.merged_path(cfg, run)
        if not (folder / "config.json").exists():
            print(f"{run}: no merged model in {folder}, skipping")
            continue
        (folder / "README.md").write_text(model_card(cfg, repo, run, runs[run], responses), encoding="utf-8",
                                          newline="\n")
        log = reports / "runs" / f"{run}.json"
        if log.exists():
            shutil.copyfile(log, folder / "training_log.json")
        if (reports / "loss_curves.png").exists():
            shutil.copyfile(reports / "loss_curves.png", folder / "loss_curves.png")
        if args.dry_run:
            print(f"would upload {folder} to {repo}: {', '.join(sorted(p.name for p in folder.iterdir()))}")
            continue
        api.create_repo(repo, private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message="Upload SFT model")
        uploaded[run] = f"https://huggingface.co/{repo}"
        print(f"uploaded {uploaded[run]}")

    if uploaded:
        previous = common.read_json(reports / "hub.json", {"repos": {}})
        write_json(reports / "hub.json", {"public": args.public, "repos": {**previous["repos"], **uploaded}})


if __name__ == "__main__":
    main()
