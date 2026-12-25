"""Choose the best CPT checkpoint and prepare it for fine-tuning.

The choice uses validation perplexity only (stats.select_best), with the
tolerance fixed in the config before any run. The chosen adapter is merged
into the base model, so fine-tuning can load it like any other model:

    AutoModelForCausalLM.from_pretrained("data/final_project/cpt_runs/best_merged")

    python -m final_project.cpt.select_best
"""
import argparse
import shutil

from final_project.cpt import common, stats
from final_project.data_prep.common import write_json

MERGED = "best_merged"


def validation_ppl(perplexity):
    return {name: {"urdu": entry["sets"]["val_urdu"]["ppl"], "english": entry["sets"]["val_english"]["ppl"]}
            for name, entry in perplexity["models"].items()}


def merge(cfg, summary, target):
    """Write the run as a plain transformers model, with its tokenizer."""
    import torch

    source = common.run_dir(cfg, summary["run_name"])
    if summary["method"] == "full":
        shutil.copytree(source / "model", target, dirs_exist_ok=True)
        return
    from peft import PeftModel
    from transformers import AutoConfig

    # A QLoRA adapter is merged into the unquantised base model.
    base = common.load_model(cfg["base_model"], dtype=torch.float32, device="cpu")
    model = PeftModel.from_pretrained(base, str(source / "adapter")).merge_and_unload()
    # Saved in the precision the base model is published in, so it loads like the base.
    dtype = AutoConfig.from_pretrained(cfg["base_model"]).dtype or torch.float32
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    model.to(dtype).save_pretrained(str(target))
    common.load_tokenizer(cfg["base_model"]).save_pretrained(str(target))


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-merge", action="store_true", help="only record the choice")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    reports = common.reports_dir(cfg)
    perplexity = common.read_json(reports / "perplexity.json")
    if not perplexity:
        raise SystemExit("run final_project.cpt.perplexity first")
    runs = common.finished_runs(cfg)
    scored = validation_ppl(perplexity)
    missing = [name for name in runs if name not in scored]
    if missing:
        raise SystemExit(f"no perplexity yet for {missing}, run final_project.cpt.perplexity again")
    unfinished = [mix for mix in cfg["mixes"] if mix not in runs]
    if unfinished:
        print(f"warning: choosing without the unfinished runs {unfinished}")
    scored = {name: values for name, values in scored.items() if name == "base" or name in runs}

    tolerance = cfg["selection"]["max_english_ppl_increase"]
    choice = stats.select_best(scored, tolerance)
    best = choice["best"]
    result = {**choice, "max_english_ppl_increase": tolerance, "validation_ppl": scored,
              "candidates_missing": unfinished, "method": runs[best]["method"]}
    if not args.no_merge:
        target = common.output_dir(cfg) / MERGED
        merge(cfg, runs[best], target)
        result["merged_model"] = f"{cfg['output_dir']}/{MERGED}"
    write_json(reports / "best.json", result)
    print(f"best checkpoint: {best} ({choice['rule']})")


if __name__ == "__main__":
    main()
