"""Short runs that compare training settings before the real ones.

Every variant in config "pilot.variants" is trained on the same mix with the
same small token budget and compared on validation perplexity only, so the
held-out sets play no part in choosing the settings. The variants cover the
LoRA rank, the learning rate, QLoRA and full fine-tuning.

    python -m final_project.cpt.pilot
    python -m final_project.cpt.pilot --only lora_r8 lora_r64

The learning rate schedule is squeezed into the short budget, so read the table
as a comparison between variants, not as the loss a full run will reach.
"""
import argparse

from final_project.cpt import common, perplexity, train
from final_project.data_prep.common import write_json


def variant_config(base_args, pilot, overrides):
    cfg = common.config_from_args(base_args)
    for key, value in overrides.items():
        common.set_key(cfg, key, value)
    cfg["train"]["train_tokens"] = pilot["train_tokens"]
    cfg["train"]["eval_points"] = 2
    # Pilot runs are short, and a full fine-tuning checkpoint would take several GB.
    cfg["train"]["save_points"] = 0
    cfg["train"]["monitor_tokens"] = min(cfg["train"]["monitor_tokens"], 20000)
    cfg["output_dir"] = str(common.output_dir(cfg) / "pilot")
    # The pilot keeps its logs apart so they do not appear among the real runs.
    cfg["reports_dir"] = str(common.reports_dir(cfg) / "pilot_runs")
    return cfg


def missing_requirement(cfg):
    if cfg["method"] != "qlora":
        return None
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        return "bitsandbytes not installed"
    return None if common.precision() != "fp32" else "QLoRA needs a GPU"


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", help="run only these variants")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)
    pilot = cfg["pilot"]
    unknown = set(args.only or []) - set(pilot["variants"])
    if unknown:
        raise SystemExit(f"unknown variants {sorted(unknown)}, the config has {sorted(pilot['variants'])}")

    reports = common.reports_dir(cfg)
    result = common.read_json(reports / "pilot.json", {})
    if result.get("mix") != pilot["mix"] or result.get("train_tokens") != pilot["train_tokens"]:
        result = {"mix": pilot["mix"], "train_tokens": pilot["train_tokens"], "variants": {}}

    for name, overrides in pilot["variants"].items():
        if args.only and name not in args.only:
            continue
        variant = variant_config(args, pilot, overrides)
        # common.output_dir prefers CPT_OUTPUT_DIR, so the run name carries the prefix too.
        run_name = f"pilot-{name}"
        reason = missing_requirement(variant)
        if reason:
            print(f"{name}: skipped, {reason}")
            result["variants"][name] = {"skipped": reason}
            continue
        summary = common.read_json(common.run_dir(variant, run_name) / "summary.json")
        if summary is None:
            summary = train.train_run(variant, pilot["mix"], run_name)
        specs = common.model_specs(variant, {run_name: summary})
        del specs["base"]
        scores = perplexity.evaluate(variant, specs, ("val_urdu", "val_english"))
        sets = scores["models"][run_name]["sets"]
        result["variants"][name] = {
            "urdu": sets["val_urdu"]["ppl"],
            "english": sets["val_english"]["ppl"],
            "hours": round(summary["seconds_this_session"] / 3600, 3),
            "overrides": overrides,
        }
        write_json(reports / "pilot.json", result)

    write_json(reports / "pilot.json", result)
    for name, v in result["variants"].items():
        print(name, v.get("skipped") or f"Urdu {v['urdu']:.3f}, English {v['english']:.3f}")


if __name__ == "__main__":
    main()
