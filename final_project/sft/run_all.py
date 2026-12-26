"""Run all of stage 3 in order: train, answer the evaluation prompts, figures, report.

    python -m final_project.sft.run_all --trial    # a short check first
    python -m final_project.sft.run_all            # both runs
    python -m final_project.sft.run_all --run sft_base   # run B only, before the CPT checkpoint exists

Finished training runs and existing answers are skipped. --trial uses a small
budget and its own sft_trial folder, so it cannot overwrite real results; if the
CPT checkpoint does not exist yet, the trial starts run A from the base model.
Uploading to the Hub is a separate step (push_to_hub).
"""
import argparse
import json
import os
import subprocess
import sys

from final_project import ROOT
from final_project.sft import common, report

TRIAL = {
    "train.max_examples": 400,
    "train.epochs": 1,
    "train.eval_points": 2,
    "train.save_points": 2,
    "train.logging_steps": 1,
    "generate.max_new_tokens": 48,
    "generate.max_prompts": 6,
}


def trial_setup(cfg):
    """The environment and --set arguments of a trial run."""
    root = common.output_dir(cfg).parent / "sft_trial"
    root.mkdir(parents=True, exist_ok=True)
    document = root / "report.md"
    document.write_text(f"# Trial run, not a result\n\n{report.START}\n{report.END}\n", encoding="utf-8")
    settings = {**TRIAL, "reports_dir": str(root / "reports"), "report_doc": str(document)}
    if common.cpt_model(cfg) is None:
        print("trial: no CPT checkpoint yet, run A starts from the base model")
        settings["cpt_model"] = cfg["base_model"]
    # SFT_OUTPUT_DIR takes precedence over the config, so it is replaced too.
    env = {**os.environ, "SFT_OUTPUT_DIR": str(root / "runs")}
    return env, [x for key, value in settings.items() for x in ("--set", f"{key}={json.dumps(value)}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trial", action="store_true", help="a short end to end check in a separate folder")
    parser.add_argument("--run", default="all", help='train only this run: sft_cpt, sft_base or "all"')
    common.add_config_args(parser)
    args = parser.parse_args()

    env, trial = trial_setup(common.config_from_args(args)) if args.trial else (None, [])
    passed = (["--config", args.config] if args.config else []) + trial
    passed += [x for item in args.set or [] for x in ("--set", item)]
    for module, extra in (("train", ["--run", args.run]), ("generate", []), ("plots", []), ("report", [])):
        print(f"\n=== {module}", flush=True)
        # A new process for each step, so that GPU memory is released in between.
        subprocess.run([sys.executable, "-X", "utf8", "-m", f"final_project.sft.{module}", *extra, *passed],
                       cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
