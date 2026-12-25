"""Run all of stage 2 in order. Finished training runs are skipped.

    python -m final_project.cpt.run_all --trial --pilot    # a short check first
    python -m final_project.cpt.run_all --pilot            # the real runs
    python -m final_project.cpt.run_all

--trial uses a small budget and its own folder (cpt_trial, next to the normal
output folder), so it cannot overwrite real results. Run it first on a new
machine. Uploading to the Hub is a separate step (final_project.cpt.push_to_hub).
"""
import argparse
import json
import os
import subprocess
import sys

from final_project.cpt import common, report
from tools.datapaths import ROOT

TRIAL = {
    "train.train_tokens": 200_000,
    "train.eval_points": 2,
    "train.monitor_tokens": 20_000,
    "eval.max_docs": 20,
    "pilot.train_tokens": 100_000,
}


def trial_setup(cfg):
    """The environment and --set arguments of a trial run."""
    root = common.output_dir(cfg).parent / "cpt_trial"
    root.mkdir(parents=True, exist_ok=True)
    document = root / "report.md"
    document.write_text(f"# Trial run, not a result\n\n{report.START}\n{report.END}\n", encoding="utf-8")
    settings = {**TRIAL, "reports_dir": str(root / "reports"), "report_doc": str(document)}
    # CPT_OUTPUT_DIR takes precedence over the config, so it is replaced too.
    env = {**os.environ, "CPT_OUTPUT_DIR": str(root / "runs")}
    return env, [x for key, value in settings.items() for x in ("--set", f"{key}={json.dumps(value)}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pilot", action="store_true", help="run the settings comparison first")
    parser.add_argument("--trial", action="store_true", help="a short end to end check in a separate folder")
    common.add_config_args(parser)
    args = parser.parse_args()

    env, trial = trial_setup(common.config_from_args(args)) if args.trial else (None, [])
    # The settings given on the command line come last, so they win over the trial ones.
    passed = (["--config", args.config] if args.config else []) + trial
    passed += [x for item in args.set or [] for x in ("--set", item)]
    steps = [("pilot", [])] if args.pilot else []
    steps += [("train", ["--mix", "all"]), ("perplexity", []), ("select_best", []), ("probe", []),
              ("plots", []), ("report", [])]
    for module, extra in steps:
        print(f"\n=== {module}", flush=True)
        # A new process for each step, so that GPU memory is released in between.
        subprocess.run([sys.executable, "-X", "utf8", "-m", f"final_project.cpt.{module}", *extra, *passed],
                       cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
