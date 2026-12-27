"""Settings, paths and model choice shared by the SFT scripts.

Model loading and precision come from the CPT stage (cpt/common.py), so both
stages load and train the model the same way. torch and transformers are
imported inside functions, so settings can be tested without them.
"""
import copy
import json
import os
from pathlib import Path

from final_project import ROOT
from final_project.cpt import common as cpt_common
from final_project.cpt.common import (  # noqa: F401  (re-exported for the SFT scripts)
    METHODS, free_memory, load_model, load_tokenizer, parse_override, precision, set_key, torch_dtype,
    use_single_gpu,
)
from final_project.data_prep.common import read_json  # noqa: F401

CONFIG_PATH = ROOT / "final_project" / "configs" / "sft.json"
KINDS = ("cpt", "base")
LABELS = {"sft_cpt": "CPT then SFT (run A)", "sft_base": "SFT only (run B)"}
# Qwen2.5 ends every chat turn with this token. The trained models stop on it.
END_OF_TURN = "<|im_end|>"
MERGED = "merged"


def load_config(path=None, overrides=()):
    """Read sft.json and apply "key=value" strings or (key, value) pairs."""
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        cfg = copy.deepcopy(json.load(fh))
    for item in overrides:
        key, value = parse_override(item) if isinstance(item, str) else item
        set_key(cfg, key, value)
    if cfg["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {cfg['method']!r}")
    for run, kind in cfg["runs"].items():
        if kind not in KINDS:
            raise ValueError(f"run {run!r} must start from one of {KINDS}, got {kind!r}")
    return cfg


def config_from_args(args):
    return load_config(args.config, args.set or [])


def add_config_args(parser):
    parser.add_argument("--config", help="path to a config file (default: final_project/configs/sft.json)")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override one setting, for example --set train.epochs=1 (repeatable)")


def _resolve(value, env=None):
    path = Path(os.environ[env]) if env and os.environ.get(env) else Path(value)
    return path if path.is_absolute() else ROOT / path


def data_dir(cfg):
    """The datasets from data preparation. SFT_DATA_DIR overrides the config."""
    return _resolve(cfg["data_dir"], "SFT_DATA_DIR")


def output_dir(cfg):
    """Checkpoints, adapters and merged models. Set SFT_OUTPUT_DIR to a Drive folder on Colab."""
    return _resolve(cfg["output_dir"], "SFT_OUTPUT_DIR")


def reports_dir(cfg):
    path = _resolve(cfg["reports_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def report_doc(cfg):
    return _resolve(cfg["report_doc"])


def run_dir(cfg, run):
    return output_dir(cfg) / run


def cpt_model(cfg):
    """The best CPT checkpoint: a local folder or a Hub id, or None if it does not exist yet.

    Without a setting this is best_merged in the CPT output folder, which follows
    CPT_OUTPUT_DIR the same way the CPT scripts do.
    """
    value = os.environ.get("SFT_CPT_MODEL") or cfg["cpt_model"]
    if value:
        local = _resolve(value)
        return str(local) if local.exists() else value
    from final_project.cpt.select_best import MERGED as CPT_MERGED

    default = cpt_common.output_dir(cpt_common.load_config()) / CPT_MERGED
    return str(default) if (default / "config.json").exists() else None


def start_model(cfg, run):
    """The model a run fine-tunes: the base model for run B, the CPT checkpoint for run A."""
    if cfg["runs"][run] == "base":
        return cfg["base_model"]
    model = cpt_model(cfg)
    if model is None:
        raise SystemExit(
            "run A needs the best CPT checkpoint, which is not there yet.\n"
            "Finish stage 2 (python -m final_project.cpt.run_all), or point to the checkpoint with\n"
            "  --set cpt_model=<folder or Hub id>   or the SFT_CPT_MODEL environment variable.\n"
            "Run B does not need it: python -m final_project.sft.train --run sft_base")
    return model


def finished_runs(cfg):
    """{run name: summary} for every run in the config that finished training."""
    runs = {}
    for name in cfg["runs"]:
        summary = read_json(run_dir(cfg, name) / "summary.json")
        if summary:
            runs[name] = summary
    return runs


def merged_path(cfg, run):
    return run_dir(cfg, run) / MERGED


def end_of_turn_ids(tokenizer):
    """Generation stops at the end of the assistant turn, or at the end of text."""
    ids = [tokenizer.convert_tokens_to_ids(END_OF_TURN), tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    return [i for i in dict.fromkeys(ids) if i is not None and i != tokenizer.unk_token_id]
