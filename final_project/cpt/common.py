"""Settings, paths and model loading shared by the CPT scripts.

Importing this module does not import torch or transformers, so the settings,
selection and reporting code can be tested without them.
"""
import copy
import json
import os
from pathlib import Path

from tools.datapaths import ROOT

CONFIG_PATH = ROOT / "final_project" / "configs" / "cpt.json"
METHODS = ("lora", "qlora", "full")


def set_key(cfg, dotted, value):
    """Set cfg["a"]["b"] from "a.b". The key must already exist."""
    *parents, last = dotted.split(".")
    node = cfg
    for key in parents:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"unknown setting {dotted!r}")
        node = node[key]
    if last not in node:
        raise KeyError(f"unknown setting {dotted!r}")
    node[last] = value


def parse_override(item):
    """"a.b=3" -> ("a.b", 3). Values that are not JSON are kept as strings."""
    if "=" not in item:
        raise ValueError(f"expected key=value, got {item!r}")
    key, raw = item.split("=", 1)
    try:
        return key, json.loads(raw)
    except json.JSONDecodeError:
        return key, raw


def load_config(path=None, overrides=()):
    """Read cpt.json and apply "key=value" strings or (key, value) pairs."""
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, value = parse_override(item) if isinstance(item, str) else item
        set_key(cfg, key, value)
    if cfg["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {cfg['method']!r}")
    return cfg


def config_from_args(args):
    return load_config(args.config, args.set or [])


def add_config_args(parser):
    parser.add_argument("--config", help="path to a config file (default: final_project/configs/cpt.json)")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override one setting, for example --set lora.r=16 (repeatable)")


def _resolve(value, env=None):
    path = Path(os.environ[env]) if env and os.environ.get(env) else Path(value)
    return path if path.is_absolute() else ROOT / path


def data_dir(cfg):
    """Adeena's datasets. CPT_DATA_DIR overrides it."""
    return _resolve(cfg["data_dir"], "CPT_DATA_DIR")


def output_dir(cfg):
    """Checkpoints and adapters. Set CPT_OUTPUT_DIR to a Drive folder on Colab."""
    return _resolve(cfg["output_dir"], "CPT_OUTPUT_DIR")


def reports_dir(cfg):
    path = _resolve(cfg["reports_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def report_doc(cfg):
    """The report section that report.py fills in."""
    return _resolve(cfg["report_doc"])


def run_dir(cfg, run_name):
    return output_dir(cfg) / run_name


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def finished_runs(cfg):
    """{run name: summary} for every mix in the config that finished training."""
    runs = {}
    for name in cfg["mixes"]:
        summary = read_json(run_dir(cfg, name) / "summary.json")
        if summary:
            runs[name] = summary
    return runs


def use_single_gpu():
    """The Trainer would split batches across all GPUs (Kaggle gives two), which
    changes the step count and so the compute budget. Call before importing torch."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def precision():
    """"bf16" or "fp16" on a GPU, "fp32" on a CPU.

    torch reports emulated bf16 as supported on a T4, so the compute capability
    is checked instead.
    """
    import torch

    if not torch.cuda.is_available():
        return "fp32"
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


def torch_dtype():
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision()]


def load_tokenizer(name_or_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name_or_path, method="lora", dtype=None, device=None):
    """The model as it is trained or evaluated. "qlora" loads the weights in 4-bit NF4."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = dtype or torch_dtype()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"dtype": dtype}
    if method == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": 0} if device == "cuda" else "cpu"
        return AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    return AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs).to(device)


def model_specs(cfg, runs):
    """What to evaluate: the untouched base model, then one entry per finished run."""
    specs = {"base": {"model": cfg["base_model"], "adapter": None, "method": "lora"}}
    for name, summary in runs.items():
        path = run_dir(cfg, name)
        if summary["method"] == "full":
            specs[name] = {"model": str(path / "model"), "adapter": None, "method": "full"}
        else:
            specs[name] = {"model": cfg["base_model"], "adapter": str(path / "adapter"), "method": summary["method"]}
    return specs


def load_spec(spec, dtype=None, device=None):
    """Load an entry of model_specs, ready for inference."""
    model = load_model(spec["model"], spec["method"], dtype, device)
    if spec["adapter"]:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"])
    return model.eval()


def free_memory():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
