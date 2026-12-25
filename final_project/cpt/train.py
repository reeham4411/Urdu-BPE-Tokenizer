"""Continual pre-training of Qwen2.5-0.5B on one Urdu and English mix.

LoRA (or QLoRA, or full fine-tuning) with transformers, peft and trl. TRL's
SFTTrainer treats a dataset with a "text" column as language modelling: it
appends <|endoftext|> to every document, tokenizes, and packs the documents
into fixed blocks. With "bfd_split" packing the documents in a block get their
own position ids, so one document cannot attend to another.

Every mix is trained for the same number of optimizer steps, computed from
train.train_tokens, so the runs differ only in the share of Urdu.

    python -m final_project.cpt.train --mix ur80_en20
    python -m final_project.cpt.train --mix all
    python -m final_project.cpt.train --mix ur80_en20 --run-name trial --set train.train_tokens=200000

A run that was interrupted (a Colab disconnect) continues from its last
checkpoint when the same command is run again.
"""
import argparse
import json
import platform
import time
from pathlib import Path

from final_project.cpt import common
from final_project.data_prep.common import read_jsonl, write_json

# Settings that must not change between the two halves of a resumed run.
FIXED = ("seed", "base_model", "method", "lora", "packing", "train")


def budget_steps(train):
    """Optimizer steps for the token budget. Equal for every mix."""
    return max(1, train["train_tokens"] // tokens_per_full_step(train))


def tokens_per_full_step(train, block_size=None):
    block_size = block_size or train["block_size"]
    return block_size * train["batch_size"] * train["gradient_accumulation"]


def merge_log(history, tokens_per_step, base_eval):
    """One row per step from the Trainer's log, starting with the base model at step 0."""
    rows = {0: {"step": 0, **base_eval}}
    for entry in history:
        step = entry.get("step")
        if step is None or "train_runtime" in entry:
            continue
        row = rows.setdefault(step, {"step": step})
        for key, value in entry.items():
            if key in ("loss", "learning_rate", "grad_norm") or (key.startswith("eval_") and key.endswith("_loss")):
                row[key] = value
    for step, row in rows.items():
        row["tokens"] = int(step * tokens_per_step)
    return [rows[step] for step in sorted(rows)]


def text_dataset(path, max_tokens=0):
    """The "text" column of a JSONL file, optionally only its first max_tokens tokens."""
    from datasets import Dataset

    texts, total = [], 0
    for row in read_jsonl(path):
        texts.append(row["text"])
        total += row.get("tokens", 0)
        if max_tokens and total >= max_tokens:
            break
    if not texts:
        raise SystemExit(f"{path} is empty")
    return Dataset.from_dict({"text": texts})


def publish_log(cfg, folder):
    """Copy a finished run's summary and loss log into the reports folder.

    The original stays next to the checkpoints (on Drive when training on
    Colab), so the reports can be restored after a disconnect.
    """
    record = common.read_json(folder / "run.json")
    if record:
        target = common.reports_dir(cfg) / "runs"
        target.mkdir(exist_ok=True)
        write_json(target / f"{folder.name}.json", record)


def data_files(cfg, mix):
    base = common.data_dir(cfg)
    files = {
        "train": base / "cpt" / mix / "train.jsonl",
        "mix": base / "cpt" / mix / "val.jsonl",
        "urdu": base / "urdu" / "val.jsonl",
        "english": base / "english" / "val.jsonl",
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit("missing data files:\n  " + "\n  ".join(missing)
                         + "\nRun the data_prep scripts first (docs/final_project/01_data_preparation.md).")
    return files


def check_resume(cfg, folder):
    """Refuse to continue a run whose settings changed."""
    current = {key: cfg[key] for key in FIXED}
    saved = common.read_json(folder / "run_config.json")
    if saved is not None and saved != current:
        changed = [key for key in FIXED if saved.get(key) != current[key]]
        raise SystemExit(f"{folder} was started with different settings ({', '.join(changed)}). "
                         "Use another --run-name, or move that folder away to start again.")
    write_json(folder / "run_config.json", current)


def train_run(cfg, mix, run_name=None):
    import torch
    import transformers
    import trl
    import peft
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    run_name = run_name or mix
    folder = common.run_dir(cfg, run_name)
    folder.mkdir(parents=True, exist_ok=True)
    files = data_files(cfg, mix)
    check_resume(cfg, folder)

    train, method = cfg["train"], cfg["method"]
    block = cfg["packing"]["block_size"]
    steps = budget_steps({**train, "block_size": block})
    precision = common.precision()
    transformers.set_seed(cfg["seed"])

    tokenizer = common.load_tokenizer(cfg["base_model"])
    # Full fine-tuning needs fp32 weights (fp16 gradients cannot be unscaled); the
    # frozen LoRA base can stay in half precision.
    dtype = torch.float32 if method == "full" else common.torch_dtype()
    model = common.load_model(cfg["base_model"], method, dtype)
    peft_config = None
    if method != "full":
        lora = cfg["lora"]
        peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                 use_rslora=lora["use_rslora"], target_modules=lora["target_modules"],
                                 bias="none", task_type="CAUSAL_LM")
        if method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=train["gradient_checkpointing"])

    args = SFTConfig(
        output_dir=str(folder),
        max_steps=steps,
        per_device_train_batch_size=train["batch_size"],
        per_device_eval_batch_size=train["batch_size"],
        gradient_accumulation_steps=train["gradient_accumulation"],
        learning_rate=train["learning_rate"],
        weight_decay=train["weight_decay"],
        warmup_steps=int(steps * train["warmup_fraction"]),
        lr_scheduler_type=train["lr_scheduler"],
        max_grad_norm=train["max_grad_norm"],
        gradient_checkpointing=train["gradient_checkpointing"],
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        use_cpu=precision == "fp32",
        logging_steps=train["logging_steps"],
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=max(1, steps // train["eval_points"]),
        prediction_loss_only=True,
        save_strategy="steps" if train["save_points"] else "no",
        save_steps=max(1, steps // max(train["save_points"], 1)),
        save_total_limit=1,
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataset_text_field="text",
        max_length=block,
        packing=True,
        packing_strategy=cfg["packing"]["strategy"],
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=text_dataset(files["train"]),
        eval_dataset={
            "mix": text_dataset(files["mix"]),
            "urdu": text_dataset(files["urdu"], train["monitor_tokens"]),
            "english": text_dataset(files["english"], train["monitor_tokens"]),
        },
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    lengths = [len(ids) for ids in trainer.train_dataset["input_ids"]]
    per_step = sum(lengths) / len(lengths) * train["batch_size"] * train["gradient_accumulation"]
    needed = steps * train["batch_size"] * train["gradient_accumulation"]
    if needed > len(lengths):
        print(f"warning: the budget needs {needed:,} blocks but {mix} has {len(lengths):,}, "
              "so part of the data is repeated")
    print(f"{run_name}: {steps:,} steps, about {int(steps * per_step):,} tokens, "
          f"{len(lengths):,} packed blocks, {method}, {precision}")

    checkpoint = get_last_checkpoint(str(folder))
    base_eval = common.read_json(folder / "base_eval.json")
    if base_eval is None:
        if checkpoint:
            raise SystemExit(f"{folder} has a checkpoint but no base_eval.json")
        # LoRA starts at zero, so this is the loss of the untouched base model.
        base_eval = {k: v for k, v in trainer.evaluate().items() if k.endswith("_loss")}
        write_json(folder / "base_eval.json", base_eval)

    if checkpoint:
        print(f"resuming from {checkpoint}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    start_step = int(Path(checkpoint).name.split("-")[-1]) if checkpoint else 0
    trainer.train(resume_from_checkpoint=checkpoint)
    seconds = time.time() - start

    trainer.save_model(str(folder / ("model" if method == "full" else "adapter")))
    log = merge_log(trainer.state.log_history, per_step, base_eval)
    final_eval = {k: v for k, v in log[-1].items() if k.startswith("eval_")}
    manifest = common.read_json(common.data_dir(cfg) / "cpt" / mix / "manifest.json", {})
    summary = {
        "run_name": run_name,
        "mix": mix,
        "method": method,
        "base_model": cfg["base_model"],
        "lora": cfg["lora"] if method != "full" else None,
        "packing": cfg["packing"],
        "train": train,
        "seed": cfg["seed"],
        "steps": steps,
        "tokens_per_step": round(per_step, 1),
        "tokens_trained": int(steps * per_step),
        "packed_blocks": len(lengths),
        "urdu_share": (manifest.get("train") or {}).get("urdu_share", manifest.get("urdu_ratio")),
        "base_eval": base_eval,
        "final_eval": final_eval,
        "precision": precision,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "resumed_from_step": start_step,
        "seconds_this_session": round(seconds, 1),
        "tokens_per_second": round((steps - start_step) * per_step / max(seconds, 1e-9), 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "trl": trl.__version__},
    }
    write_json(folder / "run.json", {"summary": summary, "log": log})
    publish_log(cfg, folder)
    # Written last: its presence marks the run as finished.
    write_json(folder / "summary.json", summary)
    del trainer, model
    common.free_memory()
    return summary


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mix", required=True, help='a mix name such as ur80_en20, or "all"')
    parser.add_argument("--run-name", help="output folder name (default: the mix name)")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    if args.mix == "all" and args.run_name:
        raise SystemExit("--run-name cannot be used with --mix all")
    for mix in cfg["mixes"] if args.mix == "all" else [args.mix]:
        folder = common.run_dir(cfg, args.run_name or mix)
        if (folder / "summary.json").exists():
            check_resume(cfg, folder)
            publish_log(cfg, folder)
            print(f"{folder.name}: already finished, skipping")
            continue
        summary = train_run(cfg, mix, args.run_name)
        print(json.dumps({k: summary[k] for k in ("run_name", "steps", "tokens_trained", "base_eval",
                                                  "final_eval", "tokens_per_second")}, indent=2))


if __name__ == "__main__":
    main()
