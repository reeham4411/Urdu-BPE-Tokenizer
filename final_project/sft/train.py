"""Supervised fine-tuning of the CPT checkpoint (run A) and of the base model (run B).

    python -m final_project.sft.train --run sft_base
    python -m final_project.sft.train --run all
    python -m final_project.sft.train --run sft_cpt --set cpt_model=user/qwen2.5-0.5b-urdu-cpt

Both runs use the same data, settings and number of steps, so research question 2
compares only the starting point. Examples are rendered in ChatML with the Qwen
chat template, and the loss is computed on the assistant replies only: TRL swaps
in a copy of the template that marks the assistant turns, and the closing
<|im_end|> is part of the reply, so the model learns to stop.

An interrupted run resumes from its last checkpoint when the same command is
run again. A finished run is skipped.
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

from final_project.cpt.train import merge_log
from final_project.data_prep.common import read_jsonl, write_json
from final_project.sft import common

# Settings that must not change between the two halves of a resumed run.
FIXED = ("seed", "method", "lora", "train")


def render_lengths(tokenizer, conversations):
    """Length in tokens of every conversation as the model sees it, system message included."""
    texts = tokenizer.apply_chat_template(conversations, tokenize=False)
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def load_examples(path, tokenizer, max_length, max_examples=0):
    """The conversations of a split, without those longer than max_length.

    Long examples are dropped rather than cut: a cut reply loses its <|im_end|>,
    which would teach the model not to stop.
    """
    conversations = []
    for row in read_jsonl(path):
        conversations.append(row["messages"])
        if max_examples and len(conversations) >= max_examples:
            break
    if not conversations:
        raise SystemExit(f"{path} is empty")
    lengths = []
    for start in range(0, len(conversations), 512):
        lengths += render_lengths(tokenizer, conversations[start:start + 512])
    kept = [c for c, n in zip(conversations, lengths) if n <= max_length]
    stats = {"examples": len(kept), "dropped_too_long": len(conversations) - len(kept),
             "tokens": sum(n for n in lengths if n <= max_length)}
    return kept, stats


def data_files(cfg):
    folder = common.data_dir(cfg) / "sft"
    files = {"train": folder / "train.jsonl", "val": folder / "val.jsonl"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit("missing data files:\n  " + "\n  ".join(missing)
                         + "\nRun python -m final_project.data_prep.build_sft first "
                           "(final_project/docs/01_data_preparation.md).")
    return files


def run_settings(cfg, start):
    return {**{key: cfg[key] for key in FIXED}, "start_model": start}


def check_resume(cfg, folder, start):
    """Refuse to continue a run whose settings or starting model changed."""
    current = run_settings(cfg, start)
    saved = common.read_json(folder / "run_config.json")
    if saved is not None and saved != current:
        changed = [key for key in current if saved.get(key) != current[key]]
        raise SystemExit(f"{folder} was started with different settings ({', '.join(changed)}). "
                         "Use another folder (SFT_OUTPUT_DIR), or move that folder away to start again.")
    write_json(folder / "run_config.json", current)


def chat_token_norms(model, tokenizer):
    """Embedding size of the ChatML tokens relative to the median token.

    The embeddings stay frozen, so a token the base model never trained (a norm
    near zero) could not be learned here. Qwen2.5 trains them; this records it.
    """
    import torch

    weight = model.get_input_embeddings().weight.detach().float()
    norms = weight.norm(dim=1)
    median = norms.median().item() or 1.0
    out = {}
    for token in ("<|im_start|>", common.END_OF_TURN):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id < len(norms):
            out[token] = round(norms[token_id].item() / median, 3)
    low = [t for t, v in out.items() if v < 0.1]
    if low:
        print(f"warning: {low} look untrained in the starting model; consider lora.modules_to_save")
    del weight, norms
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out


def save_merged(cfg, run, method, start, tokenizer):
    """The run as a plain transformers model that stops at <|im_end|>, with its tokenizer."""
    import torch
    from transformers import AutoConfig

    folder = common.run_dir(cfg, run)
    target = common.merged_path(cfg, run)
    if method == "full":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(folder / "model"), dtype=torch.float32)
    else:
        from peft import PeftModel

        # A QLoRA adapter is merged into the unquantised starting model.
        base = common.load_model(start, dtype=torch.float32, device="cpu")
        model = PeftModel.from_pretrained(base, str(folder / "adapter")).merge_and_unload()
    dtype = AutoConfig.from_pretrained(start).dtype or torch.float32
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    stop = common.end_of_turn_ids(tokenizer)
    model.config.eos_token_id = stop[0]
    model.generation_config.eos_token_id = stop
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.to(dtype).save_pretrained(str(target))
    tokenizer.save_pretrained(str(target))
    del model
    common.free_memory()
    return target


def publish_log(cfg, folder):
    """Copy a finished run's summary and loss log into the reports folder."""
    record = common.read_json(folder / "run.json")
    if record:
        target = common.reports_dir(cfg) / "runs"
        target.mkdir(exist_ok=True)
        write_json(target / f"{folder.name}.json", record)


def train_run(cfg, run):
    import torch
    import transformers
    import trl
    import peft
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    folder = common.run_dir(cfg, run)
    folder.mkdir(parents=True, exist_ok=True)
    start = common.start_model(cfg, run)
    files = data_files(cfg)
    check_resume(cfg, folder, start)

    train, method = cfg["train"], cfg["method"]
    precision = common.precision()
    transformers.set_seed(cfg["seed"])

    tokenizer = common.load_tokenizer(start)
    train_rows, train_stats = load_examples(files["train"], tokenizer, train["max_length"], train["max_examples"])
    val_rows, val_stats = load_examples(files["val"], tokenizer, train["max_length"],
                                        max(train["max_examples"] // 10, 1) if train["max_examples"] else 0)

    dtype = torch.float32 if method == "full" else common.torch_dtype()
    model = common.load_model(start, method, dtype)
    chat_tokens = chat_token_norms(model, tokenizer)
    peft_config = None
    if method != "full":
        lora = cfg["lora"]
        peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                 use_rslora=lora["use_rslora"], target_modules=lora["target_modules"],
                                 bias="none", task_type="CAUSAL_LM")
        if method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=train["gradient_checkpointing"])

    # The step counts are set below, once the prepared data shows how many there are.
    args = SFTConfig(
        output_dir=str(folder),
        max_steps=1,
        per_device_train_batch_size=train["batch_size"],
        per_device_eval_batch_size=train["batch_size"],
        gradient_accumulation_steps=train["gradient_accumulation"],
        learning_rate=train["learning_rate"],
        weight_decay=train["weight_decay"],
        warmup_steps=0,
        lr_scheduler_type=train["lr_scheduler"],
        max_grad_norm=train["max_grad_norm"],
        gradient_checkpointing=train["gradient_checkpointing"],
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        # fp32 means no CUDA; an Apple GPU (MPS) is still used when there is one.
        use_cpu=precision == "fp32" and not torch.backends.mps.is_available(),
        logging_steps=train["logging_steps"],
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=1,
        prediction_loss_only=True,
        save_strategy="steps" if train["save_points"] else "no",
        save_steps=1,
        save_total_limit=1,
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        max_length=train["max_length"],
        packing=train["packing"],
        packing_strategy="bfd",
        assistant_only_loss=True,
        eos_token=common.END_OF_TURN,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"messages": train_rows}),
        eval_dataset=Dataset.from_dict({"messages": val_rows}),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    # The step count follows from the prepared data, which is the same for both runs.
    lengths = [len(ids) for ids in trainer.train_dataset["input_ids"]]
    per_update = train["batch_size"] * train["gradient_accumulation"]
    steps = max(1, math.ceil(len(lengths) / per_update) * train["epochs"])
    # Set on the same object: a new SFTConfig would reset the accelerator the trainer already holds.
    trainer.args.max_steps = steps
    trainer.args.eval_steps = max(1, steps // train["eval_points"])
    trainer.args.save_steps = max(1, steps // max(train["save_points"], 1))
    trainer.args.warmup_steps = int(steps * train["warmup_fraction"])
    per_step = sum(lengths) / len(lengths) * per_update
    print(f"{run}: from {start}, {train_stats['examples']:,} examples ({train_stats['dropped_too_long']:,} too long), "
          f"{len(lengths):,} {'packed blocks' if train['packing'] else 'sequences'}, {steps:,} steps, "
          f"{method}, {precision}")

    checkpoint = get_last_checkpoint(str(folder))
    base_eval = common.read_json(folder / "base_eval.json")
    if base_eval is None:
        if checkpoint:
            raise SystemExit(f"{folder} has a checkpoint but no base_eval.json")
        # LoRA starts at zero, so this is the loss of the starting model on the replies.
        base_eval = {k: v for k, v in trainer.evaluate().items() if k.endswith("_loss")}
        write_json(folder / "base_eval.json", base_eval)

    if checkpoint:
        print(f"resuming from {checkpoint}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began = time.time()
    start_step = int(Path(checkpoint).name.split("-")[-1]) if checkpoint else 0
    trainer.train(resume_from_checkpoint=checkpoint)
    seconds = time.time() - began

    trainer.save_model(str(folder / ("model" if method == "full" else "adapter")))
    log = merge_log(trainer.state.log_history, per_step, base_eval)
    final_eval = {k: v for k, v in log[-1].items() if k.startswith("eval_")}
    if not final_eval:
        final_eval = {k: v for k, v in trainer.evaluate().items() if k.endswith("_loss")}
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    tokenizer = trainer.processing_class
    del trainer, model
    common.free_memory()
    merged = save_merged(cfg, run, method, start, tokenizer)

    summary = {
        "run": run,
        "label": common.LABELS.get(run, run),
        "start": cfg["runs"][run],
        "start_model": start,
        "method": method,
        "lora": cfg["lora"] if method != "full" else None,
        "train": train,
        "seed": cfg["seed"],
        "steps": steps,
        "data": {"train": train_stats, "val": val_stats},
        "tokens_per_step": round(per_step, 1),
        "tokens_trained": int(steps * per_step),
        "base_eval": base_eval,
        "final_eval": final_eval,
        "chat_token_norms": chat_tokens,
        "merged_model": str(merged),
        "precision": precision,
        "device": device,
        "resumed_from_step": start_step,
        "seconds_this_session": round(seconds, 1),
        "tokens_per_second": round((steps - start_step) * per_step / max(seconds, 1e-9), 1),
        "peak_gpu_memory_gb": peak,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "trl": trl.__version__},
    }
    write_json(folder / "run.json", {"summary": summary, "log": log})
    publish_log(cfg, folder)
    # Written last: its presence marks the run as finished.
    write_json(folder / "summary.json", summary)
    return summary


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help='sft_cpt (run A), sft_base (run B) or "all"')
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    runs = list(cfg["runs"]) if args.run == "all" else [args.run]
    unknown = [r for r in runs if r not in cfg["runs"]]
    if unknown:
        raise SystemExit(f"unknown run {unknown}, expected one of {list(cfg['runs'])} or all")
    for run in runs:
        folder = common.run_dir(cfg, run)
        if (folder / "summary.json").exists():
            check_resume(cfg, folder, common.start_model(cfg, run))
            publish_log(cfg, folder)
            print(f"{run}: already finished, skipping")
            continue
        summary = train_run(cfg, run)
        print(json.dumps({k: summary[k] for k in ("run", "start_model", "steps", "tokens_trained", "base_eval",
                                                  "final_eval", "tokens_per_second")}, indent=2))


if __name__ == "__main__":
    main()
