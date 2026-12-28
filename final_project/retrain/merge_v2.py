"""Merge the Kaggle retrain adapters into full models, on the CPU.

The same steps as the notebook:
  1. CPT adapter into Qwen2.5-0.5B (fp32 on the CPU, saved in the base model's
     precision), as cpt.select_best.merge does.
  2. Run A: the sft_cpt adapter into that merged CPT model; run B: the sft_base
     adapter into Qwen2.5-0.5B. Both stop at <|im_end|>, as sft.train.save_merged does.

    python -m final_project.retrain.merge_v2 --adapters "E:/LLM A1/retrain_output/adapters" --out "E:/LLM A1/models"
"""
import argparse
from pathlib import Path

BASE = "Qwen/Qwen2.5-0.5B"


def merge(start, adapter, target, stop_at_end_of_turn):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig

    from final_project.cpt import common
    from final_project.sft.common import end_of_turn_ids

    base = common.load_model(start, dtype=torch.float32, device="cpu")
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    dtype = AutoConfig.from_pretrained(start).dtype or torch.float32
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    tokenizer = common.load_tokenizer(start)
    if stop_at_end_of_turn:
        stop = end_of_turn_ids(tokenizer)
        model.config.eos_token_id = stop[0]
        model.generation_config.eos_token_id = stop
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.to(dtype).save_pretrained(str(target))
    tokenizer.save_pretrained(str(target))
    print(f"saved {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--adapters", required=True, help="the adapters folder of the Kaggle output")
    parser.add_argument("--out", required=True, help="folder for the merged models")
    args = parser.parse_args()
    adapters, out = Path(args.adapters), Path(args.out)
    cpt = out / "cpt_v2"
    merge(BASE, adapters / "cpt_ur90_en10", cpt, stop_at_end_of_turn=False)
    merge(str(cpt), adapters / "sft_cpt", out / "run_a_v2", stop_at_end_of_turn=True)
    merge(BASE, adapters / "sft_base", out / "run_b_v2", stop_at_end_of_turn=True)


if __name__ == "__main__":
    main()
