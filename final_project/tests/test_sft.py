"""Tests for supervised fine-tuning.

    python -m unittest final_project.tests.test_sft

Nothing is downloaded. The masking and end-to-end tests build a tiny random
Qwen2 model with the ChatML tokens and the Qwen2.5 chat template, and are
skipped without torch, peft or trl; the end-to-end one takes a few minutes on a CPU.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from final_project import ROOT
from final_project.cpt import report as cpt_report
from final_project.sft import common, report
from final_project.sft.generate import check, summarise

HEAVY = ("torch", "transformers", "datasets", "peft", "trl", "accelerate", "matplotlib")
HAVE_HEAVY = all(importlib.util.find_spec(name) for name in HEAVY)

PAIRS = [
    ("پاکستان کا دارالحکومت کیا ہے؟", "پاکستان کا دارالحکومت اسلام آباد ہے۔"),
    ("پانی کیوں ضروری ہے؟", "پانی زندگی کے لیے ضروری ہے۔"),
    ("What is the capital of Pakistan?", "The capital of Pakistan is Islamabad."),
    ("Why is water important?", "Water is necessary for life."),
]


class Settings(unittest.TestCase):
    def test_both_runs_share_every_setting(self):
        cfg = common.load_config()
        self.assertEqual(cfg["runs"], {"sft_cpt": "cpt", "sft_base": "base"})
        # One train/lora block for both runs: question 2 compares only the starting model.
        self.assertNotIn("sft_cpt", cfg["train"])

    def test_overrides_and_refusals(self):
        cfg = common.load_config(overrides=["train.epochs=1", "lora.r=8"])
        self.assertEqual((cfg["train"]["epochs"], cfg["lora"]["r"]), (1, 8))
        with self.assertRaises(KeyError):
            common.load_config(overrides=["train.epoch=1"])
        with self.assertRaises(ValueError):
            common.load_config(overrides=["method=adalora"])
        with self.assertRaises(ValueError):
            common.load_config(overrides=['runs.sft_cpt="instruct"'])

    def test_same_base_model_as_cpt(self):
        from final_project.cpt import common as cpt_common

        self.assertEqual(common.load_config()["base_model"], cpt_common.load_config()["base_model"])

    def test_run_b_starts_from_the_base_model(self):
        cfg = common.load_config()
        self.assertEqual(common.start_model(cfg, "sft_base"), "Qwen/Qwen2.5-0.5B")

    def test_run_a_needs_the_cpt_checkpoint(self):
        cfg = common.load_config()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CPT_OUTPUT_DIR": tmp}):
            os.environ.pop("SFT_CPT_MODEL", None)
            with self.assertRaises(SystemExit) as caught:
                common.start_model(cfg, "sft_cpt")
            self.assertIn("sft_base", str(caught.exception))
            (Path(tmp) / "best_merged").mkdir()
            (Path(tmp) / "best_merged" / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(common.start_model(cfg, "sft_cpt"), str(Path(tmp) / "best_merged"))
        hub = common.load_config(overrides=["cpt_model=someone/qwen2.5-0.5b-urdu-cpt"])
        self.assertEqual(common.start_model(hub, "sft_cpt"), "someone/qwen2.5-0.5b-urdu-cpt")

    def test_the_report_section_has_the_markers(self):
        document = common.report_doc(common.load_config()).read_text(encoding="utf-8")
        self.assertIn(cpt_report.START, document)
        self.assertIn(cpt_report.END, document)


class Checks(unittest.TestCase):
    PROMPT = {"expected_lang": "ur"}

    def test_reply_language(self):
        self.assertTrue(check("اسلام آباد پاکستان کا دارالحکومت ہے۔", self.PROMPT, True)["right_language"])
        wrong = check("Islamabad is the capital.", self.PROMPT, False)
        self.assertFalse(wrong["right_language"])
        self.assertFalse(wrong["stopped"])
        self.assertTrue(check("", self.PROMPT, True)["empty"])
        self.assertGreater(check("首都是伊斯兰堡", self.PROMPT, True)["chinese_share"], 0.5)

    def test_summary_per_language(self):
        rows = [{"lang": "ur", "answer_tokens": 10, **check("پاکستان", self.PROMPT, True)},
                {"lang": "en", "answer_tokens": 30, **check("Pakistan", {"expected_lang": "en"}, False)},
                {"lang": "en", "answer_tokens": 20, **check("پاکستان", {"expected_lang": "en"}, True)}]
        summary = summarise(rows)
        self.assertEqual(summary["all"]["prompts"], 3)
        self.assertEqual(summary["ur"]["right_language"], 1.0)
        self.assertEqual(summary["en"]["right_language"], 0.5)
        self.assertEqual(summary["en"]["answer_tokens"], 25.0)

    def test_question_2_is_left_to_the_judge(self):
        def run(loss):
            return {"summary": {"final_eval": {"eval_loss": loss}}}

        text = report.question_2({"sft_cpt": run(1.20), "sft_base": run(1.35)})
        self.assertIn("Run A (CPT then SFT) ended at a lower validation loss", text)
        self.assertIn("LLM judge", text)
        self.assertIn("practically the same", report.question_2({"sft_cpt": run(1.2), "sft_base": run(1.205)}))
        self.assertIsNone(report.question_2({"sft_base": run(1.2)}))


def tiny_model(folder, seed=0):
    """A tiny random Qwen2 with a byte level tokenizer, the ChatML tokens and the Qwen2.5 chat template."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl.chat_template_utils import qwen2_5_base_chat_template

    core = Tokenizer(models.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    lines = [text for pair in PAIRS for text in pair] + ["system user assistant You are a helpful assistant."]
    core.train_from_iterator(lines, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                        additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tokenizer.chat_template = qwen2_5_base_chat_template
    tokenizer.save_pretrained(folder)
    torch.manual_seed(seed)
    eos = tokenizer.eos_token_id
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                         tie_word_embeddings=True, eos_token_id=eos, pad_token_id=eos, bos_token_id=eos)
    Qwen2ForCausalLM(config).save_pretrained(folder)
    return tokenizer


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sft_rows(count, long_ones=0):
    rows = []
    for i in range(count):
        prompt, answer = PAIRS[i % len(PAIRS)]
        rows.append({"id": f"ex-{i}", "messages": [{"role": "user", "content": prompt},
                                                   {"role": "assistant", "content": answer}]})
    for i in range(long_ones):
        rows.append({"id": f"long-{i}", "messages": [{"role": "user", "content": PAIRS[0][0]},
                                                     {"role": "assistant", "content": " ".join([PAIRS[0][1]] * 40)}]})
    return rows


@unittest.skipUnless(HAVE_HEAVY, "torch, transformers, peft or trl is not installed")
class Masking(unittest.TestCase):
    def test_loss_only_on_the_replies_and_their_end_of_turn(self):
        from datasets import Dataset
        from transformers import AutoModelForCausalLM
        from trl import SFTConfig, SFTTrainer

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = tiny_model(tmp)
            args = SFTConfig(output_dir=tmp, max_length=512, packing=True, packing_strategy="bfd",
                             assistant_only_loss=True, eos_token="<|im_end|>", report_to="none", use_cpu=True,
                             per_device_train_batch_size=1)
            data = Dataset.from_dict({"messages": [r["messages"] for r in sft_rows(2)]})
            trainer = SFTTrainer(model=AutoModelForCausalLM.from_pretrained(tmp), args=args, train_dataset=data,
                                 processing_class=tokenizer)
            self.assertEqual(len(trainer.train_dataset), 1)  # both examples in one packed block
            batch = trainer.data_collator([trainer.train_dataset[0]])
            labels = batch["labels"][0].tolist()
            trained = tokenizer.decode([t for t in labels if t != -100])
            self.assertEqual(trained.replace("\n", ""),
                             f"{PAIRS[0][1]}<|im_end|>{PAIRS[1][1]}<|im_end|>")
            # Each example starts its own positions, so they cannot attend to each other.
            self.assertEqual(batch["position_ids"][0].tolist().count(0), 2)

    def test_long_examples_are_dropped_not_cut(self):
        from final_project.sft.train import load_examples

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = tiny_model(tmp)
            path = Path(tmp) / "train.jsonl"
            write_rows(path, sft_rows(6, long_ones=2))
            kept, stats = load_examples(path, tokenizer, max_length=120)
            self.assertEqual((len(kept), stats["dropped_too_long"]), (6, 2))
            kept, _ = load_examples(path, tokenizer, max_length=120, max_examples=3)
            self.assertEqual(len(kept), 3)


@unittest.skipUnless(HAVE_HEAVY, "torch, transformers, peft or trl is not installed")
class EndToEnd(unittest.TestCase):
    """run_all for both runs, extra answers and a dry run upload, on the tiny model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        tiny_model(root / "base", seed=0)
        tiny_model(root / "cpt", seed=1)
        write_rows(root / "data" / "sft" / "train.jsonl", sft_rows(40, long_ones=3))
        write_rows(root / "data" / "sft" / "val.jsonl", sft_rows(8))
        cfg = common.load_config()
        cfg.update(base_model=str(root / "base"), cpt_model=str(root / "cpt"), data_dir=str(root / "data"),
                   output_dir=str(root / "runs"), reports_dir=str(root / "reports"),
                   report_doc=str(root / "section.md"))
        cfg["lora"].update(r=4, alpha=8)
        cfg["train"].update(epochs=2, max_length=128, batch_size=2, gradient_accumulation=1, learning_rate=0.01,
                            logging_steps=1, eval_points=2, save_points=2)
        cfg["generate"].update(max_new_tokens=4, batch_size=16)
        cls.root, cls.cfg = root, cfg
        (root / "section.md").write_text(f"# Section\n\n{report.START}\n{report.END}\n", encoding="utf-8")
        (root / "sft.json").write_text(json.dumps(cfg), encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if not k.startswith(("SFT_", "CPT_"))}
        env.update(HF_HUB_OFFLINE="1", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
        cls.output = ""
        for module, extra in (("run_all", []), ("generate", ["--only-extra", "--extra", f"base={root / 'base'}"]),
                              ("push_to_hub", ["--dry-run"]), ("train", ["--run", "all"])):
            done = subprocess.run(
                [sys.executable, "-m", f"final_project.sft.{module}", *extra, "--config", str(root / "sft.json")],
                cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode:
                raise AssertionError(f"{module} failed:\n{done.stdout[-4000:]}\n{done.stderr[-4000:]}")
            cls.output += done.stdout

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read(self, name):
        return json.loads((self.root / "reports" / name).read_text(encoding="utf-8"))

    def test_both_runs_have_the_same_budget_and_different_starts(self):
        a = self.read("runs/sft_cpt.json")["summary"]
        b = self.read("runs/sft_base.json")["summary"]
        self.assertEqual(a["steps"], b["steps"])
        self.assertEqual(a["data"], b["data"])
        self.assertEqual(a["data"]["train"]["dropped_too_long"], 3)
        self.assertEqual((a["start_model"], b["start_model"]), (str(self.root / "cpt"), str(self.root / "base")))
        self.assertNotEqual(a["base_eval"], b["base_eval"])
        for summary in (a, b):
            self.assertLess(summary["final_eval"]["eval_loss"], summary["base_eval"]["eval_loss"])

    def test_log_starts_before_training(self):
        log = self.read("runs/sft_base.json")["log"]
        self.assertEqual(log[0]["step"], 0)
        self.assertIn("eval_loss", log[0])
        self.assertIn("loss", log[1])

    def test_merged_model_stops_at_the_end_of_turn(self):
        from transformers import AutoTokenizer, GenerationConfig

        folder = self.root / "runs" / "sft_cpt" / "merged"
        tokenizer = AutoTokenizer.from_pretrained(folder)
        self.assertEqual(tokenizer.eos_token, "<|im_end|>")
        self.assertIsNotNone(tokenizer.chat_template)
        stop = GenerationConfig.from_pretrained(folder).eos_token_id
        self.assertIn(tokenizer.convert_tokens_to_ids("<|im_end|>"), stop)

    def test_merged_model_matches_its_adapter(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        folder = self.root / "runs" / "sft_base"
        ids = torch.tensor([[1, 5, 9, 20, 33, 2]])
        merged = AutoModelForCausalLM.from_pretrained(folder / "merged", dtype=torch.float32).eval()
        base = AutoModelForCausalLM.from_pretrained(self.root / "base", dtype=torch.float32)
        adapter = PeftModel.from_pretrained(base, str(folder / "adapter")).eval()
        with torch.no_grad():
            torch.testing.assert_close(merged(ids).logits, adapter(ids).logits, atol=1e-4, rtol=1e-4)

    def test_answers_for_every_prompt_and_model(self):
        responses = self.read("responses.json")
        self.assertEqual(set(responses["models"]), {"sft_cpt", "sft_base", "base"})
        for name in ("sft_cpt", "sft_base", "base"):
            rows = [json.loads(line) for line in
                    (self.root / "reports" / "responses" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 60)
            self.assertTrue(all(r["answer_tokens"] <= 4 for r in rows))
        self.assertIn("## ur-qa-01", (self.root / "reports" / "responses.md").read_text(encoding="utf-8"))

    def test_finished_runs_are_skipped(self):
        self.assertIn("sft_cpt: already finished, skipping", self.output)
        self.assertIn("sft_base: already finished, skipping", self.output)

    def test_report_figure_and_model_cards(self):
        section = (self.root / "section.md").read_text(encoding="utf-8")
        for heading in ("### Runs", "### Loss", "### First look at question 2", "### Answers to the evaluation prompts",
                        "### Figures"):
            self.assertIn(heading, section)
        self.assertTrue((self.root / "reports" / "loss_curves.png").exists())
        card = (self.root / "runs" / "sft_cpt" / "merged" / "README.md").read_text(encoding="utf-8")
        self.assertIn("license: cc-by-nc-sa-3.0", card)
        self.assertIn("continually pre-trained", card)
        self.assertTrue((self.root / "runs" / "sft_base" / "merged" / "training_log.json").exists())
        self.assertIn("would upload", self.output)


if __name__ == "__main__":
    unittest.main()
