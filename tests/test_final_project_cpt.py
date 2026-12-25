"""Tests for continual pre-training (final_project/cpt).

None of them downloads anything. The last two classes build a tiny random
Qwen2 model and tokenizer on the spot and are skipped when torch, peft or trl
are not installed. The end to end run takes a few minutes on a laptop CPU.

    python -m unittest tests.test_final_project_cpt -v
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from final_project.cpt import common, report, stats  # noqa: E402
from final_project.cpt.perplexity import comparison_pairs, windows  # noqa: E402
from final_project.cpt.train import budget_steps, merge_log  # noqa: E402
from tools.datapaths import ROOT  # noqa: E402

HEAVY = ("torch", "transformers", "datasets", "peft", "trl", "accelerate", "matplotlib")
HAVE_HEAVY = all(importlib.util.find_spec(name) for name in HEAVY)
MIXES = ["ur70_en30", "ur80_en20", "ur90_en10"]


class Settings(unittest.TestCase):
    def test_overrides(self):
        cfg = common.load_config(overrides=["lora.r=16", "method=qlora", ("train.learning_rate", 1e-5)])
        self.assertEqual((cfg["lora"]["r"], cfg["method"], cfg["train"]["learning_rate"]), (16, "qlora", 1e-5))

    def test_unknown_setting_and_method_are_refused(self):
        with self.assertRaises(KeyError):
            common.load_config(overrides=["lora.rank=16"])
        with self.assertRaises(ValueError):
            common.load_config(overrides=["method=adalora"])

    def test_mixes_match_the_data_config(self):
        from final_project.data_prep.build_cpt_mixes import mix_name
        from final_project.data_prep.common import load_config

        data = load_config()["cpt"]
        cfg = common.load_config()
        self.assertEqual(cfg["mixes"], [mix_name(r) for r in data["urdu_ratios"]])
        self.assertEqual(cfg["train"]["train_tokens"], data["train_tokens"])

    def test_every_pilot_variant_is_a_valid_config(self):
        for overrides in common.load_config()["pilot"]["variants"].values():
            common.load_config(overrides=list(overrides.items()))

    def test_budget_does_not_depend_on_the_mix(self):
        train = {"train_tokens": 30_000_000, "batch_size": 4, "gradient_accumulation": 4, "block_size": 1024}
        self.assertEqual(budget_steps(train), 1831)
        self.assertEqual(budget_steps({**train, "train_tokens": 10}), 1)


class Statistics(unittest.TestCase):
    def test_perplexity(self):
        self.assertAlmostEqual(stats.perplexity([math.log(4) * 10], [10]), 4.0)

    def test_same_model_has_ratio_one(self):
        nll, tokens = [30.0, 55.0, 20.0], [10, 20, 8]
        result = stats.paired_ratio(nll, nll, tokens, 200, 1)
        self.assertEqual(result, {"ratio": 1.0, "ci": [1.0, 1.0]})

    def test_better_model_has_ratio_below_one(self):
        tokens = [10, 20, 30, 40]
        worse = [30.0, 58.0, 93.0, 118.0]
        better = [n - 0.2 * t for n, t in zip(worse, tokens)]
        result = stats.paired_ratio(better, worse, tokens, 500, 1)
        self.assertAlmostEqual(result["ratio"], math.exp(-0.2))
        self.assertLess(result["ci"][1], 1)
        low, high = stats.bootstrap_interval(worse, tokens, 500, 1)
        self.assertLessEqual(low, stats.perplexity(worse, tokens))
        self.assertGreaterEqual(high, stats.perplexity(worse, tokens))


class Selection(unittest.TestCase):
    BASE = {"urdu": 20.0, "english": 10.0}

    def test_english_tolerance_is_respected(self):
        ppl = {"base": self.BASE, "a": {"urdu": 12.0, "english": 10.2}, "b": {"urdu": 9.0, "english": 12.0}}
        choice = stats.select_best(ppl, 0.05)
        self.assertEqual(choice["best"], "a")
        self.assertEqual(choice["eligible"], ["a"])

    def test_fallback_when_every_run_forgets_english(self):
        ppl = {"base": self.BASE, "a": {"urdu": 12.0, "english": 11.0}, "b": {"urdu": 9.0, "english": 12.0}}
        choice = stats.select_best(ppl, 0.05)
        self.assertEqual(choice["best"], "b")
        self.assertEqual(choice["eligible"], [])

    def test_needs_a_run(self):
        with self.assertRaises(ValueError):
            stats.select_best({"base": self.BASE}, 0.05)


class Pieces(unittest.TestCase):
    def test_windows_predict_every_token_once(self):
        ids = list(range(1, 24))
        parts = windows(ids, 0, 8)
        self.assertEqual([t for w in parts for t in w[1:]], ids)
        self.assertTrue(all(w[0] == 0 and len(w) <= 8 for w in parts))
        self.assertEqual(windows([], 0, 8), [])

    def test_comparisons(self):
        pairs = comparison_pairs(["base", *MIXES], MIXES)
        self.assertIn(("ur90_en10", "base"), pairs)
        self.assertIn(("ur90_en10", "ur70_en30"), pairs)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(comparison_pairs(["pilot"], MIXES), [])

    def test_log_starts_with_the_base_model(self):
        history = [{"step": 1, "loss": 3.0}, {"step": 2, "eval_urdu_loss": 2.0, "eval_urdu_runtime": 1},
                   {"step": 2, "eval_english_loss": 2.5}, {"step": 2, "train_runtime": 9, "train_loss": 3}]
        log = merge_log(history, 100, {"eval_urdu_loss": 4.0})
        self.assertEqual([row["step"] for row in log], [0, 1, 2])
        self.assertEqual(log[0], {"step": 0, "eval_urdu_loss": 4.0, "tokens": 0})
        self.assertEqual(log[2], {"step": 2, "eval_urdu_loss": 2.0, "eval_english_loss": 2.5, "tokens": 200})


def fake_perplexity(urdu, english, significant=True, docs=500):
    """Comparisons as perplexity.py writes them, from made up values for the tests."""
    values = {"heldout_urdu": urdu, "heldout_english": english}
    names = list(urdu)
    result = {"models": {n: {"sets": {s: {"ppl": v[n], "docs": docs} for s, v in values.items()}} for n in names},
              "comparisons": {}}
    for set_name, ppl in values.items():
        rows = []
        for a, b in comparison_pairs(names, MIXES):
            ratio = ppl[a] / ppl[b]
            margin = 0.001 if significant else 0.5
            rows.append({"model": a, "against": b, "ratio": ratio, "ci": [ratio - margin, ratio + margin]})
        result["comparisons"][set_name] = rows
    return result


class Answer(unittest.TestCase):
    def answer(self, urdu, english, **kwargs):
        names = ["base", *MIXES]
        return report.answer_question_1(common.load_config(),
                                        fake_perplexity(dict(zip(names, urdu)), dict(zip(names, english)), **kwargs))

    def test_trade_off(self):
        text = self.answer([20, 14, 13, 12], [10, 10.1, 10.4, 10.9])
        self.assertIn("**Yes.**", text)
        self.assertIn("Urdu perplexity fell at every step", text)
        self.assertIn("English perplexity rose at every step", text)

    def test_no_difference(self):
        text = self.answer([20, 14, 13.9, 14.1], [10, 10.1, 10.2, 10.1], significant=False)
        self.assertIn("No measurable difference", text)

    def test_a_negligible_change_is_not_a_verdict(self):
        text = self.answer([20, 14, 13.95, 13.9], [10, 10.01, 10.02, 10.05])
        self.assertIn("No measurable difference", text)

    def test_trial_runs_get_no_verdict(self):
        text = self.answer([20, 14, 13, 12], [10, 10.1, 10.4, 10.9], docs=2)
        self.assertIn("No verdict", text)
        self.assertNotIn("**Yes.**", text)

    def test_an_unsteady_trend_is_said(self):
        text = self.answer([20, 14, 12, 13], [10, 10.1, 10.2, 10.3])
        self.assertIn("Urdu perplexity was lowest at `ur80_en20`", text)

    def test_more_urdu_makes_urdu_worse(self):
        self.assertIn("**No.**", self.answer([20, 12, 13, 14], [10, 10, 10.2, 10.4]))

    def test_markers(self):
        document = f"top\n{report.START}\nold\n{report.END}\nbottom"
        self.assertEqual(report.insert(document, "new"), f"top\n{report.START}\nnew\n{report.END}\nbottom")
        with self.assertRaises(ValueError):
            report.insert("no markers", "new")

    def test_the_report_section_has_the_markers(self):
        document = common.report_doc(common.load_config()).read_text(encoding="utf-8")
        self.assertIn(report.START, document)
        self.assertIn(report.END, document)


URDU_LINES = ["پاکستان ایک خوبصورت ملک ہے۔", "لاہور میں بہت سے تاریخی مقامات ہیں۔",
              "پانی زندگی کے لیے ضروری ہے۔", "بچے روز صبح اسکول جاتے ہیں۔"]
ENGLISH_LINES = ["Pakistan is a beautiful country.", "Lahore has many historic places.",
                 "Water is necessary for life.", "Children go to school every morning."]


def tiny_model(folder):
    """A few thousand random weights with a byte level tokenizer trained on the lines above."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    core = Tokenizer(models.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=["<|endoftext|>"], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    core.train_from_iterator(URDU_LINES + ENGLISH_LINES, trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<|endoftext|>",
                                        pad_token="<|endoftext|>")
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    eos = tokenizer.eos_token_id
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                         tie_word_embeddings=True, eos_token_id=eos, pad_token_id=eos, bos_token_id=eos)
    Qwen2ForCausalLM(config).save_pretrained(folder)
    return tokenizer


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def tiny_data(folder, tokenizer):
    def rows(lines, lang, count):
        out = []
        for i in range(count):
            text = f"{lines[i % len(lines)]} {lines[(i + 1) % len(lines)]}"
            out.append({"id": f"{lang}-{i}", "lang": lang, "source": "urwiki" if i % 2 else "ufal", "text": text,
                        "tokens": len(tokenizer(text)["input_ids"])})
        return out

    for lang, lines in (("urdu", URDU_LINES), ("english", ENGLISH_LINES)):
        write_rows(folder / lang / "val.jsonl", rows(lines, lang[:2], 8))
        write_rows(folder / lang / "heldout.jsonl", rows(lines, lang[:2], 8))
    for name, urdu in zip(MIXES, (7, 8, 9)):
        mix = rows(URDU_LINES, "ur", urdu * 12) + rows(ENGLISH_LINES, "en", (10 - urdu) * 12)
        write_rows(folder / "cpt" / name / "train.jsonl", mix)
        write_rows(folder / "cpt" / name / "val.jsonl", mix[::10])
        (folder / "cpt" / name / "manifest.json").write_text(
            json.dumps({"urdu_ratio": urdu / 10, "train": {"urdu_share": urdu / 10}}), encoding="utf-8")


@unittest.skipUnless(HAVE_HEAVY, "torch, transformers, peft or trl is not installed")
class Packing(unittest.TestCase):
    def test_documents_in_one_block_cannot_see_each_other(self):
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM
        from trl import pack_dataset
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = tiny_model(tmp)
            model = AutoModelForCausalLM.from_pretrained(tmp).eval()
            eos = tokenizer.eos_token_id
            docs = [tokenizer(text)["input_ids"] + [eos] for text in (URDU_LINES[0], ENGLISH_LINES[0])]
            length = sum(map(len, docs))
            packed = pack_dataset(Dataset.from_dict({"input_ids": docs, "labels": docs}), length, "bfd_split")
            self.assertEqual(len(packed), 1)
            batch = DataCollatorForLanguageModeling(pad_token_id=eos)([packed[0]])
            with torch.no_grad():
                together = model(input_ids=batch["input_ids"], position_ids=batch["position_ids"],
                                 use_cache=False).logits[0]
                lengths = packed[0]["seq_lengths"]
                start = 0
                for n in lengths:
                    ids = batch["input_ids"][:, start:start + n]
                    alone = model(input_ids=ids, use_cache=False).logits[0]
                    torch.testing.assert_close(together[start:start + n], alone, atol=1e-4, rtol=1e-4)
                    start += n
            # The end of text token stays a target, so the model learns where documents end.
            self.assertIn(eos, batch["labels"][0].tolist())


@unittest.skipUnless(HAVE_HEAVY, "torch, transformers, peft or trl is not installed")
class EndToEnd(unittest.TestCase):
    """run_all with the pilot and a dry run upload, on the tiny model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        tokenizer = tiny_model(root / "model")
        tiny_data(root / "data", tokenizer)
        cfg = common.load_config()
        cfg.update(base_model=str(root / "model"), data_dir=str(root / "data"), output_dir=str(root / "runs"),
                   reports_dir=str(root / "reports"), report_doc=str(root / "section.md"))
        cfg["lora"].update(r=4, alpha=8)
        cfg["packing"]["block_size"] = 64
        cfg["train"].update(train_tokens=1024, batch_size=2, gradient_accumulation=2, learning_rate=0.01,
                            logging_steps=1, eval_points=2, save_points=2, monitor_tokens=200)
        cfg["eval"].update(batch_size=2, window=64, val_max_tokens=500, bootstrap_samples=50)
        cfg["probe"]["max_new_tokens"] = 5
        cfg["pilot"] = {"mix": "ur80_en20", "train_tokens": 512,
                        "variants": {"lora": {}, "full": {"method": "full"}, "qlora": {"method": "qlora"}}}
        cls.root, cls.cfg = root, cfg
        (root / "section.md").write_text(f"# Section\n\n{report.START}\n{report.END}\n", encoding="utf-8")
        (root / "cpt.json").write_text(json.dumps(cfg), encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if not k.startswith("CPT_")}
        env.update(HF_HUB_OFFLINE="1", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
        cls.output = ""
        short = ["--trial", "--set", "train.train_tokens=512", "--set", "train.monitor_tokens=200"]
        for module, extra in (("run_all", ["--pilot"]), ("push_to_hub", ["--dry-run"]), ("train", ["--mix", "all"]),
                              ("run_all", short)):
            if module == "train":
                (root / "reports" / "runs" / "ur80_en20.json").unlink()
            if extra is short:
                cls.before_trial = (root / "section.md").read_text(encoding="utf-8")
            done = subprocess.run(
                [sys.executable, "-m", f"final_project.cpt.{module}", *extra, "--config", str(root / "cpt.json")],
                cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if done.returncode:
                raise AssertionError(f"{module} failed:\n{done.stdout[-4000:]}\n{done.stderr[-4000:]}")
            cls.output += done.stdout

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read(self, name):
        return json.loads((self.root / "reports" / name).read_text(encoding="utf-8"))

    def test_runs_share_the_budget_and_start_at_the_base_model(self):
        runs = [self.read(f"runs/{m}.json")["summary"] for m in MIXES]
        self.assertEqual({r["steps"] for r in runs}, {4})
        perplexity = self.read("perplexity.json")
        for run in runs:
            self.assertNotEqual(run["base_eval"], run["final_eval"])
        self.assertEqual(set(perplexity["models"]), {"base", *MIXES})

    def test_pilot_compares_variants_on_validation_only(self):
        variants = self.read("pilot.json")["variants"]
        self.assertEqual(set(variants["lora"]) & {"urdu", "english"}, {"urdu", "english"})
        self.assertIn("urdu", variants["full"])
        self.assertIn("skipped", variants["qlora"])
        self.assertIn("### Choosing the settings (pilot)", (self.root / "section.md").read_text(encoding="utf-8"))

    def test_finished_runs_are_skipped(self):
        self.assertIn("ur80_en20: already finished, skipping", self.output)
        self.assertIn("log", self.read("runs/ur80_en20.json"))

    def test_merged_checkpoint_scores_like_its_adapter(self):
        from final_project.cpt import perplexity as ppl

        best = self.read("best.json")
        specs = {"merged": {"model": str(self.root / "runs" / "best_merged"), "adapter": None, "method": "full"}}
        cfg = {**self.cfg, "eval": {**self.cfg["eval"], "max_docs": 0}}
        merged = ppl.evaluate(cfg, specs, ("val_urdu",))["models"]["merged"]["sets"]["val_urdu"]["ppl"]
        # On a GPU this scores in half precision, the run itself was scored on the CPU.
        adapter = best["validation_ppl"][best["best"]]["urdu"]
        self.assertAlmostEqual(merged, adapter, delta=adapter * 0.005)
        self.assertGreater(abs(best["validation_ppl"]["base"]["urdu"] - adapter), adapter * 0.01)

    def test_report_and_figures(self):
        section = (self.root / "section.md").read_text(encoding="utf-8")
        for heading in ("### Runs", "### Held-out perplexity", "### Answer to question 1", "### Best checkpoint",
                        "### What the models write"):
            self.assertIn(heading, section)
        for name in ("results.md", "loss_curves.png", "monitor_ppl.png", "heldout_ppl.png", "probe.md"):
            self.assertTrue((self.root / "reports" / name).exists(), name)
        self.assertIn("![Held-out perplexity](heldout_ppl.png)",
                      (self.root / "reports" / "results.md").read_text(encoding="utf-8"))

    def test_trial_run_leaves_the_real_results_alone(self):
        self.assertEqual((self.root / "section.md").read_text(encoding="utf-8"), self.before_trial)
        trial = self.root / "cpt_trial"
        self.assertTrue((trial / "runs" / "ur80_en20" / "summary.json").exists())
        self.assertIn("### Runs", (trial / "report.md").read_text(encoding="utf-8"))
        steps = {self.read(f"runs/{m}.json")["summary"]["steps"] for m in MIXES}
        self.assertEqual(steps, {4})

    def test_model_card(self):
        card = (self.root / "runs" / "best_merged" / "README.md").read_text(encoding="utf-8")
        self.assertIn("license: cc-by-nc-sa-3.0", card)
        self.assertIn("## Held-out perplexity", card)


if __name__ == "__main__":
    unittest.main()
