"""Tests for stage 4 (final_project/eval, final_project/demo, final_project/report). No downloads, no API calls.

    python -m unittest final_project.tests.test_eval -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from final_project.eval import judge, loader, metrics, stats


class Loader(unittest.TestCase):
    def test_string_fields_become_types(self):
        row = loader.normalise_row({"id": "x", "answer": "hi", "answer_tokens": "384", "right_language": "True",
                                    "stopped": "False", "empty": "False", "chinese_share": "0.0",
                                    "reference": "None", "reply_lang": "ur"})
        self.assertIs(row["right_language"], True)
        self.assertIs(row["stopped"], False)
        self.assertEqual(row["answer_tokens"], 384)
        self.assertEqual(row["chinese_share"], 0.0)
        self.assertIsNone(row["reference"])

    def test_typed_fields_pass_through(self):
        row = loader.normalise_row({"answer": None, "answer_tokens": 12, "stopped": True})
        self.assertEqual(row, {"answer": "", "answer_tokens": 12, "stopped": True})

    def test_bad_boolean_raises(self):
        with self.assertRaises(ValueError):
            loader.to_bool("maybe")

    def test_file_is_not_changed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jsonl"
            raw = json.dumps({"id": "1", "answer": "x", "stopped": "True", "answer_tokens": "5"}) + "\n"
            p.write_text(raw, encoding="utf-8")
            rows = loader.load_answers(p)
            self.assertIs(rows[0]["stopped"], True)
            self.assertEqual(p.read_text(encoding="utf-8"), raw)


class Language(unittest.TestCase):
    def test_urdu_english_and_mixed(self):
        self.assertEqual(metrics.reply_language("پاکستان کا دارالحکومت اسلام آباد ہے۔"), "ur")
        self.assertEqual(metrics.reply_language("The capital of Pakistan is Islamabad."), "en")
        self.assertEqual(metrics.reply_language("12345 ..."), "none")
        self.assertEqual(metrics.reply_language("这是中文回答"), "cjk")

    def test_code_mixed_urdu_stays_urdu(self):
        text = "میں نے laptop پر email بھیجی ہے اور جواب کا انتظار ہے"
        self.assertEqual(metrics.reply_language(text), "ur")
        self.assertAlmostEqual(metrics.code_switch_rate(text, "ur"), 2 / 12)

    def test_no_majority_is_mixed(self):
        self.assertEqual(metrics.reply_language("abc اب 中文字"), "mixed")

    def test_code_switch_english_answer(self):
        self.assertAlmostEqual(metrics.code_switch_rate("the word پانی means water", "en"), 1 / 5)
        self.assertEqual(metrics.code_switch_rate("", "ur"), 0.0)


class Metrics(unittest.TestCase):
    def test_loop_detection(self):
        looping = " ".join(["یہ ایک جملہ ہے جو دہرایا جاتا ہے"] * 10)
        self.assertTrue(metrics.repetition(looping)["loop"])
        fine = "Many companies now let staff choose between remote and office work, which cuts commuting."
        self.assertFalse(metrics.repetition(fine)["loop"])

    def test_loop_without_spaces(self):
        self.assertTrue(metrics.repetition("个人资讯" * 30)["loop"])

    def test_stray_scripts(self):
        row = {"id": "x", "lang": "ur", "task": "qa", "expected_lang": "ur", "answer": "جواب общи 中 \ufffd",
               "stopped": True, "answer_tokens": 5, "reference": None}
        s = metrics.score_answer(row)
        self.assertTrue(s["stray_script"])
        self.assertEqual(s["cjk_chars"], 1)
        self.assertEqual(s["other_script_chars"], 5)    # four Cyrillic letters and one U+FFFD

    def test_chrf_only_with_reference_and_task(self):
        base = {"id": "x", "lang": "en", "expected_lang": "en", "answer": "He went home.", "stopped": True,
                "answer_tokens": 4}
        self.assertIsNone(metrics.score_answer({**base, "task": "qa", "reference": "He went home."})["chrf"])
        self.assertIsNone(metrics.score_answer({**base, "task": "translation", "reference": None})["chrf"])
        self.assertEqual(metrics.score_answer({**base, "task": "translation", "reference": "He went home."})["chrf"],
                         100.0)

    def test_chrf_normalises_urdu(self):
        # Arabic yeh and kaf in the answer, Urdu letters in the reference: normalisation makes them equal
        self.assertEqual(metrics.chrf("كتاب يہاں ہے", "کتاب یہاں ہے", "ur"), 100.0)

    def test_summary_skips_missing_chrf(self):
        rows = [{k: 0 for k in metrics.NUMERIC} for _ in range(2)]
        rows[0]["chrf"], rows[1]["chrf"] = 50.0, None
        s = metrics.summarise(rows)
        self.assertEqual(s["chrf"], 50.0)
        self.assertEqual(s["chrf_n"], 1)


class JudgeParsing(unittest.TestCase):
    GOOD = {"reason": "ok", "correctness": 4, "instruction": 3, "language": 5, "fluency": 2,
            "hallucination": False, "wrong_language": False, "code_switching": True, "repetition_no_stop": False}

    def test_plain_json(self):
        self.assertEqual(judge.parse_single(json.dumps(self.GOOD)), self.GOOD)

    def test_fenced_and_surrounded(self):
        text = "Here you go:\n```json\n" + json.dumps(self.GOOD) + "\n```\nThanks"
        self.assertEqual(judge.parse_single(text)["fluency"], 2)

    def test_braces_inside_strings(self):
        data = dict(self.GOOD, reason="uses {braces} and \"quotes\"")
        self.assertEqual(judge.parse_single(json.dumps(data))["reason"], 'uses {braces} and "quotes"')

    def test_loose_types_are_accepted(self):
        data = dict(self.GOOD, correctness="5", instruction=4.0, hallucination="true", code_switching=0)
        parsed = judge.parse_single(json.dumps(data))
        self.assertEqual((parsed["correctness"], parsed["instruction"]), (5, 4))
        self.assertIs(parsed["hallucination"], True)
        self.assertIs(parsed["code_switching"], False)

    def test_invalid_replies_raise(self):
        for bad in ["no json here", "{\"reason\": \"x\"", json.dumps(dict(self.GOOD, correctness=7)),
                    json.dumps({k: v for k, v in self.GOOD.items() if k != "fluency"}),
                    json.dumps(dict(self.GOOD, hallucination="maybe")), json.dumps(dict(self.GOOD, language=True))]:
            with self.assertRaises(ValueError):
                judge.parse_single(bad)

    def test_pair_parsing(self):
        self.assertEqual(judge.parse_pair('{"reason": "x", "winner": 1}')["winner"], "1")
        self.assertEqual(judge.parse_pair('{"reason": "x", "winner": "Tie"}')["winner"], "tie")
        with self.assertRaises(ValueError):
            judge.parse_pair('{"reason": "x", "winner": "A"}')

    def test_prompt_hides_model(self):
        prompt = {"task": "qa", "expected_lang": "ur", "prompt": "سوال", "reference": None}
        msg = judge.single_message(prompt, {"answer": "جواب", "stopped": False}, 100)
        self.assertNotIn("run_a", msg)
        self.assertIn("cut at the length limit", msg)
        self.assertIn("(none", msg)

    def test_long_answer_is_clipped(self):
        self.assertTrue(judge.clip("x" * 50, 10).endswith("truncated for judging ...]"))


class Pairwise(unittest.TestCase):
    def rows(self, ab, ba):
        return [{"id": "p", "lang": "ur", "task": "qa", "order": "AB", "winner": ab},
                {"id": "p", "lang": "ur", "task": "qa", "order": "BA", "winner": ba}]

    def test_agreement_and_bias(self):
        self.assertEqual(judge.combine_pairs(self.rows("A", "A"))[0]["result"], "A")
        self.assertEqual(judge.combine_pairs(self.rows("A", "B"))[0]["result"], "tie")
        self.assertEqual(judge.combine_pairs(self.rows("B", "tie"))[0]["result"], "B_weak")
        self.assertEqual(judge.combine_pairs(self.rows("tie", "tie"))[0]["result"], "tie")

    def test_incomplete_pair_is_skipped(self):
        self.assertEqual(judge.combine_pairs(self.rows("A", "A")[:1]), [])


class JudgeQuota(unittest.TestCase):
    """A used-up daily quota stops the judge at once, and partial results are never used."""

    def make(self, error):
        cfg = {"judge": {"max_retries": 2, "prompt_version": "test", "prices_usd_per_million": {}}}
        j = judge.Judge.__new__(judge.Judge)
        j.provider, j.model, j.cfg = "gemini", "fake", cfg
        j.cache, j.cache_path = {}, None
        import threading
        j.lock, j.temperature_ok, j.exhausted = threading.Lock(), True, False
        j.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}
        calls = []

        def call(system, messages):
            calls.append(1)
            raise RuntimeError(error)
        j._call = call
        return j, calls

    def test_daily_quota_stops_without_retries(self):
        j, calls = self.make("429 RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        with self.assertRaises(judge.QuotaExhausted):
            j.ask("s", "u", judge.parse_single)
        self.assertEqual(len(calls), 1)
        self.assertTrue(j.exhausted)
        with self.assertRaises(judge.QuotaExhausted):  # later items fail without another call
            j.ask("s", "u2", judge.parse_single)
        self.assertEqual(len(calls), 1)

    def test_partial_coverage_is_not_complete(self):
        from final_project.eval import common
        with tempfile.TemporaryDirectory() as tmp:
            old = common.RESULTS
            common.RESULTS = Path(tmp)
            try:
                self.assertFalse(common.judge_complete("primary"))
                common.write_json(Path(tmp) / "judge" / "judges.json",
                                  {"primary": {"judged": 10, "expected": 240, "complete": False},
                                   "secondary": {"judged": 240, "expected": 240, "complete": True}})
                self.assertFalse(common.judge_complete("primary"))
                self.assertTrue(common.judge_complete("secondary"))
            finally:
                common.RESULTS = old


class Stats(unittest.TestCase):
    def test_paired_bootstrap(self):
        r = stats.paired_bootstrap([1, 1, 1, 1], [0, 0, 0, 0], samples=200)
        self.assertEqual((r["mean_diff"], r["lo"], r["hi"]), (1.0, 1.0, 1.0))
        self.assertEqual(stats.paired_bootstrap([1, 2], [1, 2], samples=100)["p"], 1.0)

    def test_paired_bootstrap_is_repeatable(self):
        a, b = [3, 4, 2, 5, 1, 4], [2, 4, 3, 3, 1, 2]
        self.assertEqual(stats.paired_bootstrap(a, b, 500, 7), stats.paired_bootstrap(a, b, 500, 7))

    def test_mean_ci(self):
        mean, lo, hi = stats.bootstrap_mean_ci([1, 2, 3, 4, 5], samples=500)
        self.assertEqual(mean, 3.0)
        self.assertTrue(lo <= 3.0 <= hi)

    def test_sign_test(self):
        self.assertEqual(stats.sign_test(0, 0), 1.0)
        self.assertAlmostEqual(stats.sign_test(9, 1), 0.0215, places=4)


class Demo(unittest.TestCase):
    def test_messages_and_hint(self):
        from final_project.demo import backend

        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": " "},
                {"role": "tool", "content": "x"}]
        self.assertEqual(backend.build_messages(msgs), [{"role": "user", "content": "hi"}])
        hinted = backend.build_messages(msgs, "ur")
        self.assertEqual(hinted[0]["role"], "system")
        self.assertTrue(hinted[0]["content"].startswith(backend.SYSTEM_DEFAULT))


class Report(unittest.TestCase):
    def test_missing_values_show_pending(self):
        from final_project.report import build

        self.assertIn("PENDING", build.pending("x"))
        self.assertEqual(build.join_and(["a", "b", "c"]), "a, b and c")    # no Oxford comma
        self.assertEqual(build.pct(0.875), "88%")


if __name__ == "__main__":
    unittest.main()
