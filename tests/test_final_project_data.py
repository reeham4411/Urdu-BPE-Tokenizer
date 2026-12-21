"""Tests for the final project data preparation (final_project/data_prep).

These need no downloads. Run from the repository root:
    python -m unittest tests.test_final_project_data -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from final_project.data_prep.build_cpt_mixes import mix_name, take  # noqa: E402
from final_project.data_prep.build_sft import Decontaminator, check  # noqa: E402
from final_project.data_prep.check_eval_prompts import problems  # noqa: E402
from final_project.data_prep.common import (  # noqa: E402
    EVAL_PROMPTS_PATH, clean_urdu, language_of, load_config, read_jsonl,
    text_key, urdu_share,
)

SFT = load_config()["sft"]


class Language(unittest.TestCase):
    def test_urdu_and_english(self):
        self.assertEqual(language_of("پاکستان کا دارالحکومت اسلام آباد ہے۔"), "ur")
        self.assertEqual(language_of("The capital of Pakistan is Islamabad."), "en")
        self.assertIsNone(language_of("144 / 12 = 12"))

    def test_code_mixing_stays_urdu(self):
        self.assertEqual(language_of("میں نے laptop پر email بھیجی ہے اور جواب کا انتظار ہے۔"), "ur")

    def test_share_without_letters_is_zero(self):
        self.assertEqual(urdu_share("123 456"), 0.0)


class CleanUrdu(unittest.TestCase):
    def test_uses_assignment_normalisation(self):
        text, _ = clean_urdu("<b>كتاب</b>  ي")
        self.assertEqual(text, "کتاب ی")

    def test_removes_personal_data(self):
        text, removed = clean_urdu("رابطہ کریں test@example.com پر")
        self.assertNotIn("@", text)
        self.assertEqual(removed, 1)

    def test_text_key_ignores_spacing_and_case(self):
        self.assertEqual(text_key("Hello   World"), text_key("hello world"))


class SftRules(unittest.TestCase):
    def test_urdu_question_with_urdu_answer_is_kept(self):
        self.assertIsNone(check("پاکستان کا دارالحکومت کیا ہے؟", "اسلام آباد۔", "ur", "qa", SFT))

    def test_urdu_question_with_english_answer_is_dropped(self):
        reason = check("پاکستان کا دارالحکومت کون سا شہر ہے؟", "The capital is Islamabad.", "ur", "qa", SFT)
        self.assertEqual(reason, "reply_language_mismatch")

    def test_translation_may_change_language(self):
        self.assertIsNone(check("اس جملے کا انگریزی میں ترجمہ کریں: 'وہ گھر گیا۔'", "He went home.", "ur", "translation", SFT))

    def test_english_example_with_urdu_is_dropped(self):
        self.assertEqual(check("Say hello", "سلام، آپ کیسے ہیں؟", "en", "general", SFT), "wrong_language")

    def test_empty_response_is_dropped(self):
        self.assertEqual(check("Say hello", "", "en", "general", SFT), "empty")

    def test_eval_prompts_are_caught(self):
        decon = Decontaminator(SFT["decontam_ngram"])
        first = next(read_jsonl(EVAL_PROMPTS_PATH))
        self.assertTrue(decon.hit(first["prompt"]))
        self.assertFalse(decon.hit("ایک بالکل نیا سوال جو کسی جانچ میں نہیں ہے"))


class Mixes(unittest.TestCase):
    def test_names(self):
        self.assertEqual(mix_name(0.7), "ur70_en30")
        self.assertEqual(mix_name(0.9), "ur90_en10")

    def test_take_reaches_target(self):
        index = [("a", 40), ("b", 40), ("c", 40)]
        self.assertEqual(take(index, 70), (["a", "b"], 80))
        self.assertEqual(take(index, 0), ([], 0))

    def test_prefixes_are_nested(self):
        index = [(str(i), 10) for i in range(100)]
        small, _ = take(index, 300)
        large, _ = take(index, 600)
        self.assertEqual(large[:len(small)], small)


class EvalPrompts(unittest.TestCase):
    def test_prompt_file_is_valid(self):
        rows = list(read_jsonl(EVAL_PROMPTS_PATH))
        self.assertGreaterEqual(len(rows), 50)
        self.assertEqual(problems(rows), [])


if __name__ == "__main__":
    unittest.main()
