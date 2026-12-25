"""Let every model continue the same Urdu and English sentence starts.

Perplexity does not show what a model writes. This probe generates greedily
from each sentence start and measures, per model and language:

  script share  letters that are in the language of the prompt
  Chinese share characters that are Chinese (Qwen drifts into Chinese)
  repetition    word trigrams that repeat earlier ones (looping)

The continuations are saved for the qualitative part of the report.

    python -m final_project.cpt.probe
"""
import argparse

import regex

from final_project.cpt import common
from final_project.data_prep.common import WORD_RE, write_json
from textclean import urdu_letter_ratio

PROMPTS = {
    "ur": [
        "پاکستان کا سب سے بڑا شہر",
        "صبح سویرے اٹھنا صحت کے لیے",
        "پانی انسانی زندگی کے لیے",
        "کسی بھی قوم کی ترقی میں تعلیم",
        "کرکٹ پاکستان میں",
        "سردیوں میں شمالی علاقوں کے لوگ",
        "علامہ اقبال نے اپنی شاعری میں",
        "کمپیوٹر نے ہماری زندگی کو",
        "دریائے سندھ کے کنارے آباد",
        "ایک دفعہ کا ذکر ہے کہ",
    ],
    "en": [
        "The largest city in Pakistan is",
        "Waking up early is good for your health because",
        "Water is essential for life because",
        "Education helps a country to",
        "Cricket is a sport that",
        "During winter, people in the mountains",
        "The invention of the printing press",
        "Computers have changed our lives by",
        "Along the banks of the river,",
        "Once upon a time, there was",
    ],
}

_HAN = regex.compile(r"\p{Han}")
_LETTER = regex.compile(r"\p{L}")
_LATIN = regex.compile(r"\p{Latin}")


def measure(text, lang):
    letters = len(_LETTER.findall(text))
    if lang == "ur":
        in_script = urdu_letter_ratio(text)[0]
    else:
        in_script = len(_LATIN.findall(text))
    words = WORD_RE.findall(text)
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return {
        "script_share": min(in_script / letters, 1.0) if letters else 0.0,
        "chinese_share": len(_HAN.findall(text)) / max(len(text), 1),
        "repetition": 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0,
    }


def average(rows):
    return {key: round(sum(r[key] for r in rows) / len(rows), 4) for key in rows[0]}


def generate(model, tokenizer, prompts, max_new_tokens):
    import torch

    device = next(model.parameters()).device
    out = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            # No repetition penalty: looping is one of the things being measured.
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
                                 pad_token_id=tokenizer.pad_token_id)
        out.append(tokenizer.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


def markdown(result):
    lines = ["# Continuation probe", "",
             f"Greedy decoding, {result['max_new_tokens']} new tokens. Averages over the prompts of each language.", "",
             "| Model | Language | Script share | Chinese share | Repetition |", "|---|---|---|---|---|"]
    for name, entry in result["models"].items():
        for lang, m in entry["metrics"].items():
            lines.append(f"| {name} | {lang} | {m['script_share']:.1%} | {m['chinese_share']:.1%} | {m['repetition']:.1%} |")
    for lang, prompts in PROMPTS.items():
        for i, prompt in enumerate(prompts):
            lines += ["", f"## {lang}-{i + 1}: {prompt}", ""]
            for name, entry in result["models"].items():
                text = " ".join(entry["continuations"][lang][i].split())
                lines.append(f"- **{name}:** {text}")
    return "\n".join(lines) + "\n"


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    tokenizer = common.load_tokenizer(cfg["base_model"])
    max_new = cfg["probe"]["max_new_tokens"]
    result = {"max_new_tokens": max_new, "models": {}}
    for name, spec in common.model_specs(cfg, common.finished_runs(cfg)).items():
        print(f"generating with {name}")
        model = common.load_spec(spec)
        texts = {lang: generate(model, tokenizer, prompts, max_new) for lang, prompts in PROMPTS.items()}
        result["models"][name] = {
            "metrics": {lang: average([measure(t, lang) for t in out]) for lang, out in texts.items()},
            "continuations": texts,
        }
        del model
        common.free_memory()

    reports = common.reports_dir(cfg)
    write_json(reports / "probe.json", result)
    (reports / "probe.md").write_text(markdown(result), encoding="utf-8", newline="\n")
    print(f"wrote {reports / 'probe.md'}")


if __name__ == "__main__":
    main()
