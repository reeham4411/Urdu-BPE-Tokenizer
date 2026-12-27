"""Answer the 60 evaluation prompts with every fine-tuned model.

    python -m final_project.sft.generate
    python -m final_project.sft.generate --extra base=Qwen/Qwen2.5-0.5B --extra instruct=Qwen/Qwen2.5-0.5B-Instruct

Every model gets the prompt in the Qwen chat template (with its default system
message, as in training) and answers with greedy decoding, so the answers can be
reproduced and the models differ only in their weights. --extra adds any other
model under a name of your choice, so stage 4 can answer the same prompts with
the baselines in exactly the same way.

Writes, in final_project/reports/sft/:
    responses/<model>.jsonl   one answer per prompt, with simple checks
    responses.json            the checks per model and prompt language
    responses.md              every answer side by side, for reading
A model whose answers exist is skipped; --force answers again.
"""
import argparse

import regex

from final_project.data_prep.common import EVAL_PROMPTS_PATH, language_of, read_jsonl, write_json, write_jsonl
from final_project.sft import common

_HAN = regex.compile(r"\p{Han}")


def check(answer, prompt, stopped):
    """Checks that need no judge: reply language, Chinese drift, and whether the model stopped."""
    lang = language_of(answer)
    return {
        "reply_lang": lang,
        "right_language": lang == prompt["expected_lang"],
        "chinese_share": round(len(_HAN.findall(answer)) / max(len(answer), 1), 4),
        "stopped": stopped,
        "empty": not answer.strip(),
    }


def summarise(rows):
    """Share of answers passing each check, for all prompts and per prompt language."""
    def part(items):
        n = max(len(items), 1)
        return {"prompts": len(items),
                "right_language": round(sum(r["right_language"] for r in items) / n, 4),
                "stopped": round(sum(r["stopped"] for r in items) / n, 4),
                "chinese_share": round(sum(r["chinese_share"] for r in items) / n, 4),
                "empty": round(sum(r["empty"] for r in items) / n, 4),
                "answer_tokens": round(sum(r["answer_tokens"] for r in items) / n, 1)}

    out = {"all": part(rows)}
    for lang in sorted({r["lang"] for r in rows}):
        out[lang] = part([r for r in rows if r["lang"] == lang])
    return out


def load_prompts(limit=0):
    prompts = list(read_jsonl(EVAL_PROMPTS_PATH))
    return prompts[:limit] if limit else prompts


def answer_all(model_path, prompts, max_new_tokens, batch_size, repetition_penalty=1.0):
    import torch

    tokenizer = common.load_tokenizer(model_path)
    tokenizer.padding_side = "left"
    # Without CUDA an Apple GPU (MPS) is much faster than the CPU.
    device = "mps" if not torch.cuda.is_available() and torch.backends.mps.is_available() else None
    model = common.load_model(model_path, "full", device=device).eval()
    device = next(model.parameters()).device
    stop = common.end_of_turn_ids(tokenizer)
    out = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                               add_generation_prompt=True) for p in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=repetition_penalty,
                                 eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
        for prompt, row in zip(batch, ids[:, inputs["input_ids"].shape[1]:].tolist()):
            ends = [i for i, t in enumerate(row) if t in stop]
            stopped = bool(ends)
            row = row[:ends[0]] if ends else row
            answer = tokenizer.decode(row, skip_special_tokens=True).strip()
            out.append({"id": prompt["id"], "lang": prompt["lang"], "task": prompt["task"],
                        "expected_lang": prompt["expected_lang"], "prompt": prompt["prompt"],
                        "reference": prompt.get("reference"), "answer": answer, "answer_tokens": len(row),
                        **check(answer, prompt, stopped)})
        print(f"  {min(start + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    del model
    common.free_memory()
    return out


def markdown(results, settings):
    names = list(results)
    lines = ["# Answers to the evaluation prompts", "",
             f"Greedy decoding, repetition penalty {settings.get('repetition_penalty', 1.0)}, at most {settings['max_new_tokens']} new tokens, Qwen chat template with its "
             "default system message. The checks need no judge; the quality of the answers is judged in stage 4.", "",
             "| Model | Prompts in | Right reply language | Stopped by itself | Chinese characters | Avg answer tokens |",
             "|---|---|---|---|---|---|"]
    for name in names:
        for lang, s in results[name]["summary"].items():
            lines.append(f"| {name} | {lang} | {s['right_language']:.0%} | {s['stopped']:.0%} | "
                         f"{s['chinese_share']:.1%} | {s['answer_tokens']:.0f} |")
    first = results[names[0]]["answers"]
    for i, prompt in enumerate(first):
        lines += ["", f"## {prompt['id']} ({prompt['task']}, answer in {prompt['expected_lang']})", "",
                  "> " + " ".join(prompt["prompt"].split()), ""]
        if prompt.get("reference"):
            lines += [f"Reference: {' '.join(prompt['reference'].split())}", ""]
        for name in names:
            row = results[name]["answers"][i]
            flag = "" if row["right_language"] else " *(wrong language)*"
            cut = "" if row["stopped"] else " *(cut at the token limit)*"
            lines.append(f"- **{name}**{flag}{cut}: {' '.join(row['answer'].split()) or '(empty)'}")
    return "\n".join(lines) + "\n"


def main():
    common.use_single_gpu()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=MODEL",
                        help="answer with another model too, a folder or a Hub id (repeatable)")
    parser.add_argument("--only-extra", action="store_true", help="skip the fine-tuned models")
    parser.add_argument("--force", action="store_true", help="answer again even if the answers exist")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    models = {} if args.only_extra else {run: str(common.merged_path(cfg, run)) for run in common.finished_runs(cfg)}
    for item in args.extra:
        name, _, path = item.partition("=")
        if not (name and path):
            raise SystemExit(f"expected NAME=MODEL, got {item!r}")
        models[name] = path
    if not models:
        raise SystemExit("no finished SFT run and no --extra model to answer with")

    settings = {"max_new_tokens": cfg["generate"]["max_new_tokens"], "do_sample": False,
                "repetition_penalty": cfg["generate"].get("repetition_penalty", 1.0),
                "template": "Qwen chat template, default system message"}
    prompts = load_prompts(cfg["generate"]["max_prompts"])
    reports = common.reports_dir(cfg)
    folder = reports / "responses"
    folder.mkdir(exist_ok=True)
    for name, path in models.items():
        target = folder / f"{name}.jsonl"
        if target.exists() and not args.force:
            print(f"{name}: answers exist, skipping")
            continue
        print(f"{name}: answering {len(prompts)} prompts with {path}")
        rows = answer_all(path, prompts, settings["max_new_tokens"], cfg["generate"]["batch_size"],
                          settings["repetition_penalty"])
        write_jsonl(target, rows)

    # The summary covers every model with answers, including those of earlier calls.
    earlier = (common.read_json(reports / "responses.json") or {}).get("models", {})
    models = {**{name: entry.get("model") for name, entry in earlier.items()}, **models}
    results = {}
    for name in [*cfg["runs"], *sorted(p.stem for p in folder.glob("*.jsonl"))]:
        path = folder / f"{name}.jsonl"
        if name in results or not path.exists():
            continue
        answers = list(read_jsonl(path))
        results[name] = {"summary": summarise(answers), "answers": answers}
    write_json(reports / "responses.json", {"settings": settings, "models": {
        name: {"model": models.get(name), "summary": r["summary"]} for name, r in results.items()}})
    (reports / "responses.md").write_text(markdown(results, settings), encoding="utf-8", newline="\n")
    for name, r in results.items():
        s = r["summary"]["all"]
        print(f"{name}: right language {s['right_language']:.0%}, stopped {s['stopped']:.0%}")
    print(f"wrote {reports / 'responses.md'}")


if __name__ == "__main__":
    main()
