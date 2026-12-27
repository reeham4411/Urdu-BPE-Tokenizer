"""Concrete failure examples per type and model, from the automatic checks and the judge flags.

    python -m final_project.eval.failures

Writes results/failures/failures.md and failures.json. For each failure type
and model, up to three examples, picked by a fixed rule (most severe first,
then prompt id), so the file is the same on every run with the same inputs:

* hallucination: the primary judge flagged hallucination and scored correctness <= 2
* code-switching: at least 15% of the words in the other script (or the judge flag), most first
* wrong reply language: the script check says the reply is not in the expected language
* forgetting English: an English prompt where the final model scores lower (judge mean
  of the four criteria) than both run B and the base model
* repetition / no stop: a loop and the answer was cut at the token limit
* stray scripts: CJK letters, letters of a third script or U+FFFD in the answer
"""
import csv

from final_project.eval import common, loader
from final_project.eval.judge import CRITERIA
from final_project.eval.judge_analysis import read_csv

OUT = common.RESULTS / "failures"
PER_TYPE = 3
TRIM = 320
CODE_SWITCH_MIN = 0.15
TYPES = [("hallucination", "Hallucination"), ("code_switching", "Code-switching"),
         ("wrong_language", "Wrong reply language"), ("forgetting", "Forgetting English"),
         ("repetition", "Repetition or no stop"), ("stray_script", "Stray scripts")]
LANG = {"ur": "Urdu", "en": "English", "cjk": "Chinese/Japanese/Korean", "mixed": "mixed scripts", "none": "no letters"}


def trim(text, n=TRIM):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


def _b(v):
    return str(v) == "True"


def pick(cfg):
    with open(common.RESULTS / "metrics" / "per_answer.csv", encoding="utf-8") as fh:
        metrics = {(r["model"], r["id"]): r for r in csv.DictReader(fh)}
    judge = {(r["model"], r["id"]): r for r in read_csv(common.RESULTS / "judge" / "scores_primary.csv")
             if common.judge_complete("primary")}
    answers = loader.load_all(cfg)
    prompts = {p["id"]: p for p in common.load_prompts()}
    found = {t: {} for t, _ in TYPES}

    def add(kind, model, pid, severity, why):
        ans = answers[model][list(prompts).index(pid)]["answer"]
        found[kind].setdefault(model, []).append(
            {"model": model, "id": pid, "task": prompts[pid]["task"], "prompt": trim(prompts[pid]["prompt"], 200),
             "answer": trim(ans), "why": why, "severity": severity})

    for (model, pid), m in metrics.items():
        j = judge.get((model, pid))
        if j and j["hallucination"] and j["correctness"] <= 2:
            add("hallucination", model, pid, 5 - j["correctness"], f"Judge: {j['reason']}")
        cs = float(m["code_switch"])
        if cs >= CODE_SWITCH_MIN or (j and j["code_switching"] and cs > 0):
            other = "Latin-script" if m["expected_lang"] == "ur" else "Urdu-script"
            add("code_switching", model, pid, cs, f"{cs:.0%} of the words are {other} in an answer that "
                f"should be {LANG[m['expected_lang']]}.")
        if not _b(m["right_language"]):
            add("wrong_language", model, pid, 1, f"Expected {LANG[m['expected_lang']]}, the reply is "
                f"{LANG.get(m['reply_lang'], m['reply_lang'])} by script.")
        if _b(m["loop"]) and not _b(m["stopped"]):
            add("repetition", model, pid, float(m["rep3"]), f"Cut at {m['answer_tokens']} tokens; "
                f"{float(m['rep3']):.0%} of word trigrams repeat, top 4-gram seen {m['top4_count']} times.")
        if _b(m["stray_script"]):
            add("stray_script", model, pid, int(m["cjk_chars"]) + int(m["other_script_chars"]),
                f"{m['cjk_chars']} CJK and {m['other_script_chars']} other-script or broken characters.")

    # forgetting: final model worse than both run B and base on an English prompt
    final, other = cfg["final_model"], [k for k in cfg["pair"] if k != cfg["final_model"]]
    comparators = [k for k in [*other, "base"] if k in answers]
    if judge and final in answers and comparators:
        for pid, p in prompts.items():
            if p["lang"] != "en":
                continue
            score = {k: sum(judge[(k, pid)][c] for c in CRITERIA) / 4 for k in [final, *comparators]
                     if (k, pid) in judge}
            if final in score and all(k in score for k in comparators) and \
                    all(score[final] < score[k] for k in comparators):
                gap = min(score[k] for k in comparators) - score[final]
                found["forgetting"].setdefault(final, []).append({
                    "model": final, "id": pid, "task": p["task"], "prompt": trim(p["prompt"], 200),
                    "answer": trim(answers[final][list(prompts).index(pid)]["answer"]), "severity": gap,
                    "why": "Judge mean score " + ", ".join(f"{common.label(cfg, k)} {v:.2f}" for k, v in score.items())
                           + "."})
    for kind in found:
        for model in found[kind]:
            found[kind][model].sort(key=lambda e: (-e["severity"], e["id"]))
            found[kind][model] = {"count": len(found[kind][model]), "examples": found[kind][model][:PER_TYPE]}
    return found


def markdown(cfg, found):
    lines = ["# Failure examples", "",
             "Picked automatically by the rules in `final_project/eval/failures.py`, most severe first. "
             "Answers are trimmed. \"Judge\" lines quote the primary judge's reason.", ""]
    for kind, title in TYPES:
        lines += [f"## {title}", ""]
        if not found[kind]:
            lines += ["No cases found.", ""]
            continue
        for model in common.model_keys(cfg):
            if model not in found[kind]:
                continue
            entry = found[kind][model]
            lines += [f"### {common.label(cfg, model)}: {entry['count']} of 60 answers", ""]
            for e in entry["examples"]:
                lines += [f"- **{e['id']}** ({e['task']}). Prompt: {e['prompt']}",
                          f"  - Answer: {e['answer']}", f"  - Why: {e['why']}"]
            lines.append("")
    return "\n".join(lines)


def run(cfg=None):
    cfg = cfg or common.load_config()
    found = pick(cfg)
    common.write_json(OUT / "failures.json", found)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "failures.md").write_text(markdown(cfg, found), encoding="utf-8", newline="\n")
    counts = {k: {m: v["count"] for m, v in found[k].items()} for k in found}
    print(f"failures: {counts}")
    return found


if __name__ == "__main__":
    run()
