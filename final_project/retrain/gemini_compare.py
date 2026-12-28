"""Gemini against run A v2 on 15 of the 60 evaluation prompts.

Gemini answers through the demo's gemini_backend (key from GEMINI_API_KEY only).
Answers are saved one by one to gemini_answers.jsonl, so a second call does not
spend the free quota again. chrF uses the same function as the evaluation.

    python -m final_project.retrain.gemini_compare
"""
import json
from pathlib import Path

from final_project.demo import gemini_backend
from final_project.eval import common
from final_project.eval.metrics import chrf, reply_language

HERE = Path(__file__).resolve().parent
ANSWERS = HERE / "gemini_answers.jsonl"
# 8 Urdu and 7 English prompts across the three tasks, all with a reference.
IDS = ["ur-qa-01", "ur-qa-04", "ur-qa-07", "ur-sum-01", "ur-sum-04", "ur-tr-01", "ur-tr-04", "ur-tr-07",
       "en-qa-01", "en-qa-04", "en-qa-07", "en-sum-01", "en-sum-04", "en-tr-01", "en-tr-04"]


def ask(prompt):
    text = ""
    for text in gemini_backend.stream_reply([{"role": "user", "content": prompt}], hint="auto"):
        pass
    return text


def main():
    prompts = {p["id"]: p for p in common.load_prompts()}
    done = {r["id"]: r for r in common.read_jsonl(ANSWERS)} if ANSWERS.exists() else {}
    for pid in IDS:
        if pid in done:
            continue
        answer = ask(prompts[pid]["prompt"])
        if answer in (gemini_backend.NO_KEY, gemini_backend.NO_QUOTA, gemini_backend.FAILED):
            raise SystemExit(f"{pid}: Gemini did not answer ({answer})")
        done[pid] = {"id": pid, "answer": answer}
        with open(ANSWERS, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(done[pid], ensure_ascii=False) + "\n")
        print(f"{pid}: {len(answer)} chars", flush=True)

    run_a = {r["id"]: r for r in common.read_jsonl(common.RESULTS / "generation" / "responses" / "run_a_v2.jsonl")}
    rows = []
    for pid in IDS:
        p = prompts[pid]
        g, a = done[pid]["answer"], run_a[pid]["answer"]
        rows.append({"id": pid, "lang": p["lang"], "task": p["task"], "expected_lang": p["expected_lang"],
                     "prompt": p["prompt"], "reference": p.get("reference"),
                     "gemini": g, "run_a_v2": a,
                     "chrf_gemini": chrf(g, p["reference"], p["expected_lang"]) if p.get("reference") else None,
                     "chrf_run_a_v2": chrf(a, p["reference"], p["expected_lang"]) if p.get("reference") else None,
                     "lang_gemini": reply_language(g), "lang_run_a_v2": reply_language(a),
                     "stopped_run_a_v2": run_a[pid]["stopped"]})
    common.write_json(HERE / "gemini_comparison.json", rows)
    for r in rows:
        print(r["id"], round(r["chrf_gemini"], 1), round(r["chrf_run_a_v2"], 1), r["lang_gemini"], r["lang_run_a_v2"])


if __name__ == "__main__":
    main()
