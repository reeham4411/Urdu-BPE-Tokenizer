"""Metrics table and Q2 comparison for the retrained runs (run_a_v2, run_b_v2).

Run python -m final_project.eval.metrics first. This reads its per-answer table,
writes the before/after table to final_project/retrain/eval_v2.md and the paired
comparison of run A v2 against run B v2 to final_project/eval/results/q2/q2_v2.json
(the same paired bootstrap as q2_analysis, which keeps its own pair, run_a and run_b).

    python -m final_project.retrain.eval_v2
"""
import csv
import json
from pathlib import Path

from final_project.eval import common
from final_project.eval.q2_analysis import METRICS, compare

HERE = Path(__file__).resolve().parent
ORDER = ["base", "instruct", "run_a", "run_b", "run_a_v2", "run_b_v2"]


def main():
    cfg = common.load_config()
    table = common.read_json(common.RESULTS / "metrics" / "summary.json")["table"]
    cell = {(r["model"], r["lang"]): r for r in table if r["task"] == "all"}

    def pct(v):
        return "n/a" if v is None else f"{100 * v:.0f}%"

    def num(v):
        return "n/a" if v is None else f"{v:.1f}"

    lines = ["| Model | Right language (ur) | Right language (en) | Stopped by itself | Looping | Stray scripts | chrF (ur) | chrF (en) |",
             "|---|---|---|---|---|---|---|---|"]
    for key in ORDER:
        if (key, "all") not in cell:
            continue
        a, ur, en = cell[(key, "all")], cell[(key, "ur")], cell[(key, "en")]
        lines.append(f"| {common.label(cfg, key)} | {pct(ur['right_language'])} | {pct(en['right_language'])} | "
                     f"{pct(a['stopped'])} | {pct(a['loop'])} | {pct(a['stray_script'])} | {num(ur['chrf'])} | {num(en['chrf'])} |")
    note = ("All 60 prompts per model (30 Urdu, 30 English). Right language is split by prompt language. "
            "chrF is only for summarisation and translation prompts with a reference. "
            "Old runs: answers from final_project/eval/results/generation; v2 runs: the answers made on Kaggle.")
    (HERE / "eval_v2.md").write_text("# Metrics before and after the retrain\n\n" + note + "\n\n" + "\n".join(lines) + "\n",
                                     encoding="utf-8", newline="\n")
    print("\n".join(lines))

    with open(common.RESULTS / "metrics" / "per_answer.csv", encoding="utf-8") as fh:
        per = list(csv.DictReader(fh))
    a, b = cfg["pair_v2"]
    ma = sorted([r for r in per if r["model"] == a], key=lambda r: r["id"])
    mb = sorted([r for r in per if r["model"] == b], key=lambda r: r["id"])
    result = {"pair": [a, b], "labels": {a: common.label(cfg, a), b: common.label(cfg, b)},
              "metrics": compare(ma, mb, [k for k, _ in METRICS], cfg["bootstrap_samples"], cfg["seed"])}
    common.write_json(common.RESULTS / "q2" / "q2_v2.json", result)
    for key in ("right_language", "stopped", "loop", "chrf"):
        r = result["metrics"]["all"].get(key)
        if r:
            print(key, json.dumps(r))


if __name__ == "__main__":
    main()
