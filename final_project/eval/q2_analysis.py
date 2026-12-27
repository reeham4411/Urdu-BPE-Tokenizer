"""Research question 2: does CPT before SFT beat SFT alone? Run A against run B.

    python -m final_project.eval.q2_analysis

Both runs answered the same 60 prompts, so every comparison is paired by
prompt: the mean difference A - B with a 95% paired bootstrap interval and a
bootstrap p-value, for all prompts, per prompt language and per language and
task. The head-to-head judge result gets an exact sign test (ties excluded).

The provenance of both runs (starting model, SFT steps, validation loss before
and after SFT) is read from the training logs on the Hub, and the facts about
the CPT model run A started from come from the CPT stage's result files in
final_project/reports/cpt/. Both are saved to results/q2/provenance.json, so
the report never types them.
"""
import csv
import json

from final_project import ROOT
from final_project.eval import common
from final_project.eval.judge import CRITERIA, FLAGS
from final_project.eval.judge_analysis import read_csv
from final_project.eval.stats import paired_bootstrap, sign_test

OUT = common.RESULTS / "q2"
METRICS = [("right_language", "Right reply language (share)"), ("code_switch", "Code-switching (word share)"),
           ("stray_script", "Stray scripts (share)"), ("stopped", "Stopped by itself (share)"),
           ("loop", "Looping (share)"), ("rep3", "Repeated trigrams (share)"), ("chrf", "chrF"),
           ("answer_tokens", "Answer tokens")]
LOWER_IS_BETTER = {"code_switch", "stray_script", "loop", "rep3", "answer_tokens",
                   "hallucination", "wrong_language", "code_switching", "repetition_no_stop"}


def _num(value):
    if value in ("", None, "None"):
        return None
    if value in ("True", "False"):
        return float(value == "True")
    return float(value)


PROVENANCE_VERSION = 2
CPT_REPORTS = ROOT / "final_project" / "reports" / "cpt"


def cpt_model(run_a_start):
    """The CPT model run A started from, from the CPT stage's own result files."""
    best = common.read_json(CPT_REPORTS / "best.json")
    if not best:
        return None
    name = best["best"]
    run = (common.read_json(CPT_REPORTS / "runs" / f"{name}.json") or {}).get("summary", {})
    hub = common.read_json(CPT_REPORTS / "hub.json", {}).get("repos", {})
    hf_id = hub.get("merged", "").replace("https://huggingface.co/", "")
    ppl = common.read_json(CPT_REPORTS / "perplexity.json", {})

    def change(set_name):
        for c in ppl.get("comparisons", {}).get(set_name, []):
            if c["model"] == name and c["against"] == "base":
                return {"ratio": round(c["ratio"], 4), "ci": [round(x, 4) for x in c["ci"]]}
        return None

    return {"name": name, "hf_id": hf_id, "rule": best.get("rule"), "matches_run_a_start": hf_id == run_a_start,
            "steps": run.get("steps"), "tokens_trained": run.get("tokens_trained"),
            "urdu_share": run.get("urdu_share"),
            "val_urdu_loss_base": round(run["base_eval"]["eval_urdu_loss"], 4) if run else None,
            "val_urdu_loss_after": round(run["final_eval"]["eval_urdu_loss"], 4) if run else None,
            "val_english_loss_base": round(run["base_eval"]["eval_english_loss"], 4) if run else None,
            "val_english_loss_after": round(run["final_eval"]["eval_english_loss"], 4) if run else None,
            "heldout_urdu_vs_base": change("heldout_urdu"), "heldout_english_vs_base": change("heldout_english")}


def provenance(cfg):
    """Facts about how runs A and B were made, from the files on the Hub (cached after the first read)."""
    path = OUT / "provenance.json"
    a, b = cfg["pair"]
    wanted = {k: cfg["models"][k] for k in (a, b)}
    cached = common.read_json(path)
    revisions = {}
    for k in (a, b):
        meta = common.read_json(common.RESULTS / "generation" / "responses" / f"{k}.meta.json", {})
        revisions[k] = meta.get("revision")
    if cached and cached.get("revisions") == revisions and cached.get("version") == PROVENANCE_VERSION:
        return cached
    from huggingface_hub import hf_hub_download

    common.setup_hf_home(cfg)
    out = {"version": PROVENANCE_VERSION, "revisions": revisions, "runs": {}}
    for k, spec in wanted.items():
        log_file = hf_hub_download(spec["hf_id"], "training_log.json", revision=revisions[k] or "main")
        with open(log_file, encoding="utf-8") as fh:
            s = json.load(fh)["summary"]
        start = s["start_model"]
        out["runs"][k] = {
            "hf_id": spec["hf_id"], "start_model": start.rsplit("/", 1)[-1] if "/" in start and start.startswith("/")
            else start, "steps": s["steps"], "train_examples": s["data"]["train"]["examples"],
            "tokens_trained": s["tokens_trained"], "epochs": s["train"]["epochs"],
            "learning_rate": s["train"]["learning_rate"], "lora_r": s["lora"]["r"],
            "val_examples": s["data"]["val"]["examples"],
            "val_loss_before": round(s["base_eval"]["eval_loss"], 4),
            "val_loss_after": round(s["final_eval"]["eval_loss"], 4)}
    ra, rb = out["runs"][a], out["runs"][b]
    out["gap_before"] = round(rb["val_loss_before"] - ra["val_loss_before"], 4)
    out["gap_after"] = round(rb["val_loss_after"] - ra["val_loss_after"], 4)
    out["sft_gain_a"] = round(ra["val_loss_before"] - ra["val_loss_after"], 4)
    out["sft_gain_b"] = round(rb["val_loss_before"] - rb["val_loss_after"], 4)
    out["cpt_model"] = cpt_model(out["runs"][a]["start_model"])
    common.write_json(path, out)
    return out


def paired(rows_a, rows_b, key, samples, seed):
    pairs = [(x, y) for x, y in zip(rows_a, rows_b) if x is not None and y is not None]
    return paired_bootstrap([p[0] for p in pairs], [p[1] for p in pairs], samples, seed)


def compare(table_a, table_b, keys, samples, seed):
    """{part: {key: paired result}} for all prompts, per language and per language x task."""
    ids = [r["id"] for r in table_a]
    b_index = {r["id"]: r for r in table_b}
    parts = {"all": ids}
    for lang in ("ur", "en"):
        parts[lang] = [i for i, r in zip(ids, table_a) if r["lang"] == lang]
        for task in ("qa", "summarization", "translation"):
            parts[f"{lang}-{task}"] = [i for i, r in zip(ids, table_a) if r["lang"] == lang and r["task"] == task]
    a_index = {r["id"]: r for r in table_a}
    out = {}
    for part, pids in parts.items():
        out[part] = {}
        for key in keys:
            xa = [_num(a_index[i].get(key)) for i in pids]
            xb = [_num(b_index[i].get(key)) for i in pids]
            out[part][key] = paired(xa, xb, key, samples, seed)
    return out


def run(cfg=None):
    cfg = cfg or common.load_config()
    a, b = cfg["pair"]
    samples, seed = cfg["bootstrap_samples"], cfg["seed"]
    result = {"pair": [a, b], "labels": {a: common.label(cfg, a), b: common.label(cfg, b)},
              "lower_is_better": sorted(LOWER_IS_BETTER)}
    with open(common.RESULTS / "metrics" / "per_answer.csv", encoding="utf-8") as fh:
        per = list(csv.DictReader(fh))
    ma = sorted([r for r in per if r["model"] == a], key=lambda r: r["id"])
    mb = sorted([r for r in per if r["model"] == b], key=lambda r: r["id"])
    result["metrics"] = compare(ma, mb, [k for k, _ in METRICS], samples, seed)
    for role in ("primary", "secondary"):
        rows = read_csv(common.RESULTS / "judge" / f"scores_{role}.csv")
        if not rows or not common.judge_complete(role):
            continue
        for r in rows:
            r["overall"] = sum(r[k] for k in CRITERIA) / len(CRITERIA)
        ja = sorted([r for r in rows if r["model"] == a], key=lambda r: r["id"])
        jb = sorted([r for r in rows if r["model"] == b], key=lambda r: r["id"])
        result[f"judge_{role}"] = {"judge": rows[0]["judge"],
                                   "comparison": compare(ja, jb, [*CRITERIA, "overall", *FLAGS], samples, seed)}
    pairs = read_csv(common.RESULTS / "judge" / "pairwise.csv") if common.judge_complete("pairwise") else []
    if pairs:
        def count(items):
            c = {"A": 0, "B": 0, "tie": 0, "A_weak": 0, "B_weak": 0}
            for r in items:
                c[r["result"]] += 1
            wins, losses = c["A"] + c["A_weak"], c["B"] + c["B_weak"]
            return {**c, "n": len(items), "a_wins": wins, "b_wins": losses, "ties": c["tie"],
                    "consistent": sum(r["consistent"] == "True" for r in items),
                    "sign_test_p": sign_test(wins, losses)}
        result["pairwise"] = {"all": count(pairs)}
        for lang in ("ur", "en"):
            result["pairwise"][lang] = count([r for r in pairs if r["lang"] == lang])
            for task in ("qa", "summarization", "translation"):
                result["pairwise"][f"{lang}-{task}"] = count(
                    [r for r in pairs if r["lang"] == lang and r["task"] == task])
    try:
        result["provenance"] = provenance(cfg)
    except Exception as err:  # offline: keep the rest of the analysis
        result["provenance"] = common.read_json(OUT / "provenance.json") or {"error": str(err)}
    common.write_json(OUT / "q2.json", result)
    print(f"q2: wrote {OUT / 'q2.json'}")
    return result


if __name__ == "__main__":
    run()
