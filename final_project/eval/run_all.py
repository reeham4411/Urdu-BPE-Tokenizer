"""Stage 4 in one command: answers, checks, judge, analysis, plots and the report tables.

    python -m final_project.eval.run_all
    python -m final_project.eval.run_all --skip-judge          # no API calls
    python -m final_project.eval.run_all --skip-generation     # use the answers on disk

Edit final_project/eval/config.json (model ids or revisions) and run this again:
answers are regenerated only for models whose Hub commit changed, judge calls
are cached, and every table, plot and failure example is rebuilt. Perplexity
runs on a GPU (see RUNBOOK_EVAL.md); its CSV is picked up here when present.
"""
import argparse
import time
import traceback

from final_project.eval import common


def step(name, fn, results, required=False):
    start = time.time()
    print(f"\n== {name}", flush=True)
    try:
        fn()
        results[name] = {"ok": True, "seconds": round(time.time() - start, 1)}
    except SystemExit as err:
        results[name] = {"ok": False, "error": str(err)}
        print(f"   {name} skipped: {err}")
        if required:
            raise
    except Exception as err:  # keep going: later steps use whatever results exist
        results[name] = {"ok": False, "error": f"{type(err).__name__}: {err}"}
        traceback.print_exc()
        print(f"   {name} failed: {err}")
        if required:
            raise


def consistency():
    """How many regenerated answers of runs A and B match Laiba's committed answers word for word."""
    from final_project import ROOT
    from final_project.eval import loader

    cfg = common.load_config()
    out = {}
    for key, ref in cfg["generation"].get("reference_answers", {}).items():
        mine, theirs = loader.answers_path(key), ROOT / ref
        if not (mine.exists() and theirs.exists()):
            continue
        if loader.load_meta(key).get("source") == ref:   # the SFT stage's answers are used as they are
            continue
        a = {r["id"]: r for r in loader.load_answers(mine)}
        b = {r["id"]: r for r in loader.load_answers(theirs)}
        same = sum(a[i]["answer"].strip() == b[i]["answer"].strip() for i in a if i in b)
        same_start = sum(a[i]["answer"][:100] == b[i]["answer"][:100] for i in a if i in b)
        out[key] = {"reference": ref, "prompts": len(a), "identical": same, "same_first_100_chars": same_start,
                    "stopped_mine": sum(r["stopped"] for r in a.values()),
                    "stopped_reference": sum(r["stopped"] for r in b.values())}
    common.write_json(common.RESULTS / "generation" / "consistency.json", out)
    print(f"consistency with the SFT stage's answers: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--no-secondary", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    cfg = common.load_config()
    common.setup_hf_home(cfg)
    results = {}

    from final_project.eval import (failures, generate_answers, judge, judge_analysis, metrics, perplexity_run,
                                    plots, q2_analysis)

    if not args.skip_generation:
        def gen():
            for key in common.model_keys(cfg):
                generate_answers.answer(cfg, key)
            generate_answers.tidy_summary(cfg)
        step("answers", gen, results, required=True)
    step("consistency", consistency, results)
    step("metrics", lambda: metrics.run(cfg), results, required=True)
    if not args.skip_judge:
        step("judge", lambda: judge.run(cfg, use_secondary=not args.no_secondary), results)
    step("judge summary", lambda: judge_analysis.run(cfg), results)
    if common.judge_complete("primary") and \
            not (common.RESULTS / "judge" / "human_check.csv").exists():
        step("human check export", lambda: judge_analysis.export_human(cfg), results)
    if (common.RESULTS / "judge" / "human_check.csv").exists():
        step("human agreement", judge_analysis.human_agreement, results)
    step("held-out overlap with the CPT stage", perplexity_run.heldout_overlap, results)
    if (perplexity_run.OUT / perplexity_run.JSON_NAME).exists():
        step("perplexity table", perplexity_run.to_csv, results)
    step("question 2", lambda: q2_analysis.run(cfg), results)
    step("failures", lambda: failures.run(cfg), results)
    step("plots", lambda: plots.run(cfg), results)

    from final_project.report import build
    step("report", lambda: build.run(pdf=not args.no_pdf), results)
    common.write_json(common.RESULTS / "run_all.json", {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                        "steps": results})
    failed = [k for k, v in results.items() if not v["ok"]]
    print(f"\nrun_all finished; steps not completed: {failed or 'none'}")


if __name__ == "__main__":
    main()
