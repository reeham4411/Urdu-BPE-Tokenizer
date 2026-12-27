"""Write the SFT results from the measured files into the report section.

    python -m final_project.sft.report

Reads final_project/reports/sft/, writes results.md there and replaces the text
between the results markers in final_project/docs/03_supervised_finetuning.md.
Every number comes from those files.
"""
import argparse
import math

from assignment1.tools.markdown import table
from final_project.cpt.report import END, START, insert, link_base
from final_project.sft import common


def hours(summary):
    resumed = " (resumed)" if summary.get("resumed_from_step") else ""
    return f"{summary['seconds_this_session'] / 3600:.2f}{resumed}"


def run_section(runs):
    rows = []
    for name, data in runs.items():
        s = data["summary"]
        rows.append([f"{name}: {s['label']}", f"`{s['start_model']}`", s["method"], f"{s['data']['train']['examples']:,}",
                     f"{s['steps']:,}", f"{s['tokens_trained']:,}", hours(s), s["precision"],
                     s.get("peak_gpu_memory_gb") or "CPU"])
    out = ["### Runs", "",
           table(["run", "starts from", "method", "training examples", "steps", "tokens trained", "hours",
                  "precision", "peak GPU GB"], rows),
           "", f"Device: {', '.join(sorted({d['summary']['device'] for d in runs.values()}))}."]
    dropped = {name: d["summary"]["data"]["train"]["dropped_too_long"] for name, d in runs.items()}
    if any(dropped.values()):
        out += ["", "Examples longer than the context were left out rather than cut: "
                + ", ".join(f"{n:,} in {name}" for name, n in dropped.items()) + "."]
    losses = []
    for name, data in runs.items():
        s = data["summary"]
        train = [row["loss"] for row in data["log"] if "loss" in row]
        losses.append([name, f"{train[-1]:.3f}" if train else "?",
                       f"{s['base_eval']['eval_loss']:.3f}", f"{s['final_eval']['eval_loss']:.3f}"])
    out += ["", "### Loss", "",
            "Loss per reply token; prompts are not scored. Validation is the same 2% split of the SFT data for "
            "both runs, scored with the same tokenizer, so the two runs compare directly.", "",
            table(["run", "last training loss", "validation loss before", "validation loss after"], losses)]
    return out


def question_2(runs):
    """What the loss says about question 2. The judge in stage 4 gives the answer."""
    if not {"sft_cpt", "sft_base"} <= set(runs):
        return None
    a = runs["sft_cpt"]["summary"]["final_eval"]["eval_loss"]
    b = runs["sft_base"]["summary"]["final_eval"]["eval_loss"]
    if abs(a - b) < 0.01:
        verdict = "The two runs ended at practically the same validation loss"
    elif a < b:
        verdict = "Run A (CPT then SFT) ended at a lower validation loss than run B (SFT only)"
    else:
        verdict = "Run B (SFT only) ended at a lower validation loss than run A (CPT then SFT)"
    return (f"{verdict}. Validation loss: run A {a:.3f}, run B {b:.3f} (perplexity on the replies "
            f"{math.exp(a):.2f} and {math.exp(b):.2f}). Loss only shows how well each model predicts the reference replies. Whether "
            "the answers are better is decided by the LLM judge in stage 4, from the answers below.")


def responses_section(responses, relative):
    rows = []
    for name, entry in responses["models"].items():
        for lang, s in entry["summary"].items():
            if lang == "all":
                continue
            rows.append([name, lang, f"{s['right_language']:.0%}", f"{s['stopped']:.0%}", f"{s['chinese_share']:.1%}",
                         f"{s['answer_tokens']:.0f}"])
    settings = responses["settings"]
    return ["### Answers to the evaluation prompts", "",
            f"Greedy decoding, repetition penalty {settings.get('repetition_penalty', 1.0)}, "
            f"at most {settings['max_new_tokens']} new tokens. All answers are in "
            f"[responses.md]({relative}/responses.md) and, one file per model, in `responses/`.", "",
            table(["model", "prompts in", "right reply language", "stopped by itself", "Chinese characters",
                   "avg answer tokens"], rows)]


def build(cfg):
    reports = common.reports_dir(cfg)
    runs = {}
    for name in cfg["runs"]:
        data = common.read_json(reports / "runs" / f"{name}.json")
        if data:
            runs[name] = data
    responses = common.read_json(reports / "responses.json")
    hub = common.read_json(reports / "hub.json")
    relative = link_base(reports, common.report_doc(cfg))

    out = []
    if runs:
        out += run_section(runs) + [""]
        answer = question_2(runs)
        if answer:
            out += ["### First look at question 2", "", answer, ""]
    if responses:
        out += responses_section(responses, relative) + [""]
    if hub:
        out += ["### Models on the Hugging Face Hub", "",
                table(["run", "repository"], [[name, url] for name, url in hub["repos"].items()]), ""]
    if (reports / "loss_curves.png").exists():
        out += ["### Figures", "", f"![Training and validation loss]({relative}/loss_curves.png)", ""]
    return "\n".join(out).strip() if out else "No runs yet."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-doc", action="store_true", help="write results.md but leave the report section alone")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    text = build(cfg)
    document = common.report_doc(cfg)
    path = common.reports_dir(cfg) / "results.md"
    local = text.replace(link_base(path.parent, document) + "/", "")
    path.write_text("# Supervised fine-tuning results\n\n" + local + "\n", encoding="utf-8", newline="\n")
    if not args.no_doc:
        document.write_text(insert(document.read_text(encoding="utf-8"), text), encoding="utf-8", newline="\n")
    print(f"wrote {path}")



if __name__ == "__main__":
    main()
