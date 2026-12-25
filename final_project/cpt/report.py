"""Write the CPT results from the measured files, and put them into the report section.

Reads reports/final_project/cpt/ (runs/, perplexity.json, best.json,
probe.json, pilot.json), writes results.md there and replaces the text between
the results markers in docs/final_project/02_continual_pretraining.md. Every
number and every sentence about the results comes from those files.

    python -m final_project.cpt.report
"""
import argparse
import os

from final_project.cpt import common
START, END = "<!-- results:start -->", "<!-- results:end -->"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def link_base(reports, document):
    """How the report section refers to the reports folder."""
    try:
        return os.path.relpath(reports, document.parent).replace("\\", "/")
    except ValueError:  # another drive on Windows
        return reports.as_posix()


def percent(ratio):
    return f"{(ratio - 1) * 100:+.1f}%"


def direction(comparison, min_change=0.0):
    """-1: A has clearly lower perplexity, +1: higher, 0: no difference that counts.

    It counts when the interval excludes "no change" and the change is at least
    min_change. With many documents even a negligible change has a narrow
    interval, hence the second condition.
    """
    low, high = comparison["ci"]
    if abs(comparison["ratio"] - 1) < min_change:
        return 0
    if high < 1:
        return -1
    if low > 1:
        return 1
    return 0


def interval(comparison):
    return f"{percent(comparison['ratio'])} (95% interval {percent(comparison['ci'][0])} to {percent(comparison['ci'][1])})"


def find(perplexity, set_name, model, against):
    for c in perplexity["comparisons"].get(set_name, []):
        if c["model"] == model and c["against"] == against:
            return c
    return None


def answer_question_1(cfg, perplexity):
    """The answer to "does more Urdu help Urdu at the cost of English?", from the held-out comparisons."""
    done = [m for m in cfg["mixes"] if m in perplexity["models"]]
    if len(done) < 2:
        return "Question 1 needs at least two finished mixes."
    low, high = done[0], done[-1]
    urdu = find(perplexity, "heldout_urdu", high, low)
    english = find(perplexity, "heldout_english", high, low)
    smallest, fewest = cfg["report"]["min_change"], cfg["report"]["min_docs"]
    u, e = direction(urdu, smallest), direction(english, smallest)
    docs = min(perplexity["models"][low]["sets"][s]["docs"] for s in ("heldout_urdu", "heldout_english"))

    if docs < fewest:
        verdict = (f"**No verdict: this is a trial run.** Only {docs} held-out documents were scored, "
                   f"and at least {fewest} are needed.")
    elif u == -1 and e == 1:
        verdict = "**Yes.** More Urdu improved Urdu fluency, and English got worse."
    elif u == -1 and e == 0:
        verdict = "**Urdu improved without a measurable cost to English.**"
    elif u == -1:
        verdict = "**No trade-off appeared.** More Urdu improved both Urdu and English perplexity."
    elif u == 0 and e == 1:
        verdict = "**More Urdu did not measurably help Urdu, but it did hurt English.**"
    elif u == 0 and e == 0:
        verdict = "**No measurable difference.** Neither Urdu nor English perplexity changed clearly between the mixes."
    elif u == 0:
        verdict = "**More Urdu did not measurably help Urdu.** English perplexity improved."
    else:
        verdict = "**No.** Urdu perplexity was worse with more Urdu in the mix."

    lines = [verdict, "",
             f"A difference counts when its 95% interval excludes zero and it is at least {smallest:.0%}.", "",
             f"Going from `{low}` to `{high}`, held-out Urdu perplexity changed by {interval(urdu)} "
             f"and held-out English perplexity by {interval(english)}.", ""]
    for name in (low, high):
        u_base = find(perplexity, "heldout_urdu", name, "base")
        e_base = find(perplexity, "heldout_english", name, "base")
        lines.append(f"* Against the base model, `{name}` changed Urdu perplexity by {percent(u_base['ratio'])} "
                     f"and English by {percent(e_base['ratio'])}.")

    def trend(set_name):
        values = [perplexity["models"][m]["sets"][set_name]["ppl"] for m in done]
        if all(b < a for a, b in zip(values, values[1:])):
            return "fell at every step"
        if all(b > a for a, b in zip(values, values[1:])):
            return "rose at every step"
        return "did not move in one direction"

    if len(done) > 2:
        urdu_trend, english_trend = trend("heldout_urdu"), trend("heldout_english")
        lines += ["", f"With more Urdu across the {len(done)} mixes, Urdu perplexity {urdu_trend} "
                      f"and English perplexity {english_trend}."]
        if "one direction" in urdu_trend:
            best = min(done, key=lambda m: perplexity["models"][m]["sets"]["heldout_urdu"]["ppl"])
            lines.append(f"The verdict compares the two ends only; Urdu perplexity was lowest at `{best}`.")
    return "\n".join(lines)


def run_section(runs):
    rows = []
    for name, data in runs.items():
        s = data["summary"]
        share = f"{s['urdu_share']:.1%}" if s.get("urdu_share") is not None else "?"
        resumed = " (resumed)" if s.get("resumed_from_step") else ""
        rows.append([name, s["method"], share, f"{s['steps']:,}", f"{s['tokens_trained']:,}",
                     f"{s['tokens_per_second']:,.0f}", f"{s['seconds_this_session'] / 3600:.2f}{resumed}",
                     s["precision"], s.get("peak_gpu_memory_gb") or "CPU"])
    out = ["### Runs", "", table(["run", "method", "Urdu share", "steps", "tokens trained", "tokens/s",
                                   "hours", "precision", "peak GPU GB"], rows),
           "", f"Device: {', '.join(sorted({d['summary']['device'] for d in runs.values()}))}."]
    losses = []
    for name, data in runs.items():
        s = data["summary"]
        train = [row["loss"] for row in data["log"] if "loss" in row]
        cells = [name, f"{train[-1]:.3f}" if train else "?"]
        for key in ("eval_mix_loss", "eval_urdu_loss", "eval_english_loss"):
            cells.append(f"{s['base_eval'][key]:.3f} → {s['final_eval'][key]:.3f}")
        losses.append(cells)
    out += ["", "### Loss", "", "Validation loss before training (base model) and after it.", "",
            table(["run", "last training loss", "validation, own mix", "validation, Urdu", "validation, English"],
                  losses)]
    return out


def perplexity_section(cfg, perplexity):
    models = perplexity["models"]
    names = [n for n in models]
    rows = []
    for name in names:
        row = [name]
        for set_name in ("heldout_urdu", "heldout_english"):
            v = models[name]["sets"][set_name]
            comparison = find(perplexity, set_name, name, "base")
            row += [f"{v['ppl']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]",
                    percent(comparison["ratio"]) if comparison else ""]
        rows.append(row)
    urdu, english = models[names[0]]["sets"]["heldout_urdu"], models[names[0]]["sets"]["heldout_english"]
    out = ["### Held-out perplexity", "",
           f"Urdu: {urdu['docs']:,} documents, {urdu['tokens']:,} tokens. English: {english['docs']:,} documents, "
           f"{english['tokens']:,} tokens. Lower is better. Intervals are 95% bootstrap intervals over documents.", "",
           table(["model", "Urdu PPL", "vs base", "English PPL", "vs base"], rows)]
    if perplexity.get("max_docs"):
        out += ["", f"**Trial run:** only the first {perplexity['max_docs']} documents of each set were scored."]

    rows = []
    for set_name, lang in (("heldout_urdu", "Urdu"), ("heldout_english", "English")):
        for c in perplexity["comparisons"][set_name]:
            if c["against"] != "base":
                clear = "yes" if direction(c) else "no"
                rows.append([lang, f"{c['model']} vs {c['against']}", interval(c), clear])
    if rows:
        out += ["", "Paired comparisons between mixes (same documents):", "",
                table(["language", "comparison", "change in perplexity", "clear difference"], rows)]

    sources = sorted(urdu["by_source"])
    rows = [[name] + [f"{models[name]['sets']['heldout_urdu']['by_source'][s]['ppl']:.3f}" for s in sources]
            for name in names]
    header = ["model"] + [f"{s} ({urdu['by_source'][s]['docs']:,} docs)" for s in sources]
    out += ["", "Urdu held-out perplexity by corpus source:", "", table(header, rows)]
    return out


def build(cfg):
    reports = common.reports_dir(cfg)
    runs = {}
    for name in cfg["mixes"]:
        data = common.read_json(reports / "runs" / f"{name}.json")
        if data:
            runs[name] = data
    perplexity = common.read_json(reports / "perplexity.json")
    best = common.read_json(reports / "best.json")
    probe = common.read_json(reports / "probe.json")
    pilot = common.read_json(reports / "pilot.json")

    relative = link_base(reports, common.report_doc(cfg))
    out = []
    if pilot:
        rows = [[name, f"skipped: {v['skipped']}", "", ""] if "skipped" in v else
                [name, f"{v['urdu']:.3f}", f"{v['english']:.3f}", f"{v['hours']:.2f}"]
                for name, v in pilot["variants"].items()]
        out += ["### Choosing the settings (pilot)", "",
                f"Short runs on `{pilot['mix']}` with {pilot['train_tokens']:,} tokens each, compared on "
                "validation perplexity only.", "",
                table(["variant", "Urdu val PPL", "English val PPL", "hours"], rows), ""]
    if runs:
        out += run_section(runs) + [""]
    if perplexity:
        out += perplexity_section(cfg, perplexity) + [""]
        out += ["### Answer to question 1", "", answer_question_1(cfg, perplexity), "",
                "Each mix was trained once with one seed. The intervals show how much the result depends on "
                "which documents are scored, not how much it would change with another seed.", ""]
    if best:
        out += ["### Best checkpoint", "",
                f"`{best['best']}`: {best['rule']}. The choice used validation perplexity only.", ""]
        if best.get("candidates_missing"):
            out += [f"Runs not finished when this was chosen: {', '.join(best['candidates_missing'])}.", ""]
    if probe:
        rows = [[name, lang, f"{m['script_share']:.1%}", f"{m['chinese_share']:.1%}", f"{m['repetition']:.1%}"]
                for name, entry in probe["models"].items() for lang, m in entry["metrics"].items()]
        out += ["### What the models write", "",
                "Greedy continuations of ten sentence starts per language. All of them are in "
                f"[probe.md]({relative}/probe.md).", "",
                table(["model", "language", "in the right script", "Chinese characters", "repeated trigrams"], rows), ""]

    figures = [("loss_curves.png", "Training and validation loss"),
               ("monitor_ppl.png", "Validation perplexity per language during training"),
               ("heldout_ppl.png", "Held-out perplexity")]
    present = [(f, caption) for f, caption in figures if (reports / f).exists()]
    if present:
        out += ["### Figures", "",
                "The bars of the last figure show each model's own interval. Whether two models differ is judged "
                "by the paired comparisons above, which can be clear even where these bars overlap.", ""]
        for f, caption in present:
            out += [f"![{caption}]({relative}/{f})", ""]
    return "\n".join(out).strip() if out else "No runs yet."


def insert(document, text):
    head, found_start, rest = document.partition(START)
    _, found_end, tail = rest.partition(END)
    if not (found_start and found_end):
        raise ValueError(f"the document needs the markers {START} and {END}")
    return f"{head}{START}\n{text}\n{END}{tail}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-doc", action="store_true", help="write results.md but leave the report section alone")
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    text = build(cfg)
    document = common.report_doc(cfg)
    path = common.reports_dir(cfg) / "results.md"
    # Figure links in the report section are relative to its folder, not to results.md.
    local = text.replace(link_base(path.parent, document) + "/", "")
    path.write_text("# Continual pre-training results\n\n" + local + "\n", encoding="utf-8", newline="\n")
    if not args.no_doc:
        document.write_text(insert(document.read_text(encoding="utf-8"), text), encoding="utf-8", newline="\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
