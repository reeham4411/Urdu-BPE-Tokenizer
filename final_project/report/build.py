"""Fill the final report from the result files and print it to PDF.

    python -m final_project.report.build
    python -m final_project.report.build --no-pdf

report.md holds the text with placeholders: {{name}} for a number or a
sentence, {{table:name}} for a table and {{fig:file.png}} for a figure from
final_project/eval/plots/. Every value is read from a result file; anything
that does not exist yet is shown as PENDING. Writes report_built.md,
report.html and report.pdf (headless Chrome or Edge, as in Assignment 1).
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from final_project import ROOT
from final_project.eval import common

HERE = ROOT / "final_project" / "report"
REPORTS = ROOT / "final_project" / "reports"
RES = common.RESULTS
PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")
PENDING = '<span class="pending">PENDING</span>'


def pending(what):
    return f'<span class="pending">PENDING: {what}</span>'


# ---------------------------------------------------------------- formatting

def n(x):
    return f"{int(round(x)):,}"


def pct(x, digits=0):
    return "n/a" if x is None else f"{100 * float(x):.{digits}f}%"


def f2(x, d=2):
    return "n/a" if x is None else f"{float(x):.{d}f}"


def signed(x, d=2):
    return "n/a" if x is None else f"{float(x):+.{d}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def join_and(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- context

class Context:
    def __init__(self):
        self.cfg = common.load_config()
        self.labels = {k: v["label"] for k, v in self.cfg["models"].items()}
        self.prompts = common.load_prompts()
        self.urdu = common.read_json(REPORTS / "urdu_prep.json", {})
        self.english = common.read_json(REPORTS / "english_prep.json", {})
        self.mixes = common.read_json(REPORTS / "cpt_mixes.json", {})
        self.sft = common.read_json(REPORTS / "sft.json", {})
        self.dstats = common.read_json(REPORTS / "data_stats.json", {})
        self.sft_runs = {k: (common.read_json(REPORTS / "sft" / "runs" / f"{k}.json", {}) or {}).get("summary")
                         for k in ("sft_cpt", "sft_base")}
        self.cpt_ppl = common.read_json(REPORTS / "cpt" / "perplexity.json")
        self.cpt_best = common.read_json(REPORTS / "cpt" / "best.json", {})
        self.cpt_runs = {m: (common.read_json(REPORTS / "cpt" / "runs" / f"{m}.json", {}) or {}).get("summary")
                         for m in (self.cpt_ppl or {}).get("models", {}) if m != "base"}
        self.cpt_mixes_run = common.read_json(REPORTS / "cpt" / "data" / "cpt_mixes.json", {})
        self.overlap = common.read_json(RES / "perplexity" / "heldout_overlap.json", {})
        self.metrics = read_csv(RES / "metrics" / "summary.csv")
        self.judges = common.read_json(RES / "judge" / "judges.json", {})
        self.selection = common.read_json(RES / "judge" / "selection.json", {})
        self.jsum = common.read_json(RES / "judge" / "summary.json", {})
        self.human = common.read_json(RES / "judge" / "human_agreement.json")
        self.q2 = common.read_json(RES / "q2" / "q2.json", {})
        self.fail = common.read_json(RES / "failures" / "failures.json", {})
        self.ppl = read_csv(RES / "perplexity" / "perplexity.csv")
        self.cost = common.read_json(RES / "judge" / "cost.json", {})
        self.consistency = common.read_json(RES / "generation" / "consistency.json", {})
        self.meta = {k: common.read_json(RES / "generation" / "responses" / f"{k}.meta.json", {})
                     for k in self.cfg["models"]}
        self.models = [k for k in self.cfg["models"] if self.meta.get(k)]
        self.prov = self.q2.get("provenance", {}) if isinstance(self.q2.get("provenance"), dict) else {}

    def metric(self, model, lang, task, key):
        for r in self.metrics:
            if r["model"] == model and r["lang"] == lang and r["task"] == task:
                v = r.get(key)
                return None if v in ("", "None", None) else float(v)
        return None

    def judge_row(self, role, model, part="all"):
        for r in self.jsum.get(role, {}).get("summary", []):
            if r["model"] == model and r["part"] == part:
                return r
        return None


# ---------------------------------------------------------------- values

def values(c):
    v = {}
    cfg = c.cfg
    a, b = cfg["pair"]
    v["url_run_a"] = f"https://huggingface.co/{cfg['models'][a]['hf_id']}"
    v["url_run_b"] = f"https://huggingface.co/{cfg['models'][b]['hf_id']}"
    tpw = c.dstats.get("tokens_per_word", {})
    v["qwen_tpw_ur"] = f2(tpw.get("urdu", {}).get("qwen_per_word")) if tpw else PENDING
    v["qwen_tpw_en"] = f2(tpw.get("english", {}).get("qwen_per_word")) if tpw else PENDING
    v["bpe_tpw_ur"] = f2(tpw.get("urdu", {}).get("urdu_bpe_per_word")) if tpw else PENDING

    # data
    v["urdu_train_docs"] = n(c.urdu["train"]["docs_out"]) if c.urdu else PENDING
    v["urdu_train_tokens"] = f"{c.urdu['train']['tokens_out'] / 1e6:.1f}M" if c.urdu else PENDING
    v["english_pool_tokens"] = f"{c.english['splits']['train']['tokens'] / 1e6:.1f}M" if c.english else PENDING
    v["cpt_budget"] = f"{c.mixes['train_tokens'] / 1e6:.0f}M" if c.mixes else PENDING
    v["urdu_heldout_docs"] = n(c.urdu["heldout"]["docs_out"]) if c.urdu else PENDING
    v["urdu_heldout_tokens"] = n(c.urdu["heldout"]["tokens_out"]) if c.urdu else PENDING
    v["english_heldout_docs"] = n(c.english["splits"]["heldout"]["docs"]) if c.english else PENDING
    v["english_heldout_tokens"] = n(c.english["splits"]["heldout"]["tokens"]) if c.english else PENDING
    if c.sft:
        v["sft_train"] = n(c.sft["train"]["examples"])
        v["sft_val"] = n(c.sft["val"]["examples"])
        v["sft_ur_share"] = pct(c.sft["train"]["by_group"]["ur"] / c.sft["train"]["examples"])
    else:
        v["sft_train"] = v["sft_val"] = v["sft_ur_share"] = PENDING

    # CPT
    v["cpt_section"] = cpt_section(c)
    v["cpt_run_budget"] = (f"{c.cpt_mixes_run['train_tokens'] / 1e6:.0f}M" if c.cpt_mixes_run else PENDING)

    # SFT
    sa, sb = c.sft_runs.get("sft_cpt"), c.sft_runs.get("sft_base")
    if sa and sb:
        v["sft_lora_r"] = sa["lora"]["r"]
        v["sft_lr"] = f"{sa['train']['learning_rate']:g}"
        v["sft_examples"] = n(sa["data"]["train"]["examples"])
        v["sft_epochs"] = sa["train"]["epochs"]
        v["sft_steps"] = sa["steps"]
        v["sft_tokens"] = n(sa["tokens_trained"])
    else:
        for k in ("sft_lora_r", "sft_lr", "sft_examples", "sft_epochs", "sft_steps", "sft_tokens"):
            v[k] = PENDING
    cm = c.prov.get("cpt_model")
    v["run_a_start"] = (f"the best CPT model ({mix_name(cm['name'])}, `{cm['hf_id']}`)" if cm
                        else "the best CPT model " + PENDING)

    # evaluation setup
    langs = {"ur": 0, "en": 0}
    for p in c.prompts:
        langs[p["lang"]] += 1
    with_ref = sum(bool(p.get("reference")) for p in c.prompts)
    v["n_prompts"] = len(c.prompts)
    v["prompt_mix"] = (f"{langs['ur']} in Urdu and {langs['en']} in English, each with 10 QA, 10 summarisation "
                       f"and 10 translation prompts ({with_ref} with a reference answer)")
    any_meta = next((m for m in c.meta.values() if m), None)
    v["rep_penalty"] = any_meta["settings"]["repetition_penalty"] if any_meta else PENDING
    v["max_new_tokens"] = any_meta["settings"]["max_new_tokens"] if any_meta else PENDING
    v["model_revisions"] = join_and(f"{c.labels[k]} `{c.meta[k]['revision'][:7]}`" for k in c.models) \
        if c.models else PENDING
    src = {k: c.meta[k].get("source") for k in c.models}
    mine = [k for k in c.models if not src[k]]
    sft = [k for k in c.models if src[k]]
    rev = lambda ks: join_and(f"{c.labels[k]} `{c.meta[k]['revision'][:7]}`" for k in ks)
    if sft:
        v["generation_note"] = (f"{join_and(c.labels[k] for k in mine)} were answered on our CPU from exact Hub "
                                f"commits ({rev(mine)}). For {join_and(c.labels[k] for k in sft)} we use the answers "
                                "the SFT stage generated with the same script and settings on an Apple GPU from the "
                                f"weights published as {rev(sft)}.")
    else:
        v["generation_note"] = f"All answers were generated on the same CPU from exact Hub commits ({rev(c.models)})."
    v["judge_setup"] = judge_setup(c)
    v["judge_agreement_text"] = agreement_text(c)
    v["q2_provenance_text"] = q2_provenance(c)
    v["q2_pairwise_text"] = q2_pairwise(c)
    v["q2_conclusion"] = q2_conclusion(c)
    v["failure_text"] = (("Counts come from the automatic checks and the primary judge's flags; the examples are "
                          if c.jsum.get("primary") else "Counts come from the automatic checks only; hallucination "
                          "and forgetting need the judge and are not counted. The examples are ") + (
                         "picked by fixed rules (most severe first). Three examples per type and model are in "
                         "`final_project/eval/results/failures/failures.md`.")) if c.fail else "No failure analysis was run."
    v["failure_examples"] = failure_examples(c)
    v["demo_link"] = ""
    v["limitations"] = limitations(c)
    v["conclusion"] = conclusion(c)
    v["status_banner"] = status_banner(c)
    return v


def mix_name(name):
    """ur90_en10 -> 90/10 mix"""
    try:
        ur, en = name.split("_")
        return f"{ur[2:]}/{en[2:]} mix"
    except ValueError:
        return name


def change_text(ratio, ci):
    """Percent change with its 95% interval, for example "-2.8% (95% interval -3.1% to -2.4%)"."""
    return f"{(ratio - 1) * 100:+.1f}% (95% interval {(ci[0] - 1) * 100:+.1f}% to {(ci[1] - 1) * 100:+.1f}%)"


def cpt_section(c):
    p, best = c.cpt_ppl, c.cpt_best.get("best")
    if not (p and best and c.cpt_runs.get(best)):
        return pending("the CPT section")
    runs = c.cpt_runs
    r = runs[best]
    sets = p["models"]["base"]["sets"]
    hu, he = sets["heldout_urdu"], sets["heldout_english"]
    steps = {x["steps"] for x in runs.values() if x}
    tokens = [x["tokens_trained"] for x in runs.values() if x]
    text = (f"The planned budget did not fit the deadline, so the three mixes were trained on a reduced budget on "
            f"one {r['device']} GPU: LoRA rank {r['lora']['r']}, learning rate {r['train']['learning_rate']:g}, "
            f"{join_and(str(x) for x in sorted(steps))} steps and {min(tokens) / 1e6:.2f}M to "
            f"{max(tokens) / 1e6:.2f}M tokens per mix, with the same settings and seed for each. These runs drew "
            f"their Urdu text from the earlier corpus split and scored perplexity on {n(hu['docs'])} Urdu "
            f"documents ({n(hu['tokens'])} tokens) and {n(he['docs'])} English documents ({n(he['tokens'])} "
            "tokens) that were not trained on.\n\n")
    rows = []
    comps = p["comparisons"]
    for m in p["models"]:
        u, e = p["models"][m]["sets"]["heldout_urdu"], p["models"][m]["sets"]["heldout_english"]
        cu = next((x for x in comps["heldout_urdu"] if x["model"] == m and x["against"] == "base"), None)
        ce = next((x for x in comps["heldout_english"] if x["model"] == m and x["against"] == "base"), None)
        rows.append(["Qwen2.5-0.5B (base)" if m == "base" else mix_name(m), f"{f2(u['ppl'])} [{f2(u['ci'][0])}, {f2(u['ci'][1])}]",
                     f"{(cu['ratio'] - 1) * 100:+.1f}%" if cu else "", f"{f2(e['ppl'])} [{f2(e['ci'][0])}, "
                     f"{f2(e['ci'][1])}]", f"{(ce['ratio'] - 1) * 100:+.1f}%" if ce else ""])
    text += ("Held-out perplexity of the CPT models, with 95% bootstrap intervals over documents.\n\n" +
             md_table(["Model", "Urdu PPL", "vs base", "English PPL", "vs base"], rows) + "\n\n")
    mixes = sorted(m for m in p["models"] if m != "base")
    lo, hi = mixes[0], mixes[-1]
    cu = next((x for x in comps["heldout_urdu"] if x["model"] == hi and x["against"] == lo), None)
    ce = next((x for x in comps["heldout_english"] if x["model"] == hi and x["against"] == lo), None)
    vs_base_u = [x["ratio"] for x in comps["heldout_urdu"] if x["against"] == "base"]
    vs_base_e = [x["ratio"] for x in comps["heldout_english"] if x["against"] == "base"]
    if cu and ce:
        more_urdu_helps = cu["ci"][1] < 1
        english_worse = ce["ci"][0] > 1
        text += (f"Going from the {mix_name(lo)} to the {mix_name(hi)} changed Urdu perplexity by "
                 f"{change_text(cu['ratio'], cu['ci'])} and English perplexity by {change_text(ce['ratio'], ce['ci'])}, "
                 "measured on the same documents. Against the base model every mix lowered Urdu perplexity by "
                 f"{(1 - max(vs_base_u)) * 100:.1f}% to {(1 - min(vs_base_u)) * 100:.1f}%, while English changed by "
                 f"{(min(vs_base_e) - 1) * 100:+.1f}% to {(max(vs_base_e) - 1) * 100:+.1f}%. ")
        if more_urdu_helps and english_worse:
            text += ("**Answer to Q1:** yes. More Urdu in CPT gave lower Urdu perplexity and slightly higher English "
                     "perplexity, but the differences between mixes are small next to the gain over the base model, "
                     "and each mix was trained once with one seed. ")
        else:
            text += ("**Answer to Q1:** the mixes do not show a clear trade-off at this budget; each was trained "
                     "once with one seed. ")
    text += (f"The selection rule ({c.cpt_best.get('rule')}) picked the {mix_name(best)}, which run A starts from.")
    return text


JUDGE_NOT_RUN = ("The judge was built but could not score the answers: the OpenAI key had no credits and the Gemini free tier allows 20 requests per model per day, against about 600 calls for a full run. It was piloted on the few answers the quota allowed to check the prompt and the JSON parsing; those partial scores are not used as results. The rubric, the prompts and the cached client are in `final_project/eval/` (`rubric.md`, `judge.py`), ready to run once a key has billing. The comparison below therefore rests on the automatic checks, chrF and the CPT stage's perplexity.")


def judge_setup(c):
    if not c.jsum.get("primary"):
        return ("Each answer was to be scored 1 to 5 by an LLM judge on correctness, instruction following, reply "
                "language and fluency, with flags for hallucination, wrong language, code-switching and "
                "repetition, one anonymised answer per call at temperature 0, plus a head-to-head check of run A "
                "against run B in both answer orders. " + JUDGE_NOT_RUN)
    p = c.judges.get("primary", {})
    s = c.judges.get("secondary")
    text = (f"The primary judge is `{p.get('model')}`" + (f" and the second judge `{s['model']}`" if s else "") +
            ". Each call sees the task, the expected reply language, the prompt, the reference and whether the "
            "answer stopped by itself, plus one answer. The model name is never shown and the answers are judged "
            "in a random order")
    temps = {j.get("temperature") for j in c.judges.values()}
    text += ", at temperature 0. " if temps == {0} else ". "
    text += ("It writes a short reason, then scores correctness, instruction following, reply language and "
             "fluency from 1 to 5 and sets four flags (hallucination, wrong language, code-switching, repetition "
             "or no stop). The rubric is in `final_project/eval/rubric.md`. ")
    if c.cfg["judge"].get("pairwise"):
        text += ("The primary judge also compares run A and run B head to head on each prompt, twice with the "
                 "answer order swapped. ")
    if c.selection.get("primary_fallback_reason"):
        skipped = [s["model"] for s in c.selection.get("skipped", []) if s["role"] == "primary"]
        text += (f"The planned OpenAI judge could not be used: every candidate ({join_and(skipped)}) refused "
                 "calls because the API key had no credits. A Gemini model on the free tier is the primary judge "
                 "until the OpenAI run is repeated. ")
    unfinished = []
    for role, name in (("primary", "primary judge"), ("secondary", "second judge"), ("pairwise", "head-to-head check")):
        cov = c.judges.get(role)
        if cov and "judged" in cov and not cov.get("complete"):
            unfinished.append(f"the {name} {n(cov['judged'])} of {n(cov['expected'])}")
    if unfinished:
        why = (" because the daily request quota of the free tier ran out" if c.judges.get("quota_used_up") else "")
        text += (f"The judge run stopped{why}: so far {join_and(unfinished)} items are scored. Partial scores are "
                 "not used in this report; every call is cached, so a later run continues where this one "
                 "stopped. ")
    spent = c.cost.get("total_usd_all_runs_estimate")
    if spent is not None:
        text += f"Estimated judge cost at list prices: {spent:.2f} USD."
    return text


def agreement_text(c):
    ag = c.jsum.get("agreement")
    parts = []
    if ag and "all" in ag:
        allc = ag["all"]
        parts.append(
            f"The two judges agree within one point on {pct(allc['correctness']['within_1'])} of correctness scores "
            f"(quadratic kappa {f2(allc['correctness']['kappa_quadratic'])}, Spearman "
            f"{f2(allc['correctness']['spearman'])}) and on {pct(allc['fluency']['within_1'])} of fluency scores "
            f"(quadratic kappa {f2(allc['fluency']['kappa_quadratic'])}).")
        if "ur" in ag and "en" in ag:
            ku = ag["ur"]["correctness"]["kappa_quadratic"]
            ke = ag["en"]["correctness"]["kappa_quadratic"]
            if ku is not None and ke is not None and ku < ke - 0.1:
                parts.append(f"Agreement is lower on Urdu prompts (quadratic kappa {f2(ku)} against {f2(ke)} on "
                             "English), so the Urdu judge scores are less certain.")
            else:
                parts.append(f"On correctness the quadratic kappa is {f2(ku)} on Urdu prompts and {f2(ke)} on "
                             "English prompts.")
    elif c.jsum.get("primary"):
        parts.append("Only one judge finished, so there are no agreement figures.")
    if c.human:
        h = c.human.get("all", {})
        parts.append(f"On {c.human.get('filled_rows')} answers scored by a team member, the primary judge's "
                     f"correctness score is within one point of the human score on "
                     f"{pct(h.get('correctness', {}).get('within_1'))}.")
    elif c.jsum.get("primary"):
        parts.append("The human check of 20 judged answers was not done in time.")
    return " ".join(parts)


def q2_provenance(c):
    p = c.prov
    a, b = c.cfg["pair"]
    if not p.get("runs"):
        return pending("provenance of runs A and B")
    ra, rb = p["runs"][a], p["runs"][b]
    cm = p.get("cpt_model") or {}
    text = (f"Run A starts from the best CPT model ({mix_name(cm.get('name', '?'))}, {cm.get('steps')} CPT steps on "
            f"{(cm.get('tokens_trained') or 0) / 1e6:.1f}M tokens), followed by a {ra['steps']}-step SFT on "
            f"{n(ra['train_examples'])} conversations. Run B gets the same SFT on the base model. The results below "
            "hold only for these reduced budgets. ")
    if cm and not cm.get("matches_run_a_start"):
        text += pending("check: run A's training log names another starting model than the CPT stage's best model. ")
    text += (f"Before SFT, run A's starting model already had a lower validation loss on the SFT replies than the "
             f"base model ({f2(ra['val_loss_before'], 3)} against {f2(rb['val_loss_before'], 3)}, a gap of "
             f"{f2(p['gap_before'], 3)}). After SFT the gap was {f2(p['gap_after'], 3)}: SFT lowered the loss by "
             f"{f2(p['sft_gain_a'], 3)} for run A and {f2(p['sft_gain_b'], 3)} for run B. ")
    text += ("Each comparison below pairs the two answers to the same prompt: A - B is the mean difference with a "
             "95% paired bootstrap interval.")
    return text


Q2_ROWS = [("metrics", "right_language", "all", "Right reply language", "pct"),
           ("metrics", "right_language", "ur", "Right reply language, Urdu prompts", "pct"),
           ("metrics", "stopped", "all", "Stopped by itself", "pct"),
           ("metrics", "loop", "all", "Looping", "pct"),
           ("metrics", "stray_script", "all", "Stray scripts", "pct"),
           ("metrics", "chrf", "ur", "chrF, Urdu prompts", "num"),
           ("metrics", "chrf", "en", "chrF, English prompts", "num"),
           ("judge_primary", "correctness", "all", "Judge: correctness", "num"),
           ("judge_primary", "instruction", "all", "Judge: instruction", "num"),
           ("judge_primary", "language", "all", "Judge: reply language", "num"),
           ("judge_primary", "fluency", "all", "Judge: fluency", "num"),
           ("judge_primary", "overall", "ur", "Judge: mean of four, Urdu prompts", "num"),
           ("judge_primary", "overall", "en", "Judge: mean of four, English prompts", "num"),
           ("judge_primary", "hallucination", "all", "Judge: hallucination", "pct")]


def q2_lookup(c, source, key, part):
    if source == "metrics":
        return c.q2.get("metrics", {}).get(part, {}).get(key)
    return c.q2.get(source, {}).get("comparison", {}).get(part, {}).get(key)


def q2_means(c, source, key, part, model):
    if source == "metrics":
        return c.metric(model, part, "all", key)
    if key == "overall":
        r = c.judge_row("primary", model, part)
        return r["overall"] if r else None
    r = c.judge_row("primary", model, part)
    return r.get(key) if r else None


def table_q2(c):
    a, b = c.cfg["pair"]
    if not c.q2.get("metrics"):
        return pending("Q2 table")
    rows = []
    for source, key, part, name, kind in Q2_ROWS:
        res = q2_lookup(c, source, key, part)
        if not res or res.get("n", 0) == 0:
            continue
        ma, mb = q2_means(c, source, key, part, a), q2_means(c, source, key, part, b)
        if kind == "pct":
            vals = (pct(ma), pct(mb), f"{100 * res['mean_diff']:+.0f} pts [{100 * res['lo']:+.0f}, {100 * res['hi']:+.0f}]")
        else:
            vals = (f2(ma), f2(mb), f"{res['mean_diff']:+.2f} [{res['lo']:+.2f}, {res['hi']:+.2f}]")
        rows.append([name, *vals, f2(res["p"], 3)])
    return md_table(["Measure", "Run A", "Run B", "A - B [95% CI]", "p"], rows)


def significant(c):
    """(name, a_better) for every Q2 row whose interval excludes zero."""
    lower = set(c.q2.get("lower_is_better", []))
    out = []
    for source, key, part, name, _ in Q2_ROWS:
        res = q2_lookup(c, source, key, part)
        if res and res.get("n") and res["lo"] is not None and (res["lo"] > 0 or res["hi"] < 0):
            a_higher = res["mean_diff"] > 0
            out.append((name, a_higher != (key in lower)))
    return out


def q2_pairwise(c):
    pw = c.q2.get("pairwise", {}).get("all")
    if not pw:
        return ""
    ur, en = c.q2["pairwise"].get("ur", {}), c.q2["pairwise"].get("en", {})
    return (f"Head to head, the judge preferred run A on {pw['a_wins']} prompts and run B on {pw['b_wins']}, with "
            f"{pw['ties']} ties (exact sign test p = {f2(pw['sign_test_p'], 3)}); a preference counts only when it "
            f"holds in both answer orders or one order is a tie. It gave the same verdict in both orders on "
            f"{pw['consistent']} of {pw['n']} prompts. On Urdu prompts the split is {ur.get('a_wins')} to "
            f"{ur.get('b_wins')} ({ur.get('ties')} ties) and on English prompts {en.get('a_wins')} to "
            f"{en.get('b_wins')} ({en.get('ties')} ties).")


def q2_conclusion(c):
    if not c.q2.get("metrics"):
        return ""
    sig = significant(c)
    better = [s for s, good in sig if good]
    worse = [s for s, good in sig if not good]
    text = f"With {len(c.prompts)} prompts the intervals are wide. "
    if not sig:
        text += "No difference between run A and run B in the table excludes zero at the 95% level. "
    else:
        if better:
            text += f"Run A is better beyond the 95% interval on: {join_and(s.lower() for s in better)}. "
        if worse:
            text += f"Run A is worse beyond the 95% interval on: {join_and(s.lower() for s in worse)}. "
        text += "On every other measure the interval includes zero. "
    judge_sig = [s for s, _ in sig if s.startswith("Judge")]
    overall = q2_lookup(c, "judge_primary", "overall", "all")
    if overall and overall.get("n"):
        if overall["lo"] > 0:
            verdict = "the judge rates run A's answers higher overall, so CPT before SFT helped in this setup"
        elif overall["hi"] < 0:
            verdict = "the judge rates run A's answers lower overall, so CPT before SFT did not help in this setup"
        else:
            verdict = ("the judge's overall scores do not separate the two runs, so this setup cannot show that "
                       "CPT before SFT improves the answers, even though run A predicts the reference replies "
                       "better (lower validation loss)")
        text += f"Answer to Q2: {verdict}."
    else:
        text += ("Answer to Q2: on the automatic checks above, " + q2_auto_verdict(c) + " Without judge scores we "
                 "cannot say whether the answers are better in content, so this answer is limited to language, "
                 "stopping, looping and overlap with the reference.")
    return text


def q2_auto_verdict(c):
    sig = significant(c)
    better = [s for s, good in sig if good]
    worse = [s for s, good in sig if not good]
    if not sig:
        return ("run A (CPT then SFT) and run B (SFT only) cannot be told apart at the 95% level, so this setup "
                "does not show that CPT before SFT helps, even though run A has the lower validation loss on the "
                "SFT replies.")
    if better and not worse:
        return "run A is better on " + join_and(s.lower() for s in better) + ", so CPT before SFT helped there."
    if worse and not better:
        return ("the only measure that separates the runs beyond the 95% interval is " + join_and(s.lower() for s in worse)
                + ", where run A is worse, so these checks give no sign that CPT before SFT helped.")
    return ("the evidence is mixed: run A is better on " + join_and(s.lower() for s in better) + " and worse on "
            + join_and(s.lower() for s in worse) + ".")


def failure_examples(c):
    if not c.fail:
        return ""
    names = {"hallucination": "Hallucination", "code_switching": "Code-switching",
             "wrong_language": "Wrong reply language", "forgetting": "Forgetting English",
             "repetition": "Repetition or no stop", "stray_script": "Stray scripts"}
    order = [c.cfg["final_model"], *[k for k in c.cfg["models"] if k != c.cfg["final_model"]]]
    lines = []
    for kind, title in names.items():
        found = c.fail.get(kind, {})
        model = next((m for m in order if m in found and found[m]["examples"]), None)
        if not model:
            continue
        e = found[model]["examples"][0]
        answer = e["answer"] if len(e["answer"]) <= 150 else e["answer"][:150] + " ..."
        lines.append(f"- **{title}** ({c.labels[model]}, `{e['id']}`): \"{answer}\" {e['why']}")
    return "\n".join(lines)


def limitations(c):
    items = []
    cm = c.prov.get("cpt_model")
    sa = c.sft_runs.get("sft_cpt")
    if cm and sa:
        items.append(f"Both training stages ran on reduced budgets: CPT on about {cm['tokens_trained'] / 1e6:.0f}M "
                     f"tokens per mix ({cm['steps']} steps) instead of 30M, and SFT on {sa['steps']} steps over "
                     f"{n(sa['data']['train']['examples'])} conversations instead of 49,000 for two epochs. "
                     "Each run was trained once with one seed.")
    ov = c.overlap.get("cpt_val_urdu") if c.overlap else None
    if ov and ov.get("found") and c.ppl:
        items.append(f"The first {ov['docs']} of the {c.overlap['full_heldout_docs']} Urdu held-out documents in "
                     "the perplexity table were the CPT stage's validation set, which picked the best mix. They were "
                     "never trained on, but the choice of run A's starting model saw them.")
    items.append(f"One seed per run and {len(c.prompts)} prompts (10 per language and task), so per-task numbers "
                 "rest on 10 answers and the intervals are wide.")
    if not c.jsum.get("primary"):
        items.append("No LLM judge or human scores: the judge could not run for lack of API quota, so answer "
                     "quality beyond language, stopping, looping and chrF is not measured.")
    elif c.selection.get("primary_fallback_reason"):
        items.append("The judge is a Gemini model on the free tier, not the planned OpenAI model, and both judges "
                     "come from the same provider. LLM judges can be lenient or inconsistent on Urdu.")
    if not c.human and c.jsum.get("primary"):
        items.append("The human check of the judge was not done.")
    items.append("The script check cannot tell Urdu from other languages in Arabic script (Arabic, Persian, "
                 "Punjabi), and counts names and loanwords in Latin script as code-switching.")
    srcs = c.urdu.get("train", {}).get("tokens_by_source", {}) if c.urdu else {}
    if srcs:
        total = sum(srcs.values())
        items.append(f"The data statistics label {pct(srcs.get('wikipedia_dump', 0) / total)} of the Urdu training "
                     "tokens as Wikipedia dump text, but the CPT data was built from the earlier corpus split, "
                     "which holds no dump text (issue 1 in `final_project/eval/ISSUES_FOR_TEAM.md`). The source "
                     "shares in the data section are therefore wrong; token totals are not affected.")
    items.append(f"Answers use a repetition penalty of {c.meta[c.models[0]]['settings']['repetition_penalty']} "
                 "(as in the SFT stage), which breaks loops but can push odd words into an answer." if c.models
                 else "Decoding settings pending.")
    cons = c.consistency
    if cons:
        parts = [f"{c.labels.get(k, k)} {v['identical']} of {v['prompts']}" for k, v in cons.items()]
        items.append("Runs A and B were answered again on our CPU from the Hub weights (stored in bf16); the "
                     f"answers match the SFT stage's answers word for word for {join_and(parts)} prompts, so small "
                     "numerical differences change some greedy outputs.")
    src = {k: c.meta[k].get("source") for k in c.models}
    if any(src.values()):
        from_sft = [c.labels[k] for k in c.models if src[k]]
        mine = [c.labels[k] for k in c.models if not src[k]]
        items.append(f"The answers of {join_and(from_sft)} come from the SFT stage (Apple GPU, fp32, local weights), "
                     f"while {join_and(mine)} were answered on our CPU from the Hub weights, with the same script "
                     "and decoding settings. Small numerical differences between devices can change some greedy "
                     "outputs.")
    if not c.ppl:
        items.append("Held-out perplexity of the final models (Instruct, run A and run B) was not measured in "
                     "time; the notebook for it is `final_project/eval/notebooks/perplexity_kaggle.ipynb`.")
    return "\n".join(f"- {i}" for i in items)


def conclusion(c):
    final = c.cfg["final_model"]
    if final not in c.models:
        return pending("conclusion")
    others = [k for k in c.models if k != final]
    rl = {k: c.metric(k, "all", "all", "right_language") for k in c.models}
    parts = [f"{c.labels[final]} answers in the expected language on {pct(rl[final])} of prompts, against "
             + join_and(f"{pct(rl[k])} for {c.labels[k]}" for k in others) + "."]
    jr = {k: c.judge_row("primary", k) for k in c.models}
    if all(jr.values()):
        parts.append(f"Its mean judge score is {f2(jr[final]['overall'])} out of 5, against "
                     + join_and(f"{f2(jr[k]['overall'])} for {c.labels[k]}" for k in others) + ".")
    best = max((k for k in c.models if jr.get(k)), key=lambda k: jr[k]["overall"], default=None)
    if best and best != final:
        parts.append(f"{c.labels[best]} has the highest mean judge score, so our reduced-budget model does not yet "
                     "beat the strongest baseline.")
    q = q2_conclusion(c)
    if "Answer to Q2:" in q:
        parts.append(q.split("Answer to Q2:")[1].strip().capitalize())
    parts.append("Full-budget CPT and SFT runs, judge scores and final-model perplexity are needed before these "
                 "conclusions can be taken as final.")
    return " ".join(parts)


def status_banner(c):
    missing = []
    if not c.cpt_ppl:
        missing.append("CPT runs 2 and 3 and the CPT section")
    if not c.ppl:
        missing.append("held-out perplexity of the final models")
    if not c.jsum.get("primary"):
        missing.append("judge scores")
    elif not c.jsum.get("secondary"):
        missing.append("second judge")
    if not c.human:
        missing.append("human check of the judge")
    return ""   # gaps are stated in the text and the limitations, not in a banner
    if not missing:
        return ""
    return (f'<p class="pending"><b>Draft built {time.strftime("%Y-%m-%d")}.</b> Still PENDING: '
            f"{join_and(missing)}. Every number is filled in from the result files by "
            f"<code>python -m final_project.report.build</code>.</p>")


# ---------------------------------------------------------------- tables

def tables(c):
    t = {}
    if c.mixes:
        t["cpt_mixes"] = md_table(["Mix", "Urdu tokens", "English tokens", "Urdu share", "Documents (ur / en)"], [
            [name, n(m["train"]["ur"]["tokens"]), n(m["train"]["en"]["tokens"]), pct(m["train"]["urdu_share"]),
             f"{n(m['train']['ur']['docs'])} / {n(m['train']['en']['docs'])}"] for name, m in c.mixes["mixes"].items()])
    sa, sb = c.sft_runs.get("sft_cpt"), c.sft_runs.get("sft_base")
    if sa and sb:
        t["sft_runs"] = md_table(["Run", "Starts from", "Steps", "Val. loss before", "Val. loss after"], [
            ["A (CPT then SFT)", "CPT, " + (mix_name(c.prov["cpt_model"]["name"]) if c.prov.get("cpt_model")
                                            else "best mix"), sa["steps"], f2(sa["base_eval"]["eval_loss"], 3),
             f2(sa["final_eval"]["eval_loss"], 3)],
            ["B (SFT only)", "Qwen2.5-0.5B", sb["steps"], f2(sb["base_eval"]["eval_loss"], 3),
             f2(sb["final_eval"]["eval_loss"], 3)]])
    if c.metrics:
        rows = []
        for k in c.models:
            rows.append([c.labels[k], pct(c.metric(k, "ur", "all", "right_language")),
                         pct(c.metric(k, "en", "all", "right_language")), pct(c.metric(k, "all", "all", "stopped")),
                         pct(c.metric(k, "all", "all", "loop")), pct(c.metric(k, "all", "all", "stray_script")),
                         pct(c.metric(k, "ur", "all", "code_switch"), 1), f2(c.metric(k, "ur", "all", "chrf"), 1),
                         f2(c.metric(k, "en", "all", "chrf"), 1)])
        t["auto_metrics"] = ("Automatic checks, 60 prompts per model (30 per language; chrF over the 20 summary "
                             "and translation prompts per language).\n\n" + md_table(
                                 ["Model", "Right lang. (ur)", "Right lang. (en)", "Stopped", "Looping",
                                  "Stray script", "Code-switch (ur)", "chrF (ur)", "chrF (en)"], rows))
    if c.jsum.get("primary"):
        sec = "secondary" in c.jsum
        rows = []
        for k in c.models:
            r = c.judge_row("primary", k)
            if not r:
                continue
            row = [c.labels[k], f2(r["correctness"]), f2(r["instruction"]), f2(r["language"]), f2(r["fluency"]),
                   f2(r["overall"]), pct(r["hallucination"])]
            if sec:
                r2 = c.judge_row("secondary", k)
                row.append(f2(r2["overall"]) if r2 else "n/a")
            rows.append(row)
        header = ["Model", "Correct.", "Instruct.", "Language", "Fluency", "Mean", "Halluc."]
        if sec:
            header.append(f"Mean ({c.jsum['secondary']['judge']})")
        t["judge_scores"] = (f"Judge scores (1-5) from `{c.jsum['primary']['judge']}`, mean over 60 answers per "
                             "model; hallucination is the share of answers flagged.\n\n" + md_table(header, rows))
    else:
        t["judge_scores"] = ""
    if c.ppl:
        by = {(r["model"], r["set"]): r for r in c.ppl}
        order = ["base", *[k for k in c.cfg["models"] if k != "base"], *c.cfg.get("perplexity_models", {})]
        rows = []
        for k in dict.fromkeys(order):
            u, e = by.get((k, "heldout_urdu")), by.get((k, "heldout_english"))
            if not (u and e):
                continue
            label = c.labels.get(k) or c.cfg.get("perplexity_models", {}).get(k, {}).get("label", k)
            rows.append([label, f"{f2(u['ppl'])} [{f2(u['ppl_lo'])}, {f2(u['ppl_hi'])}]",
                         f"{float(u['change_vs_base_pct']):+.1f}%", f2(u["bits_per_byte"], 3),
                         f"{f2(e['ppl'])} [{f2(e['ppl_lo'])}, {f2(e['ppl_hi'])}]",
                         f"{float(e['change_vs_base_pct']):+.1f}%", f2(e["bits_per_byte"], 3)])
        t["perplexity"] = ("Held-out perplexity with 95% bootstrap intervals (method of the CPT stage).\n\n" +
                           md_table(["Model", "Urdu PPL", "vs base", "Urdu bits/byte", "English PPL", "vs base",
                                     "English bits/byte"], rows))
    else:
        t["perplexity"] = ("Held-out perplexity of Instruct, run A and run B was not measured in time; section 3 "
                           "gives the CPT stage's perplexity for the base model and the three mixes.")
    t["q2"] = table_q2(c)
    if c.fail:
        names = [("hallucination", "Hallucination"), ("code_switching", "Code-switching"),
                 ("wrong_language", "Wrong language"), ("forgetting", "Forgetting English"),
                 ("repetition", "Repetition / no stop"), ("stray_script", "Stray scripts")]
        rows = []
        if not c.jsum.get("primary"):
            names = [x for x in names if x[0] not in ("hallucination", "forgetting")]
        for kind, title in names:
            rows.append([title] + [str(c.fail.get(kind, {}).get(k, {}).get("count", 0))
                                   if kind != "forgetting" or k == c.cfg["final_model"] else "-" for k in c.models])
        t["failures"] = ("Answers with each failure, out of 60 per model.\n\n" +
                         md_table(["Failure", *[c.labels[k] for k in c.models]], rows))
    else:
        t["failures"] = pending("failure table")
    return t


# ---------------------------------------------------------------- assembly

def fill(template, c):
    vals = values(c)
    tabs = tables(c)

    def sub(match):
        key = match.group(1).strip()
        if key.startswith("table:"):
            return tabs.get(key[6:], pending(f"table {key[6:]}"))
        if key.startswith("fig:"):
            name = key[4:]
            path = common.PLOTS / name
            return f"![{name}](../eval/plots/{name})" if path.exists() else ""
        return str(vals.get(key, pending(key)))

    return PLACEHOLDER.sub(sub, template)


def to_html(md_text):
    import markdown

    from assignment1.report.build_report import CSS

    css = CSS + "\nimg { max-width: 86%; }\n.pending { color: #a00; font-weight: 600; }\n"
    body = markdown.markdown(md_text, extensions=["tables", "md_in_html"])
    return ("<!doctype html><html><head><meta charset='utf-8'><title>Adapting Qwen2.5-0.5B to Urdu and English"
            f"</title><style>{css}</style></head><body>{body}</body></html>")


def run(pdf=True):
    c = Context()
    text = fill((HERE / "report.md").read_text(encoding="utf-8"), c)
    (HERE / "report_built.md").write_text(text, encoding="utf-8", newline="\n")
    html = HERE / "report.html"
    html.write_text(to_html(text), encoding="utf-8")
    pending_count = text.count("PENDING")
    info = {"pending_markers": pending_count}
    if pdf:
        from assignment1.report.build_report import page_count, print_pdf

        out = HERE / "report.pdf"
        try:
            print_pdf(html, out)
            info["pages"] = page_count(out)
        except SystemExit as err:
            info["pdf_error"] = str(err)
    print(f"report: {HERE / 'report_built.md'}; {info}")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    run(pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
