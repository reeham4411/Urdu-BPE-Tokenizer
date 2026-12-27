"""Summaries of the judge scores, agreement between the two judges, and the human check.

    python -m final_project.eval.judge_analysis              # summaries and judge agreement
    python -m final_project.eval.judge_analysis --export-human
    python -m final_project.eval.judge_analysis --human-agreement

Agreement per criterion: Spearman's rho, Cohen's kappa (unweighted) and
quadratically weighted kappa for the 1-5 scores, Cohen's kappa for the flags,
for all answers and separately for Urdu and English prompts.

The human check exports 20 judged answers, stratified by model and prompt
language, without model names, to results/judge/human_check.csv. Fill in the
human_* columns, then --human-agreement compares them with the primary judge.
"""
import argparse
import csv
import random
from collections import defaultdict

from final_project.eval import common, loader
from final_project.eval.judge import CRITERIA, FLAGS
from final_project.eval.stats import bootstrap_mean_ci

OUT = common.RESULTS / "judge"


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in CRITERIA:
            if k in r and r[k] not in ("", None):
                r[k] = int(r[k])
        for k in FLAGS:
            if k in r and r[k] not in ("", None):
                r[k] = str(r[k]).strip().lower() in ("true", "1", "yes", "y")
    return rows


def summary(rows, samples, seed):
    """Mean of each criterion and flag rate per model, overall and per prompt language, with 95% CIs."""
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], "all"].append(r)
        groups[r["model"], r["lang"]].append(r)
        groups[r["model"], f"{r['lang']}-{r['task']}"].append(r)
    for (model, part), items in sorted(groups.items()):
        entry = {"model": model, "part": part, "n": len(items)}
        for k in CRITERIA:
            mean, lo, hi = bootstrap_mean_ci([r[k] for r in items], samples, seed)
            entry[k], entry[f"{k}_lo"], entry[f"{k}_hi"] = mean, lo, hi
        entry["overall"] = round(sum(sum(r[k] for k in CRITERIA) / len(CRITERIA) for r in items) / len(items), 3)
        for k in FLAGS:
            entry[k] = round(sum(r[k] for r in items) / len(items), 3)
        out.append(entry)
    return out


def agreement(a_rows, b_rows):
    """Agreement between two sets of judgements of the same answers."""
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score

    b_index = {(r["model"], r["id"]): r for r in b_rows}
    pairs = [(a, b_index[(a["model"], a["id"])]) for a in a_rows if (a["model"], a["id"]) in b_index]
    result = {}
    for part in ("all", "ur", "en"):
        sel = [(a, b) for a, b in pairs if part == "all" or a["lang"] == part]
        if len(sel) < 5:
            continue
        entry = {"n": len(sel)}
        for k in CRITERIA:
            x, y = [a[k] for a, _ in sel], [b[k] for _, b in sel]
            rho = spearmanr(x, y).statistic if len(set(x)) > 1 and len(set(y)) > 1 else None
            entry[k] = {
                "spearman": None if rho is None else round(float(rho), 3),
                "kappa": round(float(cohen_kappa_score(x, y, labels=[1, 2, 3, 4, 5])), 3),
                "kappa_quadratic": round(float(cohen_kappa_score(x, y, labels=[1, 2, 3, 4, 5],
                                                                 weights="quadratic")), 3),
                "exact": round(sum(i == j for i, j in zip(x, y)) / len(x), 3),
                "within_1": round(sum(abs(i - j) <= 1 for i, j in zip(x, y)) / len(x), 3),
                "mean_a": round(sum(x) / len(x), 3), "mean_b": round(sum(y) / len(y), 3)}
        for k in FLAGS:
            x, y = [a[k] for a, _ in sel], [b[k] for _, b in sel]
            entry[k] = {"kappa": round(float(cohen_kappa_score(x, y, labels=[False, True])), 3),
                        "agree": round(sum(i == j for i, j in zip(x, y)) / len(x), 3),
                        "rate_a": round(sum(x) / len(x), 3), "rate_b": round(sum(y) / len(y), 3)}
        result[part] = entry
    return result


def export_human(cfg, n=None):
    """A blind, stratified sample of judged answers for a human to score."""
    primary = read_csv(OUT / "scores_primary.csv")
    if not primary or not common.judge_complete("primary"):
        raise SystemExit("the primary judge has not scored every answer yet; run the judge first")
    n = n or cfg["human_check"]["n"]
    answers = loader.load_all(cfg)
    prompts = {p["id"]: p for p in common.load_prompts()}
    rng = random.Random(cfg["seed"])
    cells = defaultdict(list)
    for r in primary:
        cells[r["model"], r["lang"]].append(r)
    keys = sorted(cells)
    for k in keys:
        rng.shuffle(cells[k])
    chosen, round_no = [], 0
    while len(chosen) < n:
        added = False
        for k in keys:
            if round_no < len(cells[k]) and len(chosen) < n:
                chosen.append(cells[k][round_no])
                added = True
        if not added:
            break
        round_no += 1
    rng.shuffle(chosen)
    rows, key_rows = [], []
    for i, r in enumerate(chosen, 1):
        item = f"H{i:02d}"
        idx = [p for p in prompts].index(r["id"])
        ans = answers[r["model"]][idx]
        p = prompts[r["id"]]
        rows.append({"item": item, "prompt_id": r["id"], "lang": r["lang"], "task": r["task"],
                     "expected_lang": p["expected_lang"], "prompt": p["prompt"], "reference": p.get("reference") or "",
                     "answer": ans["answer"], "stopped_by_itself": ans["stopped"],
                     **{f"human_{k}": "" for k in CRITERIA}, **{f"human_{k}": "" for k in FLAGS}, "human_notes": ""})
        key_rows.append({"item": item, "model": r["model"], "prompt_id": r["id"]})
    path = OUT / "human_check.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:   # BOM so Excel shows Urdu correctly
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT / "human_check_key.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(key_rows[0]))
        writer.writeheader()
        writer.writerows(key_rows)
    print(f"wrote {path} ({len(rows)} answers); scores 1-5, flags true/false; key in human_check_key.csv")


def human_agreement():
    path = OUT / "human_check.csv"
    with open(path, encoding="utf-8-sig") as fh:
        human = list(csv.DictReader(fh))
    with open(OUT / "human_check_key.csv", encoding="utf-8") as fh:
        key = {r["item"]: r for r in csv.DictReader(fh)}
    filled = [h for h in human if all(str(h[f"human_{k}"]).strip() for k in CRITERIA)]
    if not filled:
        raise SystemExit(f"no rows of {path} have all four human scores filled in yet")
    rows = []
    for h in filled:
        k = key[h["item"]]
        row = {"model": k["model"], "id": h["prompt_id"], "lang": h["lang"]}
        for c in CRITERIA:
            row[c] = int(h[f"human_{c}"])
        for f in FLAGS:
            row[f] = str(h[f"human_{f}"]).strip().lower() in ("true", "1", "yes", "y")
        rows.append(row)
    primary = read_csv(OUT / "scores_primary.csv")
    result = agreement(primary, rows)
    result["filled_rows"] = len(filled)
    common.write_json(OUT / "human_agreement.json", result)
    print(f"human vs primary judge on {len(filled)} answers:")
    for c in CRITERIA:
        a = result.get("all", {}).get(c, {})
        print(f"  {c}: exact {a.get('exact')}, within 1 {a.get('within_1')}, spearman {a.get('spearman')}")
    return result


def run(cfg=None):
    cfg = cfg or common.load_config()
    samples, seed = cfg["bootstrap_samples"], cfg["seed"]
    out = {}
    for role in ("primary", "secondary"):
        rows = read_csv(OUT / f"scores_{role}.csv")
        if rows and common.judge_complete(role):
            out[role] = {"judge": rows[0]["judge"], "summary": summary(rows, samples, seed)}
    if "primary" in out and "secondary" in out:
        out["agreement"] = agreement(read_csv(OUT / "scores_primary.csv"), read_csv(OUT / "scores_secondary.csv"))
    pairs = read_csv(OUT / "pairwise.csv") if common.judge_complete("pairwise") else []
    if pairs:
        counts = defaultdict(lambda: defaultdict(int))
        for r in pairs:
            for part in ("all", r["lang"], f"{r['lang']}-{r['task']}"):
                counts[part][r["result"]] += 1
                counts[part]["consistent"] += r["consistent"] == "True"
                counts[part]["n"] += 1
        out["pairwise"] = {"pair": cfg["pair"], "counts": {k: dict(v) for k, v in counts.items()}}
    out["coverage"] = common.judge_coverage()
    common.write_json(OUT / "summary.json", out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--export-human", action="store_true")
    parser.add_argument("--human-agreement", action="store_true")
    args = parser.parse_args()
    cfg = common.load_config()
    if args.export_human:
        export_human(cfg)
    elif args.human_agreement:
        human_agreement()
    else:
        run(cfg)


if __name__ == "__main__":
    main()
