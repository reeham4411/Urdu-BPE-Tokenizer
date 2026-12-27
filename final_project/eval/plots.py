"""Figures for the evaluation, from the result files.

    python -m final_project.eval.plots

Writes PNGs to final_project/eval/plots/. Each model keeps one colour on every
figure (validated categorical slots 1-4 of the reference palette, adjacent
pairs). Bars carry their values as labels, so no reading depends on colour
alone.
"""
import csv

from final_project.eval import common
from final_project.eval.judge import CRITERIA

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TIE = "#9a9a9a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CRITERION_NAMES = {"correctness": "Correctness", "instruction": "Instruction", "language": "Reply language",
                   "fluency": "Fluency", "overall": "Mean of four"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def colour_map(cfg):
    return {k: COLOURS[i % len(COLOURS)] for i, k in enumerate(common.model_keys(cfg))}


def grouped_bars(ax, groups, series, values, colours, labels, fmt="{:.2f}", errors=None, ymax=None):
    """Bars grouped by category; values[s][g]. Thin bars with a small gap, a value on each bar."""
    n = len(series)
    width = 0.8 / n
    for si, s in enumerate(series):
        xs = [g + (si - (n - 1) / 2) * width for g in range(len(groups))]
        ys = [values[s][g] if values[s][g] is not None else 0 for g in range(len(groups))]
        err = None
        if errors:
            err = [[max(ys[g] - errors[s][g][0], 0) for g in range(len(groups))],
                   [max(errors[s][g][1] - ys[g], 0) for g in range(len(groups))]]
        ax.bar(xs, ys, width * 0.88, color=colours[s], label=labels[s], yerr=err,
               error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#555555"}, zorder=3)
        for x, y, raw in zip(xs, ys, [values[s][g] for g in range(len(groups))]):
            if raw is not None:
                ax.text(x, y + (ymax or max(ys + [1])) * 0.012, fmt.format(raw), ha="center", va="bottom",
                        fontsize=6.5, color=TEXT, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    if ymax:
        ax.set_ylim(0, ymax)


def _save(fig, name):
    common.PLOTS.mkdir(parents=True, exist_ok=True)
    path = common.PLOTS / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def metric_rows():
    path = common.RESULTS / "metrics" / "summary.csv"
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick(rows, model, lang, task, key):
    for r in rows:
        if r["model"] == model and r["lang"] == lang and r["task"] == task:
            return None if r[key] in ("", "None") else float(r[key])
    return None


def plot_share(cfg, key, title, ylabel, name):
    plt = _plt()
    rows = metric_rows()
    models = [m for m in common.model_keys(cfg) if any(r["model"] == m for r in rows)]
    groups = [("all", "All prompts"), ("ur", "Urdu prompts"), ("en", "English prompts")]
    values = {m: [None if (v := pick(rows, m, g, "all", key)) is None else 100 * v for g, _ in groups]
              for m in models}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    grouped_bars(ax, groups, models, values, colour_map(cfg), {m: common.label(cfg, m) for m in models},
                 fmt="{:.0f}", ymax=112)
    ax.set_xticklabels([g for _, g in groups])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7.5, ncol=len(models), loc="upper left", bbox_to_anchor=(0, -0.12))
    return _save(fig, name)


def plot_chrf(cfg):
    plt = _plt()
    rows = metric_rows()
    models = [m for m in common.model_keys(cfg) if any(r["model"] == m for r in rows)]
    groups = [("ur", "summarization", "Urdu summary"), ("ur", "translation", "Into Urdu"),
              ("en", "summarization", "English summary"), ("en", "translation", "Into English")]
    values = {m: [pick(rows, m, lang, task, "chrf") for lang, task, _ in groups] for m in models}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    top = max([v for vs in values.values() for v in vs if v is not None] + [10])
    grouped_bars(ax, groups, models, values, colour_map(cfg), {m: common.label(cfg, m) for m in models},
                 fmt="{:.1f}", ymax=top * 1.15)
    ax.set_xticklabels([g for *_, g in groups])
    ax.set_ylabel("chrF (0-100)")
    ax.set_title("chrF against the reference, 10 prompts per bar", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7.5, ncol=len(models), loc="upper left", bbox_to_anchor=(0, -0.12))
    return _save(fig, "chrf.png")


def plot_judge(cfg, role="primary"):
    summary = common.read_json(common.RESULTS / "judge" / "summary.json", {})
    if role not in summary:
        return None
    plt = _plt()
    rows = [r for r in summary[role]["summary"] if r["part"] == "all"]
    models = [m for m in common.model_keys(cfg) if any(r["model"] == m for r in rows)]
    by = {r["model"]: r for r in rows}
    crit = list(CRITERIA)
    values = {m: [by[m][c] for c in crit] for m in models}
    errors = {m: [(by[m][f"{c}_lo"], by[m][f"{c}_hi"]) for c in crit] for m in models}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    grouped_bars(ax, crit, models, values, colour_map(cfg), {m: common.label(cfg, m) for m in models},
                 fmt="{:.1f}", errors=errors, ymax=5.6)
    ax.set_xticklabels([CRITERION_NAMES[c] for c in crit])
    ax.set_ylabel("Mean judge score (1-5)")
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_title(f"Judge scores, 60 prompts per model ({summary[role]['judge']}), 95% bootstrap CI",
                 loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7.5, ncol=len(models), loc="upper left", bbox_to_anchor=(0, -0.12))
    return _save(fig, f"judge_scores_{role}.png")


def plot_pairwise(cfg):
    q2 = common.read_json(common.RESULTS / "q2" / "q2.json", {})
    if "pairwise" not in q2:
        return None
    plt = _plt()
    a, b = cfg["pair"]
    cmap = colour_map(cfg)
    parts = [("all", "All 60 prompts"), ("ur", "Urdu prompts"), ("en", "English prompts")]
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    for y, (part, name) in enumerate(parts):
        c = q2["pairwise"][part]
        segs = [(c["a_wins"], cmap[a], f"{common.label(cfg, a)} better"), (c["ties"], TIE, "Tie"),
                (c["b_wins"], cmap[b], f"{common.label(cfg, b)} better")]
        left = 0
        for value, colour, lab in segs:
            ax.barh(len(parts) - 1 - y, value, left=left, color=colour, height=0.5,
                    edgecolor="white", linewidth=1.5, label=lab if y == 0 else None)
            if value:
                ax.text(left + value / 2, len(parts) - 1 - y, str(value), ha="center", va="center", fontsize=8,
                        color=TEXT)
            left += value
    ax.set_yticks(range(len(parts)))
    ax.set_yticklabels([n for _, n in reversed(parts)])
    ax.set_xlabel("Prompts (win only if the judge agrees in both answer orders)")
    ax.set_title("Head-to-head judge: run A against run B", loc="left", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.35))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return _save(fig, "q2_pairwise.png")


def run(cfg=None):
    cfg = cfg or common.load_config()
    made = [plot_share(cfg, "right_language", "Answers in the expected language (script check)",
                       "Answers (%)", "language_correct.png"),
            plot_share(cfg, "stopped", "Answers that ended by themselves (not cut at 384 tokens)",
                       "Answers (%)", "stop_rate.png"),
            plot_chrf(cfg), plot_judge(cfg, "primary"), plot_judge(cfg, "secondary"), plot_pairwise(cfg)]
    import matplotlib.pyplot as plt
    plt.close("all")
    made = [m for m in made if m]
    print(f"plots: {[p.name for p in made]}")
    return made


if __name__ == "__main__":
    run()
