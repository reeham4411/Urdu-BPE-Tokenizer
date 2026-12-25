"""Figures for the CPT section of the report.

    loss_curves.png   training and validation loss of every run
    monitor_ppl.png   Urdu and English validation perplexity during training
    heldout_ppl.png   final held-out perplexity with 95% intervals

The mixes are ordered (more and more Urdu), so they use one blue ramp from
light to dark, and the base model is grey.

    python -m final_project.cpt.plots
"""
import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from final_project.cpt import common  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASE_COLOR = "#9c9c9c"
MIX_COLORS = ["#84b9f3", "#257de0", "#0f4a96"]
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "ytick.major.size": 0, "legend.frameon": False,
})


def mix_color(cfg, name):
    return MIX_COLORS[cfg["mixes"].index(name) % len(MIX_COLORS)]


def label(name):
    """ur70_en30 -> 70/30 Urdu/English."""
    if name == "base":
        return "base"
    urdu, english = name.replace("ur", "").split("_en")
    return f"{urdu}/{english}"


def load_logs(cfg):
    logs = {}
    for name in cfg["mixes"]:
        data = common.read_json(common.reports_dir(cfg) / "runs" / f"{name}.json")
        if data:
            logs[name] = data["log"]
    return logs


def token_unit(logs):
    """Millions of tokens for real runs, thousands for trial runs."""
    most = max(row["tokens"] for log in logs.values() for row in log)
    return (1e6, "millions") if most >= 2e6 else (1e3, "thousands")


def series(log, key, unit):
    points = [(row["tokens"] / unit, row[key]) for row in log if key in row]
    return [p[0] for p in points], [p[1] for p in points]


def end_labels(ax, items):
    """Write each line's name after its last point, pushing labels apart if they would collide."""
    low, high = ax.get_ylim()
    gap = (high - low) * 0.07
    placed = None
    for x, y, text in sorted(items, key=lambda item: item[1]):
        at = y if placed is None else max(y, placed + gap)
        placed = at
        ax.annotate(text, (x, at), xytext=(5, 0), textcoords="offset points", va="center", color=INK, fontsize=8,
                    annotation_clip=False)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def loss_curves(cfg, logs, path):
    fig, axes = plt.subplots(1, len(logs), figsize=(3.1 * len(logs), 2.8), sharey=True, squeeze=False)
    unit, unit_name = token_unit(logs)
    for ax, (name, log) in zip(axes[0], logs.items()):
        x, y = series(log, "loss", unit)
        ax.plot(x, y, color=TRAIN_COLOR, linewidth=2, label="training")
        x, y = series(log, "eval_mix_loss", unit)
        ax.plot(x, y, color=VAL_COLOR, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                label="validation (same mix)")
        ax.set_title(f"{label(name)} Urdu/English")
        ax.set_xlabel(f"training tokens ({unit_name})")
    axes[0][0].set_ylabel("loss per token")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, path)


def monitor_ppl(cfg, logs, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    unit, unit_name = token_unit(logs)
    for ax, (lang, title) in zip(axes, (("urdu", "Urdu"), ("english", "English"))):
        ends = []
        for name, log in logs.items():
            x, y = series(log, f"eval_{lang}_loss", unit)
            y = [math.exp(v) for v in y]
            ax.plot(x, y, color=mix_color(cfg, name), linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", label=f"{label(name)} Urdu/English")
            ends.append((x[-1], y[-1], label(name)))
        end_labels(ax, ends)
        ax.set_title(f"{title} validation perplexity")
        ax.set_xlabel(f"training tokens ({unit_name})")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(names))
    fig.tight_layout(w_pad=4)
    save(fig, path)


def heldout_ppl(cfg, perplexity, path):
    names = [n for n in ["base", *cfg["mixes"]] if n in perplexity["models"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, (set_name, title) in zip(axes, (("heldout_urdu", "Urdu"), ("heldout_english", "English"))):
        values = [perplexity["models"][n]["sets"][set_name] for n in names]
        heights = [v["ppl"] for v in values]
        errors = [[max(v["ppl"] - v["ci"][0], 0) for v in values], [max(v["ci"][1] - v["ppl"], 0) for v in values]]
        colors = [BASE_COLOR if n == "base" else mix_color(cfg, n) for n in names]
        ax.bar(range(len(names)), heights, width=0.6, color=colors, yerr=errors,
               error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for i, v in enumerate(values):
            ax.annotate(f"{v['ppl']:.2f}", (i, v["ci"][1]), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(names)), [label(n) for n in names])
        ax.set_ylim(0, max(v["ci"][1] for v in values) * 1.15)
        ax.set_title(f"{title} held-out perplexity")
        ax.set_xlabel("model (Urdu/English share)")
    fig.tight_layout(w_pad=3)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)
    reports = common.reports_dir(cfg)

    logs = load_logs(cfg)
    if logs:
        loss_curves(cfg, logs, reports / "loss_curves.png")
        monitor_ppl(cfg, logs, reports / "monitor_ppl.png")
    perplexity = common.read_json(reports / "perplexity.json")
    if perplexity:
        heldout_ppl(cfg, perplexity, reports / "heldout_ppl.png")
    if not logs and not perplexity:
        raise SystemExit("nothing to plot yet")
    print(f"figures written to {reports}")


if __name__ == "__main__":
    main()
