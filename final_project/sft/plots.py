"""Loss curves of the two SFT runs.

    python -m final_project.sft.plots

    loss_curves.png   training loss and validation loss (on the replies) of run A and run B

Both runs train on the same data for the same number of steps, so their curves
share the axes. Step 0 is the starting model before fine-tuning.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from final_project.cpt.plots import save  # noqa: E402  (also applies the shared figure style)
from final_project.sft import common  # noqa: E402

RUN_COLORS = {"sft_cpt": "#0f4a96", "sft_base": "#f47230"}
OTHER = "#9c9c9c"


def load_logs(cfg):
    logs = {}
    for name in cfg["runs"]:
        data = common.read_json(common.reports_dir(cfg) / "runs" / f"{name}.json")
        if data:
            logs[name] = data["log"]
    return logs


def series(log, key):
    points = [(row["step"], row[key]) for row in log if key in row]
    return [p[0] for p in points], [p[1] for p in points]


def loss_curves(logs, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, (key, title) in zip(axes, (("loss", "Training loss"), ("eval_loss", "Validation loss"))):
        for name, log in logs.items():
            x, y = series(log, key)
            style = {"marker": "o", "markersize": 5, "markeredgecolor": "white"} if key == "eval_loss" else {}
            ax.plot(x, y, color=RUN_COLORS.get(name, OTHER), linewidth=2, label=common.LABELS.get(name, name),
                    **style)
        ax.set_title(title)
        ax.set_xlabel("optimizer step")
    axes[0].set_ylabel("loss per reply token")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(names))
    fig.tight_layout(w_pad=3)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_config_args(parser)
    args = parser.parse_args()
    cfg = common.config_from_args(args)

    logs = load_logs(cfg)
    if not logs:
        raise SystemExit("nothing to plot yet")
    path = common.reports_dir(cfg) / "loss_curves.png"
    loss_curves(logs, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
