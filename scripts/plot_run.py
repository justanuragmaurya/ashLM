"""Plot a run from its own metrics.jsonl: no W&B needed.

    # get a run's folder from the Modal Volume to your Mac (config.json, metrics.jsonl, train.log)
    uv run --with modal modal volume get ashlm ashlm/runs/base/d26 runs/base/

    uv run python -m scripts.plot_run runs/base/d26                 # x axis: training minutes
    uv run python -m scripts.plot_run runs/base/d26 --x tokens      # or: step

Writes into the run folder:
    loss.png       training loss over time (every step faint, smoothed solid) + validation bpb points
    overview.png   four panels, one measure each: train loss, val bpb, learning rate, GPU utilization
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt

from ashlm.runlog import read_metrics

# One validated series color (categorical slot 1) on a white surface; text and grid stay neutral so
# the data is the only colored thing on the page.
SERIES = "#257de0"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

X_LABELS = {"minutes": "training time (minutes)", "tokens": "tokens trained (billions)", "step": "step"}


def style(ax, title: str, ylabel: str, xlabel: str, pad: float = 6) -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold", pad=pad)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=0)


def x_of(record: dict, x: str) -> float:
    if x == "tokens":
        return record.get("tokens", 0) / 1e9
    if x == "minutes":
        return record.get("minutes", 0.0)
    return record["step"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="folder containing metrics.jsonl")
    parser.add_argument("--x", choices=list(X_LABELS), default="minutes")
    args = parser.parse_args()

    records = read_metrics(os.path.join(args.run_dir, "metrics.jsonl"))
    train = [r for r in records if r["kind"] == "train"]
    val = [r for r in records if r["kind"] == "val"]
    assert train, "no training steps logged yet"
    xs = [x_of(r, args.x) for r in train]
    xlabel = X_LABELS[args.x]
    name = os.path.basename(os.path.normpath(args.run_dir))

    # ----- loss.png: the one chart you asked for -----
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.plot(xs, [r["loss"] for r in train], color=SERIES, alpha=0.25, linewidth=0.8)  # every step: noisy
    ax.plot(xs, [r["loss_smooth"] for r in train], color=SERIES, linewidth=1.6)  # smoothed trend
    last = train[-1]
    ax.annotate(f"{last['loss_smooth']:.3f}", (xs[-1], last["loss_smooth"]), xytext=(6, 0),
                textcoords="offset points", va="center", color=TEXT, fontsize=9)
    style(ax, f"{name}: training loss", "loss (nats per token)", xlabel, pad=20)  # room for the note
    ax.text(0, 1.015, "faint: every step   solid: smoothed", transform=ax.transAxes, color=TEXT_MUTED,
            fontsize=8, va="bottom")
    fig.tight_layout()
    loss_path = os.path.join(args.run_dir, "loss.png")
    fig.savefig(loss_path, facecolor="white")
    plt.close(fig)

    # ----- overview.png: one measure per panel, never two scales on one axis -----
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=150)
    ax = axes[0, 0]
    ax.plot(xs, [r["loss_smooth"] for r in train], color=SERIES, linewidth=1.6)
    style(ax, "Training loss (smoothed)", "nats per token", xlabel)
    ax = axes[0, 1]
    if val:
        vx = [x_of(r, args.x) for r in val]
        ax.plot(vx, [r["bpb"] for r in val], color=SERIES, linewidth=1.6, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.0)
        ax.annotate(f"{val[-1]['bpb']:.3f}", (vx[-1], val[-1]["bpb"]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    style(ax, "Validation bits per byte", "bits per byte (lower is better)", xlabel)
    ax = axes[1, 0]
    ax.plot(xs, [r["lr_mult"] for r in train], color=SERIES, linewidth=1.6)
    style(ax, "Learning-rate multiplier", "x base learning rate", xlabel)
    ax = axes[1, 1]
    ax.plot(xs, [r["mfu"] for r in train], color=SERIES, linewidth=1.2)
    style(ax, "GPU utilization (MFU)", "% of peak bf16 FLOPs", xlabel)
    fig.tight_layout()
    overview_path = os.path.join(args.run_dir, "overview.png")
    fig.savefig(overview_path, facecolor="white")
    plt.close(fig)

    print(f"{len(train)} steps, {len(val)} evals -> {loss_path}, {overview_path}")


if __name__ == "__main__":
    main()
