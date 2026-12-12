"""Generate the schematic figures used by report/REPORT.md."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.optimization import config, evaluator  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#dbeafe"
GREEN = "#dcfce7"
AMBER = "#fef3c7"
GREY = "#f1f5f9"


def _box(ax, x, y, text, width=0.34, height=0.10, colour=BLUE, fontsize=10):
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            linewidth=1.2,
            edgecolor="#334155",
            facecolor=colour,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.2,
            color="#334155",
            shrinkA=2,
            shrinkB=2,
        )
    )


def encoding_figure():
    labels = [
        "WM\n(gene 0)",
        "DW\n(gene 1)",
        "EV0\n(2)",
        "EV1\n(3)",
        "EV2\n(4)",
        "EV3\n(5)",
        "WH0\n(6)",
        "WH1\n(7)",
        "WH2\n(8)",
    ]
    values = evaluator.baseline_chromosome()
    bounds = [
        (job["earliest_start"], job["latest_start"]) for job in config.JOBS
    ]
    colours = [GREEN, GREEN, AMBER, AMBER, AMBER, AMBER, BLUE, BLUE, BLUE]
    figure, axis = plt.subplots(figsize=(12, 3.2))
    axis.set_xlim(-0.6, len(labels) - 0.4)
    axis.set_ylim(-0.9, 1.2)
    axis.axis("off")
    for index, (label, value, (low, high), colour) in enumerate(
        zip(labels, values, bounds, colours)
    ):
        axis.add_patch(
            FancyBboxPatch(
                (index - 0.42, -0.25),
                0.84,
                0.62,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                linewidth=1.2,
                edgecolor="#334155",
                facecolor=colour,
            )
        )
        axis.text(index, 0.30, label, ha="center", va="center", fontsize=9)
        axis.text(
            index,
            0.02,
            str(value),
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
        )
        axis.text(
            index,
            -0.48,
            f"[{low}, {high}]",
            ha="center",
            va="center",
            fontsize=8,
            color="#475569",
        )
    axis.annotate(
        "",
        xy=(-0.48, 0.72),
        xytext=(5.48, 0.72),
        arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.2),
    )
    axis.text(2.5, 0.82, "interruptible EV chunks (4 genes)", ha="center", fontsize=9)
    axis.annotate(
        "",
        xy=(5.52, 0.72),
        xytext=(8.48, 0.72),
        arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.2),
    )
    axis.text(7.0, 0.82, "interruptible WH chunks (3 genes)", ha="center", fontsize=9)
    axis.text(
        4.0,
        -0.82,
        "Example: baseline chromosome. Each gene is a start slot; bounds are "
        "[earliest_start, latest_start].",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    figure.tight_layout()
    return figure


def pipeline_figure():
    figure, axis = plt.subplots(figsize=(12, 3.4))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    boxes = [
        (0.10, "Data + config\nappliances, prices,\nsolar/base load"),
        (0.32, "Evaluator\n(frozen)\ncost, peak, violations"),
        (0.54, "GA / MA\noperators + local\nsearch"),
        (0.76, "Experiments\nCSV evidence\n+ statistics"),
        (0.94, "Plots + report\nPNG figures and\nMarkdown report"),
    ]
    for x, text in boxes:
        _box(axis, x, 0.55, text, width=0.17, height=0.30, colour=GREY, fontsize=9)
    for left, right in zip(boxes, boxes[1:]):
        _arrow(axis, (left[0] + 0.085, 0.55), (right[0] - 0.085, 0.55))
    axis.text(
        0.5,
        0.12,
        "One shared evaluation budget; all reported numbers come from saved CSVs.",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    figure.tight_layout()
    return figure


def _flow(axis, steps, title):
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.set_title(title, fontsize=13, fontweight="bold")
    y_positions = [0.90 - index * 0.135 for index in range(len(steps))]
    for y, text in zip(y_positions, steps):
        colour = AMBER if text.startswith("Local search") else BLUE
        _box(axis, 0.5, y, text, width=0.62, height=0.095, colour=colour, fontsize=9)
    for upper, lower in zip(y_positions, y_positions[1:]):
        _arrow(axis, (0.5, upper - 0.055), (0.5, lower + 0.055))
    return axis


def ga_flow_figure():
    steps = [
        "Initialise population (random starts inside each window)",
        "Evaluate fitness = cost + 10*peak + 1000*violations",
        "Budget reached?  Yes -> return best-so-far",
        "Select parents (tournament / roulette / rank)",
        "Crossover (one-point / two-point / uniform)",
        "Mutate (random reset / shift / swap) and clamp",
        "Survivor selection (generational / mu+lambda / steady) + elitism",
    ]
    figure, axis = plt.subplots(figsize=(9, 8))
    _flow(axis, steps, "GA control flow")
    figure.tight_layout()
    return figure


def ma_flow_figure():
    steps = [
        "Initialise population (same seed as GA)",
        "Evaluate fitness = cost + 10*peak + 1000*violations",
        "Budget reached?  Yes -> return best-so-far",
        "Local search top-k individuals (shift +/-1..3; group shift)",
        "Replace individual if improved (Lamarckian)",
        "Select parents, crossover, mutate and clamp",
        "Survivor selection (generational / mu+lambda / steady) + elitism",
    ]
    figure, axis = plt.subplots(figsize=(9, 8))
    _flow(axis, steps, "MA control flow")
    figure.tight_layout()
    return figure


def before_after_figure():
    chromosome = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    baseline = evaluator.baseline_net_profile()
    optimized = evaluator.net_profile(chromosome)
    baseline_result = evaluator.evaluate(evaluator.baseline_chromosome())
    optimized_result = evaluator.evaluate(chromosome)
    hours = list(range(config.SLOTS_PER_DAY))
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(hours, baseline, marker="o", label="baseline", color="#94a3b8")
    axis.plot(hours, optimized, marker="s", label="optimised", color="#2563eb")
    axis.fill_between(hours, optimized, alpha=0.12, color="#2563eb")
    axis.set_xlabel("Hour (slot 0 = 00:00)")
    axis.set_ylabel("Net import (kW)")
    axis.set_title("Before/after example, ToU prices")
    axis.set_xticks(hours)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper left")
    axis.annotate(
        f"baseline: cost {baseline_result['cost']:.2f}, "
        f"peak {baseline_result['peak']:.2f} kW",
        xy=(19, baseline[19]),
        xytext=(10.5, 10.4),
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color="#64748b"),
    )
    axis.annotate(
        f"optimised: cost {optimized_result['cost']:.2f}, "
        f"peak {optimized_result['peak']:.2f} kW",
        xy=(10, optimized[10]),
        xytext=(1.5, 8.2),
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color="#2563eb"),
    )
    price_axis = axis.twinx()
    price_axis.step(
        hours, config.PRICES, where="mid",
        color="#dc2626", linestyle="--", alpha=0.7, label="price",
    )
    price_axis.set_ylabel("Price (relative units/kWh)", color="#dc2626")
    price_axis.tick_params(axis="y", labelcolor="#dc2626")
    figure.tight_layout()
    return figure


def main():
    figures = {
        "encoding": encoding_figure(),
        "pipeline": pipeline_figure(),
        "ga_flow": ga_flow_figure(),
        "ma_flow": ma_flow_figure(),
        "before_after_example": before_after_figure(),
    }
    for name, figure in figures.items():
        path = OUT / f"{name}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        print(path)


if __name__ == "__main__":
    main()
