"""All figures, regenerated from saved CSVs without running optimisation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.optimization import config

RESULTS_DIR = Path("results")
COLORS = plt.cm.tab20.colors


def _read(results_dir, name):
    path = Path(results_dir) / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run the matching src.experiments subcommand first"
        )
    return pd.read_csv(path)


def convergence_generation_figure(results_dir=RESULTS_DIR, algorithm="GA"):
    data = _read(results_dir, "convergence_generations.csv")
    data = data[data["algorithm"] == algorithm]
    grouped = data.groupby("generation")["best_so_far"].agg(["mean", "min", "max"])
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(grouped.index, grouped["mean"], label="Mean best-so-far")
    axis.fill_between(
        grouped.index,
        grouped["min"],
        grouped["max"],
        alpha=0.25,
        label="Min-max band across seeds",
    )
    axis.set_xlabel("Generation")
    axis.set_ylabel("Best-so-far objective (lower is better)")
    axis.set_title(
        f"{algorithm} convergence, x-axis: generations (tou, "
        f"{data['seed'].nunique()} seeds)"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def convergence_comparison_figure(results_dir=RESULTS_DIR):
    data = _read(results_dir, "convergence_evaluations.csv")
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for algorithm in ("GA", "MA"):
        selected = data[data["algorithm"] == algorithm]
        grouped = selected.groupby("evaluation")["best_so_far"].mean()
        axis.plot(grouped.index, grouped.values, label=f"{algorithm} mean")
    axis.set_xlabel("Evaluations (shared budget)")
    axis.set_ylabel("Best-so-far objective (lower is better)")
    axis.set_title("GA vs MA convergence, x-axis: evaluations")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def history_figure(histories):
    """Best-so-far lines for in-memory GA/MA histories (GUI helper)."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for algorithm, history in histories.items():
        axis.plot(
            [entry["generation"] for entry in history],
            [entry["best_so_far"] for entry in history],
            label=algorithm,
        )
    axis.set_xlabel("Generation")
    axis.set_ylabel("Best-so-far objective (lower is better)")
    axis.set_title("Convergence, x-axis: generations")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def profile_figure(profile, scenario="tou"):
    """Stacked appliance bars, net load, price and solar for one scenario."""
    appliances = list(config.APPLIANCES)
    hours = profile["hour"]
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for axis, prefix, title in (
        (axes[0], "baseline", "Baseline"),
        (axes[1], "optimized", "Optimized"),
    ):
        bottom = pd.Series(0.0, index=profile.index)
        for index, name in enumerate(appliances):
            values = profile[f"{prefix}_{name}"]
            axis.bar(
                hours,
                values,
                bottom=bottom,
                label=name,
                color=COLORS[index % len(COLORS)],
                width=0.85,
            )
            bottom = bottom + values
        net = profile[f"{prefix}_net_kw"]
        axis.plot(hours, net, color="black", linewidth=2, label="net import after solar")
        peak_slot = int(net.idxmax())
        axis.annotate(
            f"peak {net.max():.2f} kW",
            xy=(profile.loc[peak_slot, "hour"], net.max()),
            xytext=(8, 8),
            textcoords="offset points",
        )
        axis.plot(
            hours,
            profile["solar_kw"],
            color="goldenrod",
            linestyle=":",
            linewidth=2,
            label="solar generation",
        )
        axis.set_ylabel("kW")
        axis.set_title(f"{title} load profile - {scenario} pricing")
        axis.grid(True, alpha=0.2)
    price_axis = axes[1].twinx()
    price_axis.step(
        hours,
        profile["price"],
        where="mid",
        color="tab:red",
        linestyle="--",
        label="price",
    )
    price_axis.set_ylabel("Price (per kWh)", color="tab:red")
    price_axis.tick_params(axis="y", labelcolor="tab:red")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    axes[1].set_xlabel("Hour")
    axes[1].set_xticks(list(hours))
    figure.suptitle(
        f"Before/after household load - {scenario} (stacked appliance bars; "
        "gaps inside an appliance are interruptions)"
    )
    figure.tight_layout()
    return figure


def tradeoff_figure(results_dir=RESULTS_DIR):
    data = _read(results_dir, "sweep.csv")
    grouped = (
        data.groupby(["w_peak", "algorithm"])[["cost", "peak"]]
        .mean()
        .reset_index()
    )
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for algorithm, marker in (("GA", "o"), ("MA", "s")):
        selected = grouped[grouped["algorithm"] == algorithm]
        axis.plot(
            selected["peak"],
            selected["cost"],
            marker=marker,
            label=algorithm,
        )
        for _, row in selected.iterrows():
            axis.annotate(
                f"w={int(row['w_peak'])}",
                (row["peak"], row["cost"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
            )
    axis.set_xlabel("Mean peak net import (kW)")
    axis.set_ylabel("Mean cost")
    axis.set_title("Cost-vs-peak trade-off from the W_PEAK sweep")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def generate_all(results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    figures = {}
    for algorithm in ("GA", "MA"):
        path = results_dir / f"convergence_{algorithm.lower()}.png"
        convergence_generation_figure(results_dir, algorithm).savefig(path)
        plt.close()
        figures[algorithm] = path
    path = results_dir / "convergence_compare.png"
    convergence_comparison_figure(results_dir).savefig(path)
    plt.close()
    figures["compare"] = path
    for scenario in ("flat", "tou", "spiky"):
        profile = _read(results_dir, f"profile_{scenario}.csv")
        path = results_dir / f"profiles_{scenario}.png"
        profile_figure(profile, scenario).savefig(path)
        plt.close()
        figures[scenario] = path
    path = results_dir / "tradeoff_cost_peak.png"
    tradeoff_figure(results_dir).savefig(path)
    plt.close()
    figures["tradeoff"] = path
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    figures = generate_all(args.results_dir)
    for name, path in figures.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
