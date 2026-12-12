"""Figures for the convergence, savings, profile and one-factor experiments.

Every function takes the rows produced by ``src.experiments`` (a list of dicts
or a pandas DataFrame), so no intermediate CSV files are needed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.optimization import config

COLORS = plt.cm.tab20.colors

FACTOR_TITLES = {
    "parent_selection": "Parent selection",
    "crossover": "Crossover",
    "mutation": "Mutation method",
    "mutation_rate": "Mutation rate",
    "population_size": "Population size",
    "local_search": "Local search",
    "elitism": "Elitism",
    "survivor_selection": "Survivor selection",
}


def save_figure(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _finish(figure, axis, xlabel, ylabel, title):
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def convergence_generation_figure(generations, algorithm="GA"):
    """Best-so-far objective per generation, mean and min-max band across seeds."""
    data = pd.DataFrame(generations)
    data = data[data["algorithm"] == algorithm]
    grouped = data.groupby("generation")["best_so_far"].agg(["mean", "min", "max"])
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(grouped.index, grouped["mean"], label="Mean best-so-far")
    axis.fill_between(
        grouped.index, grouped["min"], grouped["max"],
        alpha=0.25, label="Min-max band across seeds",
    )
    return _finish(
        figure, axis, "Generation", "Best-so-far objective (lower is better)",
        f"{algorithm} convergence across generations ({data['seed'].nunique()} seeds)",
    )


def convergence_comparison_figure(evaluations):
    """GA versus MA on the shared evaluation budget."""
    data = pd.DataFrame(evaluations)
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for algorithm in ("GA", "MA"):
        selected = data[data["algorithm"] == algorithm]
        grouped = selected.groupby("evaluation")["best_so_far"].mean()
        axis.plot(grouped.index, grouped.values, label=f"{algorithm} mean")
    return _finish(
        figure, axis, "Evaluations (shared budget)",
        "Best-so-far objective (lower is better)",
        "GA vs MA convergence on the shared evaluation budget",
    )


def history_figure(histories):
    """Best-so-far lines for in-memory GA/MA histories (GUI helper)."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for algorithm, history in histories.items():
        axis.plot(
            [entry["generation"] for entry in history],
            [entry["best_so_far"] for entry in history],
            label=algorithm,
        )
    return _finish(
        figure, axis, "Generation", "Best-so-far objective (lower is better)",
        "Convergence across generations",
    )


def profile_figure(profile):
    """Stacked appliance bars, net load, price and solar."""
    profile = pd.DataFrame(profile)
    hours = profile["hour"]
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for axis, prefix, title in (
        (axes[0], "baseline", "Baseline"),
        (axes[1], "optimized", "Optimized"),
    ):
        bottom = pd.Series(0.0, index=profile.index)
        for index, name in enumerate(config.APPLIANCES):
            values = profile[f"{prefix}_{name}"]
            axis.bar(
                hours, values, bottom=bottom, label=name,
                color=COLORS[index % len(COLORS)], width=0.85,
            )
            bottom = bottom + values
        net = profile[f"{prefix}_net_kw"]
        axis.plot(hours, net, color="black", linewidth=2, label="net import after solar")
        axis.annotate(
            f"peak {net.max():.2f} kW",
            xy=(profile.loc[net.idxmax(), "hour"], net.max()),
            xytext=(8, 8),
            textcoords="offset points",
        )
        axis.plot(
            hours, profile["solar_kw"], color="goldenrod",
            linestyle=":", linewidth=2, label="solar generation",
        )
        axis.set_ylabel("kW")
        axis.set_title(f"{title} load profile")
        axis.grid(True, alpha=0.2)
    price_axis = axes[1].twinx()
    price_axis.step(
        hours, profile["price"], where="mid",
        color="tab:red", linestyle="--", label="price",
    )
    price_axis.set_ylabel("Price (per kWh)", color="tab:red")
    price_axis.tick_params(axis="y", labelcolor="tab:red")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    axes[1].set_xlabel("Hour")
    axes[1].set_xticks(list(hours))
    figure.suptitle(
        "Before/after household load (stacked appliance bars; "
        "gaps inside an appliance are interruptions)"
    )
    figure.tight_layout()
    return figure


def discussion_figure(discussion, experiment, title=None):
    """Mean +/- std objective per setting across budgets, one panel per row ``panel``."""
    data = pd.DataFrame(discussion)
    data = data[data["experiment"] == experiment]
    if data.empty:
        raise ValueError(f"no discussion rows for experiment {experiment!r}")
    data = data.assign(setting=data["setting"].astype(str))
    panels = list(dict.fromkeys(data["panel"])) if "panel" in data.columns else [None]
    figure, axes = plt.subplots(
        1, len(panels), figsize=(7 * len(panels) if len(panels) > 1 else 9, 5.5), squeeze=False
    )
    heading = title or FACTOR_TITLES.get(experiment, experiment)
    for axis, panel in zip(axes[0], panels):
        panel_data = data if panel is None else data[data["panel"] == panel]
        for index, setting in enumerate(dict.fromkeys(panel_data["setting"])):
            grouped = (
                panel_data[panel_data["setting"] == setting]
                .groupby("budget")["objective"]
                .agg(["mean", "std"])
                .sort_index()
                .fillna(0.0)
            )
            color = COLORS[index % len(COLORS)]
            axis.plot(grouped.index, grouped["mean"], marker="o", color=color, label=setting)
            axis.fill_between(
                grouped.index,
                grouped["mean"] - grouped["std"],
                grouped["mean"] + grouped["std"],
                color=color, alpha=0.15,
            )
        axis.set_xscale("log")
        axis.set_xlabel("Evaluation budget (log scale)")
        axis.set_ylabel("Mean best objective (lower is better)")
        axis.set_title(str(panel) if panel is not None else f"{heading}: mean +/- std across seeds")
        axis.grid(True, alpha=0.3)
        axis.legend(title="Setting", fontsize=8)
    if any(panel is not None for panel in panels):
        figure.suptitle(f"{heading}: mean +/- std across seeds")
    figure.tight_layout()
    return figure


def savings_figure(savings):
    """Baseline versus best-found cost and peak."""
    data = pd.DataFrame(savings)
    if data.empty:
        raise ValueError("no savings rows")
    row = data.iloc[0]
    labels = ["baseline", "best found"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, key, ylabel, title in (
        (axes[0], "cost", "Cost", "Cost: baseline vs best found"),
        (axes[1], "peak", "Peak net import (kW)", "Peak: baseline vs best found"),
    ):
        axis.bar(labels, [row[f"baseline_{key}"], row[f"optimized_{key}"]])
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, axis="y", alpha=0.3)
    figure.suptitle("Savings summary")
    figure.tight_layout()
    return figure