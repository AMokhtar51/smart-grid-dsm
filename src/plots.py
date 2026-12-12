"""Figures for the convergence and one-factor experiments.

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
    "elitism": "Elitism",
    "survivor_selection": "Survivor selection",
    "local_search": "Local search",
}


def _frame(data):
    """Accept either a DataFrame or a list of row dicts."""
    return data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)


def save_figure(figure, path):
    """Save one figure and close it; return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def convergence_generation_figure(generations, algorithm="GA"):
    """Best-so-far objective per generation, mean and min-max band across seeds."""
    data = _frame(generations)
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
        f"{algorithm} convergence across generations "
        f"({data['seed'].nunique()} seeds)"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def convergence_comparison_figure(evaluations):
    """GA versus MA on the shared evaluation budget."""
    data = _frame(evaluations)
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for algorithm in ("GA", "MA"):
        selected = data[data["algorithm"] == algorithm]
        grouped = selected.groupby("evaluation")["best_so_far"].mean()
        axis.plot(grouped.index, grouped.values, label=f"{algorithm} mean")
    axis.set_xlabel("Evaluations (shared budget)")
    axis.set_ylabel("Best-so-far objective (lower is better)")
    axis.set_title("GA vs MA convergence on the shared evaluation budget")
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
    axis.set_title("Convergence across generations")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def profile_figure(profile):
    """Stacked appliance bars, net load, price and solar."""
    profile = _frame(profile)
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
        axis.set_title(f"{title} load profile")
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
        "Before/after household load (stacked appliance bars; "
        "gaps inside an appliance are interruptions)"
    )
    figure.tight_layout()
    return figure


def discussion_figure(discussion, experiment):
    """Mean +/- std objective per setting across the discussion budgets."""
    data = _frame(discussion)
    data = data[data["experiment"] == experiment]
    if data.empty:
        raise ValueError(f"no discussion rows for experiment {experiment!r}")
    settings = list(dict.fromkeys(data["setting"].astype(str)))
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for index, setting in enumerate(settings):
        selected = data[data["setting"].astype(str) == setting]
        grouped = (
            selected.groupby("budget")["objective"]
            .agg(["mean", "std"])
            .sort_index()
            .fillna(0.0)
        )
        color = COLORS[index % len(COLORS)]
        axis.plot(
            grouped.index,
            grouped["mean"],
            marker="o",
            color=color,
            label=setting,
        )
        axis.fill_between(
            grouped.index,
            grouped["mean"] - grouped["std"],
            grouped["mean"] + grouped["std"],
            color=color,
            alpha=0.15,
        )
    axis.set_xlabel("Evaluation budget (log scale)")
    axis.set_ylabel("Mean best objective (lower is better)")
    axis.set_title(
        f"{FACTOR_TITLES.get(experiment, experiment)}: "
        "mean +/- std across seeds"
    )
    axis.set_xscale("log")
    axis.grid(True, alpha=0.3)
    axis.legend(title="Setting", fontsize=8)
    figure.tight_layout()
    return figure


def savings_figure(savings):
    """Baseline versus best-found cost and peak."""
    data = _frame(savings)
    if data.empty:
        raise ValueError("no savings rows")
    row = data.iloc[0]
    labels = ["baseline", "best found"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(labels, [row["baseline_cost"], row["optimized_cost"]])
    axes[0].set_ylabel("Cost")
    axes[0].set_title("Cost: baseline vs best found")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(labels, [row["baseline_peak"], row["optimized_peak"]])
    axes[1].set_ylabel("Peak net import (kW)")
    axes[1].set_title("Peak: baseline vs best found")
    axes[1].grid(True, axis="y", alpha=0.3)
    figure.suptitle("Savings summary")
    figure.tight_layout()
    return figure


def tradeoff_figure(sweep):
    """Cost-versus-peak trade-off from the W_PEAK sweep."""
    data = _frame(sweep)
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
