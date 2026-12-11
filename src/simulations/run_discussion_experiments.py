"""One-factor-at-a-time experiments for the discussion section.

Run from the project root:

    python -m src.simulations.run_discussion_experiments

Each experiment changes exactly one GA factor and keeps every other parameter
at its default. All settings use the same seeds and evaluation budget, and
results are written to ``results/`` as CSV, markdown and PNG files.
"""

import csv
import os
import statistics
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.optimization import config, ga, memetic

RESULTS_DIR = "results"
BUDGET = 1000
SEEDS = list(config.SEEDS)

EXPERIMENTS = [
    {
        "name": "parent_selection",
        "factor": "PARENT_SELECTION",
        "settings": [
            ("tournament", {"PARENT_SELECTION": "tournament"}),
            ("roulette", {"PARENT_SELECTION": "roulette"}),
            ("rank", {"PARENT_SELECTION": "rank"}),
        ],
    },
    {
        "name": "crossover",
        "factor": "CROSSOVER_METHOD",
        "settings": [
            ("one_point", {"CROSSOVER_METHOD": "one_point"}),
            ("two_point", {"CROSSOVER_METHOD": "two_point"}),
            ("uniform", {"CROSSOVER_METHOD": "uniform"}),
        ],
    },
    {
        "name": "mutation",
        "factor": "MUTATION_METHOD",
        "settings": [
            ("random_reset", {"MUTATION_METHOD": "random_reset"}),
            ("shift", {"MUTATION_METHOD": "shift"}),
            ("swap", {"MUTATION_METHOD": "swap"}),
        ],
    },
    {
        "name": "population_size",
        "factor": "POPULATION_SIZE",
        "settings": [
            ("20", {"POPULATION_SIZE": 20}),
            ("50", {"POPULATION_SIZE": 50}),
            ("100", {"POPULATION_SIZE": 100}),
        ],
    },
    {
        "name": "survivor_selection",
        "factor": "SURVIVOR_SELECTION",
        "settings": [
            ("generational", {"SURVIVOR_SELECTION": "generational"}),
            ("mu_plus_lambda", {"SURVIVOR_SELECTION": "mu_plus_lambda"}),
        ],
    },
    {
        "name": "elitism",
        "factor": "ELITISM",
        "settings": [
            ("0", {"ELITISM": 0}),
            ("2", {"ELITISM": 2}),
            ("5", {"ELITISM": 5}),
        ],
    },
    {
        "name": "local_search",
        "factor": "algorithm",
        "settings": [
            ("GA", {"algorithm": "GA"}),
            ("MA", {"algorithm": "MA"}),
        ],
    },
]


@contextmanager
def _config_override(**kwargs):
    old = {key: getattr(config, key) for key in kwargs}
    try:
        for key, value in kwargs.items():
            setattr(config, key, value)
        yield
    finally:
        for key, value in old.items():
            setattr(config, key, value)


def _run_setting(overrides, seed, budget):
    overrides = dict(overrides)
    algorithm = overrides.pop("algorithm", "GA")
    runner = ga.run_ga if algorithm == "GA" else memetic.run_memetic
    with _config_override(**overrides):
        out = runner(seed, budget=budget)
    result = out["best_result"]
    return {
        "algorithm": algorithm,
        "seed": seed,
        "objective": result["objective"],
        "cost": result["cost"],
        "peak": result["peak"],
        "feasible": result["feasible"],
        "evaluations": out["evaluations_used"],
    }


def _summarise(rows):
    objectives = [row["objective"] for row in rows]
    return {
        "mean_objective": statistics.mean(objectives),
        "std_objective": statistics.stdev(objectives) if len(objectives) > 1 else 0.0,
        "mean_cost": statistics.mean(row["cost"] for row in rows),
        "mean_peak": statistics.mean(row["peak"] for row in rows),
        "feasible_runs": sum(1 for row in rows if row["feasible"]),
        "n_seeds": len(rows),
        "mean_evaluations": statistics.mean(row["evaluations"] for row in rows),
    }


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_summary(name, labels, summary, path):
    means = [row["mean_objective"] for row in summary]
    stds = [row["std_objective"] for row in summary]

    plt.figure(figsize=(9, 5.5))
    positions = range(len(labels))
    plt.bar(positions, means, yerr=stds, capsize=5)
    plt.xticks(list(positions), labels)
    plt.xlabel(name.replace("_", " ").title())
    plt.ylabel("Mean final objective (lower is better)")
    plt.title(f"Effect of {name.replace('_', ' ')} on GA final objective")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _write_markdown(path, summaries):
    lines = [
        "# One-factor-at-a-time experiments",
        "",
        f"Budget per run: {BUDGET} evaluations. Seeds per setting: {len(SEEDS)}.",
        "Every experiment changes one factor and keeps all other parameters at "
        "their defaults. All numbers below come from the final code run.",
        "",
    ]
    for name, rows in summaries.items():
        lines += [
            f"## {name.replace('_', ' ').title()}",
            "",
            "| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, summary in rows:
            lines.append(
                f"| {label} | {summary['mean_objective']:.3f} | "
                f"{summary['std_objective']:.3f} | {summary['mean_cost']:.3f} | "
                f"{summary['mean_peak']:.3f} | "
                f"{summary['feasible_runs']}/{summary['n_seeds']} | "
                f"{summary['mean_evaluations']:.1f} |"
            )
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def run_all(budget=BUDGET, seeds=None, results_dir=RESULTS_DIR):
    seeds = list(SEEDS if seeds is None else seeds)
    os.makedirs(results_dir, exist_ok=True)
    all_rows = []
    summaries = {}

    for experiment in EXPERIMENTS:
        name = experiment["name"]
        experiment_rows = []
        summary_rows = []
        labels = []

        for label, overrides in experiment["settings"]:
            labels.append(label)
            rows = []
            for seed in seeds:
                row = _run_setting(overrides, seed, budget)
                row.update({"experiment": name, "setting": label})
                rows.append(row)
                all_rows.append(row)
            experiment_rows.extend(rows)
            summary_rows.append((label, _summarise(rows)))

        summaries[name] = summary_rows
        _write_csv(
            os.path.join(results_dir, f"discussion_{name}.csv"),
            [
                "experiment",
                "setting",
                "algorithm",
                "seed",
                "objective",
                "cost",
                "peak",
                "feasible",
                "evaluations",
            ],
            experiment_rows,
        )
        _write_csv(
            os.path.join(results_dir, f"discussion_{name}_summary.csv"),
            [
                "setting",
                "mean_objective",
                "std_objective",
                "mean_cost",
                "mean_peak",
                "feasible_runs",
                "n_seeds",
                "mean_evaluations",
            ],
            [dict(setting=label, **summary) for label, summary in summary_rows],
        )
        _plot_summary(
            name,
            labels,
            [summary for _, summary in summary_rows],
            os.path.join(results_dir, f"discussion_{name}.png"),
        )
        print(f"{name}: done")

    _write_csv(
        os.path.join(results_dir, "discussion_all_runs.csv"),
        [
            "experiment",
            "setting",
            "algorithm",
            "seed",
            "objective",
            "cost",
            "peak",
            "feasible",
            "evaluations",
        ],
        all_rows,
    )
    _write_markdown(os.path.join(results_dir, "discussion_summary.md"), summaries)
    return summaries


def main():
    run_all()
    print(f"Discussion results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
