"""Experiments for the report: GA and MA convergence, and the effect of each design choice.

Usage:
    python -m src.experiments all
"""

import argparse
import statistics
from pathlib import Path

from src import plots
from src.optimization import config, evaluator, ga, memetic

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
ALGORITHMS = {"GA": ga.run_ga, "MA": memetic.run_memetic}
DISCUSSION_BUDGETS = (250, 500, 1000)
TOL = 1e-9
BOTH = ("GA", "MA")


def _options(key, values):
    return [(str(value), {key: value}) for value in values]


FACTORS = {
    "parent_selection": (
        "Parents' selection",
        "tournament",
        _options("PARENT_SELECTION", ("tournament", "roulette", "rank")),
        BOTH,
    ),
    "crossover": (
        "Crossover",
        "one_point",
        _options("CROSSOVER_METHOD", ("one_point", "two_point", "uniform")),
        BOTH,
    ),
    "mutation": (
        "Mutation method",
        "random_reset",
        _options("MUTATION_METHOD", ("random_reset", "shift", "swap")),
        BOTH,
    ),
    "mutation_rate": (
        "Mutation rate",
        "0.1",
        _options("MUTATION_RATE", (0.01, 0.05, 0.1, 0.2, 0.4)),
        BOTH,
    ),
    "population_size": (
        "Population size",
        "50",
        _options("POPULATION_SIZE", (10, 20, 50, 100)),
        BOTH,
    ),
    "local_search": (
        "Local search",
        "GA (no local search)",
        [
            ("GA (no local search)", {"algorithm": "GA"}),
            ("MA default", {"algorithm": "MA"}),
            ("MA top_k=1", {"algorithm": "MA", "LOCAL_SEARCH_TOP_K": 1}),
            ("MA top_k=5", {"algorithm": "MA", "LOCAL_SEARCH_TOP_K": 5}),
            ("MA max_shift=1", {"algorithm": "MA", "LOCAL_SEARCH_MAX_SHIFT": 1}),
            ("MA max_shift=5", {"algorithm": "MA", "LOCAL_SEARCH_MAX_SHIFT": 5}),
            ("MA no group shift", {"algorithm": "MA", "LOCAL_SEARCH_GROUP_SHIFT": False}),
        ],
        ("MA",),
    ),
    "survivor_selection": (
        "Survivors' selection",
        "generational",
        _options(
            "SURVIVOR_SELECTION", ("generational", "mu_plus_lambda", "steady_state")
        ),
        BOTH,
    ),
    "elitism": (
        "Elitism",
        "2",
        _options("ELITISM", (0, 1, 2, 5)),
        BOTH,
    ),
}


def _parse_ints(text):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            values.extend(range(int(start), int(end) + 1))
        else:
            values.append(int(part))
    return values


def _std(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _run_one(algorithm, seed, budget, params=None):
    out = ALGORITHMS[algorithm](seed, budget=budget, **(params or {}))
    result = out["best_result"]
    return {
        "budget": budget,
        "algorithm": algorithm,
        "seed": seed,
        "objective": result["objective"],
        "cost": result["cost"],
        "peak": result["peak"],
        "violations": result["violations"],
        "execution_time": out["execution_time"],
    }


def run_discussion(seeds=None, budgets=None, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    budgets = list(DISCUSSION_BUDGETS if budgets is None else budgets)
    results_dir = Path(results_dir)
    rows = []
    for factor, (title, _, settings, panels) in FACTORS.items():
        start = len(rows)
        for panel in panels:
            for label, params in settings:
                params = dict(params)
                algorithm = params.pop("algorithm", panel)
                for budget in budgets:
                    for seed in seeds:
                        row = _run_one(algorithm, seed, budget, params)
                        rows.append(
                            {**row, "experiment": factor, "setting": label, "panel": panel}
                        )
                print(f"discussion {factor} {panel} {label}: done", flush=True)
        plots.save_figure(
            plots.discussion_figure(rows[start:], factor, title),
            results_dir / f"discussion_{factor}.png",
        )
    return rows


def _profile_rows(chromosome):
    baseline = evaluator.baseline_chromosome()
    baseline_loads = evaluator.appliance_loads(baseline)
    optimized_loads = evaluator.appliance_loads(chromosome)
    baseline_net = evaluator.net_profile(baseline)
    optimized_net = evaluator.net_profile(chromosome)
    rows = []
    for slot in range(config.SLOTS_PER_DAY):
        row = {
            "hour": slot,
            "price": config.PRICES[slot],
            "solar_kw": config.SOLAR_KW[slot],
            "base_kw": config.BASE_LOAD_KW[slot],
            "baseline_net_kw": baseline_net[slot],
            "optimized_net_kw": optimized_net[slot],
        }
        for name in config.APPLIANCES:
            row[f"baseline_{name}"] = baseline_loads[name][slot]
            row[f"optimized_{name}"] = optimized_loads[name][slot]
        rows.append(row)
    return rows


def run_convergence(seeds=None, budget=None, results_dir=RESULTS_DIR):
    """Run GA and MA on every seed; save the convergence and profile plots."""
    seeds = list(config.SEEDS if seeds is None else seeds)
    budget = config.CONVERGENCE_BUDGET if budget is None else budget
    results_dir = Path(results_dir)
    generation_rows, evaluation_rows, final_rows = [], [], []
    best_objective, best_chromosome = float("inf"), None

    for algorithm, runner in ALGORITHMS.items():
        for seed in seeds:
            out = runner(seed, budget=budget, record_history=True)
            result = out["best_result"]
            final_rows.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "objective": result["objective"],
                    "cost": result["cost"],
                    "peak": result["peak"],
                    "violations": result["violations"],
                    "execution_time": out["execution_time"],
                }
            )
            for entry in out["history"]:
                generation_rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "generation": entry["generation"],
                        "best_so_far": entry["best_so_far"],
                    }
                )
            for entry in out["trace"]:
                evaluation_rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "evaluation": entry["evaluation"],
                        "best_so_far": entry["best_so_far"],
                    }
                )
            if result["objective"] < best_objective:
                best_objective, best_chromosome = result["objective"], out["best_chromosome"]
        print(f"convergence {algorithm}: done", flush=True)

    for algorithm in ALGORITHMS:
        plots.save_figure(
            plots.convergence_generation_figure(generation_rows, algorithm),
            results_dir / f"convergence_{algorithm.lower()}.png",
        )
    plots.save_figure(
        plots.convergence_comparison_figure(evaluation_rows),
        results_dir / "convergence_compare.png",
    )
    plots.save_figure(
        plots.profile_figure(_profile_rows(best_chromosome)),
        results_dir / "profiles_tou.png",
    )
    plots.save_figure(
        plots.savings_figure([evaluator.savings(best_chromosome)]),
        results_dir / "savings_summary.png",
    )
    return final_rows, best_chromosome


def _application_lines(final_rows, best_chromosome, budget):
    n_seeds = len({row["seed"] for row in final_rows})
    lines = [
        "## 1. Application of the GA and the MA",
        "",
        f"Both algorithms ran on {n_seeds} seeds with a budget of {budget} "
        f"evaluations. Objective = cost + {config.W_PEAK:g} * peak + "
        f"{config.W_PENALTY:g} * violations; lower is better.",
        "",
        "| Algorithm | Mean objective ± std | Best | Worst | Mean cost | Mean peak | Mean violations | Mean time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    by_seed = {}
    for algorithm in ALGORITHMS:
        sel = [r for r in final_rows if r["algorithm"] == algorithm]
        objectives = [r["objective"] for r in sel]
        by_seed[algorithm] = {r["seed"]: r["objective"] for r in sel}
        lines.append(
            f"| {algorithm} | {statistics.mean(objectives):.4f} ± {_std(objectives):.4f} | "
            f"{min(objectives):.4f} | {max(objectives):.4f} | "
            f"{statistics.mean(r['cost'] for r in sel):.4f} | "
            f"{statistics.mean(r['peak'] for r in sel):.4f} | "
            f"{statistics.mean(r['violations'] for r in sel):.3f} | "
            f"{statistics.mean(r['execution_time'] for r in sel):.4f} |"
        )
    diffs = [by_seed["MA"][s] - by_seed["GA"][s] for s in by_seed["GA"]]
    better = sum(d < -TOL for d in diffs)
    worse = sum(d > TOL for d in diffs)
    saving = evaluator.savings(best_chromosome)
    lines += [
        "",
        f"With the same seed, the MA beat the GA on {better} of {len(diffs)} seeds, "
        f"tied on {len(diffs) - better - worse} and lost on {worse}.",
        "",
        f"The best schedule found cuts cost from {saving['baseline_cost']:.3f} to "
        f"{saving['optimized_cost']:.3f} ({saving['cost_savings_pct']:.1f}% lower) and "
        f"peak from {saving['baseline_peak']:.3f} kW to {saving['optimized_peak']:.3f} kW "
        f"({saving['peak_savings_pct']:.1f}% lower) compared with the naive baseline.",
        "",
        "### Performance across generations",
        "",
        "![GA convergence](convergence_ga.png)",
        "",
        "![MA convergence](convergence_ma.png)",
        "",
        "![GA vs MA](convergence_compare.png)",
        "",
        "### Best schedule: before and after",
        "",
        "![Load profiles](profiles_tou.png)",
        "",
        "![Savings summary](savings_summary.png)",
        "",
    ]
    return lines


def _stats(rows, factor, panel):
    groups = {}
    times = {}
    for row in rows:
        if row["experiment"] == factor and row["panel"] == panel:
            key = (row["setting"], row["budget"])
            groups.setdefault(key, []).append(row["objective"])
            times.setdefault(key, []).append(row.get("execution_time", 0.0))
    return (
        {key: (statistics.mean(v), _std(v)) for key, v in groups.items()},
        {key: statistics.mean(v) for key, v in times.items()},
    )


def _compare(stats, labels, default, budget):
    best = min(labels, key=lambda label: stats[(label, budget)][0])
    default_mean, default_std = stats[(default, budget)]
    best_mean, best_std = stats[(best, budget)]
    gain = (default_mean - best_mean) / default_mean * 100 if default_mean else 0.0
    clear = default_mean - best_mean > max(default_std, best_std)
    return best, gain, clear


def _discussion_lines(rows):
    budgets = sorted({row["budget"] for row in rows})
    top = budgets[-1]
    n_seeds = len({row["seed"] for row in rows})
    lines = [
        "## 2. Discussion and analysis of results",
        "",
        f"One factor changes at a time and everything else stays at the default. "
        f"Seeds: {n_seeds}. Budgets: {budgets}. Table cells are the mean ± std of "
        "the best objective across seeds (lower is better); bold is the best "
        "setting in that column. A difference is called clear when the gap "
        "between the default's mean and the best setting's mean is larger than "
        "the larger of their standard deviations.",
        "",
        f"### Summary at budget {top}",
        "",
        f"| Factor | Algorithm | Default | Best setting | Improvement over default | Clear? | Mean time @{top} (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    sections = []
    for factor, (title, default, settings, panels) in FACTORS.items():
        labels = [label for label, _ in settings]
        sections += [f"### {title}", "", f"![{title}](discussion_{factor}.png)", ""]
        for panel in panels:
            stats, times = _stats(rows, factor, panel)
            best, gain, clear = _compare(stats, labels, default, top)
            best_time = times[(best, top)]
            if best == default:
                verdict = f"the default ({default}) is the best setting"
                lines.append(
                    f"| {title} | {panel} | {default} | {best} | - | - | {best_time:.4f} |"
                )
            else:
                spread = "a clear difference" if clear else "within the seed-to-seed spread"
                verdict = f"{best} is best, {gain:.1f}% lower than {default} ({spread})"
                lines.append(
                    f"| {title} | {panel} | {default} | {best} | {gain:.1f}% | "
                    f"{'yes' if clear else 'no'} | {best_time:.4f} |"
                )
            sections += [
                f"**{panel}**: at budget {top}, {verdict}.",
                "",
                "| Setting | "
                + " | ".join(f"Budget {b}" for b in budgets)
                + f" | Mean time @{top} (s) |",
                "|---|" + "---|" * (len(budgets) + 1),
            ]
            best_at = {b: min(labels, key=lambda l: stats[(l, b)][0]) for b in budgets}
            for label in labels:
                cells = []
                for b in budgets:
                    mean, std = stats[(label, b)]
                    text = f"{mean:.4f} ± {std:.4f}"
                    cells.append(f"**{text}**" if best_at[b] == label else text)
                cells.append(f"{times[(label, top)]:.4f}")
                name = f"{label} (default)" if label == default else label
                sections.append(f"| {name} | " + " | ".join(cells) + " |")
            sections.append("")
    return lines + [""] + sections


def _write_analysis(final_rows, best_chromosome, discussion_rows, budget, results_dir):
    n_seeds = len({row["seed"] for row in final_rows})
    budgets = sorted({row["budget"] for row in discussion_rows})
    lines = [
        "# Analysis of results",
        "",
        "Genetic algorithm (GA) versus memetic algorithm (MA: the GA plus hill "
        "climbing) on the smart-grid scheduling problem. Regenerate with "
        "`python3 -m src.experiments all`.",
        "",
        f"Configuration: {n_seeds} seeds (`0..{n_seeds - 1}`), "
        f"convergence budget `{budget}`, discussion budgets `{budgets}`, "
        f"population size `{config.POPULATION_SIZE}`, local search top-k `{config.LOCAL_SEARCH_TOP_K}`, "
        f"max shift `{config.LOCAL_SEARCH_MAX_SHIFT}`, max evals/call `{config.LOCAL_SEARCH_MAX_EVALS}`, "
        f"LS budget fraction `{config.LOCAL_SEARCH_BUDGET_FRACTION}`.",
        "",
    ]
    lines += _application_lines(final_rows, best_chromosome, budget)
    lines += _discussion_lines(discussion_rows)
    path = Path(results_dir) / "analysis.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_all(seeds=None, discussion_budgets=None, convergence_budget=None, results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    budget = config.CONVERGENCE_BUDGET if convergence_budget is None else convergence_budget
    final_rows, best_chromosome = run_convergence(seeds, budget, results_dir)
    discussion_rows = run_discussion(seeds, discussion_budgets, results_dir)
    path = _write_analysis(final_rows, best_chromosome, discussion_rows, budget, results_dir)
    print(f"wrote {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("all", "discussion", "convergence"))
    parser.add_argument("--seeds", default=f"0-{config.NUM_SEEDS - 1}")
    parser.add_argument(
        "--budgets", default=",".join(str(b) for b in DISCUSSION_BUDGETS)
    )
    parser.add_argument(
        "--convergence-budget", type=int, default=config.CONVERGENCE_BUDGET
    )
    args = parser.parse_args(argv)
    seeds = _parse_ints(args.seeds)
    budgets = _parse_ints(args.budgets)
    if args.command == "discussion":
        run_discussion(seeds, budgets)
    elif args.command == "convergence":
        run_convergence(seeds, args.convergence_budget)
    else:
        run_all(seeds, budgets, args.convergence_budget)


if __name__ == "__main__":
    main()