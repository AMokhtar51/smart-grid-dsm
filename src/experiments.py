"""One experiment runner: benchmark, discussion, sweep and convergence.
Usage:
    python -m src.experiments all
"""

import argparse
import ast
import itertools
import statistics
from pathlib import Path

from src import plots
from src.optimization import config, evaluator, ga, memetic
from src.optimization.overrides import overrides

RESULTS_DIR = Path("results")
BUDGETS = config.BENCHMARK_BUDGETS
DISCUSSION_BUDGETS = config.DISCUSSION_BUDGETS
TOL = 1e-9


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


def _interruptions(chromosome):
    out = {}
    for item in evaluator.appliance_runs(chromosome):
        if config.APPLIANCES[item["appliance"]].interruptible:
            out[item["appliance"]] = item["interruptions"]
    return out


def _schedule_text(chromosome):
    chunks = []
    for item in evaluator.appliance_runs(chromosome):
        runs = ", ".join(
            f"{start:02d}-{end - 1:02d}" for start, end in item["runs"]
        )
        chunks.append(
            f"{item['appliance']}: {runs or '-'} "
            f"({len(item['runs'])} run(s))"
        )
    return "; ".join(chunks)


def _run_one(algorithm, seed, budget, params=None):
    params = dict(params or {})
    runner = ga.run_ga if algorithm == "GA" else memetic.run_memetic
    out = runner(seed, budget=budget, **params)
    result = out["best_result"]
    interruptions = _interruptions(out["best_chromosome"])
    return {
        "budget": budget,
        "algorithm": algorithm,
        "seed": seed,
        "objective": result["objective"],
        "cost": result["cost"],
        "peak": result["peak"],
        "violations": result["violations"],
        "feasible": result["feasible"],
        "evaluations": out["evaluations_used"],
        "ls_calls": out.get("ls_calls", 0),
        "ls_evaluations": out.get("ls_evaluations", 0),
        "ls_time": out.get("ls_time", 0.0),
        "interruptions_total": sum(interruptions.values()),
        "schedule": _schedule_text(out["best_chromosome"]),
        "chromosome": str(list(out["best_chromosome"])),
        "_interruptions": interruptions,
    }


def _stats(values):
    values = list(values)
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "best": min(values),
        "worst": max(values),
    }


def wilcoxon_signed_rank(first, second):
    """Two-sided exact signed-rank p-value; all-zero differences give p=1."""
    differences = [b - a for a, b in zip(first, second)]
    nonzero = [value for value in differences if abs(value) > TOL]
    if not nonzero:
        return 1.0
    order = sorted(range(len(nonzero)), key=lambda i: abs(nonzero[i]))
    ranks = [0.0] * len(nonzero)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(
            abs(nonzero[order[j + 1]]) - abs(nonzero[order[i]])
        ) <= TOL:
            j += 1
        average = (i + 1 + j + 1) / 2.0
        for position in range(i, j + 1):
            ranks[order[position]] = average
        i = j + 1
    weights = [int(round(2 * rank)) for rank in ranks]
    total = sum(weights)
    w_plus = sum(
        weight
        for weight, difference in zip(weights, nonzero)
        if difference > 0
    )
    distribution = [0] * (total + 1)
    distribution[0] = 1
    for weight in weights:
        for value in range(total, weight - 1, -1):
            distribution[value] += distribution[value - weight]
    count_le = sum(distribution[: w_plus + 1])
    count_ge = sum(distribution[w_plus:])
    p_value = 2.0 * min(count_le, count_ge) / (2 ** len(nonzero))
    return min(1.0, p_value)


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in the original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def _paired_rows(rows, first="GA", second="MA"):
    out = []
    for budget in sorted({row["budget"] for row in rows}):
        ga_rows = {
            row["seed"]: row
            for row in rows
            if row["budget"] == budget and row["algorithm"] == first
        }
        ma_rows = {
            row["seed"]: row
            for row in rows
            if row["budget"] == budget and row["algorithm"] == second
        }
        seeds = sorted(set(ga_rows) & set(ma_rows))
        if not seeds:
            continue
        ga_values = [ga_rows[seed]["objective"] for seed in seeds]
        ma_values = [ma_rows[seed]["objective"] for seed in seeds]
        differences = [b - a for a, b in zip(ga_values, ma_values)]
        better = sum(1 for value in differences if value < -TOL)
        worse = sum(1 for value in differences if value > TOL)
        ties = len(differences) - better - worse
        p_value = wilcoxon_signed_rank(ga_values, ma_values)
        out.append(
            {
                "budget": budget,
                "n": len(seeds),
                "ma_better": better,
                "tie": ties,
                "ma_worse": worse,
                "median_paired_difference": statistics.median(differences),
                "p": p_value,
            }
        )
    for row, adjusted in zip(out, holm_adjust([row["p"] for row in out])):
        row["p_holm"] = adjusted
        row["label"] = "identical" if row["ma_better"] == row["ma_worse"] == 0 else (
            "significant" if adjusted < 0.05 else "not significant"
        )
    return out


def _ev_peak_lower_bound():
    """Minimum EV-only net peak over all non-overlapping EV chunk placements.

    This is a lower bound on the household peak: all other appliances are
    ignored.  It is validation, not an optimisation competitor.
    """
    ev_jobs = [job for job in config.JOBS if job["appliance"] == "ev_charger"]
    if not ev_jobs:
        return 0.0
    ranges = [
        range(job["earliest_start"], job["latest_start"] + 1) for job in ev_jobs
    ]
    n = config.SLOTS_PER_DAY
    best = float("inf")
    for starts in itertools.product(*ranges):
        coverage = [0] * n
        valid = True
        for job, start in zip(ev_jobs, starts):
            for offset in range(job["duration_h"]):
                slot = start + offset
                if not 0 <= slot < n or coverage[slot]:
                    valid = False
                    break
                coverage[slot] = 1
            if not valid:
                break
        if not valid:
            continue
        ev_power = ev_jobs[0]["power_kw"]
        net = [
            max(
                0.0,
                coverage[slot] * ev_power
                + config.BASE_LOAD_KW[slot]
                - config.SOLAR_KW[slot],
            )
            for slot in range(n)
        ]
        best = min(best, max(net))
    return best


def _savings_rows(rows):
    """Baseline versus best-found cost/peak savings."""
    if not rows:
        return []
    best = min(rows, key=lambda row: row["objective"])
    chromosome = best["chromosome"]
    if isinstance(chromosome, str):
        chromosome = ast.literal_eval(chromosome)
    saving = evaluator.savings(chromosome)
    return [
        {
            "algorithm": best["algorithm"],
            "seed": best["seed"],
            "baseline_cost": saving["baseline_cost"],
            "optimized_cost": saving["optimized_cost"],
            "cost_savings_pct": saving["cost_savings_pct"],
            "baseline_peak": saving["baseline_peak"],
            "optimized_peak": saving["optimized_peak"],
            "peak_savings_pct": saving["peak_savings_pct"],
        }
    ]


def _savings_lines(savings_rows):
    lines = [
        "## Savings",
        "",
        "Baseline is the naive user schedule; best found is the minimum-objective "
        "row. This is not a certified optimum.",
        "",
        "| Baseline cost | Best cost | Cost saving | "
        "Baseline peak (kW) | Best peak (kW) | Peak saving |",
        "|---|---|---|---|---|---|",
    ]
    for row in savings_rows:
        lines.append(
            f"| {row['baseline_cost']:.3f} | "
            f"{row['optimized_cost']:.3f} | "
            f"{row['cost_savings_pct']:.2f}% | "
            f"{row['baseline_peak']:.3f} | {row['optimized_peak']:.3f} | "
            f"{row['peak_savings_pct']:.2f}% |"
        )
    lines.append("")
    return lines


def _benchmark_table(rows, best_known):
    lines = [
        "| Budget | Algorithm | Seeds at best found | Median objective | Mean | Std | Best | Worst | Mean cost | Mean peak | Violations | Interruptions | LS calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for budget in sorted({row["budget"] for row in rows}):
        for algorithm in ("GA", "MA"):
            selected = [
                row
                for row in rows
                if row["budget"] == budget
                and row["algorithm"] == algorithm
            ]
            if not selected:
                continue
            objectives = [row["objective"] for row in selected]
            stats = _stats(objectives)
            at_best = sum(
                1 for value in objectives if abs(value - best_known) <= TOL
            )
            lines.append(
                f"| {budget} | {algorithm} | {at_best}/{len(selected)} | "
                f"{stats['median']:.4f} | {stats['mean']:.4f} | "
                f"{stats['std']:.4f} | {stats['best']:.4f} | "
                f"{stats['worst']:.4f} | "
                f"{statistics.mean(row['cost'] for row in selected):.4f} | "
                f"{statistics.mean(row['peak'] for row in selected):.4f} | "
                f"{statistics.mean(row['violations'] for row in selected):.3f} | "
                f"{statistics.mean(row['interruptions_total'] for row in selected):.3f} | "
                f"{statistics.mean(row['ls_calls'] for row in selected):.1f} |"
            )
    return lines


def _benchmark_lines(rows, best_known, paired):
    seeds = sorted({row["seed"] for row in rows})
    budgets = sorted({row["budget"] for row in rows})
    lines = [
        "## GA vs MA benchmark",
        "",
        f"Seeds: {len(seeds)}. Budget ladder: {budgets}. "
        "Objective = cost + W_PEAK * peak + 1000 * violations; lower is better.",
        f"W_PEAK = {config.W_PEAK}. 'Best found' means the best objective seen in "
        "this run set; it is not a certified global optimum.",
        "",
        f"Best found objective: {best_known:.4f}. "
        "Cost and peak are reported separately below.",
        "",
    ]
    lines += _benchmark_table(rows, best_known)
    lines += [
        "",
        "| Budget | MA better | Tie | MA worse | Median MA-GA | Raw p | Holm p | Label |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in paired:
        lines.append(
            f"| {row['budget']} | {row['ma_better']} | {row['tie']} | "
            f"{row['ma_worse']} | {row['median_paired_difference']:.4f} | "
            f"{row['p']:.4g} | {row['p_holm']:.4g} | {row['label']} |"
        )
    lines += [
        "",
        "Holm correction is applied across budgets. "
        "An all-ties block is reported as p = 1 and label 'identical'.",
        "",
    ]
    return lines


def run_benchmark(seeds=None, budgets=None, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    budgets = list(BUDGETS if budgets is None else budgets)
    rows = []
    for budget in budgets:
        for seed in seeds:
            rows.append(_run_one("GA", seed, budget))
            rows.append(_run_one("MA", seed, budget))
        print(f"benchmark budget {budget}: done", flush=True)

    best_known = min(row["objective"] for row in rows)
    results_dir = Path(results_dir)
    plots.save_figure(
        plots.savings_figure(_savings_rows(rows)),
        results_dir / "savings_summary.png",
    )
    print(f"benchmark wrote {results_dir / 'savings_summary.png'}")
    return rows, best_known


def _discussion_settings():
    return [
        (
            "parent_selection",
            "tournament",
            [
                ("tournament", {"PARENT_SELECTION": "tournament"}),
                ("roulette", {"PARENT_SELECTION": "roulette"}),
                ("rank", {"PARENT_SELECTION": "rank"}),
            ],
        ),
        (
            "crossover",
            "one_point",
            [
                ("one_point", {"CROSSOVER_METHOD": "one_point"}),
                ("two_point", {"CROSSOVER_METHOD": "two_point"}),
                ("uniform", {"CROSSOVER_METHOD": "uniform"}),
            ],
        ),
        (
            "mutation",
            "random_reset",
            [
                ("random_reset", {"MUTATION_METHOD": "random_reset"}),
                ("shift", {"MUTATION_METHOD": "shift"}),
                ("swap", {"MUTATION_METHOD": "swap"}),
            ],
        ),
        (
            "mutation_rate",
            "0.1",
            [
                (str(rate), {"MUTATION_RATE": rate})
                for rate in config.MUTATION_RATE_OPTIONS
            ],
        ),
        (
            "population_size",
            "50",
            [
                ("10", {"POPULATION_SIZE": 10}),
                ("20", {"POPULATION_SIZE": 20}),
                ("50", {"POPULATION_SIZE": 50}),
                ("100", {"POPULATION_SIZE": 100}),
            ],
        ),
        (
            "elitism",
            "2",
            [
                ("0", {"ELITISM": 0}),
                ("1", {"ELITISM": 1}),
                ("2", {"ELITISM": 2}),
                ("5", {"ELITISM": 5}),
            ],
        ),
        (
            "survivor_selection",
            "generational",
            [
                ("generational", {"SURVIVOR_SELECTION": "generational"}),
                ("mu_plus_lambda", {"SURVIVOR_SELECTION": "mu_plus_lambda"}),
                ("steady_state", {"SURVIVOR_SELECTION": "steady_state"}),
            ],
        ),
        (
            "local_search",
            "GA",
            [
                ("GA", {}),
                ("MA", {"algorithm": "MA"}),
                ("MA top-k=1", {"algorithm": "MA", "LOCAL_SEARCH_TOP_K": 1}),
                ("MA top-k=5", {"algorithm": "MA", "LOCAL_SEARCH_TOP_K": 5}),
                (
                    "MA max shift=1",
                    {"algorithm": "MA", "LOCAL_SEARCH_MAX_SHIFT": 1},
                ),
                (
                    "MA max shift=5",
                    {"algorithm": "MA", "LOCAL_SEARCH_MAX_SHIFT": 5},
                ),
                (
                    "MA no group shift",
                    {"algorithm": "MA", "LOCAL_SEARCH_GROUP_SHIFT": False},
                ),
            ],
        ),
    ]


def _discussion_lines(all_rows, budgets, n_seeds):
    lines = [
        "## One-factor-at-a-time study",
        "",
        f"Fixed instance and pricing: ToU. Seeds: {n_seeds}. "
        f"Budgets: {list(budgets)}. W_PEAK = {config.W_PEAK}.",
        "Each table changes one factor while all other parameters stay at the "
        "default. Holm correction is applied within each budget row of a table.",
        "",
    ]
    for name, default_label, settings in _discussion_settings():
        lines += [
            f"### {name}",
            "",
            "| Budget | Setting | Median | Mean | Std | Best | Worst | "
            "Median diff vs default | Raw p | Holm p | Mean LS evals | Mean LS time (s) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for budget in budgets:
            default_rows = {
                row["seed"]: row
                for row in all_rows
                if row["experiment"] == name
                and row["setting"] == default_label
                and row["budget"] == budget
            }
            table_rows = []
            for label, _ in settings:
                selected = {
                    row["seed"]: row
                    for row in all_rows
                    if row["experiment"] == name
                    and row["setting"] == label
                    and row["budget"] == budget
                }
                shared = sorted(set(default_rows) & set(selected))
                values = [selected[seed]["objective"] for seed in shared]
                baseline = [default_rows[seed]["objective"] for seed in shared]
                differences = [v - b for v, b in zip(values, baseline)]
                stats = _stats(values)
                p_value = wilcoxon_signed_rank(baseline, values)
                table_rows.append(
                    (
                        label,
                        stats,
                        statistics.median(differences),
                        p_value,
                        statistics.mean(
                            selected[seed]["ls_evaluations"] for seed in shared
                        ),
                        statistics.mean(
                            selected[seed]["ls_time"] for seed in shared
                        ),
                    )
                )
            adjusted = holm_adjust([row[3] for row in table_rows])
            for (
                label,
                stats,
                median_diff,
                p_value,
                mean_ls_evals,
                mean_ls_time,
            ), p_holm in zip(table_rows, adjusted):
                lines.append(
                    f"| {budget} | {label} | {stats['median']:.4f} | "
                    f"{stats['mean']:.4f} | {stats['std']:.4f} | "
                    f"{stats['best']:.4f} | {stats['worst']:.4f} | "
                    f"{median_diff:.4f} | {p_value:.4g} | {p_holm:.4g} | "
                    f"{mean_ls_evals:.1f} | {mean_ls_time:.4f} |"
                )
        lines.append("")
    return lines


def run_discussion(seeds=None, budgets=None, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    budgets = list(DISCUSSION_BUDGETS if budgets is None else budgets)
    results_dir = Path(results_dir)
    all_rows = []
    for name, default_label, settings in _discussion_settings():
        for label, params in settings:
            params = dict(params)
            algorithm = params.pop("algorithm", "GA")
            for budget in budgets:
                for seed in seeds:
                    row = _run_one(algorithm, seed, budget, params)
                    row["experiment"] = name
                    row["setting"] = label
                    all_rows.append(row)
            print(f"discussion {name} {label}: done", flush=True)

    for name in dict.fromkeys(row["experiment"] for row in all_rows):
        plots.save_figure(
            plots.discussion_figure(all_rows, name),
            results_dir / f"discussion_{name}.png",
        )
    print(f"discussion wrote {len(dict.fromkeys(row['experiment'] for row in all_rows))} figures")
    return all_rows


def _sweep_lines(rows, bound, chosen, used_fallback):
    total_at_bound = sum(
        1 for row in rows if row["w_peak"] == chosen and row["peak"] <= bound + TOL
    )
    chosen_total = sum(1 for row in rows if row["w_peak"] == chosen)
    lines = [
        "## W_PEAK sweep",
        "",
        f"EV-only minimum net peak by exhaustive enumeration: {bound:.4f} kW. "
        "This is a lower bound; all other appliances are ignored. It is "
        "validation, not an optimisation competitor.",
        "",
        "| W_PEAK | Algorithm | Runs at bound | Median cost | Median peak | Mean interruptions (EV) | Mean interruptions (WH) | Runs with any interruption |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for w_peak in config.SWEEP_W_PEAKS:
        for algorithm in ("GA", "MA"):
            selected = [
                row
                for row in rows
                if row["w_peak"] == w_peak and row["algorithm"] == algorithm
            ]
            selected_at_bound = sum(
                1 for row in selected if row["peak"] <= bound + TOL
            )
            lines.append(
                f"| {w_peak} | {algorithm} | {selected_at_bound}/{len(selected)} | "
                f"{statistics.median(row['cost'] for row in selected):.4f} | "
                f"{statistics.median(row['peak'] for row in selected):.4f} | "
                f"{statistics.mean(row['interruptions_ev'] for row in selected):.2f} | "
                f"{statistics.mean(row['interruptions_water_heater'] for row in selected):.2f} | "
                f"{sum(1 for row in selected if row['interruptions_total'] > 0)}/{len(selected)} |"
            )
    if used_fallback:
        lines += [
            "",
            "Chosen rule: no W_PEAK reached the bound on more than half of all "
            f"runs, so the fallback chose the weight with the most runs at the "
            f"bound: W_PEAK = {chosen} ({total_at_bound}/{chosen_total} runs).",
        ]
    else:
        lines += [
            "",
            "Chosen rule: smallest W_PEAK reaching the bound on more than half "
            f"of all runs: W_PEAK = {chosen} ({total_at_bound}/{chosen_total} runs).",
        ]
    lines.append("")
    return lines


def run_sweep(seeds=None, budget=1000, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    results_dir = Path(results_dir)
    rows = []
    for w_peak in config.SWEEP_W_PEAKS:
        for algorithm in ("GA", "MA"):
            for seed in seeds:
                with overrides(w_peak=w_peak):
                    out = ga.run_ga(seed, budget=budget) if algorithm == "GA" else memetic.run_memetic(seed, budget=budget)
                result = out["best_result"]
                interruptions = _interruptions(out["best_chromosome"])
                rows.append(
                    {
                        "w_peak": w_peak,
                        "algorithm": algorithm,
                        "seed": seed,
                        "objective": result["objective"],
                        "cost": result["cost"],
                        "peak": result["peak"],
                        "violations": result["violations"],
                        "interruptions_total": sum(interruptions.values()),
                        "interruptions_ev": interruptions.get("ev_charger", 0),
                        "interruptions_water_heater": interruptions.get(
                            "water_heater", 0
                        ),
                    }
                )
            print(f"sweep w_peak={w_peak} {algorithm}: done", flush=True)
    bound = _ev_peak_lower_bound()
    chosen = None
    for w_peak in config.SWEEP_W_PEAKS:
        selected = [row for row in rows if row["w_peak"] == w_peak]
        reached = sum(1 for row in selected if row["peak"] <= bound + TOL)
        if reached > len(selected) / 2:
            chosen = w_peak
            break
    used_fallback = chosen is None
    if used_fallback:
        chosen = max(
            config.SWEEP_W_PEAKS,
            key=lambda w: sum(
                1
                for row in rows
                if row["w_peak"] == w and row["peak"] <= bound + TOL
            ),
        )
    plots.save_figure(
        plots.tradeoff_figure(rows), results_dir / "tradeoff_cost_peak.png"
    )
    print(
        f"sweep wrote {results_dir / 'tradeoff_cost_peak.png'}; "
        f"chosen W_PEAK={chosen}"
    )
    return rows, bound, chosen, used_fallback


def _profile_rows(chromosome):
    baseline_chromosome = evaluator.baseline_chromosome()
    baseline_loads = evaluator.appliance_loads(baseline_chromosome)
    optimized_loads = evaluator.appliance_loads(chromosome)
    baseline_net = evaluator.net_profile(baseline_chromosome)
    optimized_net = evaluator.net_profile(chromosome)
    prices = config.PRICES
    rows = []
    for slot in range(config.SLOTS_PER_DAY):
        row = {
            "hour": slot,
            "price": prices[slot],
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


def run_convergence(seeds=None, budget=2000, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    results_dir = Path(results_dir)
    generation_rows = []
    evaluation_rows = []
    best_chromosomes = {}

    for algorithm, runner in (("GA", ga.run_ga), ("MA", memetic.run_memetic)):
        for seed in seeds:
            out = runner(seed, budget=budget, record_history=True)
            for entry in out["history"]:
                generation_rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "generation": entry["generation"],
                        "best_so_far": entry["best_so_far"],
                        "population_best": entry["best"],
                        "population_mean": entry["mean"],
                        "population_worst": entry["worst"],
                        "best_cost_so_far": entry.get("best_cost_so_far"),
                        "best_peak_so_far": entry.get("best_peak_so_far"),
                        "population_best_cost": entry.get("best_cost"),
                        "population_mean_cost": entry.get("mean_cost"),
                        "population_best_peak": entry.get("best_peak"),
                        "population_mean_peak": entry.get("mean_peak"),
                        "local_search_evaluations": entry.get(
                            "local_search_evaluations", 0
                        ),
                        "evaluations": entry["evaluations"],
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
            previous = best_chromosomes.get(algorithm)
            if previous is None or (
                out["best_result"]["objective"] < previous[0]
            ):
                best_chromosomes[algorithm] = (
                    out["best_result"]["objective"],
                    out["best_chromosome"],
                )
        print(f"convergence {algorithm}: done", flush=True)

    for algorithm in ("GA", "MA"):
        plots.save_figure(
            plots.convergence_generation_figure(generation_rows, algorithm),
            results_dir / f"convergence_{algorithm.lower()}.png",
        )
    plots.save_figure(
        plots.convergence_comparison_figure(evaluation_rows),
        results_dir / "convergence_compare.png",
    )

    candidates = [
        (best_chromosomes[algorithm][0], algorithm, best_chromosomes[algorithm][1])
        for algorithm in ("GA", "MA")
    ]
    _, _, chromosome = min(candidates, key=lambda item: item[0])
    plots.save_figure(
        plots.profile_figure(_profile_rows(chromosome)),
        results_dir / "profiles_tou.png",
    )
    print(f"convergence wrote figures under {results_dir}")
    return generation_rows, evaluation_rows


def run_all(
    seeds=None,
    benchmark_budgets=None,
    discussion_budgets=None,
    sweep_budget=1000,
    convergence_budget=config.CONVERGENCE_BUDGET,
    results_dir=RESULTS_DIR,
):
    """Run every experiment, write the figures, and write analysis.md."""
    seeds = list(config.SEEDS if seeds is None else seeds)
    results_dir = Path(results_dir)
    benchmark_rows, best_known = run_benchmark(
        seeds, benchmark_budgets, results_dir
    )
    discussion_rows = run_discussion(seeds, discussion_budgets, results_dir)
    sweep_rows, bound, chosen, used_fallback = run_sweep(
        seeds, sweep_budget, results_dir
    )
    run_convergence(seeds, convergence_budget, results_dir)

    n_seeds = len({row["seed"] for row in benchmark_rows})
    discussion_budgets_used = sorted(
        {row["budget"] for row in discussion_rows}
    )
    lines = [
        "# Smart grid DSM analysis",
        "",
        "Generated from the in-memory experiment rows in one run; no raw CSV "
        "files are stored. Figures sit next to this file. Regenerate with "
        "`python -m src.experiments all`.",
        "",
        "## Files",
        "",
        "| File | Contents |",
        "|---|---|",
        "| `convergence_ga.png` | GA best-so-far objective per generation "
        "(mean and min-max band across seeds). |",
        "| `convergence_ma.png` | MA best-so-far objective per generation "
        "(mean and min-max band across seeds). |",
        "| `convergence_compare.png` | GA versus MA on the shared evaluation "
        "budget. |",
        "| `discussion_<factor>.png` | One-factor-at-a-time effect of parent "
        "selection, crossover, mutation method/rate, population size, elitism, "
        "survivor selection or local search. |",
        "| `profiles_tou.png` | Baseline versus optimised household load "
        "with solar and price overlaid. |",
        "| `savings_summary.png` | Cost and peak before/after for the best "
        "schedule. |",
        "| `tradeoff_cost_peak.png` | Cost-versus-peak trade-off from the W_PEAK "
        "sweep. |",
        "",
    ]
    lines += _benchmark_lines(
        benchmark_rows, best_known, _paired_rows(benchmark_rows)
    )
    lines += _savings_lines(_savings_rows(benchmark_rows))
    lines += _sweep_lines(sweep_rows, bound, chosen, used_fallback)
    lines += _discussion_lines(
        discussion_rows, discussion_budgets_used, n_seeds
    )
    path = results_dir / "analysis.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"all experiments and figures written under {results_dir}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    benchmark = sub.add_parser("benchmark", help="GA vs MA budget ladder")
    benchmark.add_argument("--seeds", default="0-29")
    benchmark.add_argument(
        "--budgets", default=",".join(str(b) for b in config.BENCHMARK_BUDGETS)
    )

    discussion = sub.add_parser("discussion", help="one-factor-at-a-time study")
    discussion.add_argument("--seeds", default="0-29")
    discussion.add_argument(
        "--budgets", default=",".join(str(b) for b in config.DISCUSSION_BUDGETS)
    )

    sweep = sub.add_parser("sweep", help="W_PEAK sweep and EV peak bound")
    sweep.add_argument("--seeds", default="0-29")
    sweep.add_argument("--budget", type=int, default=1000)

    convergence = sub.add_parser("convergence", help="GA/MA convergence histories")
    convergence.add_argument("--seeds", default="0-29")
    convergence.add_argument("--budget", type=int, default=config.CONVERGENCE_BUDGET)

    everything = sub.add_parser(
        "all", help="benchmark, discussion, sweep, convergence and plots"
    )
    everything.add_argument("--seeds", default="0-29")
    everything.add_argument(
        "--benchmark-budgets",
        default=",".join(str(b) for b in config.BENCHMARK_BUDGETS),
    )
    everything.add_argument(
        "--discussion-budgets",
        default=",".join(str(b) for b in config.DISCUSSION_BUDGETS),
    )
    everything.add_argument("--sweep-budget", type=int, default=1000)
    everything.add_argument(
        "--convergence-budget", type=int, default=config.CONVERGENCE_BUDGET
    )

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        run_benchmark(_parse_ints(args.seeds), _parse_ints(args.budgets))
    elif args.command == "discussion":
        run_discussion(_parse_ints(args.seeds), _parse_ints(args.budgets))
    elif args.command == "sweep":
        run_sweep(_parse_ints(args.seeds), args.budget)
    elif args.command == "convergence":
        run_convergence(_parse_ints(args.seeds), args.budget)
    elif args.command == "all":
        run_all(
            _parse_ints(args.seeds),
            _parse_ints(args.benchmark_budgets),
            _parse_ints(args.discussion_budgets),
            args.sweep_budget,
            args.convergence_budget,
        )


if __name__ == "__main__":
    main()
