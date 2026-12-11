"""One experiment runner: benchmark, discussion, sweep and convergence."""

import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

from src.optimization import config, evaluator, ga, memetic
from src.optimization.overrides import overrides

RESULTS_DIR = Path("results")
SCENARIOS = ("flat", "tou", "spiky")
BUDGETS = (100, 250, 500, 1000, 2000, 5000)
DISCUSSION_BUDGETS = (100, 250, 1000)
TOL = 1e-9
ROW_FIELDS = [
    "scenario",
    "budget",
    "algorithm",
    "seed",
    "objective",
    "cost",
    "peak",
    "violations",
    "feasible",
    "evaluations",
    "ls_calls",
    "ls_evaluations",
    "interruptions_total",
    "schedule",
    "chromosome",
]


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


def _run_one(algorithm, seed, budget, scenario, params=None):
    params = dict(params or {})
    runner = ga.run_ga if algorithm == "GA" else memetic.run_memetic
    with overrides(scenario=scenario):
        out = runner(seed, budget=budget, **params)
    result = out["best_result"]
    interruptions = _interruptions(out["best_chromosome"])
    return {
        "scenario": scenario,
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
        "interruptions_total": sum(interruptions.values()),
        "schedule": _schedule_text(out["best_chromosome"]),
        "chromosome": str(list(out["best_chromosome"])),
        "_interruptions": interruptions,
    }


def _write_csv(path, rows, fields=ROW_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _rounded_rows(rows):
    out = []
    for row in rows:
        copied = dict(row)
        for key in ("objective", "cost", "peak"):
            copied[key] = round(copied[key], 9)
        out.append(copied)
    return out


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
    for scenario in SCENARIOS:
        for budget in sorted({row["budget"] for row in rows}):
            ga_rows = {
                row["seed"]: row
                for row in rows
                if row["scenario"] == scenario
                and row["budget"] == budget
                and row["algorithm"] == first
            }
            ma_rows = {
                row["seed"]: row
                for row in rows
                if row["scenario"] == scenario
                and row["budget"] == budget
                and row["algorithm"] == second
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
                    "scenario": scenario,
                    "budget": budget,
                    "n": len(seeds),
                    "ma_better": better,
                    "tie": ties,
                    "ma_worse": worse,
                    "median_paired_difference": statistics.median(differences),
                    "p": p_value,
                }
            )
    for scenario in SCENARIOS:
        block = [row for row in out if row["scenario"] == scenario]
        for row, adjusted in zip(block, holm_adjust([row["p"] for row in block])):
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


def _benchmark_table(rows, scenario, best_known):
    lines = [
        "| Budget | Algorithm | Seeds at best found | Median objective | Mean | Std | Best | Worst | Mean cost | Mean peak | Violations | Interruptions | LS calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for budget in sorted({row["budget"] for row in rows}):
        for algorithm in ("GA", "MA"):
            selected = [
                row
                for row in rows
                if row["scenario"] == scenario
                and row["budget"] == budget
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


def run_benchmark(seeds=None, budgets=None, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    budgets = list(BUDGETS if budgets is None else budgets)
    rows = []
    for scenario in SCENARIOS:
        for budget in budgets:
            for seed in seeds:
                rows.append(_run_one("GA", seed, budget, scenario))
                rows.append(_run_one("MA", seed, budget, scenario))
            print(f"benchmark {scenario} budget {budget}: done", flush=True)
    results_dir = Path(results_dir)
    _write_csv(results_dir / "runs.csv", _rounded_rows(rows))

    best_known = {
        scenario: min(
            row["objective"] for row in rows if row["scenario"] == scenario
        )
        for scenario in SCENARIOS
    }
    paired = _paired_rows(rows)
    lines = [
        "# GA vs MA benchmark",
        "",
        f"Seeds: {len(seeds)}. Budget ladder: {budgets}. "
        "Objective = cost + W_PEAK * peak + 1000 * violations; lower is better.",
        f"W_PEAK = {config.W_PEAK}. 'Best found' means the best objective seen in "
        "this run set; it is not a certified global optimum.",
        "",
    ]
    for scenario in SCENARIOS:
        lines += [
            f"## {scenario}",
            "",
            f"Best found objective: {best_known[scenario]:.4f}. "
            "Cost and peak are reported separately below.",
            "",
        ]
        lines += _benchmark_table(rows, scenario, best_known[scenario])
        lines += [
            "",
            "| Budget | MA better | Tie | MA worse | Median MA-GA | Raw p | Holm p | Label |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in paired:
            if row["scenario"] != scenario:
                continue
            lines.append(
                f"| {row['budget']} | {row['ma_better']} | {row['tie']} | "
                f"{row['ma_worse']} | {row['median_paired_difference']:.4f} | "
                f"{row['p']:.4g} | {row['p_holm']:.4g} | {row['label']} |"
            )
        lines.append("")
    lines += [
        "Holm correction is applied within each scenario block across budgets. "
        "An all-ties block is reported as p = 1 and label 'identical'.",
    ]
    (results_dir / "benchmark_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"benchmark wrote {results_dir / 'runs.csv'}")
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
                    row = _run_one(algorithm, seed, budget, "tou", params)
                    row["experiment"] = name
                    row["setting"] = label
                    all_rows.append(row)
            print(f"discussion {name} {label}: done", flush=True)

    fields = ["experiment", "setting"] + ROW_FIELDS
    _write_csv(results_dir / "discussion_runs.csv", _rounded_rows(all_rows), fields)

    lines = [
        "# One-factor-at-a-time discussion experiments",
        "",
        f"Fixed instance and scenario: tou. Seeds: {len(seeds)}. "
        f"Budgets: {budgets} (1000 is a sanity row). W_PEAK = {config.W_PEAK}.",
        "Each table changes one factor while all other parameters stay at the "
        "default. Holm correction is applied within each budget row of a table.",
        "",
    ]
    for name, default_label, settings in _discussion_settings():
        lines += [
            f"## {name}",
            "",
            "| Budget | Setting | Median | Mean | Std | Best | Worst | Median diff vs default | Raw p | Holm p |",
            "|---|---|---|---|---|---|---|---|---|---|",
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
                    (label, stats, statistics.median(differences), p_value)
                )
            adjusted = holm_adjust([row[3] for row in table_rows])
            for (label, stats, median_diff, p_value), p_holm in zip(
                table_rows, adjusted
            ):
                lines.append(
                    f"| {budget} | {label} | {stats['median']:.4f} | "
                    f"{stats['mean']:.4f} | {stats['std']:.4f} | "
                    f"{stats['best']:.4f} | {stats['worst']:.4f} | "
                    f"{median_diff:.4f} | {p_value:.4g} | {p_holm:.4g} |"
                )
        lines.append("")
    (results_dir / "discussion_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"discussion wrote {results_dir / 'discussion_runs.csv'}")
    return all_rows


def run_sweep(seeds=None, budget=1000, results_dir=RESULTS_DIR):
    seeds = list(config.SEEDS if seeds is None else seeds)
    results_dir = Path(results_dir)
    rows = []
    for w_peak in (1, 2, 5, 10):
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
    _write_csv(
        results_dir / "sweep.csv",
        rows,
        [
            "w_peak",
            "algorithm",
            "seed",
            "objective",
            "cost",
            "peak",
            "violations",
            "interruptions_total",
            "interruptions_ev",
            "interruptions_water_heater",
        ],
    )
    bound = _ev_peak_lower_bound()
    chosen = None
    for w_peak in (1, 2, 5, 10):
        selected = [row for row in rows if row["w_peak"] == w_peak]
        reached = sum(1 for row in selected if row["peak"] <= bound + TOL)
        if reached > len(selected) / 2:
            chosen = w_peak
            break
    used_fallback = chosen is None
    if used_fallback:
        chosen = max(
            (1, 2, 5, 10),
            key=lambda w: sum(
                1
                for row in rows
                if row["w_peak"] == w and row["peak"] <= bound + TOL
            ),
        )
    total_at_bound = sum(
        1 for row in rows if row["w_peak"] == chosen and row["peak"] <= bound + TOL
    )
    chosen_total = sum(1 for row in rows if row["w_peak"] == chosen)
    lines = [
        "# W_PEAK sweep",
        "",
        f"EV-only minimum net peak by exhaustive enumeration: {bound:.4f} kW. "
        "This is a lower bound; all other appliances are ignored. It is "
        "validation, not an optimisation competitor.",
        "",
        "| W_PEAK | Algorithm | Runs at bound | Median cost | Median peak | Mean interruptions (EV) | Mean interruptions (WH) | Runs with any interruption |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for w_peak in (1, 2, 5, 10):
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
    (results_dir / "sweep_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    (results_dir / "chosen_w_peak.txt").write_text(f"{chosen}\n", encoding="utf-8")
    print(f"sweep wrote {results_dir / 'sweep.csv'}; chosen W_PEAK={chosen}")
    return rows, bound, chosen


def _profile_rows(chromosome, scenario):
    baseline_chromosome = evaluator.baseline_chromosome()
    baseline_loads = evaluator.appliance_loads(baseline_chromosome)
    optimized_loads = evaluator.appliance_loads(chromosome)
    baseline_net = evaluator.net_profile(baseline_chromosome, scenario=scenario)
    optimized_net = evaluator.net_profile(chromosome, scenario=scenario)
    prices = config.PRICE_SCENARIOS[scenario]
    rows = []
    for slot in range(config.SLOTS_PER_DAY):
        row = {
            "scenario": scenario,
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
    best_rows = []
    best_chromosomes = {}

    for algorithm, runner in (("GA", ga.run_ga), ("MA", memetic.run_memetic)):
        for seed in seeds:
            with overrides(scenario="tou"):
                out = runner(seed, budget=budget, record_history=True)
            for entry in out["history"]:
                generation_rows.append(
                    {
                        "scenario": "tou",
                        "algorithm": algorithm,
                        "seed": seed,
                        "generation": entry["generation"],
                        "best_so_far": entry["best_so_far"],
                        "population_best": entry["best"],
                        "population_mean": entry["mean"],
                        "population_worst": entry["worst"],
                        "evaluations": entry["evaluations"],
                    }
                )
            for entry in out["trace"]:
                evaluation_rows.append(
                    {
                        "scenario": "tou",
                        "algorithm": algorithm,
                        "seed": seed,
                        "evaluation": entry["evaluation"],
                        "best_so_far": entry["best_so_far"],
                    }
                )
            best_rows.append(
                {
                    "scenario": "tou",
                    "algorithm": algorithm,
                    "seed": seed,
                    "objective": out["best_result"]["objective"],
                    "cost": out["best_result"]["cost"],
                    "peak": out["best_result"]["peak"],
                    "violations": out["best_result"]["violations"],
                    "chromosome": str(out["best_chromosome"]),
                    "schedule": _schedule_text(out["best_chromosome"]),
                }
            )
            best_chromosomes[("tou", algorithm)] = (
                out["best_result"]["objective"],
                out["best_chromosome"],
            )
        print(f"convergence tou {algorithm}: done", flush=True)

    # Representative best schedules for the other scenarios.
    for scenario in ("flat", "spiky"):
        for algorithm, runner in (("GA", ga.run_ga), ("MA", memetic.run_memetic)):
            best = None
            for seed in seeds:
                with overrides(scenario=scenario):
                    out = runner(seed, budget=budget)
                if best is None or out["best_result"]["objective"] < best[0]:
                    best = (
                        out["best_result"]["objective"],
                        out["best_chromosome"],
                        seed,
                        out["best_result"],
                    )
            best_rows.append(
                {
                    "scenario": scenario,
                    "algorithm": algorithm,
                    "seed": best[2],
                    "objective": best[3]["objective"],
                    "cost": best[3]["cost"],
                    "peak": best[3]["peak"],
                    "violations": best[3]["violations"],
                    "chromosome": str(best[1]),
                    "schedule": _schedule_text(best[1]),
                }
            )
            best_chromosomes[(scenario, algorithm)] = (best[0], best[1])
            print(f"convergence {scenario} {algorithm}: done", flush=True)

    _write_csv(
        results_dir / "convergence_generations.csv",
        generation_rows,
        [
            "scenario",
            "algorithm",
            "seed",
            "generation",
            "best_so_far",
            "population_best",
            "population_mean",
            "population_worst",
            "evaluations",
        ],
    )
    _write_csv(
        results_dir / "convergence_evaluations.csv",
        evaluation_rows,
        ["scenario", "algorithm", "seed", "evaluation", "best_so_far"],
    )
    _write_csv(
        results_dir / "best_schedules.csv",
        best_rows,
        [
            "scenario",
            "algorithm",
            "seed",
            "objective",
            "cost",
            "peak",
            "violations",
            "chromosome",
            "schedule",
        ],
    )

    for scenario in SCENARIOS:
        candidates = [
            (best_chromosomes[(scenario, algorithm)][0], algorithm,
             best_chromosomes[(scenario, algorithm)][1])
            for algorithm in ("GA", "MA")
        ]
        _, _, chromosome = min(candidates, key=lambda item: item[0])
        profile_rows = _profile_rows(chromosome, scenario)
        _write_csv(
            results_dir / f"profile_{scenario}.csv",
            profile_rows,
            list(profile_rows[0].keys()),
        )
        schedule_rows = []
        for algorithm in ("GA", "MA"):
            for item in evaluator.appliance_runs(
                best_chromosomes[(scenario, algorithm)][1]
            ):
                schedule_rows.append(
                    {
                        "scenario": scenario,
                        "algorithm": algorithm,
                        "appliance": item["appliance"],
                        "runs": ", ".join(
                            f"{start:02d}-{end - 1:02d}"
                            for start, end in item["runs"]
                        ),
                        "n_runs": len(item["runs"]),
                        "interruptions": item["interruptions"],
                    }
                )
        _write_csv(
            results_dir / f"schedule_{scenario}.csv",
            schedule_rows,
            [
                "scenario",
                "algorithm",
                "appliance",
                "runs",
                "n_runs",
                "interruptions",
            ],
        )
    print(f"convergence wrote histories and schedules under {results_dir}")
    return generation_rows, evaluation_rows, best_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    benchmark = sub.add_parser("benchmark", help="GA vs MA budget ladder")
    benchmark.add_argument("--seeds", default="0-29")
    benchmark.add_argument("--budgets", default="100,250,500,1000,2000,5000")

    discussion = sub.add_parser("discussion", help="one-factor-at-a-time study")
    discussion.add_argument("--seeds", default="0-29")
    discussion.add_argument("--budgets", default="100,250,1000")

    sweep = sub.add_parser("sweep", help="W_PEAK sweep and EV peak bound")
    sweep.add_argument("--seeds", default="0-29")
    sweep.add_argument("--budget", type=int, default=1000)

    convergence = sub.add_parser("convergence", help="GA/MA convergence histories")
    convergence.add_argument("--seeds", default="0-29")
    convergence.add_argument("--budget", type=int, default=2000)

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        run_benchmark(_parse_ints(args.seeds), _parse_ints(args.budgets))
    elif args.command == "discussion":
        run_discussion(_parse_ints(args.seeds), _parse_ints(args.budgets))
    elif args.command == "sweep":
        run_sweep(_parse_ints(args.seeds), args.budget)
    elif args.command == "convergence":
        run_convergence(_parse_ints(args.seeds), args.budget)


if __name__ == "__main__":
    main()
