"""Illustrative peak-shaving demonstration on a relaxed EV window.

This module does NOT change the frozen instance in ``data/processed/`` or
``docs/CONTRACT.md``. It temporarily replaces ``config.JOBS`` and
``config.APPLIANCES`` in memory for one clearly labelled experiment, then
restores them. The 7 kW EV charger in the frozen instance can never reduce the
net peak below 7.5 kW (see :func:`ev_peak_floor`); the demo widens the EV
window only to show what peak shaving would look like.
"""

import copy
import csv
import itertools
import os
from contextlib import contextmanager
from dataclasses import replace

import matplotlib.pyplot as plt

from src.optimization import config, evaluator, ga

RESULTS_DIR = "results"
DEMO_EV_LATEST_END = 17  # experiment-only: frozen value is 9
DEMO_W_PEAK = 10.0  # experiment-only: frozen value is 1.0
DEMO_SEED = 0
DEMO_BUDGET = 2000


def ev_peak_floor(jobs=None):
    """Lowest possible net peak from the EV charger alone, over all windows.

    Other appliances are ignored, so this is a lower bound on the household
    peak. On the frozen instance it is 7.5 kW: four 7 kW chunks must occupy
    slots in 0..8, and at least one of those slots has no solar credit.
    """
    jobs = config.JOBS if jobs is None else jobs
    ev_jobs = [job for job in jobs if job["appliance"] == "ev_charger"]
    if not ev_jobs:
        return 0.0

    n = config.SLOTS_PER_DAY
    start_ranges = [
        range(job["earliest_start"], job["latest_start"] + 1) for job in ev_jobs
    ]
    best = float("inf")
    for starts in itertools.product(*start_ranges):
        load = [0.0] * n
        valid = True
        for job, start in zip(ev_jobs, starts):
            for offset in range(job["duration_h"]):
                slot = start + offset
                if slot >= n:
                    valid = False
                    break
                load[slot] += job["power_kw"]
            if not valid:
                break
        if not valid:
            continue
        # Reject overlapping chunks of the same appliance.
        coverage = [0] * n
        for job, start in zip(ev_jobs, starts):
            for offset in range(job["duration_h"]):
                coverage[start + offset] += 1
        if any(value > 1 for value in coverage):
            continue
        net = [
            max(0.0, load[h] + config.BASE_LOAD_KW[h] - config.SOLAR_KW[h])
            for h in range(n)
        ]
        best = min(best, max(net))
    return best


@contextmanager
def _demo_instance():
    old_jobs = config.JOBS
    old_appliances = config.APPLIANCES
    old_genes = config.N_GENES
    old_peak_weight = config.W_PEAK

    jobs = copy.deepcopy(old_jobs)
    for job in jobs:
        if job["appliance"] == "ev_charger":
            job["latest_start"] = DEMO_EV_LATEST_END - job["duration_h"]

    appliances = dict(old_appliances)
    if "ev_charger" in appliances:
        appliances["ev_charger"] = replace(
            appliances["ev_charger"], latest_end=DEMO_EV_LATEST_END
        )

    try:
        config.JOBS = jobs
        config.APPLIANCES = appliances
        config.N_GENES = len(jobs)
        # The demo is peak-focused so the coordinated EV move is reachable;
        # the frozen objective weight is restored as soon as the demo exits.
        config.W_PEAK = DEMO_W_PEAK
        yield
    finally:
        config.JOBS = old_jobs
        config.APPLIANCES = old_appliances
        config.N_GENES = old_genes
        config.W_PEAK = old_peak_weight


def run_demo(seed=DEMO_SEED, budget=DEMO_BUDGET):
    """Run the relaxed-EV-window demo and return its measured numbers."""
    with _demo_instance():
        floor = ev_peak_floor()
        baseline = evaluator.evaluate(
            evaluator.baseline_chromosome(), scenario="tou"
        )
        out = ga.run_ga(seed, budget=budget)
        chromosome = out["best_chromosome"]
        optimized = evaluator.evaluate(chromosome, scenario="tou")
        savings = evaluator.savings(chromosome, scenario="tou")
        profiles = evaluator.before_after_profiles(chromosome, scenario="tou")
        return {
            "seed": seed,
            "budget": budget,
            "ev_latest_end": DEMO_EV_LATEST_END,
            "demo_w_peak": DEMO_W_PEAK,
            "ev_peak_floor_kw": floor,
            "baseline_cost": baseline["cost"],
            "optimized_cost": optimized["cost"],
            "baseline_peak": baseline["peak"],
            "optimized_peak": optimized["peak"],
            "cost_savings_pct": savings["cost_savings_pct"],
            "peak_savings_pct": savings["peak_savings_pct"],
            "feasible": optimized["feasible"],
            "evaluations": out["evaluations_used"],
            "chromosome": list(chromosome),
            "baseline_profile": profiles["baseline"],
            "optimized_profile": profiles["optimized"],
        }


def plot_demo(demo, out=None):
    label = "illustrative relaxed-EV-window profile (NOT the frozen instance)"
    hours = range(len(demo["baseline_profile"]))

    plt.figure(figsize=(11, 6))
    plt.plot(hours, demo["baseline_profile"], label="Baseline", marker="o")
    plt.plot(hours, demo["optimized_profile"], label="Optimized", marker="s")
    plt.axhline(
        demo["ev_peak_floor_kw"],
        color="gray",
        linestyle="--",
        label=f"EV-only floor ({demo['ev_peak_floor_kw']:.2f} kW)",
    )
    plt.xlabel("Hour")
    plt.ylabel("Net electricity import (kW)")
    plt.title(
        "Peak-shaving illustration: relaxed EV window\n"
        "(experiment only, NOT the frozen instance)"
    )
    plt.xticks(list(hours))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if out is None:
        out = os.path.join(RESULTS_DIR, "profiles_peak_demo_relaxed_ev.png")
    out = str(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out)
    plt.close()
    return out


def save_demo_report(demo, frozen_floor, frozen_peak, out=None):
    if out is None:
        out = os.path.join(RESULTS_DIR, "peak_demo_relaxed_ev.md")
    out = str(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    lines = [
        "# Illustrative peak-shaving demonstration — relaxed EV window",
        "",
        "**This is NOT the frozen instance.** It is an experiment-only profile "
        "created in memory by widening the EV charger window from "
        f"`latest_end={config.DEMO_FROZEN_EV_LATEST_END}` to "
        f"`latest_end={demo['ev_latest_end']}` and, for this illustration only, "
        f"raising `W_PEAK` from `{config.W_PEAK}` to `{demo['demo_w_peak']}` so "
        "the coordinated EV move is reachable. The frozen evaluator, "
        "`docs/CONTRACT.md`, `data/processed/appliances.json` and "
        "`config/pricing.json` are untouched.",
        "",
        "## Frozen-instance result (for contrast)",
        "",
        f"- EV-only lower bound on net peak: **{frozen_floor:.2f} kW**.",
        f"- Observed baseline/optimised peak on the frozen instance: "
        f"**{frozen_peak:.2f} kW**.",
        "- The frozen 7 kW EV must occupy four slots in 0..8, where solar is "
        "zero or weak, so at least one EV slot has net import 7 + 0.5 = 7.5 kW. "
        "No schedule can reduce the frozen peak below 7.5 kW.",
        "",
        "## Relaxed-window experiment (GA)",
        "",
        f"- Seed: {demo['seed']}, budget: {demo['budget']} evaluations.",
        f"- EV window: `latest_end={demo['ev_latest_end']}` (experiment only).",
        f"- EV-only lower bound on net peak: {demo['ev_peak_floor_kw']:.2f} kW.",
        f"- Baseline peak: {demo['baseline_peak']:.2f} kW.",
        f"- Optimised peak: {demo['optimized_peak']:.2f} kW.",
        f"- Peak reduction: {demo['peak_savings_pct']:.2f}%.",
        f"- Baseline cost: {demo['baseline_cost']:.2f}.",
        f"- Optimised cost: {demo['optimized_cost']:.2f}.",
        f"- Cost saving: {demo['cost_savings_pct']:.2f}%.",
        f"- Feasible: {demo['feasible']}.",
        f"- Chromosome: `{demo['chromosome']}`.",
        "",
        "All numbers above were produced by the final code run. They are "
        "reported only to illustrate peak shaving and are not results for the "
        "frozen instance.",
        "",
    ]
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return out


def _write_demo_csv(demo, out):
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["hour", "baseline_net_kw", "optimized_net_kw"])
        for hour, (baseline, optimized) in enumerate(
            zip(demo["baseline_profile"], demo["optimized_profile"])
        ):
            writer.writerow([hour, baseline, optimized])
    return out


def write_demo_outputs(results_dir=RESULTS_DIR, seed=DEMO_SEED, budget=DEMO_BUDGET):
    """Run the demo and write its plot, CSV and clearly labelled report."""
    frozen_floor = ev_peak_floor()
    frozen_peak = evaluator.evaluate(
        evaluator.baseline_chromosome(), scenario="tou"
    )["peak"]
    demo = run_demo(seed=seed, budget=budget)

    os.makedirs(results_dir, exist_ok=True)
    plot_path = plot_demo(
        demo, out=os.path.join(results_dir, "profiles_peak_demo_relaxed_ev.png")
    )
    report_path = save_demo_report(
        demo,
        frozen_floor,
        frozen_peak,
        out=os.path.join(results_dir, "peak_demo_relaxed_ev.md"),
    )
    csv_path = _write_demo_csv(
        demo, os.path.join(results_dir, "peak_demo_relaxed_ev.csv")
    )
    return {
        "demo": demo,
        "plot": plot_path,
        "report": report_path,
        "csv": csv_path,
        "frozen_floor": frozen_floor,
        "frozen_peak": frozen_peak,
    }


# Kept as a module constant so the report can quote the untouched value.
config.DEMO_FROZEN_EV_LATEST_END = config.APPLIANCES["ev_charger"].latest_end

if __name__ == "__main__":
    written = write_demo_outputs()
    print("plot:", written["plot"])
    print("report:", written["report"])
    print("csv:", written["csv"])
