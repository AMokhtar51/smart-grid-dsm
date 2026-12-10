"""Simulation and results stub (results team - implement this file).

Team 2 hands you their best chromosome (list[int], see docs/HANDOFF.md).
Everything numerical is already computed by evaluator - your job is to wrap
and visualise it:

- evaluator.before_after_profiles(chrom, scenario="tou")
    -> {"baseline": [24 net-import kW values], "optimized": [...]}
- evaluator.savings(chrom, scenario="tou")
    -> {"baseline_cost", "optimized_cost", "cost_savings",
        "cost_savings_pct", "baseline_peak", "optimized_peak",
        "peak_savings_pct"}

What to build (matplotlib, already in requirements.txt):
- before_after_profiles / savings_summary: thin wrappers returning exactly
  what evaluator gives, so team 2's runner can call this module without
  touching evaluator internals.
- plot_profiles(chromosome, scenario=None, out=None): one chart, two lines -
  baseline vs optimised net import (kW) over the 24 hourly slots. This is the
  "load profile before/after optimisation" figure; annotate the peak value of
  each line (peak shaving) and save to results/ (default name
  results/profiles_<scenario>.png).
- save_report(chromosome, scenario=None, out=None): a comparative markdown
  report at results/report_<scenario>.md: cost savings and peak-shaving table
  from savings_summary (baseline vs optimised, absolute + %), plus a per-slot
  table of the two profiles. State the scenario and the appliance sources.

Write nothing outside results/ (the dir exists, kept by results/.gitkeep).

Expected interface:
- before_after_profiles(chromosome, scenario=None) -> dict with "baseline"
  and "optimized" per-slot net import lists.
- savings_summary(chromosome, scenario=None) -> dict from evaluator.savings.
- plot_profiles(chromosome, scenario=None, out=None) -> path of saved figure.
- save_report(chromosome, scenario=None, out=None) -> path of saved report.
"""

from src.optimization import evaluator
from pathlib import Path
import matplotlib.pyplot as plt

def before_after_profiles(chromosome, scenario=None):
    return evaluator.before_after_profiles(chromosome, scenario=scenario)


def savings_summary(chromosome, scenario=None):
    return evaluator.savings(chromosome, scenario=scenario)


def plot_profiles(chromosome, scenario=None, out=None):
    profiles = before_after_profiles(chromosome, scenario=scenario)

    baseline = profiles["baseline"]
    optimized = profiles["optimized"]

    if len(baseline) != len(optimized):
        raise ValueError("Baseline and optimized profiles must have the same length")

    hours = range(len(baseline))

    plt.figure(figsize=(12, 6))

    plt.plot(hours, baseline, label="Baseline", marker="o")
    plt.plot(hours, optimized, label="Optimized", marker="s")

    plt.xlabel("Hour")
    plt.ylabel("Net Electricity Import")
    plt.title("Baseline vs Optimized Energy Profiles")
    plt.xticks(list(hours))
    plt.grid(True)
    plt.legend()

    if out is None:
        out = Path("results") / "profiles_tou.png"
    else:
        out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out)
    plt.close()

    return out


def _scenario_label(scenario):
    return scenario if scenario is not None else "tou"


def plot_history(history, algorithm="GA", scenario=None, out=None):
    """Plot best/mean/worst objective per generation for one algorithm."""
    if not history:
        raise ValueError("history must contain at least one generation")

    generations = [row["generation"] for row in history]
    best = [row["best"] for row in history]
    mean = [row["mean"] for row in history]
    worst = [row["worst"] for row in history]
    label = _scenario_label(scenario)

    plt.figure(figsize=(10, 6))
    plt.plot(generations, best, label="Best", marker="o")
    plt.plot(generations, mean, label="Mean", marker="s")
    plt.plot(generations, worst, label="Worst", marker="^")
    plt.xlabel("Generation")
    plt.ylabel("Objective (lower is better)")
    plt.title(f"{algorithm} convergence - {label} pricing")
    plt.grid(True)
    plt.legend()

    if out is None:
        out = Path("results") / f"convergence_{algorithm.lower()}_{label}.png"
    else:
        out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    return out


def plot_history_comparison(ga_history, ma_history, scenario=None, out=None):
    """Plot the best objective per generation for GA and MA on one figure."""
    if not ga_history or not ma_history:
        raise ValueError("both histories must contain at least one generation")
    label = _scenario_label(scenario)

    plt.figure(figsize=(10, 6))
    plt.plot(
        [row["generation"] for row in ga_history],
        [row["best"] for row in ga_history],
        label="GA best",
        marker="o",
    )
    plt.plot(
        [row["generation"] for row in ma_history],
        [row["best"] for row in ma_history],
        label="MA best",
        marker="s",
    )
    plt.xlabel("Generation")
    plt.ylabel("Best objective (lower is better)")
    plt.title(f"GA vs MA convergence - {label} pricing")
    plt.grid(True)
    plt.legend()

    if out is None:
        out = Path("results") / f"convergence_compare_{label}.png"
    else:
        out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    return out


def save_report(chromosome, scenario=None, out=None):
    from src.simulations.peak_demo import ev_peak_floor

    savings = savings_summary(chromosome, scenario=scenario)
    floor = ev_peak_floor()

    report = f"""# Time-of-Use Optimization Report

## Cost Analysis

- Baseline Cost: {savings['baseline_cost']:.2f}
- Optimized Cost: {savings['optimized_cost']:.2f}
- Cost Savings: {savings['cost_savings']:.2f}
- Cost Savings Percentage: {savings['cost_savings_pct']:.2f}%

## Peak Load Analysis

- Baseline Peak: {savings['baseline_peak']:.2f}
- Optimized Peak: {savings['optimized_peak']:.2f}
- Peak Savings Percentage: {savings['peak_savings_pct']:.2f}%

## Peak Note (frozen instance)

The EV-only lower bound on the net peak is {floor:.2f} kW. The frozen
instance uses a 7.0 kW EV charger that must occupy four slots in 0..8, where
solar generation is zero or weak, so at least one EV slot has net import
7.0 + 0.5 = 7.5 kW. The optimised peak therefore cannot fall below the
baseline peak on the frozen instance. See
`results/peak_demo_relaxed_ev.md` for a clearly labelled **illustrative**
relaxed-EV-window experiment; it is not a result for the frozen instance.

## Conclusion

The optimization results show the improvement
achieved by scheduling appliances based on
Time-of-Use electricity pricing.
"""

    if out is None:
        out = Path("results") / "report_tou.md"
    else:
        out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(report, encoding="utf-8")

    return out
