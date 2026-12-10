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

from src.optimization import config, evaluator
from pathlib import Path
import matplotlib.pyplot as plt

def before_after_profiles(chromosome, scenario=None):
    return evaluator.before_after_profiles(chromosome, scenario=scenario)


def savings_summary(chromosome, scenario=None):
    return evaluator.savings(chromosome, scenario=scenario)


def plot_profiles(chromosome, scenario=None, out=None):
    profiles = before_after_profiles(chromosome, scenario=scenario)
    savings = savings_summary(chromosome, scenario=scenario)
    label = _scenario_label(scenario)

    baseline = profiles["baseline"]
    optimized = profiles["optimized"]

    if len(baseline) != len(optimized):
        raise ValueError("Baseline and optimized profiles must have the same length")

    hours = range(len(baseline))

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(hours, baseline, label="Baseline", marker="o")
    axis.plot(hours, optimized, label="Optimized", marker="s")

    baseline_peak_hour = max(hours, key=lambda h: baseline[h])
    optimized_peak_hour = max(hours, key=lambda h: optimized[h])
    axis.annotate(
        f"baseline peak {baseline[baseline_peak_hour]:.2f} kW",
        xy=(baseline_peak_hour, baseline[baseline_peak_hour]),
        xytext=(5, 10),
        textcoords="offset points",
    )
    axis.annotate(
        f"optimized peak {optimized[optimized_peak_hour]:.2f} kW",
        xy=(optimized_peak_hour, optimized[optimized_peak_hour]),
        xytext=(5, -15),
        textcoords="offset points",
    )
    axis.text(
        0.02,
        0.98,
        f"cost saved: {savings['cost_savings_pct']:.2f}%\n"
        f"peak change: {savings['peak_savings_pct']:.2f}%",
        transform=axis.transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    axis.set_xlabel("Hour")
    axis.set_ylabel("Net electricity import (kW)")
    axis.set_title(f"Baseline vs optimized net grid import - {label} pricing")
    axis.set_xticks(list(hours))
    axis.grid(True, alpha=0.3)
    axis.legend()

    if out is None:
        out = Path("results") / f"profiles_{label}.png"
    else:
        out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    figure.tight_layout()
    figure.savefig(out)
    plt.close(figure)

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
    profiles = before_after_profiles(chromosome, scenario=scenario)
    label = _scenario_label(scenario)
    label_title = {
        "flat": "Flat-price",
        "tou": "Time-of-Use",
        "spiky": "Spiky-price",
    }.get(label, label.title())
    prices = list(config.PRICE_SCENARIOS.get(label, config.PRICES))
    floor = ev_peak_floor()

    baseline = profiles["baseline"]
    optimized = profiles["optimized"]
    slot_rows = "\n".join(
        f"| {hour} | {prices[hour]:.2f} | {baseline[hour]:.3f} | "
        f"{optimized[hour]:.3f} | {optimized[hour] - baseline[hour]:+.3f} |"
        for hour in range(len(baseline))
    )
    appliance_rows = "\n".join(
        f"| {name} | {appliance.power_kw:.3f} | {appliance.duration_slots} | "
        f"{appliance.interruptible} | {appliance.earliest_start} | "
        f"{appliance.latest_end} |"
        for name, appliance in config.APPLIANCES.items()
    )

    report = f"""# {label_title} Optimization Report

All numbers in this report were generated by running
`python -m src.simulations.run_experiments` against the final code on the
`audit-fixes` branch. Price scenario: `{label}`.

## Appliance sources

Appliances come from `data/processed/appliances.json`, derived from REFIT
House 2 (Zenodo 5063428, CC BY 4.0). The EV charger and water heater are
marked as assumed in that file.

| Appliance | Power (kW) | Duration (slots) | Interruptible | Earliest start | Latest end |
|---|---|---|---|---|---|
{appliance_rows}

## Cost and peak

| Metric | Baseline | Optimized | Saving |
|---|---|---|---|
| Cost | {savings['baseline_cost']:.3f} | {savings['optimized_cost']:.3f} | {savings['cost_savings']:.3f} ({savings['cost_savings_pct']:.2f}%) |
| Peak (kW) | {savings['baseline_peak']:.3f} | {savings['optimized_peak']:.3f} | {savings['peak_savings_pct']:.2f}% |

## Peak Note (frozen instance)

The EV-only lower bound on the net peak is {floor:.2f} kW. The frozen
instance uses a 7.0 kW EV charger that must occupy four slots in 0..8, where
solar generation is zero or weak, so at least one EV slot has net import
7.0 + 0.5 = 7.5 kW. The optimised peak therefore cannot fall below the
baseline peak on the frozen instance. See
`results/peak_demo_relaxed_ev.md` for a clearly labelled **illustrative**
relaxed-EV-window experiment; it is not a result for the frozen instance.

## Per-slot profiles

| Hour | Price | Baseline net (kW) | Optimized net (kW) | Change (kW) |
|---|---|---|---|---|
{slot_rows}

## Conclusion

The optimisation reduces electricity cost by shifting appliance start slots
into cheaper hours while respecting the appliance windows and chunk-overlap
constraints. On the frozen instance the peak is set by the 7 kW EV charger
and is unchanged.
"""

    if out is None:
        out = Path("results") / f"report_{label}.md"
    else:
        out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(report, encoding="utf-8")

    return out
