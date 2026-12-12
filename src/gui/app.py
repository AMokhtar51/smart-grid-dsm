"""Streamlit GUI.  Run with: streamlit run src/gui/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from src import plots
from src.optimization import config, evaluator, ga, memetic
from src.optimization.operators import (
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    PARENT_SELECTIONS,
    SURVIVOR_SELECTIONS,
)
from src.optimization.overrides import overrides

DEFAULT_APPLIANCES = pd.DataFrame(
    [
        {
            "name": name,
            "power_kw": appliance.power_kw,
            "duration_slots": appliance.duration_slots,
            "earliest_start": appliance.earliest_start,
            "latest_end": appliance.latest_end,
            "interruptible": appliance.interruptible,
        }
        for name, appliance in config.APPLIANCES.items()
    ]
)


def _appliance_overrides(table):
    if table is None:
        return None
    frame = pd.DataFrame(table)
    required = {
        "name",
        "power_kw",
        "duration_slots",
        "earliest_start",
        "latest_end",
        "interruptible",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"appliance table missing columns: {sorted(missing)}")
    if frame["name"].duplicated().any():
        raise ValueError("appliance names must be unique")
    if set(frame["name"]) != set(config.APPLIANCES):
        raise ValueError("the appliance table must contain exactly the four instance appliances")
    overrides_map = {}
    for _, row in frame.iterrows():
        name = str(row["name"])
        power = float(row["power_kw"])
        duration = int(row["duration_slots"])
        earliest = int(row["earliest_start"])
        latest = int(row["latest_end"])
        interruptible = bool(row["interruptible"])
        if power <= 0:
            raise ValueError(f"{name}: power must be positive")
        if duration < 1:
            raise ValueError(f"{name}: duration must be at least one slot")
        if not 0 <= earliest < latest <= config.SLOTS_PER_DAY:
            raise ValueError(f"{name}: require 0 <= earliest < latest <= 24")
        if duration > latest - earliest:
            raise ValueError(f"{name}: window is shorter than the duration")
        overrides_map[name] = {
            "power_kw": power,
            "duration_slots": duration,
            "earliest_start": earliest,
            "latest_end": latest,
            "interruptible": interruptible,
        }
    return overrides_map


def _profile_frame(baseline_chromosome, optimized_chromosome):
    baseline_loads = evaluator.appliance_loads(baseline_chromosome)
    optimized_loads = evaluator.appliance_loads(optimized_chromosome)
    baseline_net = evaluator.net_profile(baseline_chromosome)
    optimized_net = evaluator.net_profile(optimized_chromosome)
    prices = config.PRICES
    rows = []
    for slot in range(config.SLOTS_PER_DAY):
        row = {
            "hour": slot,
            "price": prices[slot],
            "solar_kw": config.SOLAR_KW[slot],
            "baseline_net_kw": baseline_net[slot],
            "optimized_net_kw": optimized_net[slot],
        }
        for name in config.APPLIANCES:
            row[f"baseline_{name}"] = baseline_loads[name][slot]
            row[f"optimized_{name}"] = optimized_loads[name][slot]
        rows.append(row)
    return pd.DataFrame(rows)


def _schedule_frame(chromosome):
    return pd.DataFrame(
        [
            {
                "appliance": item["appliance"],
                "runs": item["label"] or "-",
                "n_runs": len(item["runs"]),
                "interruptions": item["interruptions"],
            }
            for item in evaluator.appliance_runs(chromosome)
        ]
    )


def compute_schedule(
    algorithm="GA",
    budget=1000,
    seed=0,
    w_peak=None,
    ga_params=None,
    ma_params=None,
    appliances=None,
):
    """Plain compute function used by the GUI and tested with pytest."""
    ga_params = dict(ga_params or {})
    ma_params = dict(ma_params or {})
    algorithms = ["GA", "MA"] if algorithm == "Compare" else [algorithm]
    if any(name not in ("GA", "MA") for name in algorithms):
        raise ValueError("algorithm must be GA, MA or Compare")

    with overrides(
        w_peak=w_peak,
        appliance_params=_appliance_overrides(appliances),
    ):
        effective_w_peak = config.W_PEAK
        baseline_chromosome = evaluator.baseline_chromosome()
        outputs = {}
        for name in algorithms:
            params = dict(ga_params)
            if name == "MA":
                params.update(ma_params)
            runner = ga.run_ga if name == "GA" else memetic.run_memetic
            run = runner(seed, budget=budget, record_history=True, **params)
            chromosome = run["best_chromosome"]
            result = run["best_result"]
            savings = evaluator.savings(chromosome)
            outputs[name] = {
                "result": result,
                "chromosome": list(chromosome),
                "metrics": {
                    "baseline_cost": savings["baseline_cost"],
                    "optimized_cost": savings["optimized_cost"],
                    "cost_savings_pct": savings["cost_savings_pct"],
                    "baseline_peak": savings["baseline_peak"],
                    "optimized_peak": savings["optimized_peak"],
                    "peak_savings_pct": savings["peak_savings_pct"],
                    "violations": result["violations"],
                    "feasible": result["feasible"],
                    "execution_time": run["execution_time"],
                },
                "schedule": _schedule_frame(chromosome),
                "profile": _profile_frame(baseline_chromosome, chromosome),
                "history": run["history"],
                "evaluations": run["evaluations_used"],
            }
    return {
        "algorithm": algorithm,
        "seed": seed,
        "w_peak": effective_w_peak,
        "algorithms": outputs,
    }


def _metrics_block(metrics):
    columns = st.columns(5)
    columns[0].metric(
        "Cost baseline",
        f"{metrics['baseline_cost']:.2f}",
    )
    columns[1].metric(
        "Cost optimised",
        f"{metrics['optimized_cost']:.2f}",
        delta=f"-{metrics['cost_savings_pct']:.1f}%",
    )
    columns[2].metric(
        "Peak baseline",
        f"{metrics['baseline_peak']:.2f} kW",
    )
    columns[3].metric(
        "Peak optimised",
        f"{metrics['optimized_peak']:.2f} kW",
        delta=f"-{metrics['peak_savings_pct']:.1f}%",
    )
    columns[4].metric(
        "Runtime",
        f"{metrics['execution_time']:.4f} s",
    )
    st.caption(
        f"Violations: {metrics['violations']} | "
        f"feasible: {metrics['feasible']}"
    )


def main():
    st.set_page_config(page_title="Smart Grid DSM", layout="wide")
    st.title("Smart Grid Demand Side Management")
    st.caption(
        "GA / MA scheduling of four appliances over 24 hourly slots with "
        "dynamic time-of-use (ToU) prices and solar generation."
    )

    st.sidebar.header("Inputs")
    algorithm = st.sidebar.radio("Algorithm", ["GA", "MA", "Compare"])
    budget = st.sidebar.number_input(
        "Evaluation budget", min_value=10, max_value=50000, value=1000, step=100
    )
    seed = st.sidebar.number_input("Seed", min_value=0, max_value=10_000, value=0)
    w_peak = st.sidebar.number_input(
        "W_PEAK (peak weight)", min_value=0.0, max_value=100.0, value=float(config.W_PEAK)
    )

    with st.sidebar.expander("GA parameters", expanded=False):
        pop_size = st.number_input(
            "Population size", min_value=4, max_value=500, value=config.POPULATION_SIZE
        )
        crossover_rate = st.slider(
            "Crossover rate", 0.0, 1.0, config.CROSSOVER_RATE
        )
        mutation_rate = st.slider(
            "Mutation rate", 0.0, 1.0, config.MUTATION_RATE
        )
        tournament_size = st.number_input(
            "Tournament size", min_value=1, max_value=50, value=config.TOURNAMENT_SIZE
        )
        elitism = st.number_input(
            "Elitism", min_value=0, max_value=50, value=config.ELITISM
        )
        parent_selection = st.selectbox(
            "Parent selection", list(PARENT_SELECTIONS), index=0
        )
        crossover_method = st.selectbox(
            "Crossover", list(CROSSOVER_METHODS), index=0
        )
        mutation_method = st.selectbox(
            "Mutation", list(MUTATION_METHODS), index=0
        )
        survivor_selection = st.selectbox(
            "Survivor selection", list(SURVIVOR_SELECTIONS), index=0
        )

    with st.sidebar.expander("MA parameters", expanded=False):
        top_k = st.number_input(
            "Local-search top-k", min_value=1, max_value=20, value=config.LOCAL_SEARCH_TOP_K
        )
        max_shift = st.number_input(
            "Max shift (slots)", min_value=1, max_value=12, value=config.LOCAL_SEARCH_MAX_SHIFT
        )
        group_shift = st.checkbox(
            "Whole-appliance group shift", value=config.LOCAL_SEARCH_GROUP_SHIFT
        )

    st.sidebar.subheader("Appliances")
    appliance_table = st.sidebar.data_editor(
        DEFAULT_APPLIANCES,
        hide_index=True,
        use_container_width=True,
        disabled=["name"],
        column_config={
            "power_kw": st.column_config.NumberColumn("power_kw", min_value=0.01, step=0.01),
            "duration_slots": st.column_config.NumberColumn("duration", min_value=1, step=1),
            "earliest_start": st.column_config.NumberColumn("earliest", min_value=0, max_value=23, step=1),
            "latest_end": st.column_config.NumberColumn("latest end", min_value=1, max_value=24, step=1),
            "interruptible": st.column_config.CheckboxColumn("interruptible"),
        },
        key="appliance_table",
    )

    run_clicked = st.sidebar.button("Run optimisation", type="primary")
    if not run_clicked:
        st.info("Set the inputs in the sidebar and press Run optimisation.")
        return

    ga_params = {
        "POPULATION_SIZE": int(pop_size),
        "CROSSOVER_RATE": float(crossover_rate),
        "MUTATION_RATE": float(mutation_rate),
        "TOURNAMENT_SIZE": int(tournament_size),
        "ELITISM": int(elitism),
        "PARENT_SELECTION": parent_selection,
        "CROSSOVER_METHOD": crossover_method,
        "MUTATION_METHOD": mutation_method,
        "SURVIVOR_SELECTION": survivor_selection,
    }
    ma_params = {
        "LOCAL_SEARCH_TOP_K": int(top_k),
        "LOCAL_SEARCH_MAX_SHIFT": int(max_shift),
        "LOCAL_SEARCH_GROUP_SHIFT": bool(group_shift),
    }
    try:
        output = compute_schedule(
            algorithm=algorithm,
            budget=int(budget),
            seed=int(seed),
            w_peak=float(w_peak),
            ga_params=ga_params,
            ma_params=ma_params,
            appliances=appliance_table,
        )
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"Invalid input: {error}")
        return

    names = list(output["algorithms"])
    columns = st.columns(len(names)) if len(names) > 1 else [st.container()]
    for column, name in zip(columns, names):
        item = output["algorithms"][name]
        with column:
            st.subheader(f"{name} schedule")
            _metrics_block(item["metrics"])
            st.dataframe(item["schedule"], hide_index=True, use_container_width=True)
            st.caption(f"Evaluations used: {item['evaluations']}")
            st.pyplot(
                plots.profile_figure(item["profile"]),
                clear_figure=True,
            )
            st.pyplot(
                plots.history_figure({name: item["history"]}),
                clear_figure=True,
            )
    if len(names) > 1:
        st.subheader("GA vs MA convergence")
        st.pyplot(
            plots.history_figure(
                {name: output["algorithms"][name]["history"] for name in names}
            ),
            clear_figure=True,
        )


if __name__ == "__main__":
    main()
