"""GUI compute logic, table validation, and plots from in-memory rows."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import experiments, plots
from src.gui.app import (
    DEFAULT_APPLIANCES,
    _appliance_overrides,
    _profile_frame,
    _schedule_frame,
    compute_schedule,
)
from src.optimization import config, evaluator


def test_appliance_table_conversion_and_validation():
    mapping = _appliance_overrides(DEFAULT_APPLIANCES)
    assert set(mapping) == set(config.APPLIANCES)
    assert mapping["ev_charger"] == {
        "power_kw": 7.0,
        "duration_slots": 4,
        "earliest_start": 0,
        "latest_end": 20,
        "interruptible": True,
    }
    assert _appliance_overrides(None) is None

    bad_power = DEFAULT_APPLIANCES.copy()
    bad_power.loc[bad_power["name"] == "washing_machine", "power_kw"] = 0.0
    with pytest.raises(ValueError, match="power"):
        _appliance_overrides(bad_power)

    bad_duration = DEFAULT_APPLIANCES.copy()
    bad_duration.loc[bad_duration["name"] == "washing_machine", "duration_slots"] = 0
    with pytest.raises(ValueError, match="at least one"):
        _appliance_overrides(bad_duration)

    bad_window = DEFAULT_APPLIANCES.copy()
    bad_window.loc[bad_window["name"] == "dishwasher", "earliest_start"] = 23
    with pytest.raises(ValueError, match="0 <= earliest"):
        _appliance_overrides(bad_window)

    too_long = DEFAULT_APPLIANCES.copy()
    too_long.loc[too_long["name"] == "washing_machine", "duration_slots"] = 23
    with pytest.raises(ValueError, match="window is shorter"):
        _appliance_overrides(too_long)

    duplicate = pd.concat([DEFAULT_APPLIANCES, DEFAULT_APPLIANCES.iloc[[0]]])
    with pytest.raises(ValueError, match="unique"):
        _appliance_overrides(duplicate)

    missing = DEFAULT_APPLIANCES.iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="exactly the four"):
        _appliance_overrides(missing)

    unknown = DEFAULT_APPLIANCES.copy()
    unknown.loc[0, "name"] = "toaster"
    with pytest.raises(ValueError, match="exactly the four"):
        _appliance_overrides(unknown)

    with pytest.raises(ValueError, match="missing columns"):
        _appliance_overrides(DEFAULT_APPLIANCES.drop(columns=["power_kw"]))


def test_profile_and_schedule_frames():
    baseline = evaluator.baseline_chromosome()
    optimized = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    profile = _profile_frame(baseline, optimized)
    assert profile.shape == (24, 13)
    assert profile.loc[19, "baseline_net_kw"] == pytest.approx(9.869)
    assert profile.loc[10, "optimized_net_kw"] == pytest.approx(4.7)
    assert profile.loc[19, "optimized_water_heater"] == 0.0

    schedule = _schedule_frame(optimized)
    assert len(schedule) == 4
    assert schedule["runs"].tolist() == ["08-09", "14-15", "10-13", "05-07"]
    assert schedule["interruptions"].tolist() == [0, 0, 0, 0]

    interrupted = evaluator.baseline_chromosome()
    interrupted[6] = 8
    interrupted[7] = 9
    interrupted[8] = 14
    frame = _schedule_frame(interrupted)
    water_heater = frame[frame["appliance"] == "water_heater"].iloc[0]
    assert water_heater["runs"] == "08-09, 14-14"
    assert water_heater["n_runs"] == 2
    assert water_heater["interruptions"] == 1


def test_compute_schedule_ga_metrics():
    output = compute_schedule(algorithm="GA", budget=60, seed=0, w_peak=10.0)
    assert output["w_peak"] == 10.0
    assert list(output["algorithms"]) == ["GA"]
    item = output["algorithms"]["GA"]
    assert 0 < item["evaluations"] <= 60
    assert len(item["chromosome"]) == config.N_GENES
    assert len(item["history"]) >= 1
    assert item["profile"].shape == (24, 13)
    assert len(item["schedule"]) == 4
    assert item["metrics"]["baseline_cost"] == pytest.approx(69.964)
    assert item["metrics"]["baseline_peak"] == pytest.approx(9.869)
    result = item["result"]
    assert result["objective"] == pytest.approx(
        result["cost"] + 10.0 * result["peak"] + 1000.0 * result["violations"]
    )
    assert item["metrics"]["optimized_cost"] == pytest.approx(result["cost"])
    assert item["metrics"]["optimized_peak"] == pytest.approx(result["peak"])
    assert item["metrics"]["execution_time"] >= 0.0


def test_compute_schedule_compare_and_w_peak_override():
    output = compute_schedule(
        algorithm="Compare", budget=40, seed=0, w_peak=5.0
    )
    assert output["w_peak"] == 5.0
    assert list(output["algorithms"]) == ["GA", "MA"]
    for item in output["algorithms"].values():
        assert item["metrics"]["baseline_cost"] == pytest.approx(69.964)
        assert item["metrics"]["baseline_peak"] == pytest.approx(9.869)
        assert 0 < item["evaluations"] <= 40
        assert item["profile"].shape == (24, 13)


def test_compute_schedule_applies_appliance_table():
    table = DEFAULT_APPLIANCES.copy()
    table.loc[table["name"] == "ev_charger", "power_kw"] = 5.0
    output = compute_schedule(
        algorithm="GA",
        budget=40,
        seed=0,
        appliances=table,
    )
    item = output["algorithms"]["GA"]
    assert item["profile"]["optimized_ev_charger"].max() == pytest.approx(5.0)
    assert item["profile"]["baseline_ev_charger"].max() == pytest.approx(5.0)
    assert item["metrics"]["baseline_peak"] < 9.869


def test_compute_schedule_rejects_bad_inputs():
    with pytest.raises(ValueError, match="algorithm must be"):
        compute_schedule(algorithm="missing", budget=10)
    bad = DEFAULT_APPLIANCES.copy()
    bad.loc[bad["name"] == "ev_charger", "power_kw"] = -1.0
    with pytest.raises(ValueError, match="power"):
        compute_schedule(algorithm="GA", budget=10, appliances=bad)


def test_penalty_dominance_holds_under_high_w_peak_and_power():
    table = DEFAULT_APPLIANCES.copy()
    table.loc[table["name"] == "ev_charger", "power_kw"] = 50.0
    before_penalty = config.W_PENALTY
    output = compute_schedule(
        algorithm="GA",
        budget=60,
        seed=0,
        w_peak=100.0,
        appliances=table,
    )
    assert config.W_PENALTY == before_penalty
    assert output["algorithms"]["GA"]["metrics"]["baseline_cost"] > 0.0
    from src.optimization.overrides import overrides

    with overrides(w_peak=100.0, appliance_params={"ev_charger": {"power_kw": 50.0}}):
        feasible_sched = [8, 14, 10, 11, 12, 13, 5, 6, 7]
        feasible_res = evaluator.evaluate(feasible_sched)
        violated_sched = list(feasible_sched)
        violated_sched[0] = 0  # window violation for washing_machine
        violated_res = evaluator.evaluate(violated_sched)
        assert violated_res["violations"] > 0
        assert violated_res["objective"] > feasible_res["objective"]
    assert config.W_PENALTY == before_penalty


def test_profile_and_history_figures():
    baseline = evaluator.baseline_chromosome()
    optimized = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    profile = _profile_frame(baseline, optimized)
    figure = plots.profile_figure(profile)
    assert figure is not None
    plt.close(figure)

    history = [
        {"generation": 0, "best_so_far": 100.0},
        {"generation": 1, "best_so_far": 90.0},
    ]
    figure = plots.history_figure({"GA": history, "MA": history})
    assert figure is not None
    plt.close(figure)


def test_plot_figures_accept_rows_directly():
    generations = [
        {"algorithm": "GA", "seed": 0, "generation": 0, "best_so_far": 100.0},
        {"algorithm": "GA", "seed": 0, "generation": 1, "best_so_far": 90.0},
    ]
    figure = plots.convergence_generation_figure(generations, "GA")
    assert figure is not None
    plt.close(figure)

    evaluations = [
        {"algorithm": "GA", "evaluation": 1, "best_so_far": 100.0},
        {"algorithm": "MA", "evaluation": 1, "best_so_far": 95.0},
    ]
    figure = plots.convergence_comparison_figure(evaluations)
    assert figure is not None
    plt.close(figure)


def test_discussion_and_savings_figures():
    discussion = [
        {"experiment": "mutation", "panel": "GA", "setting": "a", "budget": 100, "objective": 90.0},
        {"experiment": "mutation", "panel": "GA", "setting": "b", "budget": 100, "objective": 80.0},
        {"experiment": "mutation", "panel": "MA", "setting": "a", "budget": 250, "objective": 80.0},
        {"experiment": "mutation", "panel": "MA", "setting": "b", "budget": 250, "objective": 70.0},
    ]
    figure = plots.discussion_figure(discussion, "mutation", "Mutation method")
    assert figure is not None
    plt.close(figure)

    savings = [
        {
            "algorithm": "GA",
            "seed": 0,
            "baseline_cost": 69.964,
            "optimized_cost": 24.869,
            "cost_savings_pct": 64.45,
            "baseline_peak": 9.869,
            "optimized_peak": 4.7,
            "peak_savings_pct": 52.38,
        }
    ]
    figure = plots.savings_figure(savings)
    assert figure is not None
    plt.close(figure)


def test_experiments_write_figures_and_no_csvs(tmp_path):
    experiments.run_convergence(seeds=[0], budget=60, results_dir=tmp_path)
    for name in (
        "convergence_ga.png",
        "convergence_ma.png",
        "convergence_compare.png",
        "profiles_tou.png",
        "savings_summary.png",
    ):
        path = tmp_path / name
        assert path.exists() and path.stat().st_size > 0, name
    assert not list(tmp_path.glob("*.csv"))


def test_discussion_writes_one_figure_per_factor(tmp_path):
    experiments.run_discussion(seeds=[0], budgets=[20], results_dir=tmp_path)
    expected = {
        "discussion_parent_selection.png",
        "discussion_crossover.png",
        "discussion_mutation.png",
        "discussion_mutation_rate.png",
        "discussion_population_size.png",
        "discussion_elitism.png",
        "discussion_survivor_selection.png",
        "discussion_local_search.png",
    }
    assert {path.name for path in tmp_path.glob("discussion_*.png")} == expected
    assert not list(tmp_path.glob("*.csv"))
