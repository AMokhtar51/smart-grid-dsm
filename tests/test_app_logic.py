"""GUI compute logic, table validation, and plots from in-memory rows."""

from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import src.gui.app as gui_app
from src import experiments, plots
from src.gui.app import (
    DEFAULT_APPLIANCES,
    _appliance_overrides,
    _metrics_block,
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

    missing = evaluator.baseline_chromosome()
    missing[0] = 18.5  # non-integer gene contributes no load
    row = _schedule_frame(missing)
    washing_machine = row[row["appliance"] == "washing_machine"].iloc[0]
    assert washing_machine["runs"] == "-"
    assert washing_machine["n_runs"] == 0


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


def test_plot_figures_reject_empty_rows():
    other = [
        {
            "experiment": "crossover",
            "panel": "GA",
            "setting": "a",
            "budget": 10,
            "objective": 1.0,
        }
    ]
    with pytest.raises(ValueError, match="no discussion rows"):
        plots.discussion_figure(other, "mutation")
    with pytest.raises(ValueError, match="no savings rows"):
        plots.savings_figure([])


def test_metrics_block_renders_all_five_metrics(monkeypatch):
    class Column:
        def __init__(self):
            self.calls = []

        def metric(self, *args, **kwargs):
            self.calls.append((args, kwargs))

    class FakeStreamlit:
        def __init__(self):
            self.columns_list = [Column() for _ in range(5)]
            self.captions = []

        def columns(self, count):
            assert count == 5
            return self.columns_list

        def caption(self, text):
            self.captions.append(text)

    fake = FakeStreamlit()
    monkeypatch.setattr(gui_app, "st", fake)
    _metrics_block(
        {
            "baseline_cost": 69.964,
            "optimized_cost": 28.2,
            "cost_savings_pct": 59.7,
            "baseline_peak": 9.869,
            "optimized_peak": 4.7,
            "peak_savings_pct": 52.4,
            "execution_time": 0.125,
            "violations": 0,
            "feasible": True,
        }
    )
    assert [column.calls[0][0][0] for column in fake.columns_list] == [
        "Cost baseline",
        "Cost optimised",
        "Peak baseline",
        "Peak optimised",
        "Runtime",
    ]
    assert fake.captions == ["Violations: 0 | feasible: True"]


def test_main_returns_before_running_when_button_is_not_clicked(monkeypatch):
    fake = MagicMock()
    fake.sidebar.button.return_value = False
    monkeypatch.setattr(gui_app, "st", fake)

    gui_app.main()

    fake.sidebar.data_editor.assert_called_once()
    fake.info.assert_called_once()
    fake.pyplot.assert_not_called()


def test_main_runs_ga_and_renders_schedule(monkeypatch):
    fake = MagicMock()
    fake.sidebar.radio.return_value = "GA"
    fake.sidebar.number_input.side_effect = [20, 0, 10.0]
    fake.number_input.side_effect = [50, 3, 2, 2, 3]
    fake.slider.side_effect = [0.8, 0.1]
    fake.selectbox.side_effect = [
        "tournament",
        "one_point",
        "random_reset",
        "generational",
    ]
    fake.checkbox.return_value = True
    fake.sidebar.data_editor.return_value = DEFAULT_APPLIANCES
    fake.sidebar.button.return_value = True
    monkeypatch.setattr(gui_app, "st", fake)

    gui_app.main()

    fake.error.assert_not_called()
    assert fake.dataframe.call_count == 1
    assert fake.pyplot.call_count == 2


def _configure_run(monkeypatch, table=DEFAULT_APPLIANCES, algorithm="GA", budget=20):
    fake = MagicMock()
    fake.sidebar.radio.return_value = algorithm
    fake.sidebar.number_input.side_effect = [budget, 0, 10.0]
    fake.number_input.side_effect = [50, 3, 2, 2, 3]
    fake.slider.side_effect = [0.8, 0.1]
    fake.selectbox.side_effect = [
        "tournament",
        "one_point",
        "random_reset",
        "generational",
    ]
    fake.checkbox.return_value = True
    fake.sidebar.data_editor.return_value = table
    fake.sidebar.button.return_value = True
    fake.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
    monkeypatch.setattr(gui_app, "st", fake)
    return fake


def test_main_reports_invalid_appliance_input(monkeypatch):
    bad = DEFAULT_APPLIANCES.copy()
    bad.loc[bad["name"] == "washing_machine", "power_kw"] = 0.0
    fake = _configure_run(monkeypatch, table=bad)

    gui_app.main()

    fake.error.assert_called_once()
    fake.pyplot.assert_not_called()


def test_main_renders_compare_convergence(monkeypatch):
    fake = _configure_run(monkeypatch, algorithm="Compare", budget=10)

    gui_app.main()

    fake.error.assert_not_called()
    assert fake.pyplot.call_count == 5
    fake.subheader.assert_any_call("GA vs MA convergence")


def test_experiments_main_parses_and_dispatches_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(
        experiments,
        "run_discussion",
        lambda seeds, budgets: calls.append(("discussion", seeds, budgets)),
    )
    monkeypatch.setattr(
        experiments,
        "run_convergence",
        lambda seeds, budget: calls.append(("convergence", seeds, budget)),
    )
    monkeypatch.setattr(
        experiments,
        "run_all",
        lambda seeds, budgets, budget: calls.append(("all", seeds, budgets, budget)),
    )

    assert experiments._parse_ints("0-2, ,5") == [0, 1, 2, 5]
    assert experiments._parse_ints("") == []

    experiments.main(["discussion", "--seeds", "0-1", "--budgets", "20,30"])
    experiments.main(["convergence", "--seeds", "2", "--convergence-budget", "40"])
    experiments.main(["all", "--seeds", "0", "--budgets", "10"])
    assert calls == [
        ("discussion", [0, 1], [20, 30]),
        ("convergence", [2], 40),
        ("all", [0], [10], config.CONVERGENCE_BUDGET),
    ]


def test_run_all_writes_analysis_and_every_figure(tmp_path):
    path = experiments.run_all(
        seeds=[0],
        discussion_budgets=[20],
        convergence_budget=20,
        results_dir=tmp_path,
    )
    assert path == tmp_path / "analysis.md"
    text = path.read_text(encoding="utf-8")
    for heading in (
        "# Analysis of results",
        "## 1. Application of the GA and the MA",
        "## 2. Discussion and analysis of results",
        "### Summary at budget 20",
        "### Performance across generations",
    ):
        assert heading in text

    expected = {
        "convergence_ga.png",
        "convergence_ma.png",
        "convergence_compare.png",
        "profiles_tou.png",
        "savings_summary.png",
        "discussion_parent_selection.png",
        "discussion_crossover.png",
        "discussion_mutation.png",
        "discussion_mutation_rate.png",
        "discussion_population_size.png",
        "discussion_elitism.png",
        "discussion_survivor_selection.png",
        "discussion_local_search.png",
    }
    assert {item.name for item in tmp_path.glob("*.png")} == expected
    assert not list(tmp_path.glob("*.csv"))
