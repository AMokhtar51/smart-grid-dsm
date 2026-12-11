"""GUI compute logic, table validation, and plots from saved CSVs."""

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
    profile = _profile_frame(baseline, optimized, "tou")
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
    output = compute_schedule(
        scenario="tou", algorithm="GA", budget=60, seed=0, w_peak=10.0
    )
    assert output["scenario"] == "tou"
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


def test_compute_schedule_compare_and_w_peak_override():
    output = compute_schedule(
        scenario="flat", algorithm="Compare", budget=40, seed=0, w_peak=5.0
    )
    assert output["w_peak"] == 5.0
    assert list(output["algorithms"]) == ["GA", "MA"]
    for item in output["algorithms"].values():
        assert item["metrics"]["baseline_cost"] == pytest.approx(40.832)
        assert item["metrics"]["baseline_peak"] == pytest.approx(9.869)
        assert 0 < item["evaluations"] <= 40
        assert item["profile"].shape == (24, 13)


def test_compute_schedule_applies_appliance_table():
    table = DEFAULT_APPLIANCES.copy()
    table.loc[table["name"] == "ev_charger", "power_kw"] = 5.0
    output = compute_schedule(
        scenario="tou",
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


def test_profile_and_history_figures():
    baseline = evaluator.baseline_chromosome()
    optimized = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    profile = _profile_frame(baseline, optimized, "spiky")
    figure = plots.profile_figure(profile, "spiky")
    assert figure is not None
    plt.close(figure)

    history = [
        {"generation": 0, "best_so_far": 100.0},
        {"generation": 1, "best_so_far": 90.0},
    ]
    figure = plots.history_figure({"GA": history, "MA": history})
    assert figure is not None
    plt.close(figure)


def test_missing_csv_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the matching"):
        plots.convergence_generation_figure(tmp_path)
    with pytest.raises(FileNotFoundError, match="run the matching"):
        plots.tradeoff_figure(tmp_path)


def test_experiments_and_plots_regenerate_from_saved_csvs(tmp_path):
    experiments.run_sweep(seeds=[0], budget=20, results_dir=tmp_path)
    experiments.run_convergence(seeds=[0], budget=60, results_dir=tmp_path)
    for name in (
        "sweep.csv",
        "convergence_generations.csv",
        "convergence_evaluations.csv",
        "best_schedules.csv",
        "profile_flat.csv",
        "profile_tou.csv",
        "profile_spiky.csv",
    ):
        assert (tmp_path / name).exists(), name

    figures = plots.generate_all(tmp_path)
    assert set(figures) == {
        "GA",
        "MA",
        "compare",
        "flat",
        "tou",
        "spiky",
        "tradeoff",
    }
    for path in figures.values():
        assert path.exists() and path.stat().st_size > 0
    assert (tmp_path / "convergence_ga.png").exists()
    assert (tmp_path / "convergence_ma.png").exists()
    assert (tmp_path / "convergence_compare.png").exists()
    assert (tmp_path / "profiles_flat.png").exists()
    assert (tmp_path / "profiles_tou.png").exists()
    assert (tmp_path / "profiles_spiky.png").exists()
    assert (tmp_path / "tradeoff_cost_peak.png").exists()
