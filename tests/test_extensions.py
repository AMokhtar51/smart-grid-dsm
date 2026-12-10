import os
import random
import sys
from contextlib import contextmanager

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.optimization import config, evaluator
from src.optimization.ga import (
    _rank_select,
    _roulette_select,
    _select_parent,
    run_ga,
)
from src.optimization.memetic import run_memetic
from src.optimization.operators import (
    crossover_by_method,
    crossover_two_point,
    crossover_uniform,
    mutate_by_method,
    mutate_shift,
    mutate_swap,
)
from src.simulations import peak_demo, run_experiments, simulate


@contextmanager
def _override_config(**kwargs):
    old = {key: getattr(config, key) for key in kwargs}
    try:
        for key, value in kwargs.items():
            setattr(config, key, value)
        yield
    finally:
        for key, value in old.items():
            setattr(config, key, value)


# --- P1: per-generation history -------------------------------------------


def test_ga_history_is_opt_in_and_well_formed():
    plain = run_ga(42, budget=200)
    assert set(plain.keys()) == {
        "best_chromosome",
        "best_result",
        "evaluations_used",
    }

    out = run_ga(42, budget=200, record_history=True)
    assert "history" in out
    history = out["history"]
    assert len(history) >= 2
    assert [row["generation"] for row in history] == list(range(len(history)))
    for row in history:
        assert row["best"] <= row["mean"] <= row["worst"]
        assert row["evaluations"] >= 1
    evaluations = [row["evaluations"] for row in history]
    assert evaluations == sorted(evaluations)
    assert history[0]["generation"] == 0
    assert history[-1]["best"] == pytest.approx(out["best_result"]["objective"])


def test_memetic_history_records_local_search_cost():
    out = run_memetic(42, budget=300, record_history=True)
    history = out["history"]
    assert len(history) >= 2
    for row in history:
        assert "local_search_evaluations" in row
        assert "local_search_time" in row
        assert row["local_search_evaluations"] >= 0
        assert row["local_search_time"] >= 0.0
    assert sum(row["local_search_evaluations"] for row in history) <= out[
        "evaluations_used"
    ]


def test_history_plots_are_written(tmp_path):
    ga_out = run_ga(7, budget=100, record_history=True)
    ma_out = run_memetic(7, budget=100, record_history=True)

    ga_path = simulate.plot_history(
        ga_out["history"], algorithm="GA", scenario="tou", out=tmp_path / "ga.png"
    )
    ma_path = simulate.plot_history(
        ma_out["history"], algorithm="MA", scenario="tou", out=tmp_path / "ma.png"
    )
    cmp_path = simulate.plot_history_comparison(
        ga_out["history"],
        ma_out["history"],
        scenario="tou",
        out=tmp_path / "compare.png",
    )
    for path in (ga_path, ma_path, cmp_path):
        assert path.exists()
        assert path.stat().st_size > 0


def test_history_plots_reject_empty_history(tmp_path):
    with pytest.raises(ValueError):
        simulate.plot_history([], out=tmp_path / "x.png")
    with pytest.raises(ValueError):
        simulate.plot_history_comparison([], [], out=tmp_path / "y.png")


# --- P6: configurable local-search top-K -----------------------------------


def test_local_search_top_k_is_configurable(monkeypatch):
    assert config.LOCAL_SEARCH_TOP_K == 2
    monkeypatch.setattr(config, "LOCAL_SEARCH_TOP_K", 1)
    out = run_memetic(3, budget=100)
    assert out["evaluations_used"] <= 100


# --- P2: alternative operators --------------------------------------------


def _fake_population():
    return [
        ([1, 2, 3], {"objective": 10.0}),
        ([4, 5, 6], {"objective": 5.0}),
        ([7, 8, 9], {"objective": 20.0}),
    ]


def test_roulette_select_returns_a_real_parent():
    pop = _fake_population()
    rng = random.Random(11)
    chosen = _roulette_select(pop, rng)
    assert chosen in [chrom for chrom, _ in pop]


def test_rank_select_returns_a_real_parent():
    pop = _fake_population()
    rng = random.Random(11)
    chosen = _rank_select(pop, rng)
    assert chosen in [chrom for chrom, _ in pop]


def test_select_parent_unknown_method_raises():
    with pytest.raises(ValueError):
        _select_parent(_fake_population(), 3, random.Random(1), "nope")


def test_two_point_crossover_preserves_length_and_parent_genes():
    rng = random.Random(3)
    p1 = [1, 2, 3, 4, 5, 6]
    p2 = [11, 12, 13, 14, 15, 16]
    c1, c2 = crossover_two_point(p1, p2, 1.0, rng)
    assert len(c1) == len(p1) and len(c2) == len(p2)
    for i, (a, b) in enumerate(zip(c1, c2)):
        assert {a, b} == {p1[i], p2[i]}


def test_two_point_crossover_rate_zero_copies_parents():
    c1, c2 = crossover_two_point([1, 2, 3], [4, 5, 6], 0.0, random.Random(1))
    assert c1 == [1, 2, 3]
    assert c2 == [4, 5, 6]


def test_uniform_crossover_preserves_length_and_parent_genes():
    rng = random.Random(3)
    p1 = [1, 2, 3, 4, 5, 6]
    p2 = [11, 12, 13, 14, 15, 16]
    c1, c2 = crossover_uniform(p1, p2, 1.0, rng)
    assert len(c1) == len(p1) and len(c2) == len(p2)
    for i, (a, b) in enumerate(zip(c1, c2)):
        assert {a, b} == {p1[i], p2[i]}


def test_uniform_crossover_rate_zero_copies_parents():
    c1, c2 = crossover_uniform([1, 2, 3], [4, 5, 6], 0.0, random.Random(1))
    assert c1 == [1, 2, 3]
    assert c2 == [4, 5, 6]


def test_mutate_shift_respects_bounds_and_changes_mid_range_genes():
    bounds = [(0, 10), (0, 10), (0, 10)]
    out = mutate_shift([5, 5, 5], bounds, 1.0, random.Random(2))
    assert out != [5, 5, 5]
    for gene, (low, high) in zip(out, bounds):
        assert low <= gene <= high


def test_mutate_shift_clamps_at_edges():
    bounds = [(0, 0), (1, 1)]
    for seed in range(20):
        out = mutate_shift([0, 1], bounds, 1.0, random.Random(seed))
        assert out == [0, 1]


def test_mutate_swap_respects_bounds():
    bounds = [(0, 2), (8, 12), (4, 6)]
    for seed in range(20):
        out = mutate_swap([1, 10, 5], bounds, 1.0, random.Random(seed))
        for gene, (low, high) in zip(out, bounds):
            assert low <= gene <= high


def test_operator_dispatch_rejects_unknown_methods():
    with pytest.raises(ValueError):
        crossover_by_method([1], [2], 1.0, random.Random(1), method="nope")
    with pytest.raises(ValueError):
        mutate_by_method([1], [(0, 2)], 1.0, random.Random(1), method="nope")


@pytest.mark.parametrize("method", ["tournament", "roulette", "rank"])
def test_ga_parent_selection_methods_run(method):
    with _override_config(PARENT_SELECTION=method):
        out = run_ga(5, budget=150)
    assert out["evaluations_used"] <= 150
    assert len(out["best_chromosome"]) == config.N_GENES


@pytest.mark.parametrize("method", ["one_point", "two_point", "uniform"])
def test_ga_crossover_methods_run(method):
    with _override_config(CROSSOVER_METHOD=method):
        out = run_ga(5, budget=150)
    assert out["evaluations_used"] <= 150


@pytest.mark.parametrize("method", ["random_reset", "shift", "swap"])
def test_ga_mutation_methods_run(method):
    with _override_config(MUTATION_METHOD=method):
        out = run_ga(5, budget=150)
    assert out["evaluations_used"] <= 150


@pytest.mark.parametrize("method", ["generational", "mu_plus_lambda"])
def test_ga_survivor_methods_run(method):
    with _override_config(SURVIVOR_SELECTION=method):
        out = run_ga(5, budget=150)
    assert out["evaluations_used"] <= 150


def test_ga_rejects_unknown_survivor_selection():
    with _override_config(SURVIVOR_SELECTION="nope"):
        with pytest.raises(ValueError):
            run_ga(5, budget=150)


def test_ga_elitism_zero_is_allowed():
    with _override_config(ELITISM=0):
        out = run_ga(5, budget=150)
    assert out["evaluations_used"] <= 150


# --- P3: frozen peak floor and illustrative relaxed-window demo ------------


def test_frozen_ev_peak_floor_is_7_5_kw():
    assert peak_demo.ev_peak_floor() == pytest.approx(7.5)


def test_peak_demo_reduces_peak_and_restores_frozen_config():
    original_latest_end = config.APPLIANCES["ev_charger"].latest_end
    original_jobs = config.JOBS
    original_peak_weight = config.W_PEAK

    demo = peak_demo.run_demo()

    assert demo["optimized_peak"] < demo["baseline_peak"]
    assert demo["peak_savings_pct"] > 0.0
    assert demo["feasible"] is True
    assert config.APPLIANCES["ev_charger"].latest_end == original_latest_end
    assert config.JOBS is original_jobs
    assert config.W_PEAK == original_peak_weight


def test_peak_demo_outputs_are_clearly_labelled(tmp_path):
    written = peak_demo.write_demo_outputs(results_dir=str(tmp_path))
    for key in ("plot", "report", "csv"):
        path = written[key]
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    report = open(written["report"], encoding="utf-8").read()
    assert "NOT the frozen instance" in report
    assert "experiment-only" in report
    assert "EV-only lower bound" in report
    assert "7.5 kW" in report


# --- P4: scenario-aware optimisation and reporting -------------------------


def test_optimize_scenario_key_is_used_by_ga():
    with _override_config(OPTIMIZE_SCENARIO="flat"):
        out = run_ga(3, budget=150)
    chromosome = out["best_chromosome"]
    expected = evaluator.evaluate(chromosome, scenario="flat")["cost"]
    assert out["best_result"]["cost"] == pytest.approx(expected)


def test_optimize_scenario_key_is_used_by_ma():
    with _override_config(OPTIMIZE_SCENARIO="spiky"):
        out = run_memetic(3, budget=200)
    chromosome = out["best_chromosome"]
    expected = evaluator.evaluate(chromosome, scenario="spiky")["cost"]
    assert out["best_result"]["cost"] == pytest.approx(expected)


def test_run_one_records_selected_scenario():
    row = run_experiments._run_one("GA", 0, budget=100, scenario="flat")
    assert row["scenario"] == "flat"
    expected = evaluator.evaluate(row["chromosome"], scenario="flat")
    assert row["cost"] == pytest.approx(expected["cost"])


def test_plot_profiles_uses_scenario_filename(tmp_path):
    path = simulate.plot_profiles(
        evaluator.baseline_chromosome(), scenario="flat", out=tmp_path / "flat.png"
    )
    assert path.exists() and path.stat().st_size > 0


def test_report_has_scenario_sources_and_per_slot_table(tmp_path):
    path = simulate.save_report(
        evaluator.baseline_chromosome(), scenario="spiky", out=tmp_path / "spiky.md"
    )
    text = open(path, encoding="utf-8").read()
    assert "Spiky-price Optimization Report" in text
    assert "REFIT" in text and "House 2" in text
    assert "Per-slot profiles" in text
    assert "| 0 |" in text
    assert "final code" in text
    assert "Peak Note (frozen instance)" in text


def test_discussion_runner_smoke(tmp_path):
    summaries = run_experiments.run_discussion_experiments.run_all(
        budget=100, seeds=[0, 1], results_dir=str(tmp_path)
    )
    assert set(summaries) == {
        "parent_selection",
        "crossover",
        "mutation",
        "population_size",
        "survivor_selection",
        "elitism",
        "local_search",
    }
    assert (tmp_path / "discussion_summary.md").exists()
    assert (tmp_path / "discussion_parent_selection.png").exists()
