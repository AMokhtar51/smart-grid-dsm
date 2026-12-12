"""GA/MA behaviour, local search, overrides, and experiment statistics."""

import random

import pytest

from src import experiments
from src.optimization import config, evaluator, ga, memetic, operators
from src.optimization.memetic import group_shift_candidates
from src.optimization.overrides import overrides

BOUNDS = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]


def test_operators_stay_in_bounds():
    assert operators.clamp([1, 5, 9], [(0, 2), (4, 4), (8, 8)]) == [1, 4, 8]
    with pytest.raises(ValueError):
        operators.clamp([1], [(0, 1), (2, 3)])
    with pytest.raises(ValueError):
        operators.clamp([1], [(2, 1)])

    parent1 = [1, 2, 3, 4]
    parent2 = [5, 6, 7, 8]
    child1, child2 = operators.crossover(parent1, parent2, 0.0, random.Random(0))
    assert child1 == parent1 and child2 == parent2
    assert child1 is not parent1

    child1, child2 = operators.crossover(parent1, parent2, 1.0, random.Random(3))
    split = next(
        index
        for index in range(1, len(parent1))
        if child1[:index] == parent1[:index] and child1[index:] == parent2[index:]
    )
    assert child2[:split] == parent2[:split]
    assert child2[split:] == parent1[split:]

    children = operators.crossover_uniform(parent1, parent2, 1.0, random.Random(4))
    for child in children:
        assert all(
            gene in (first, second)
            for gene, first, second in zip(child, parent1, parent2)
        )

    for method in ("random_reset", "shift", "swap"):
        mutated = operators.mutate_by_method(
            [10, 10, 10], [(0, 20)] * 3, 1.0, random.Random(5), method=method
        )
        assert all(0 <= gene <= 20 for gene in mutated)
        assert operators.mutate_by_method(
            [10, 10, 10], [(0, 20)] * 3, 0.0, random.Random(5), method=method
        ) == [10, 10, 10]

    with pytest.raises(ValueError):
        operators.mutate_by_method(
            [1], [(0, 2)], 0.5, random.Random(0), method="missing"
        )
    with pytest.raises(ValueError):
        operators.crossover_by_method(
            [1], [2], 0.5, random.Random(0), method="missing"
        )
    with pytest.raises(ValueError):
        operators.crossover([1], [2, 3], 0.5, random.Random(0))


def test_ga_is_deterministic_and_respects_budget():
    first = ga.run_ga(1, budget=60, record_history=True)
    second = ga.run_ga(1, budget=60, record_history=True)
    assert first["best_chromosome"] == second["best_chromosome"]
    assert first["best_result"]["objective"] == pytest.approx(
        second["best_result"]["objective"]
    )
    assert first["evaluations_used"] == 60
    assert len(first["trace"]) == 60
    assert len(first["history"]) >= 1
    history = first["history"]
    assert history[0]["generation"] == 0
    assert all(
        later["best_so_far"] <= earlier["best_so_far"] + 1e-12
        for earlier, later in zip(history, history[1:])
    )
    chromosome = first["best_chromosome"]
    assert all(
        low <= gene <= high for gene, (low, high) in zip(chromosome, BOUNDS)
    )
    recomputed = evaluator.evaluate(chromosome)
    assert recomputed["objective"] == pytest.approx(
        first["best_result"]["objective"]
    )


def test_ga_rejects_invalid_settings():
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=0)
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=10, POPULATION_SIZE=0)
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=10, POPULATION_SIZE=4, ELITISM=4)
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=10, TOURNAMENT_SIZE=0)
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=60, SURVIVOR_SELECTION="missing")
    with pytest.raises(ValueError):
        ga.run_ga(0, budget=60, PARENT_SELECTION="missing")


def test_memetic_golden_run_and_instrumentation():
    out = memetic.run_memetic(3, budget=120, record_history=True)
    assert out["best_chromosome"] == [13, 12, 9, 11, 10, 12, 14, 15, 5]
    assert out["best_result"]["objective"] == pytest.approx(79.616)
    assert out["best_result"]["feasible"] is True
    assert out["evaluations_used"] == 120
    assert out["ls_calls"] == 1
    assert out["ls_evaluations"] == 70
    assert out["ls_skips"] == 0
    assert len(out["trace"]) == 120
    assert sum(
        entry["local_search_evaluations"] for entry in out["history"]
    ) == out["ls_evaluations"]
    recomputed = evaluator.evaluate(out["best_chromosome"])
    assert recomputed["objective"] == pytest.approx(
        out["best_result"]["objective"]
    )


def test_memetic_polishes_first_unpolished_individuals():
    out = memetic.run_memetic(0, budget=500, LOCAL_SEARCH_TOP_K=2)
    assert out["ls_calls"] == 4
    assert out["ls_evaluations"] == 402
    assert out["ls_skips"] == 5
    assert 0 < out["ls_evaluations"] < out["evaluations_used"]


def test_memetic_group_shift_flag_is_used(monkeypatch):
    calls = []

    def fake_group_shift(*args, **kwargs):
        calls.append(True)
        return []

    monkeypatch.setattr(memetic, "group_shift_candidates", fake_group_shift)
    memetic.run_memetic(0, budget=300, LOCAL_SEARCH_GROUP_SHIFT=False)
    assert calls == []

    memetic.run_memetic(0, budget=300, LOCAL_SEARCH_GROUP_SHIFT=True)
    assert calls


def test_group_shift_candidates_preserve_gaps_and_bounds():
    chromosome = [10, 12, 5, 8, 6, 9, 9, 10, 11]
    groups = {"ev_charger": [2, 3, 4, 5], "water_heater": [6, 7, 8]}
    candidates = group_shift_candidates(chromosome, BOUNDS, groups, [-1, 1])
    assert candidates[0] == [10, 12, 4, 7, 5, 8, 9, 10, 11]
    assert all(
        candidate[index] - chromosome[index]
        == candidate[2] - chromosome[2]
        for candidate in candidates[:2]
        for index in (2, 3, 4, 5)
    )
    assert len(candidates) == 4

    at_earliest = [10, 12, 0, 1, 2, 3, 5, 6, 7]
    assert group_shift_candidates(at_earliest, BOUNDS, groups, [-1]) == []
    at_latest = [10, 12, 17, 18, 19, 19, 19, 20, 21]
    assert group_shift_candidates(at_latest, BOUNDS, groups, [1]) == []


def test_local_search_helper_improves_and_respects_budget():
    evaluator.reset_eval_count()
    start = evaluator.baseline_chromosome()
    before = evaluator.evaluate(start)["objective"]
    improved = memetic.local_search(start, budget=50)
    after = evaluator.evaluate(improved)["objective"]
    assert evaluator.eval_count() <= 51
    assert after <= before
    assert all(low <= gene <= high for gene, (low, high) in zip(improved, BOUNDS))


def test_memetic_rejects_invalid_settings():
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, POPULATION_SIZE=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_TOP_K=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_MAX_SHIFT=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=60, SURVIVOR_SELECTION="missing")


def _snapshot():
    return {
        "jobs": [dict(job) for job in config.JOBS],
        "appliances": dict(config.APPLIANCES),
        "baseline": dict(config.BASELINE_START),
        "n_genes": config.N_GENES,
        "search_space": config.SEARCH_SPACE_SIZE,
        "w_peak": config.W_PEAK,
    }


def _assert_unchanged(snapshot):
    assert config.JOBS == snapshot["jobs"]
    assert config.APPLIANCES == snapshot["appliances"]
    assert config.BASELINE_START == snapshot["baseline"]
    assert config.N_GENES == snapshot["n_genes"]
    assert config.SEARCH_SPACE_SIZE == snapshot["search_space"]
    assert config.W_PEAK == snapshot["w_peak"]


def test_overrides_restore_every_field():
    snapshot = _snapshot()
    with overrides(
        w_peak=2.0,
        windows={"ev_charger": (2, 18)},
    ):
        assert config.W_PEAK == 2.0
        assert config.APPLIANCES["ev_charger"].earliest_start == 2
        assert config.BASELINE_START["ev_charger"] == 2
        assert config.N_GENES == 9
        assert config.SEARCH_SPACE_SIZE == 41_857_187_840
        assert config.JOBS[2]["baseline_start"] == 2
        assert config.JOBS[2]["latest_start"] == 17
    _assert_unchanged(snapshot)


def test_overrides_rebuild_jobs_when_duration_changes():
    snapshot = _snapshot()
    with overrides(appliance_params={"water_heater": {"duration_slots": 4}}):
        assert config.N_GENES == 10
        assert config.SEARCH_SPACE_SIZE == 1_737_236_800_000
        assert config.APPLIANCES["water_heater"].duration_slots == 4
        assert [
            job["id"] for job in config.JOBS if job["appliance"] == "water_heater"
        ] == [
            "water_heater_0",
            "water_heater_1",
            "water_heater_2",
            "water_heater_3",
        ]
        assert config.JOBS[-1]["latest_start"] == 21
    _assert_unchanged(snapshot)


def test_overrides_restore_after_errors():
    snapshot = _snapshot()
    with pytest.raises(ValueError, match="unknown appliance"):
        with overrides(windows={"missing": (0, 2)}):
            pass
    _assert_unchanged(snapshot)
    with pytest.raises(ValueError, match="unknown appliance"):
        with overrides(appliance_params={"missing": {"power_kw": 1.0}}):
            pass
    _assert_unchanged(snapshot)
    with pytest.raises(ValueError, match="unknown appliance fields"):
        with overrides(appliance_params={"ev_charger": {"made_up": 1}}):
            pass
    _assert_unchanged(snapshot)
    with pytest.raises(ValueError):
        with overrides(w_peak="bad"):
            pass
    _assert_unchanged(snapshot)


def test_overrides_no_arguments_is_a_noop():
    snapshot = _snapshot()
    with overrides():
        _assert_unchanged(snapshot)
    _assert_unchanged(snapshot)


def test_wilcoxon_signed_rank():
    assert experiments.wilcoxon_signed_rank([1, 2, 3], [1, 2, 3]) == 1.0
    assert experiments.wilcoxon_signed_rank([], []) == 1.0
    assert experiments.wilcoxon_signed_rank(
        [0] * 10, list(range(1, 11))
    ) == pytest.approx(0.001953125)
    assert experiments.wilcoxon_signed_rank([0, 0], [1, 1]) == pytest.approx(0.5)


def test_holm_adjust_and_paired_labels():
    assert experiments.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert experiments.holm_adjust([]) == []

    rows = []
    for budget in (100, 250):
        for seed in range(5):
            for algorithm in ("GA", "MA"):
                rows.append(
                    {
                        "budget": budget,
                        "seed": seed,
                        "algorithm": algorithm,
                        "objective": 50.0 + seed,
                    }
                )
    paired = experiments._paired_rows(rows)
    assert len(paired) == 2
    for row in paired:
        assert row["ma_better"] == 0
        assert row["ma_worse"] == 0
        assert row["median_paired_difference"] == 0
        assert row["p"] == 1.0
        assert row["p_holm"] == 1.0
        assert row["label"] == "identical"

    significant = []
    for seed in range(6):
        for algorithm, objective in (("GA", 10.0), ("MA", 8.0)):
            significant.append(
                {
                    "budget": 100,
                    "seed": seed,
                    "algorithm": algorithm,
                    "objective": objective,
                }
            )
    [row] = experiments._paired_rows(significant)
    assert row["ma_better"] == 6
    assert row["p"] == pytest.approx(0.03125)
    assert row["p_holm"] == pytest.approx(0.03125)
    assert row["label"] == "significant"


def test_ev_peak_lower_bound_is_validation_only():
    assert experiments._ev_peak_lower_bound() == pytest.approx(4.7)


def test_run_sweep_writes_evidence(tmp_path):
    rows, bound, chosen, used_fallback = experiments.run_sweep(
        seeds=[0], budget=30, results_dir=tmp_path
    )
    assert len(rows) == 8
    assert bound == pytest.approx(4.7)
    assert chosen in (1, 2, 5, 10)
    assert isinstance(used_fallback, bool)
    assert {row["algorithm"] for row in rows} == {"GA", "MA"}
    figure = tmp_path / "tradeoff_cost_peak.png"
    assert figure.exists() and figure.stat().st_size > 0
    assert not list(tmp_path.glob("*.csv"))


def test_run_benchmark_writes_evidence(tmp_path):
    rows, best_known = experiments.run_benchmark(
        seeds=[0], budgets=[30], results_dir=tmp_path
    )
    assert len(rows) == 2
    assert best_known == pytest.approx(min(row["objective"] for row in rows))
    assert {row["algorithm"] for row in rows} == {"GA", "MA"}
    figure = tmp_path / "savings_summary.png"
    assert figure.exists() and figure.stat().st_size > 0
    assert not list(tmp_path.glob("*.csv"))


def test_discussion_settings_have_defaults():
    settings = experiments._discussion_settings()
    assert [name for name, _, _ in settings] == [
        "parent_selection",
        "crossover",
        "mutation",
        "mutation_rate",
        "population_size",
        "elitism",
        "survivor_selection",
        "local_search",
    ]
    for name, default_label, options in settings:
        labels = [label for label, _ in options]
        assert default_label in labels, name
        for label, params in options:
            assert isinstance(label, str)
            assert isinstance(params, dict)
    by_name = {name: (default, options) for name, default, options in settings}
    assert dict(by_name["survivor_selection"][1])["steady_state"] == {
        "SURVIVOR_SELECTION": "steady_state"
    }
    rate_labels = [label for label, _ in by_name["mutation_rate"][1]]
    assert rate_labels == [str(rate) for rate in config.MUTATION_RATE_OPTIONS]


def test_history_records_cost_and_peak():
    out = ga.run_ga(1, budget=60, record_history=True)
    for entry in out["history"]:
        for key in (
            "best_cost",
            "mean_cost",
            "best_peak",
            "mean_peak",
            "best_cost_so_far",
            "best_peak_so_far",
        ):
            assert key in entry
    assert out["history"][-1]["best_cost_so_far"] == pytest.approx(
        out["best_result"]["cost"]
    )
    assert out["history"][-1]["best_peak_so_far"] == pytest.approx(
        out["best_result"]["peak"]
    )


def test_steady_state_survivor_is_supported():
    first = ga.run_ga(2, budget=80, SURVIVOR_SELECTION="steady_state")
    second = ga.run_ga(2, budget=80, SURVIVOR_SELECTION="steady_state")
    assert first["best_chromosome"] == second["best_chromosome"]
    assert first["best_result"]["feasible"] is True
    assert 0 < first["evaluations_used"] <= 80


def test_memetic_reports_local_search_time():
    out = memetic.run_memetic(3, budget=120, record_history=True)
    assert "ls_time" in out
    assert out["ls_time"] >= 0.0
    assert out["ls_time"] == pytest.approx(
        sum(entry["local_search_time"] for entry in out["history"]), abs=1e-6
    )
