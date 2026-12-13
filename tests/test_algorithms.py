"""GA/MA behaviour, local search, overrides, and experiment statistics."""

import random

import pytest

from src import experiments
from src.optimization import config, evaluator, ga, memetic, operators
from src.optimization import overrides as overrides_module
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


def test_two_point_and_uniform_crossover_and_short_swap():
    parent1 = [1, 2, 3, 4, 5]
    parent2 = [6, 7, 8, 9, 10]

    # A zero rate (and any parent shorter than the method's minimum) copies.
    assert operators.crossover_two_point(
        parent1, parent2, 0.0, random.Random(0)
    ) == (parent1, parent2)
    assert operators.crossover_two_point([1, 2], [3, 4], 1.0, random.Random(0)) == (
        [1, 2],
        [3, 4],
    )
    assert operators.crossover_uniform(
        parent1, parent2, 0.0, random.Random(0)
    ) == (parent1, parent2)

    child1, child2 = operators.crossover_two_point(
        parent1, parent2, 1.0, random.Random(1)
    )
    split = next(
        (a, b)
        for a in range(1, len(parent1) - 1)
        for b in range(a + 1, len(parent1))
        if child1 == parent1[:a] + parent2[a:b] + parent1[b:]
        and child2 == parent2[:a] + parent1[a:b] + parent2[b:]
    )
    assert 0 < split[0] < split[1] < len(parent1)

    # swap mutation leaves a one-gene chromosome untouched.
    assert operators.mutate_swap([5], [(0, 10)], 1.0, random.Random(0)) == [5]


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
    with pytest.raises(ValueError, match="unknown parameter"):
        ga.run_ga(0, budget=10, W_PEAK=5.0)
    with pytest.raises(ValueError, match="unknown parameter"):
        ga.run_ga(0, budget=10, BOGUS=1)


def test_ga_supports_roulette_and_rank_parent_selection():
    for method in ("roulette", "rank"):
        out = ga.run_ga(4, budget=80, PARENT_SELECTION=method)
        assert out["evaluations_used"] == 80
        assert all(
            low <= gene <= high
            for gene, (low, high) in zip(out["best_chromosome"], BOUNDS)
        )
        assert out["best_result"]["objective"] == pytest.approx(
            evaluator.evaluate(out["best_chromosome"])["objective"]
        )


def test_ga_supports_mu_plus_lambda_survival():
    first = ga.run_ga(2, budget=80, SURVIVOR_SELECTION="mu_plus_lambda")
    second = ga.run_ga(2, budget=80, SURVIVOR_SELECTION="mu_plus_lambda")
    assert first["best_chromosome"] == second["best_chromosome"]
    assert first["best_result"]["feasible"] is True
    assert 0 < first["evaluations_used"] <= 80


def test_ga_stops_offspring_creation_at_budget_boundary():
    # Four evaluations build the population, the fifth is the first child;
    # the second child must not be created or evaluated.
    out = ga.run_ga(0, budget=5, POPULATION_SIZE=4, ELITISM=2)
    assert out["evaluations_used"] == 5
    assert len(out["best_chromosome"]) == config.N_GENES


def test_ga_rejects_non_integer_and_boolean_genes():
    assert ga.to_int(3) == 3
    with pytest.raises(TypeError, match="boolean"):
        ga.to_int(True)
    with pytest.raises(TypeError):
        ga.to_int(1.5)
    with pytest.raises(ValueError, match="unknown survivor"):
        ga._select_survivors([], [], 0, "missing")


def test_selection_helpers_handle_degenerate_inputs():
    class HighRandom:
        def random(self):
            return 2.0

    population = [([0], {"objective": 0.0}), ([1], {"objective": 1.0})]
    assert ga._roulette_select(population, HighRandom()) == [1]
    assert ga._rank_select(population, HighRandom()) == [1]

    # Once only elites remain, steady-state has no worse individual to replace.
    survivors = ga._select_survivors(
        population[:1], [([2], {"objective": 0.5})], 1, "steady_state"
    )
    assert survivors == population[:1]


def test_memetic_golden_run_and_instrumentation():
    out = memetic.run_memetic(3, budget=120, record_history=True)
    assert out["best_chromosome"] == [12, 12, 10, 12, 11, 13, 14, 15, 5]
    assert out["best_result"]["objective"] == pytest.approx(81.192)
    assert out["best_result"]["feasible"] is True
    assert out["evaluations_used"] == 120
    assert out["ls_calls"] == 1
    assert out["ls_evaluations"] == 48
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
    out = memetic.run_memetic(0, budget=500, LOCAL_SEARCH_TOP_K=2, record_history=True)
    assert out["ls_calls"] == 3
    assert out["ls_evaluations"] == 200
    assert out["ls_skips"] == 0
    assert 0 < out["ls_evaluations"] < out["evaluations_used"]
    assert len(out["history"]) - 1 > 2


def test_ga_and_ma_equal_conditions_and_convergence_generations():
    budget = config.CONVERGENCE_BUDGET
    ga_out = ga.run_ga(0, budget=budget, record_history=True)
    ma_out = memetic.run_memetic(0, budget=budget, record_history=True)
    assert ga_out["initial_best_objective"] == pytest.approx(
        ma_out["initial_best_objective"]
    )
    assert ga_out["evaluations_used"] == budget
    assert ma_out["evaluations_used"] == budget
    assert len(ma_out["history"]) - 1 > 2
    assert len(ga_out["history"]) - 1 > 2


def test_execution_time_recorded_for_ga_and_ma():
    ga_out = ga.run_ga(0, budget=100)
    ma_out = memetic.run_memetic(0, budget=100)
    assert isinstance(ga_out["execution_time"], float)
    assert isinstance(ma_out["execution_time"], float)
    assert ga_out["execution_time"] >= 0.0
    assert ma_out["execution_time"] >= 0.0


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


def test_local_search_exits_immediately_and_on_tight_budget():
    evaluator.reset_eval_count()
    start = evaluator.baseline_chromosome()
    assert memetic.local_search(start, budget=0) == start
    assert evaluator.eval_count() == 0

    evaluator.reset_eval_count()
    improved = memetic.local_search(start, budget=20)
    assert evaluator.eval_count() <= 21
    assert all(low <= gene <= high for gene, (low, high) in zip(improved, BOUNDS))


def test_hill_climb_stops_group_shifts_at_budget(monkeypatch):
    evaluator.reset_eval_count()
    start = evaluator.baseline_chromosome()
    result = evaluator.evaluate(start)  # count = 1
    monkeypatch.setattr(memetic, "_shift_list", lambda max_shift: [])
    monkeypatch.setattr(
        memetic, "group_shift_candidates", lambda *args: [list(start)] * 3
    )

    memetic._hill_climb(start, result, evaluator.evaluate, 2, BOUNDS, 1, True)

    assert evaluator.eval_count() == 2


def test_memetic_rejects_invalid_settings():
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, POPULATION_SIZE=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_TOP_K=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_MAX_SHIFT=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_MAX_EVALS=0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_BUDGET_FRACTION=0.0)
    with pytest.raises(ValueError):
        memetic.run_memetic(0, budget=10, LOCAL_SEARCH_BUDGET_FRACTION=1.5)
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
        "w_penalty": config.W_PENALTY,
    }


def _assert_unchanged(snapshot):
    assert config.JOBS == snapshot["jobs"]
    assert config.APPLIANCES == snapshot["appliances"]
    assert config.BASELINE_START == snapshot["baseline"]
    assert config.N_GENES == snapshot["n_genes"]
    assert config.SEARCH_SPACE_SIZE == snapshot["search_space"]
    assert config.W_PEAK == snapshot["w_peak"]
    assert config.W_PENALTY == snapshot["w_penalty"]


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


def test_overrides_rejects_ineffective_w_peak(monkeypatch):
    snapshot = _snapshot()
    monkeypatch.setattr(overrides_module, "_baseline_objective", lambda: 1.0)
    with pytest.raises(ValueError, match="did not change"):
        with overrides(w_peak=2.0):
            pass
    _assert_unchanged(snapshot)


def test_overrides_no_arguments_is_a_noop():
    snapshot = _snapshot()
    with overrides():
        _assert_unchanged(snapshot)
    _assert_unchanged(snapshot)


def test_memetic_is_deterministic():
    first = memetic.run_memetic(1, budget=120)
    second = memetic.run_memetic(1, budget=120)
    assert first["best_chromosome"] == second["best_chromosome"]
    assert first["best_result"]["objective"] == pytest.approx(
        second["best_result"]["objective"]
    )


def test_discussion_settings_have_defaults():
    assert list(experiments.FACTORS) == [
        "parent_selection",
        "crossover",
        "mutation",
        "mutation_rate",
        "population_size",
        "local_search",
        "survivor_selection",
        "elitism",
    ]
    for name, (title, default_label, options, panels) in experiments.FACTORS.items():
        labels = [label for label, _ in options]
        assert default_label in labels, name
        assert panels
        for label, params in options:
            assert isinstance(label, str)
            assert isinstance(params, dict)
    assert dict(experiments.FACTORS["survivor_selection"][2])["steady_state"] == {
        "SURVIVOR_SELECTION": "steady_state"
    }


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
