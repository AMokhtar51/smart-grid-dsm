"""Memetic algorithm: the GA plus a budgeted hill climber on unpolished individuals."""

import random
import time

from src.optimization import config, evaluator
from src.optimization.ga import (
    _history_entry,
    _init_population,
    _param,
    _select_parent,
    _to_int,
)
from src.optimization.operators import clamp, crossover_by_method, mutate_by_method

LOCAL_SEARCH_TOP_K = 2
LOCAL_SEARCH_MAX_SHIFT = 3
LOCAL_SEARCH_GROUP_SHIFT = True


def _shift_list(max_shift):
    return [step for k in range(1, max_shift + 1) for step in (-k, k)]


def _appliance_groups():
    groups = {}
    for index, job in enumerate(config.JOBS):
        groups.setdefault(job["appliance"], []).append(index)
    return groups


def group_shift_candidates(chromosome, bounds, groups, shifts):
    """All in-bounds whole-appliance shifts; gaps between chunks are preserved."""
    candidates = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        for step in shifts:
            if all(
                bounds[index][0] <= chromosome[index] + step <= bounds[index][1]
                for index in indices
            ):
                candidate = list(chromosome)
                for index in indices:
                    candidate[index] += step
                candidates.append(candidate)
    return candidates


def _hill_climb(
    chromosome,
    result,
    max_evals,
    bounds,
    max_shift,
    group_shift,
    scenario,
    on_eval=None,
):
    """Single-gene and whole-appliance shifts; keep only improving moves."""
    best = list(chromosome)
    best_result = result
    shifts = _shift_list(max_shift)
    groups = _appliance_groups()

    def evaluate_candidate(candidate):
        candidate_result = evaluator.evaluate(candidate, scenario=scenario)
        if on_eval is not None:
            on_eval(candidate_result)
        return candidate_result

    improved = True
    while improved:
        improved = False
        for index in range(len(best)):
            low, high = bounds[index]
            for step in shifts:
                new_slot = best[index] + step
                if not low <= new_slot <= high:
                    continue
                if evaluator.eval_count() >= max_evals:
                    return best, best_result
                candidate = list(best)
                candidate[index] = new_slot
                candidate_result = evaluate_candidate(candidate)
                if candidate_result["objective"] < best_result["objective"]:
                    best, best_result = candidate, candidate_result
                    improved = True
        if group_shift:
            for candidate in group_shift_candidates(best, bounds, groups, shifts):
                if evaluator.eval_count() >= max_evals:
                    return best, best_result
                candidate_result = evaluate_candidate(candidate)
                if candidate_result["objective"] < best_result["objective"]:
                    best, best_result = candidate, candidate_result
                    improved = True
    return best, best_result


def local_search(chromosome, budget=None, **params):
    """Public hill-climb helper used by tests and the GUI."""
    max_evals = _param(params, "EVALUATION_BUDGET") if budget is None else budget
    max_shift = _param(params, "LOCAL_SEARCH_MAX_SHIFT")
    group_shift = _param(params, "LOCAL_SEARCH_GROUP_SHIFT")
    scenario = _param(params, "OPTIMIZE_SCENARIO")
    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    start = [_to_int(gene) for gene in clamp(chromosome, bounds)]
    if evaluator.eval_count() >= max_evals:
        return start
    start_result = evaluator.evaluate(start, scenario=scenario)
    best, _ = _hill_climb(
        start, start_result, max_evals, bounds, max_shift, group_shift, scenario
    )
    return best


def run_memetic(seed, budget=None, record_history=False, **params):
    """Run the MA; local-search evaluations share the global budget."""
    rng = random.Random(seed)
    evaluator.reset_eval_count()

    pop_size = _param(params, "POPULATION_SIZE")
    max_evals = _param(params, "EVALUATION_BUDGET") if budget is None else budget
    tournament_size = _param(params, "TOURNAMENT_SIZE")
    elitism = _param(params, "ELITISM")
    crossover_rate = _param(params, "CROSSOVER_RATE")
    mutation_rate = _param(params, "MUTATION_RATE")
    parent_selection = _param(params, "PARENT_SELECTION")
    crossover_method = _param(params, "CROSSOVER_METHOD")
    mutation_method = _param(params, "MUTATION_METHOD")
    survivor_selection = _param(params, "SURVIVOR_SELECTION")
    scenario = _param(params, "OPTIMIZE_SCENARIO")
    top_k = _param(params, "LOCAL_SEARCH_TOP_K")
    max_shift = _param(params, "LOCAL_SEARCH_MAX_SHIFT")
    group_shift = _param(params, "LOCAL_SEARCH_GROUP_SHIFT")

    if pop_size < 1:
        raise ValueError("POPULATION_SIZE must be at least 1")
    if max_evals < 1:
        raise ValueError("Evaluation budget must be at least 1")
    if tournament_size < 1:
        raise ValueError("TOURNAMENT_SIZE must be at least 1")
    if not 0 <= elitism < pop_size:
        raise ValueError("ELITISM must satisfy 0 <= ELITISM < POPULATION_SIZE")
    if survivor_selection not in ("generational", "mu_plus_lambda"):
        raise ValueError(f"unknown survivor selection method: {survivor_selection!r}")
    if top_k < 1:
        raise ValueError("LOCAL_SEARCH_TOP_K must be at least 1")
    if max_shift < 1:
        raise ValueError("LOCAL_SEARCH_MAX_SHIFT must be at least 1")

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    initial_pop = _init_population(pop_size, bounds, rng)
    evaluated_pop = []
    best_chrom = None
    best_result = None
    trace = []
    running_best = {"objective": float("inf")}

    def note(candidate_result):
        if candidate_result["objective"] < running_best["objective"]:
            running_best["objective"] = candidate_result["objective"]
        if record_history:
            trace.append(
                {
                    "evaluation": evaluator.eval_count(),
                    "best_so_far": running_best["objective"],
                }
            )

    for chromosome in initial_pop:
        if evaluator.eval_count() >= max_evals:
            break
        result = evaluator.evaluate(chromosome, scenario=scenario)
        evaluated_pop.append((chromosome, result))
        if best_result is None or result["objective"] < best_result["objective"]:
            best_chrom = list(chromosome)
            best_result = result
        note(result)

    if not evaluated_pop or best_chrom is None:
        raise ValueError("Initial population evaluation failed")
    initial_best = best_result["objective"]

    polished = set()
    ls_calls = 0
    ls_evaluations = 0
    ls_skips = 0
    history = []
    generation = 0
    if record_history:
        entry = _history_entry(generation, evaluated_pop, initial_best)
        entry["local_search_evaluations"] = 0
        entry["local_search_time"] = 0.0
        history.append(entry)

    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])
        generation_ls_evals = 0
        generation_ls_time = 0.0
        polished_this_generation = 0

        # Scan down the sorted population and polish the first k individuals
        # that have never been polished, not just the top k positions.
        for index, (chromosome, result) in enumerate(evaluated_pop):
            if polished_this_generation >= top_k:
                break
            if evaluator.eval_count() >= max_evals:
                break
            if tuple(chromosome) in polished:
                ls_skips += 1
                continue
            ls_calls += 1
            evals_before = evaluator.eval_count()
            start_time = time.perf_counter()
            new_chrom, new_result = _hill_climb(
                chromosome,
                result,
                max_evals,
                bounds,
                max_shift,
                group_shift,
                scenario,
                on_eval=note,
            )
            evaluated = evaluator.eval_count() - evals_before
            ls_evaluations += evaluated
            generation_ls_evals += evaluated
            generation_ls_time += time.perf_counter() - start_time
            polished.add(tuple(chromosome))
            polished.add(tuple(new_chrom))
            polished_this_generation += 1
            if new_result["objective"] < result["objective"]:
                evaluated_pop[index] = (new_chrom, new_result)
                if new_result["objective"] < best_result["objective"]:
                    best_chrom = list(new_chrom)
                    best_result = new_result

        evaluated_pop.sort(key=lambda item: item[1]["objective"])
        if evaluator.eval_count() >= max_evals:
            generation += 1
            if record_history:
                entry = _history_entry(
                    generation, evaluated_pop, best_result["objective"]
                )
                entry["local_search_evaluations"] = generation_ls_evals
                entry["local_search_time"] = generation_ls_time
                history.append(entry)
            break

        n_elites = min(elitism, len(evaluated_pop))
        elites = [(list(chrom), result) for chrom, result in evaluated_pop[:n_elites]]
        offspring = []
        while (
            len(offspring) < max(0, pop_size - n_elites)
            and evaluator.eval_count() < max_evals
        ):
            parent1 = _select_parent(
                evaluated_pop, tournament_size, rng, parent_selection
            )
            parent2 = _select_parent(
                evaluated_pop, tournament_size, rng, parent_selection
            )
            child1, child2 = crossover_by_method(
                parent1, parent2, crossover_rate, rng, method=crossover_method
            )
            for child in (child1, child2):
                if (
                    len(offspring) >= pop_size - n_elites
                    or evaluator.eval_count() >= max_evals
                ):
                    break
                child = mutate_by_method(
                    child, bounds, mutation_rate, rng, method=mutation_method
                )
                child = [_to_int(gene) for gene in clamp(child, bounds)]
                result = evaluator.evaluate(child, scenario=scenario)
                offspring.append((child, result))
                if result["objective"] < best_result["objective"]:
                    best_chrom = list(child)
                    best_result = result
                note(result)

        if survivor_selection == "generational":
            next_pop = elites + offspring
        else:
            combined = evaluated_pop + offspring
            combined.sort(key=lambda item: item[1]["objective"])
            next_pop = [(list(chrom), result) for chrom, result in combined[:pop_size]]
        evaluated_pop = next_pop
        generation += 1
        if record_history:
            entry = _history_entry(
                generation, evaluated_pop, best_result["objective"]
            )
            entry["local_search_evaluations"] = generation_ls_evals
            entry["local_search_time"] = generation_ls_time
            history.append(entry)

    out = {
        "best_chromosome": list(best_chrom),
        "best_result": best_result,
        "evaluations_used": evaluator.eval_count(),
        "initial_best_objective": initial_best,
        "ls_calls": ls_calls,
        "ls_evaluations": ls_evaluations,
        "ls_skips": ls_skips,
    }
    if record_history:
        out["history"] = history
        out["trace"] = trace
    return out
