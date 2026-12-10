"""Memetic algorithm = the GA from ga.py + local search (hill climbing).

After sorting each generation, the best individuals are improved by
local_search and the improved genes are written back into the population.
`budget` caps the global evaluator.eval_count(), same as in run_ga.
"""

import random
import time

from src.optimization import config, evaluator
from src.optimization.ga import (
    _history_entry,
    _init_population,
    _select_parent,
    _to_int,
)
from src.optimization.operators import (
    clamp,
    crossover_by_method,
    mutate_by_method,
)

# How many of the best individuals get polished each generation.
LOCAL_SEARCH_TOP_K = 2


def _shift_list():
    m = config.LOCAL_SEARCH_MAX_SHIFT
    return [s for k in range(1, m + 1) for s in (-k, k)]  # -1, +1, -2, +2, ...


def _hill_climb(chromosome, result, max_evals, bounds):
    """Shift one gene at a time; keep a shift if the objective improves.

    `result` is the known evaluation of `chromosome` (saves one evaluation).
    Returns (best_chromosome, best_result).
    """
    best = list(chromosome)
    best_res = result
    shifts = _shift_list()
    scenario = getattr(config, "OPTIMIZE_SCENARIO", "tou")

    improved = True
    while improved:
        improved = False
        for i in range(len(best)):
            low, high = bounds[i]
            for s in shifts:
                new_slot = best[i] + s
                if not (low <= new_slot <= high):
                    continue  # skipped, not clamped: clamping would repeat a tried move
                if evaluator.eval_count() >= max_evals:
                    return best, best_res
                candidate = list(best)
                candidate[i] = new_slot
                cand_res = evaluator.evaluate(candidate, scenario=scenario)
                if cand_res["objective"] < best_res["objective"]:
                    best, best_res = candidate, cand_res
                    improved = True
    return best, best_res


def local_search(chromosome, budget=None):
    """Return an improved copy of `chromosome` (budget as described above)."""
    max_evals = config.EVALUATION_BUDGET if budget is None else budget
    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    start = [_to_int(g) for g in clamp(chromosome, bounds)]
    if evaluator.eval_count() >= max_evals:
        return start
    scenario = getattr(config, "OPTIMIZE_SCENARIO", "tou")
    start_res = evaluator.evaluate(start, scenario=scenario)
    best, _ = _hill_climb(start, start_res, max_evals, bounds)
    return best


def run_memetic(seed, budget=None, record_history=False):
    """Run the Memetic Algorithm for a given seed and evaluation budget.

    When ``record_history`` is true, the returned dict also contains a
    ``history`` list with one row per generation (including the local-search
    evaluations and wall-clock time spent in that generation).
    """
    rng = random.Random(seed)
    evaluator.reset_eval_count()

    pop_size = config.POPULATION_SIZE
    max_evals = config.EVALUATION_BUDGET if budget is None else budget
    tournament_size = config.TOURNAMENT_SIZE
    elitism = config.ELITISM
    crossover_rate = config.CROSSOVER_RATE
    mutation_rate = config.MUTATION_RATE
    parent_selection = getattr(config, "PARENT_SELECTION", "tournament")
    crossover_method = getattr(config, "CROSSOVER_METHOD", "one_point")
    mutation_method = getattr(config, "MUTATION_METHOD", "random_reset")
    survivor_selection = getattr(config, "SURVIVOR_SELECTION", "generational")
    scenario = getattr(config, "OPTIMIZE_SCENARIO", "tou")

    if pop_size < 1:
        raise ValueError("POPULATION_SIZE must be at least 1")
    if max_evals < 1:
        raise ValueError("Evaluation budget must be at least 1")
    if tournament_size < 1:
        raise ValueError("TOURNAMENT_SIZE must be at least 1")
    if not (0 <= elitism < pop_size):
        raise ValueError("ELITISM must satisfy 0 <= ELITISM < POPULATION_SIZE")
    if survivor_selection not in ("generational", "mu_plus_lambda"):
        raise ValueError(f"unknown survivor selection method: {survivor_selection!r}")

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]

    # Initial population (same as run_ga)
    initial_pop = _init_population(pop_size, bounds, rng)
    evaluated_pop = []
    best_chrom = None
    best_result = None

    for chrom in initial_pop:
        if evaluator.eval_count() >= max_evals:
            break
        res = evaluator.evaluate(chrom, scenario=scenario)
        evaluated_pop.append((chrom, res))
        if best_result is None or res["objective"] < best_result["objective"]:
            best_chrom = list(chrom)
            best_result = res

    if not evaluated_pop or best_chrom is None:
        raise ValueError("Initial population evaluation failed")

    polished = set()  # chromosomes already local optima: don't polish again
    top_k = getattr(config, "LOCAL_SEARCH_TOP_K", LOCAL_SEARCH_TOP_K)

    history = []
    generation = 0
    if record_history:
        entry = _history_entry(generation, evaluated_pop)
        entry["local_search_evaluations"] = 0
        entry["local_search_time"] = 0.0
        history.append(entry)

    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])

        generation_ls_evals = 0
        generation_ls_time = 0.0
        # Memetic step: local search on the top individuals
        for k in range(min(top_k, len(evaluated_pop))):
            if evaluator.eval_count() >= max_evals:
                break
            chrom, res = evaluated_pop[k]
            if tuple(chrom) in polished:
                continue
            evals_before = evaluator.eval_count()
            if record_history:
                start_time = time.perf_counter()
            new_chrom, new_res = _hill_climb(chrom, res, max_evals, bounds)
            if record_history:
                generation_ls_time += time.perf_counter() - start_time
                generation_ls_evals += evaluator.eval_count() - evals_before
            polished.add(tuple(chrom))
            polished.add(tuple(new_chrom))
            if new_res["objective"] < res["objective"]:
                evaluated_pop[k] = (new_chrom, new_res)
                if new_res["objective"] < best_result["objective"]:
                    best_chrom = list(new_chrom)
                    best_result = new_res
        evaluated_pop.sort(key=lambda item: item[1]["objective"])
        if evaluator.eval_count() >= max_evals:
            generation += 1
            if record_history:
                entry = _history_entry(generation, evaluated_pop)
                entry["local_search_evaluations"] = generation_ls_evals
                entry["local_search_time"] = generation_ls_time
                history.append(entry)
            break

        n_elites = min(elitism, len(evaluated_pop))
        elites = [(list(chrom), res) for chrom, res in evaluated_pop[:n_elites]]
        target_offspring = max(0, pop_size - n_elites)
        offspring = []

        while len(offspring) < target_offspring and evaluator.eval_count() < max_evals:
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
                    len(offspring) >= target_offspring
                    or evaluator.eval_count() >= max_evals
                ):
                    break
                child = mutate_by_method(
                    child, bounds, mutation_rate, rng, method=mutation_method
                )
                child = [_to_int(g) for g in clamp(child, bounds)]

                res = evaluator.evaluate(child, scenario=scenario)
                offspring.append((child, res))
                if res["objective"] < best_result["objective"]:
                    best_chrom = list(child)
                    best_result = res

        if survivor_selection == "generational":
            next_pop = elites + offspring
        else:
            combined = evaluated_pop + offspring
            combined.sort(key=lambda item: item[1]["objective"])
            next_pop = [(list(chrom), res) for chrom, res in combined[:pop_size]]

        evaluated_pop = next_pop
        generation += 1
        if record_history:
            entry = _history_entry(generation, evaluated_pop)
            entry["local_search_evaluations"] = generation_ls_evals
            entry["local_search_time"] = generation_ls_time
            history.append(entry)

    out = {
        "best_chromosome": list(best_chrom),
        "best_result": best_result,
        "evaluations_used": evaluator.eval_count(),
    }
    if record_history:
        out["history"] = history
    return out
