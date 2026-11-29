"""Memetic algorithm = the GA from ga.py + local search (hill climbing).

After sorting each generation, the best individuals are improved by
local_search and the improved genes are written back into the population.
`budget` caps the global evaluator.eval_count(), same as in run_ga.
"""

import random

from src.optimization import config, evaluator
from src.optimization.ga import _init_population, _to_int, _tournament_select
from src.optimization.operators import clamp, crossover, mutate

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
                cand_res = evaluator.evaluate(candidate, scenario="tou")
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
    start_res = evaluator.evaluate(start, scenario="tou")
    best, _ = _hill_climb(start, start_res, max_evals, bounds)
    return best


def run_memetic(seed, budget=None):
    """Run the Memetic Algorithm for a given seed and evaluation budget."""
    rng = random.Random(seed)
    evaluator.reset_eval_count()

    pop_size = config.POPULATION_SIZE
    max_evals = config.EVALUATION_BUDGET if budget is None else budget
    tournament_size = config.TOURNAMENT_SIZE
    elitism = config.ELITISM
    crossover_rate = config.CROSSOVER_RATE
    mutation_rate = config.MUTATION_RATE

    if pop_size < 1:
        raise ValueError("POPULATION_SIZE must be at least 1")
    if max_evals < 1:
        raise ValueError("Evaluation budget must be at least 1")
    if tournament_size < 1:
        raise ValueError("TOURNAMENT_SIZE must be at least 1")
    if not (0 <= elitism < pop_size):
        raise ValueError("ELITISM must satisfy 0 <= ELITISM < POPULATION_SIZE")

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]

    # Initial population (same as run_ga)
    initial_pop = _init_population(pop_size, bounds, rng)
    evaluated_pop = []
    best_chrom = None
    best_result = None

    for chrom in initial_pop:
        if evaluator.eval_count() >= max_evals:
            break
        res = evaluator.evaluate(chrom, scenario="tou")
        evaluated_pop.append((chrom, res))
        if best_result is None or res["objective"] < best_result["objective"]:
            best_chrom = list(chrom)
            best_result = res

    if not evaluated_pop or best_chrom is None:
        raise ValueError("Initial population evaluation failed")

    polished = set()  # chromosomes already local optima: don't polish again

    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])

        # Memetic step: local search on the top individuals
        for k in range(min(LOCAL_SEARCH_TOP_K, len(evaluated_pop))):
            if evaluator.eval_count() >= max_evals:
                break
            chrom, res = evaluated_pop[k]
            if tuple(chrom) in polished:
                continue
            new_chrom, new_res = _hill_climb(chrom, res, max_evals, bounds)
            polished.add(tuple(chrom))
            polished.add(tuple(new_chrom))
            if new_res["objective"] < res["objective"]:
                evaluated_pop[k] = (new_chrom, new_res)
                if new_res["objective"] < best_result["objective"]:
                    best_chrom = list(new_chrom)
                    best_result = new_res
        evaluated_pop.sort(key=lambda item: item[1]["objective"])
        if evaluator.eval_count() >= max_evals:
            break

        n_elites = min(elitism, len(evaluated_pop))
        next_pop = [(list(chrom), res) for chrom, res in evaluated_pop[:n_elites]]

        while len(next_pop) < pop_size and evaluator.eval_count() < max_evals:
            parent1 = _tournament_select(evaluated_pop, tournament_size, rng)
            parent2 = _tournament_select(evaluated_pop, tournament_size, rng)

            child1, child2 = crossover(parent1, parent2, crossover_rate, rng)

            for child in (child1, child2):
                if len(next_pop) >= pop_size or evaluator.eval_count() >= max_evals:
                    break
                child = mutate(child, bounds, mutation_rate, rng)
                child = [_to_int(g) for g in clamp(child, bounds)]

                res = evaluator.evaluate(child, scenario="tou")
                next_pop.append((child, res))
                if res["objective"] < best_result["objective"]:
                    best_chrom = list(child)
                    best_result = res

        evaluated_pop = next_pop

    return {
        "best_chromosome": list(best_chrom),
        "best_result": best_result,
        "evaluations_used": evaluator.eval_count(),
    }
