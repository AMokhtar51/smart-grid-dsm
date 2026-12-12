"""Genetic algorithm: start-time chromosome, elitism and configurable operators."""

import operator
import random
import time

from src.optimization import config, evaluator
from src.optimization.operators import (
    SURVIVOR_SELECTIONS,
    clamp,
    crossover_by_method,
    mutate_by_method,
)

_NAMES = (
    "POPULATION_SIZE", "TOURNAMENT_SIZE", "ELITISM", "CROSSOVER_RATE",
    "MUTATION_RATE", "PARENT_SELECTION", "CROSSOVER_METHOD",
    "MUTATION_METHOD", "SURVIVOR_SELECTION",
)
_TUNABLES = _NAMES + (
    "EVALUATION_BUDGET",
    "LOCAL_SEARCH_TOP_K",
    "LOCAL_SEARCH_MAX_SHIFT",
    "LOCAL_SEARCH_MAX_EVALS",
    "LOCAL_SEARCH_BUDGET_FRACTION",
    "LOCAL_SEARCH_GROUP_SHIFT",
)


def _objective(item):
    return item[1]["objective"]

def to_int(value):
    if isinstance(value, bool):
        raise TypeError("Gene value cannot be a boolean")
    return operator.index(value)


def param(params, name):
    return params[name] if name in params else getattr(config, name)


def _init_population(pop_size, bounds, rng):
    return [
        [rng.randint(low, high) for low, high in bounds] for _ in range(pop_size)
    ]


def _tournament_select(evaluated_pop, tournament_size, rng):
    competitors = rng.sample(evaluated_pop, min(tournament_size, len(evaluated_pop)))
    winner, _ = min(competitors, key=lambda item: item[1]["objective"])
    return list(winner)


def _roulette_select(evaluated_pop, rng):
    objectives = [result["objective"] for _, result in evaluated_pop]
    worst = max(objectives)
    weights = [(worst - objective) + 1e-12 for objective in objectives]
    total = sum(weights)
    if total <= 0:
        return list(evaluated_pop[rng.randrange(len(evaluated_pop))][0])
    pick = rng.random() * total
    upto = 0.0
    for (chromosome, _), weight in zip(evaluated_pop, weights):
        upto += weight
        if pick <= upto:
            return list(chromosome)
    return list(evaluated_pop[-1][0])


def _rank_select(evaluated_pop, rng):
    n = len(evaluated_pop)
    order = sorted(range(n), key=lambda i: evaluated_pop[i][1]["objective"])
    total = n * (n + 1) / 2
    pick = rng.random() * total
    upto = 0
    for rank, index in enumerate(order, start=1):
        upto += n - rank + 1
        if pick <= upto:
            return list(evaluated_pop[index][0])
    return list(evaluated_pop[order[-1]][0])


def _select_parent(evaluated_pop, tournament_size, rng, method):
    if method == "tournament":
        return _tournament_select(evaluated_pop, tournament_size, rng)
    if method == "roulette":
        return _roulette_select(evaluated_pop, rng)
    if method == "rank":
        return _rank_select(evaluated_pop, rng)
    raise ValueError(f"unknown parent selection method: {method!r}")


def _history_entry(generation, evaluated_pop, best_so_far, best_result=None):
    objectives = [result["objective"] for _, result in evaluated_pop]
    costs = [result["cost"] for _, result in evaluated_pop]
    peaks = [result["peak"] for _, result in evaluated_pop]
    entry = {
        "generation": generation,
        "best": min(objectives),
        "mean": sum(objectives) / len(objectives),
        "worst": max(objectives),
        "best_cost": min(costs),
        "mean_cost": sum(costs) / len(costs),
        "best_peak": min(peaks),
        "mean_peak": sum(peaks) / len(peaks),
        "best_so_far": best_so_far,
        "evaluations": evaluator.eval_count(),
    }
    if best_result is not None:
        entry["best_cost_so_far"] = best_result["cost"]
        entry["best_peak_so_far"] = best_result["peak"]
    return entry


def _select_survivors(evaluated_pop, offspring, n_elites, method):
    """Return the next generation for the chosen survivor strategy.

    ``evaluated_pop`` is already sorted by objective.  ``generational`` keeps
    the elites plus the offspring; ``mu_plus_lambda`` pools parents and
    offspring; ``steady_state`` lets each offspring replace the worst
    non-elite only if it is better, so good individuals are never displaced by
    worse ones.
    """
    n_elites = min(n_elites, len(evaluated_pop))
    if method == "generational":
        elites = [(list(chrom), result) for chrom, result in evaluated_pop[:n_elites]]
        return elites + offspring
    if method == "mu_plus_lambda":
        combined = evaluated_pop + offspring
        combined.sort(key=lambda item: item[1]["objective"])
        return [(list(chrom), result) for chrom, result in combined[: len(evaluated_pop)]]
    if method == "steady_state":
        survivors = [(list(chrom), result) for chrom, result in evaluated_pop]
        for child, result in offspring:
            if len(survivors) <= n_elites:
                break
            worst = max(
                range(n_elites, len(survivors)),
                key=lambda index: survivors[index][1]["objective"],
            )
            if result["objective"] < survivors[worst][1]["objective"]:
                survivors[worst] = (list(child), result)
        return survivors
    raise ValueError(f"unknown survivor selection method: {method!r}")


def evolve(seed, budget, record_history, params, polish=None):
    for key in params:
        if key not in _TUNABLES:
            raise ValueError(f"unknown parameter: {key!r}")
    start_time = time.perf_counter()
    rng = random.Random(seed)
    evaluator.reset_eval_count()

    p = {name: param(params, name) for name in _NAMES}
    pop_size, elitism = p["POPULATION_SIZE"], p["ELITISM"]
    max_evals = param(params, "EVALUATION_BUDGET") if budget is None else budget

    if pop_size < 1:
        raise ValueError("POPULATION_SIZE must be at least 1")
    if max_evals < 1:
        raise ValueError("Evaluation budget must be at least 1")
    if p["TOURNAMENT_SIZE"] < 1:
        raise ValueError("TOURNAMENT_SIZE must be at least 1")
    if not 0 <= elitism < pop_size:
        raise ValueError("ELITISM must satisfy 0 <= ELITISM < POPULATION_SIZE")
    if p["SURVIVOR_SELECTION"] not in SURVIVOR_SELECTIONS:
        raise ValueError(f"unknown survivor selection method: {p['SURVIVOR_SELECTION']!r}")

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    best = {"chrom": None, "result": None}
    trace, history = [], []

    def evaluate(chromosome):
        result = evaluator.evaluate(chromosome)
        if best["result"] is None or result["objective"] < best["result"]["objective"]:
            best["chrom"], best["result"] = list(chromosome), result
        if record_history:
            trace.append(
                {
                    "evaluation": evaluator.eval_count(),
                    "best_so_far": best["result"]["objective"],
                }
            )
        return result

    def log(generation, extra=None):
        if record_history:
            entry = _history_entry(
                generation, pop, best["result"]["objective"], best["result"]
            )
            entry.update(extra or {})
            history.append(entry)

    pop = []
    for chromosome in _init_population(pop_size, bounds, rng):
        if evaluator.eval_count() >= max_evals:
            break
        pop.append((chromosome, evaluate(chromosome)))
    if not pop:
        raise ValueError("Initial population evaluation failed")

    initial_best = best["result"]["objective"]
    log(0, polish and {"local_search_evaluations": 0, "local_search_time": 0.0})
    generation = 0

    while evaluator.eval_count() < max_evals:
        pop.sort(key=_objective)
        extra = polish(pop, evaluate, max_evals, bounds) if polish else None
        pop.sort(key=_objective)
        if evaluator.eval_count() >= max_evals:
            generation += 1
            log(generation, extra)
            break

        n_elites = min(elitism, len(pop))
        n_children = pop_size - n_elites
        offspring = []
        while len(offspring) < n_children and evaluator.eval_count() < max_evals:
            parent1 = _select_parent(pop, p["TOURNAMENT_SIZE"], rng, p["PARENT_SELECTION"])
            parent2 = _select_parent(pop, p["TOURNAMENT_SIZE"], rng, p["PARENT_SELECTION"])
            children = crossover_by_method(
                parent1, parent2, p["CROSSOVER_RATE"], rng, method=p["CROSSOVER_METHOD"]
            )
            for child in children:
                if len(offspring) >= n_children or evaluator.eval_count() >= max_evals:
                    break
                child = mutate_by_method(
                    child, bounds, p["MUTATION_RATE"], rng, method=p["MUTATION_METHOD"]
                )
                child = [to_int(gene) for gene in clamp(child, bounds)]
                offspring.append((child, evaluate(child)))

        pop = _select_survivors(pop, offspring, n_elites, p["SURVIVOR_SELECTION"])
        generation += 1
        log(generation, extra)

    out = {
        "best_chromosome": best["chrom"],
        "best_result": best["result"],
        "evaluations_used": evaluator.eval_count(),
        "initial_best_objective": initial_best,
        "execution_time": time.perf_counter() - start_time,
    }
    if record_history:
        out["history"] = history
        out["trace"] = trace
    return out


def run_ga(seed, budget=None, record_history=False, **params):
    """Run the GA. ``params`` override config names, e.g. POPULATION_SIZE=20."""
    return evolve(seed, budget, record_history, params)
