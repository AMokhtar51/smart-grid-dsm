"""Genetic algorithm: start-time chromosome, elitism and configurable operators."""

import operator
import random

from src.optimization import config, evaluator
from src.optimization.operators import (
    SURVIVOR_SELECTIONS,
    clamp,
    crossover_by_method,
    mutate_by_method,
)


def _to_int(value):
    if isinstance(value, bool):
        raise TypeError("Gene value cannot be a boolean")
    return operator.index(value)


def _param(params, name):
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


def run_ga(seed, budget=None, record_history=False, **params):
    """Run the GA and return the best chromosome plus optional history.

    ``params`` may override any of the solver defaults in ``config`` (for
    example ``pop_size=20`` or ``parent_selection="rank"``).  Both algorithms
    build the same initial population for a given seed.
    """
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

    if pop_size < 1:
        raise ValueError("POPULATION_SIZE must be at least 1")
    if max_evals < 1:
        raise ValueError("Evaluation budget must be at least 1")
    if tournament_size < 1:
        raise ValueError("TOURNAMENT_SIZE must be at least 1")
    if not 0 <= elitism < pop_size:
        raise ValueError("ELITISM must satisfy 0 <= ELITISM < POPULATION_SIZE")
    if survivor_selection not in SURVIVOR_SELECTIONS:
        raise ValueError(f"unknown survivor selection method: {survivor_selection!r}")

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    initial_pop = _init_population(pop_size, bounds, rng)
    evaluated_pop = []
    best_chrom = None
    best_result = None
    trace = []

    for chromosome in initial_pop:
        if evaluator.eval_count() >= max_evals:
            break
        result = evaluator.evaluate(chromosome)
        evaluated_pop.append((chromosome, result))
        if best_result is None or result["objective"] < best_result["objective"]:
            best_chrom = list(chromosome)
            best_result = result
        if record_history:
            trace.append(
                {
                    "evaluation": evaluator.eval_count(),
                    "best_so_far": best_result["objective"],
                }
            )

    if not evaluated_pop or best_chrom is None:
        raise ValueError("Initial population evaluation failed")
    initial_best = best_result["objective"]

    history = []
    generation = 0
    if record_history:
        history.append(
            _history_entry(generation, evaluated_pop, initial_best, best_result)
        )

    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])
        n_elites = min(elitism, len(evaluated_pop))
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
                result = evaluator.evaluate(child)
                offspring.append((child, result))
                if result["objective"] < best_result["objective"]:
                    best_chrom = list(child)
                    best_result = result
                if record_history:
                    trace.append(
                        {
                            "evaluation": evaluator.eval_count(),
                            "best_so_far": best_result["objective"],
                        }
                    )

        evaluated_pop = _select_survivors(
            evaluated_pop, offspring, n_elites, survivor_selection
        )
        generation += 1
        if record_history:
            history.append(
                _history_entry(
                    generation,
                    evaluated_pop,
                    best_result["objective"],
                    best_result,
                )
            )

    out = {
        "best_chromosome": list(best_chrom),
        "best_result": best_result,
        "evaluations_used": evaluator.eval_count(),
        "initial_best_objective": initial_best,
    }
    if record_history:
        out["history"] = history
        out["trace"] = trace
    return out
