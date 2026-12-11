"""Genetic algorithm: start-time chromosome, elitism and configurable operators."""

import operator
import random

from src.optimization import config, evaluator
from src.optimization.operators import clamp, crossover_by_method, mutate_by_method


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


def _history_entry(generation, evaluated_pop, best_so_far):
    objectives = [result["objective"] for _, result in evaluated_pop]
    return {
        "generation": generation,
        "best": min(objectives),
        "mean": sum(objectives) / len(objectives),
        "worst": max(objectives),
        "best_so_far": best_so_far,
        "evaluations": evaluator.eval_count(),
    }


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
    scenario = _param(params, "OPTIMIZE_SCENARIO")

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

    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    initial_pop = _init_population(pop_size, bounds, rng)
    evaluated_pop = []
    best_chrom = None
    best_result = None
    trace = []

    for chromosome in initial_pop:
        if evaluator.eval_count() >= max_evals:
            break
        result = evaluator.evaluate(chromosome, scenario=scenario)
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
        history.append(_history_entry(generation, evaluated_pop, initial_best))

    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])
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
                if record_history:
                    trace.append(
                        {
                            "evaluation": evaluator.eval_count(),
                            "best_so_far": best_result["objective"],
                        }
                    )

        if survivor_selection == "generational":
            next_pop = elites + offspring
        else:
            combined = evaluated_pop + offspring
            combined.sort(key=lambda item: item[1]["objective"])
            next_pop = [(list(chrom), result) for chrom, result in combined[:pop_size]]
        evaluated_pop = next_pop
        generation += 1
        if record_history:
            history.append(
                _history_entry(generation, evaluated_pop, best_result["objective"])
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
