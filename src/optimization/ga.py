import operator
import random

from src.optimization import config, evaluator
from src.optimization.operators import (
    clamp,
    crossover_by_method,
    mutate_by_method,
)


def _to_int(value):
    if isinstance(value, bool):
        raise TypeError("Gene value cannot be a boolean")
    return operator.index(value)


def _init_population(pop_size, bounds, rng):
    """Initialize a random population of chromosomes."""
    population = []
    for _ in range(pop_size):
        chrom = [rng.randint(low, high) for low, high in bounds]
        population.append(chrom)
    return population


def _tournament_select(evaluated_pop, tournament_size, rng):
    k = min(tournament_size, len(evaluated_pop))
    competitors = rng.sample(evaluated_pop, k)
    winner, _ = min(competitors, key=lambda item: item[1]["objective"])
    return list(winner)


def _roulette_select(evaluated_pop, rng):
    """Fitness-proportional selection for minimisation (lower is better)."""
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
    """Rank-based selection: best individual gets weight n, worst gets 1."""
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


def _history_entry(generation, evaluated_pop):
    """Summarise the current population for one generation."""
    objectives = [result["objective"] for _, result in evaluated_pop]
    return {
        "generation": generation,
        "best": min(objectives),
        "mean": sum(objectives) / len(objectives),
        "worst": max(objectives),
        "evaluations": evaluator.eval_count(),
    }


def run_ga(seed: int, budget: int | None = None, record_history: bool = False) -> dict:
    """Run the Genetic Algorithm for a given seed and evaluation budget.

    When ``record_history`` is true, the returned dict also contains a
    ``history`` list with one summary row per generation. The default keeps
    the historical return shape (no history key).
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

    # Seed and evaluate initial population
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

    history = []
    generation = 0
    if record_history:
        history.append(_history_entry(generation, evaluated_pop))

    # Evolve generations until budget is exhausted
    while evaluator.eval_count() < max_evals:
        evaluated_pop.sort(key=lambda item: item[1]["objective"])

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
            history.append(_history_entry(generation, evaluated_pop))

    out = {
        "best_chromosome": list(best_chrom),
        "best_result": best_result,
        "evaluations_used": evaluator.eval_count(),
    }
    if record_history:
        out["history"] = history
    return out
