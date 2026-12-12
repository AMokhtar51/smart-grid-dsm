"""Crossover and mutation operators shared by the GA and the memetic algorithm."""


def _check_bounds(chromosome, bounds):
    if len(chromosome) != len(bounds):
        raise ValueError("Chromosome and bounds must have the same length")
    if any(low > high for low, high in bounds):
        raise ValueError("Invalid bounds")


def clamp(chromosome, bounds):
    _check_bounds(chromosome, bounds)
    return [min(max(int(gene), low), high) for gene, (low, high) in zip(chromosome, bounds)]


def _skip_crossover(parent1, parent2, crossover_rate, rng, min_length):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")
    return rng.random() >= crossover_rate or len(parent1) < min_length


def crossover(parent1, parent2, crossover_rate, rng):
    if _skip_crossover(parent1, parent2, crossover_rate, rng, 2):
        return list(parent1), list(parent2)
    point = rng.randint(1, len(parent1) - 1)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def crossover_two_point(parent1, parent2, crossover_rate, rng):
    if _skip_crossover(parent1, parent2, crossover_rate, rng, 3):
        return list(parent1), list(parent2)
    a, b = sorted(rng.sample(range(1, len(parent1)), 2))
    return (
        parent1[:a] + parent2[a:b] + parent1[b:],
        parent2[:a] + parent1[a:b] + parent2[b:],
    )


def crossover_uniform(parent1, parent2, crossover_rate, rng):
    if _skip_crossover(parent1, parent2, crossover_rate, rng, 0):
        return list(parent1), list(parent2)
    mask = [rng.random() < 0.5 for _ in parent1]
    return (
        [x if keep else y for x, y, keep in zip(parent1, parent2, mask)],
        [y if keep else x for x, y, keep in zip(parent1, parent2, mask)],
    )


def mutate(chromosome, bounds, mutation_rate, rng):
    _check_bounds(chromosome, bounds)
    mutated = list(chromosome)
    for index, (low, high) in enumerate(bounds):
        if rng.random() < mutation_rate:
            mutated[index] = rng.randint(low, high)
    return mutated


def mutate_shift(chromosome, bounds, mutation_rate, rng):
    _check_bounds(chromosome, bounds)
    mutated = list(chromosome)
    for index, (low, high) in enumerate(bounds):
        if rng.random() < mutation_rate:
            mutated[index] = min(max(mutated[index] + rng.choice((-1, 1)), low), high)
    return mutated


def mutate_swap(chromosome, bounds, mutation_rate, rng):
    _check_bounds(chromosome, bounds)
    mutated = list(chromosome)
    if len(mutated) < 2:
        return mutated
    for index in range(len(mutated)):
        if rng.random() < mutation_rate:
            other = rng.randrange(len(mutated))
            mutated[index], mutated[other] = mutated[other], mutated[index]
    return clamp(mutated, bounds)


CROSSOVER_METHODS = {
    "one_point": crossover,
    "two_point": crossover_two_point,
    "uniform": crossover_uniform,
}

MUTATION_METHODS = {
    "random_reset": mutate,
    "shift": mutate_shift,
    "swap": mutate_swap,
}

PARENT_SELECTIONS = ("tournament", "roulette", "rank")
SURVIVOR_SELECTIONS = ("generational", "mu_plus_lambda", "steady_state")


def crossover_by_method(parent1, parent2, crossover_rate, rng, method="one_point"):
    if method not in CROSSOVER_METHODS:
        raise ValueError(f"unknown crossover method: {method!r}")
    return CROSSOVER_METHODS[method](parent1, parent2, crossover_rate, rng)


def mutate_by_method(chromosome, bounds, mutation_rate, rng, method="random_reset"):
    if method not in MUTATION_METHODS:
        raise ValueError(f"unknown mutation method: {method!r}")
    return MUTATION_METHODS[method](chromosome, bounds, mutation_rate, rng)