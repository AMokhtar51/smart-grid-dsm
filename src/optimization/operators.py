"""Crossover and mutation operators shared by the GA and the memetic algorithm."""


def clamp(chromosome, bounds):
    if len(chromosome) != len(bounds):
        raise ValueError("Chromosome and bounds must have the same length")
    result = []
    for gene, (low, high) in zip(chromosome, bounds):
        if low > high:
            raise ValueError("Invalid bounds")
        gene = int(gene)
        result.append(min(max(gene, low), high))
    return result


def crossover(parent1, parent2, crossover_rate, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")
    if rng.random() >= crossover_rate or len(parent1) < 2:
        return list(parent1), list(parent2)
    point = rng.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def crossover_two_point(parent1, parent2, crossover_rate, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")
    if rng.random() >= crossover_rate or len(parent1) < 3:
        return list(parent1), list(parent2)
    point1, point2 = sorted(rng.sample(range(1, len(parent1)), 2))
    child1 = parent1[:point1] + parent2[point1:point2] + parent1[point2:]
    child2 = parent2[:point1] + parent1[point1:point2] + parent2[point2:]
    return child1, child2


def crossover_uniform(parent1, parent2, crossover_rate, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")
    if rng.random() >= crossover_rate:
        return list(parent1), list(parent2)
    child1 = []
    child2 = []
    for gene1, gene2 in zip(parent1, parent2):
        if rng.random() < 0.5:
            child1.append(gene1)
            child2.append(gene2)
        else:
            child1.append(gene2)
            child2.append(gene1)
    return child1, child2


def mutate(chromosome, bounds, mutation_rate, rng):
    if len(chromosome) != len(bounds):
        raise ValueError("Chromosome and bounds must have the same length")
    mutated = list(chromosome)
    for index, (low, high) in enumerate(bounds):
        if low > high:
            raise ValueError("Invalid bounds")
        if rng.random() < mutation_rate:
            mutated[index] = rng.randint(low, high)
    return mutated


def mutate_shift(chromosome, bounds, mutation_rate, rng):
    if len(chromosome) != len(bounds):
        raise ValueError("Chromosome and bounds must have the same length")
    mutated = list(chromosome)
    for index, (low, high) in enumerate(bounds):
        if low > high:
            raise ValueError("Invalid bounds")
        if rng.random() < mutation_rate:
            step = rng.choice((-1, 1))
            mutated[index] = min(max(mutated[index] + step, low), high)
    return mutated


def mutate_swap(chromosome, bounds, mutation_rate, rng):
    if len(chromosome) != len(bounds):
        raise ValueError("Chromosome and bounds must have the same length")
    for low, high in bounds:
        if low > high:
            raise ValueError("Invalid bounds")
    mutated = list(chromosome)
    if len(mutated) < 2:
        return mutated
    for index in range(len(mutated)):
        if rng.random() < mutation_rate:
            other = rng.randrange(len(mutated))
            if index != other:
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
    try:
        operator_fn = CROSSOVER_METHODS[method]
    except KeyError:
        raise ValueError(f"unknown crossover method: {method!r}")
    return operator_fn(parent1, parent2, crossover_rate, rng)


def mutate_by_method(chromosome, bounds, mutation_rate, rng, method="random_reset"):
    try:
        operator_fn = MUTATION_METHODS[method]
    except KeyError:
        raise ValueError(f"unknown mutation method: {method!r}")
    return operator_fn(chromosome, bounds, mutation_rate, rng)
