# Solver-side configuration: objective weights and GA parameters.
#
# The evaluator reports objective = W_COST * cost + W_PEAK * peak_kw
# + W_PENALTY * violations. With the defaults below one kWh-equivalent of cost
# and one kW of peak carry the same weight, while a single constraint
# violation costs 1000, i.e. it dominates any plausible cost/peak term.

W_COST = 1.0
W_PEAK = 1.0
W_PENALTY = 1000.0

POPULATION_SIZE = 50
TOURNAMENT_SIZE = 3
ELITISM = 2
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1

# Operator choices. Defaults reproduce the original GA exactly.
PARENT_SELECTION = "tournament"   # tournament | roulette | rank
CROSSOVER_METHOD = "one_point"    # one_point | two_point | uniform
MUTATION_METHOD = "random_reset"  # random_reset | shift | swap
SURVIVOR_SELECTION = "generational"  # generational | mu_plus_lambda

# Price scenario that the GA/MA optimise. Default preserves the original ToU run.
OPTIMIZE_SCENARIO = "tou"  # flat | tou | spiky
EVALUATION_BUDGET = 5000
LOCAL_SEARCH_MAX_SHIFT = 3
# How many of the best individuals the memetic algorithm polishes per generation.
LOCAL_SEARCH_TOP_K = 2
NUM_SEEDS = 30
