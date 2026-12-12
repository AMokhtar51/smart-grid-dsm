"""One optimisation instance: jobs, prices, solar/base load, weights, and GA/MA defaults."""

from src.constraints import SLOTS_PER_DAY, load_appliances, load_pricing

APPLIANCE_ORDER = ["washing_machine", "dishwasher", "ev_charger", "water_heater"]

# Naive user behaviour: interruptible appliances run back-to-back from here.
BASELINE_START = {
    "washing_machine": 18,
    "dishwasher": 20,
    "ev_charger": 16,
    "water_heater": 18,
}

APPLIANCES = {a.name: a for a in load_appliances()}
APPLIANCES = {name: APPLIANCES[name] for name in APPLIANCE_ORDER}


def build_jobs(appliances, baseline_start):
    """Build one start time per job.

    Uninterruptible appliances become one job of ``duration_slots``.
    Interruptible appliances become ``duration_slots`` one-slot chunk jobs.
    ``latest_start`` is ``latest_end - duration_h`` (latest_end is exclusive).
    """
    jobs = []
    for name in APPLIANCE_ORDER:
        appliance = appliances[name]
        base = baseline_start[name]
        if appliance.interruptible:
            for chunk in range(appliance.duration_slots):
                jobs.append(
                    {
                        "id": f"{name}_{chunk}",
                        "appliance": name,
                        "power_kw": appliance.power_kw,
                        "duration_h": 1,
                        "earliest_start": appliance.earliest_start,
                        "latest_start": appliance.latest_end - 1,
                        "baseline_start": base + chunk,
                    }
                )
        else:
            jobs.append(
                {
                    "id": name,
                    "appliance": name,
                    "power_kw": appliance.power_kw,
                    "duration_h": appliance.duration_slots,
                    "earliest_start": appliance.earliest_start,
                    "latest_start": appliance.latest_end - appliance.duration_slots,
                    "baseline_start": base,
                }
            )
    for job in jobs:
        if not job["earliest_start"] <= job["baseline_start"] <= job["latest_start"]:
            raise ValueError(f"invalid baseline start for job {job['id']}")
    return jobs


JOBS = build_jobs(APPLIANCES, BASELINE_START)
N_GENES = len(JOBS)
SEARCH_SPACE_SIZE = 1
for _job in JOBS:
    SEARCH_SPACE_SIZE *= _job["latest_start"] - _job["earliest_start"] + 1

PRICES = load_pricing().price_vector()

SOLAR_BY_HOUR = {
    6: 0.3,
    7: 0.8,
    8: 1.5,
    9: 2.2,
    10: 2.8,
    11: 3.2,
    12: 3.4,
    13: 3.2,
    14: 2.8,
    15: 2.2,
    16: 1.5,
    17: 0.8,
    18: 0.3,
}
SOLAR_KW = [SOLAR_BY_HOUR.get(hour, 0.0) for hour in range(SLOTS_PER_DAY)]
BASE_LOAD_KW = [0.5] * SLOTS_PER_DAY
USE_SOLAR = True
USE_BASE_LOAD = True

# Household power cap; every slot over the cap is a violation.
HOUSEHOLD_LIMIT_KW = 10.0

# objective = W_COST * cost + W_PEAK * peak + W_PENALTY * violations
W_COST = 1.0
W_PEAK = 10.0
W_PENALTY = 1000.0

POPULATION_SIZE = 50
TOURNAMENT_SIZE = 3
ELITISM = 2
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
PARENT_SELECTION = "tournament"
CROSSOVER_METHOD = "one_point"
MUTATION_METHOD = "random_reset"
SURVIVOR_SELECTION = "generational"
EVALUATION_BUDGET = 5000
LOCAL_SEARCH_TOP_K = 2
LOCAL_SEARCH_MAX_SHIFT = 3
LOCAL_SEARCH_GROUP_SHIFT = True
NUM_SEEDS = 30
SEEDS = list(range(NUM_SEEDS))

# Experiment grids.  Keep these here so every runner uses one source of truth.
SWEEP_W_PEAKS = (1, 2, 5, 10)
BENCHMARK_BUDGETS = (100, 250, 500, 1000, 2000, 5000)
DISCUSSION_BUDGETS = (100, 250, 1000)
CONVERGENCE_BUDGET = 2000
MUTATION_RATE_OPTIONS = (0.01, 0.05, 0.1, 0.2, 0.4)


def _validate():
    for label, values in (("SOLAR_KW", SOLAR_KW), ("BASE_LOAD_KW", BASE_LOAD_KW)):
        if len(values) != SLOTS_PER_DAY:
            raise ValueError(f"{label} length must be {SLOTS_PER_DAY}")
        for value in values:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{label} entries must be non-negative numbers")
    if len(PRICES) != SLOTS_PER_DAY:
        raise ValueError("PRICES length must be 24")
    if not (isinstance(HOUSEHOLD_LIMIT_KW, (int, float)) and HOUSEHOLD_LIMIT_KW > 0):
        raise ValueError("HOUSEHOLD_LIMIT_KW must be positive")


_validate()


if __name__ == "__main__":
    print(f"N_GENES = {N_GENES}")
    print(f"SEARCH_SPACE_SIZE = {SEARCH_SPACE_SIZE}")
