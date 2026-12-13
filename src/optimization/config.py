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

_loaded = {a.name: a for a in load_appliances()}
APPLIANCES = {name: _loaded[name] for name in APPLIANCE_ORDER}


def build_jobs(appliances, baseline_start):
    """Interruptible appliances become one-slot chunk jobs; others one long job."""
    jobs = []
    for name, base in baseline_start.items():
        appliance = appliances[name]
        if appliance.interruptible:
            parts = [(f"{name}_{c}", 1, base + c) for c in range(appliance.duration_slots)]
        else:
            parts = [(name, appliance.duration_slots, base)]
        for job_id, duration, start in parts:
            job = {
                "id": job_id,
                "appliance": name,
                "power_kw": appliance.power_kw,
                "duration_h": duration,
                "earliest_start": appliance.earliest_start,
                "latest_start": appliance.latest_end - duration,
                "baseline_start": start,
            }
            if not job["earliest_start"] <= start <= job["latest_start"]:
                raise ValueError(f"invalid baseline start for job {job_id}")
            jobs.append(job)
    return jobs


JOBS = build_jobs(APPLIANCES, BASELINE_START)
N_GENES = len(JOBS)
SEARCH_SPACE_SIZE = 1
for _job in JOBS:
    SEARCH_SPACE_SIZE *= _job["latest_start"] - _job["earliest_start"] + 1

PRICES = load_pricing().price_vector()
if len(PRICES) != SLOTS_PER_DAY:
    raise ValueError(f"PRICES length must be {SLOTS_PER_DAY}")

SOLAR_BY_HOUR = {
    6: 0.3, 7: 0.8, 8: 1.5, 9: 2.2, 10: 2.8, 11: 3.2, 12: 3.4,
    13: 3.2, 14: 2.8, 15: 2.2, 16: 1.5, 17: 0.8, 18: 0.3,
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
LOCAL_SEARCH_MAX_EVALS = 70
LOCAL_SEARCH_BUDGET_FRACTION = 0.4
NUM_SEEDS = 30
SEEDS = list(range(NUM_SEEDS))

CONVERGENCE_BUDGET = 2000
