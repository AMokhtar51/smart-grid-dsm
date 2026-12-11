"""Schedule evaluator for the DSM instance.

A chromosome is a flat list of start slots, one per job in ``config.JOBS``.
The evaluator never sorts or reorders the chromosome; chunk slots are sorted
only by :func:`appliance_runs`, which is a display helper.
"""

from src.optimization import config

_EVAL_COUNT = 0


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def baseline_chromosome():
    """Naive user schedule: one start per job, back-to-back for chunks."""
    return [job["baseline_start"] for job in config.JOBS]


def appliance_loads(chromosome):
    """Per-appliance load (kW) per slot; an appliance counts at most once per slot.

    Two chunks of the same appliance in one slot are an invalid schedule.  They
    are still reported here as one appliance-slot contribution so that the
    invalid chromosome cannot pretend to draw twice its rating.
    """
    n = config.SLOTS_PER_DAY
    loads = {name: [0.0] * n for name in config.APPLIANCES}
    occupied = {name: set() for name in config.APPLIANCES}
    if len(chromosome) != config.N_GENES:
        raise ValueError(f"chromosome length {len(chromosome)} != {config.N_GENES}")
    for index, start in enumerate(chromosome):
        job = config.JOBS[index]
        if not _is_int(start):
            continue
        for offset in range(job["duration_h"]):
            slot = start + offset
            if not 0 <= slot < n:
                continue
            if slot in occupied[job["appliance"]]:
                continue
            occupied[job["appliance"]].add(slot)
            loads[job["appliance"]][slot] += job["power_kw"]
    return loads


def load_profile(chromosome):
    per_appliance = appliance_loads(chromosome)
    return [
        sum(per_appliance[name][slot] for name in per_appliance)
        for slot in range(config.SLOTS_PER_DAY)
    ]


def _violations(chromosome):
    if len(chromosome) != config.N_GENES:
        raise ValueError(f"chromosome length {len(chromosome)} != {config.N_GENES}")
    n = config.SLOTS_PER_DAY
    violations = 0
    for index, start in enumerate(chromosome):
        job = config.JOBS[index]
        if not _is_int(start):
            violations += job["duration_h"]
            continue
        if start < job["earliest_start"]:
            violations += job["earliest_start"] - start
        end = start + job["duration_h"]
        latest_finish = job["latest_start"] + job["duration_h"]
        if end > latest_finish:
            violations += end - latest_finish
    by_appliance = {}
    for index, start in enumerate(chromosome):
        if not _is_int(start):
            continue
        job = config.JOBS[index]
        by_appliance.setdefault(job["appliance"], []).append(
            (start, job["duration_h"])
        )
    for chunks in by_appliance.values():
        if len(chunks) < 2:
            continue
        coverage = [0] * n
        for start, duration in chunks:
            for offset in range(duration):
                slot = start + offset
                if 0 <= slot < n:
                    coverage[slot] += 1
        for slot in range(n):
            if coverage[slot] > 1:
                violations += coverage[slot] - 1
    return violations


def evaluate(
    chromosome,
    prices=None,
    scenario=None,
    use_solar=None,
    use_base_load=None,
):
    """Score one schedule; lower objective is better.

    Power drawn by two chunks of the same appliance in the same slot is counted
    once and the overlap is additionally penalised as a constraint violation.
    """
    global _EVAL_COUNT
    if len(chromosome) != config.N_GENES:
        raise ValueError(f"chromosome length {len(chromosome)} != {config.N_GENES}")
    if prices is None:
        if scenario is not None:
            if scenario not in config.PRICE_SCENARIOS:
                raise ValueError(f"unknown price scenario: {scenario!r}")
            prices = config.PRICE_SCENARIOS[scenario]
        else:
            prices = config.PRICES
    prices = list(prices)
    if len(prices) != config.SLOTS_PER_DAY:
        raise ValueError(f"prices length must be {config.SLOTS_PER_DAY}")
    if any(
        not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0
        for price in prices
    ):
        raise ValueError("prices must be non-negative numbers")

    if use_solar is None:
        use_solar = config.USE_SOLAR
    if use_base_load is None:
        use_base_load = config.USE_BASE_LOAD

    n = config.SLOTS_PER_DAY
    load = load_profile(chromosome)
    base = list(config.BASE_LOAD_KW) if use_base_load else [0.0] * n
    solar = list(config.SOLAR_KW) if use_solar else [0.0] * n
    net = [max(0.0, load[slot] + base[slot] - solar[slot]) for slot in range(n)]

    violations = _violations(chromosome)
    cap = config.HOUSEHOLD_LIMIT_KW
    if cap is not None:
        violations += sum(1 for value in net if value > cap + 1e-9)

    cost = sum(net[slot] * prices[slot] for slot in range(n))
    peak = max(net) if n else 0.0
    penalty = config.W_PENALTY * violations
    objective = config.W_COST * cost + config.W_PEAK * peak + penalty
    _EVAL_COUNT += 1

    return {
        "feasible": violations == 0,
        "violations": violations,
        "cost": cost,
        "peak": peak,
        "penalty": penalty,
        "objective": objective,
        "components": {
            "cost": cost,
            "peak": peak,
            "violations": violations,
            "penalty": penalty,
        },
        "net_import": net,
        "load_profile": load,
    }


def net_profile(chromosome, scenario=None, use_solar=None, use_base_load=None):
    return evaluate(
        chromosome,
        scenario=scenario,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )["net_import"]


def baseline_net_profile(scenario=None, use_solar=None, use_base_load=None):
    return net_profile(
        baseline_chromosome(),
        scenario=scenario,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )


def savings(chromosome, scenario=None, use_solar=None, use_base_load=None):
    baseline = evaluate(
        baseline_chromosome(),
        scenario=scenario,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )
    optimized = evaluate(
        chromosome,
        scenario=scenario,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )
    base_cost = baseline["cost"]
    opt_cost = optimized["cost"]
    base_peak = baseline["peak"]
    opt_peak = optimized["peak"]
    return {
        "baseline_cost": base_cost,
        "optimized_cost": opt_cost,
        "cost_savings": base_cost - opt_cost,
        "cost_savings_pct": (base_cost - opt_cost) / base_cost * 100.0
        if base_cost
        else 0.0,
        "baseline_peak": base_peak,
        "optimized_peak": opt_peak,
        "peak_savings_pct": (base_peak - opt_peak) / base_peak * 100.0
        if base_peak
        else 0.0,
    }


def before_after_profiles(
    chromosome, scenario=None, use_solar=None, use_base_load=None
):
    return {
        "baseline": baseline_net_profile(
            scenario=scenario, use_solar=use_solar, use_base_load=use_base_load
        ),
        "optimized": net_profile(
            chromosome,
            scenario=scenario,
            use_solar=use_solar,
            use_base_load=use_base_load,
        ),
    }


def appliance_runs(chromosome):
    """Sorted runs per appliance for display only.

    Returns one dict per appliance with ``runs`` as ``[start, end_exclusive)``
    pairs, ``interruptions`` (= runs - 1) and a compact label such as
    ``"02-03, 11-12"``.
    """
    if len(chromosome) != config.N_GENES:
        raise ValueError(f"chromosome length {len(chromosome)} != {config.N_GENES}")
    slots = {name: set() for name in config.APPLIANCES}
    for index, start in enumerate(chromosome):
        if not _is_int(start):
            continue
        job = config.JOBS[index]
        for offset in range(job["duration_h"]):
            slot = start + offset
            if 0 <= slot < config.SLOTS_PER_DAY:
                slots[job["appliance"]].add(slot)
    out = []
    for name in config.APPLIANCES:
        ordered = sorted(slots[name])
        runs = []
        for slot in ordered:
            if runs and slot == runs[-1][1]:
                runs[-1][1] = slot + 1
            else:
                runs.append([slot, slot + 1])
        label = ", ".join(f"{start:02d}-{end - 1:02d}" for start, end in runs)
        out.append(
            {
                "appliance": name,
                "runs": runs,
                "label": label,
                "interruptions": max(0, len(runs) - 1),
            }
        )
    return out


def reset_eval_count():
    global _EVAL_COUNT
    _EVAL_COUNT = 0


def eval_count():
    return _EVAL_COUNT
