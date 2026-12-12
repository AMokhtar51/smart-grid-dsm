"""Schedule evaluator: scores a list of start slots, one per job in config.JOBS."""

from src.optimization import config

_EVAL_COUNT = 0


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_length(chromosome):
    if len(chromosome) != config.N_GENES:
        raise ValueError(f"chromosome length {len(chromosome)} != {config.N_GENES}")


def baseline_chromosome():
    return [job["baseline_start"] for job in config.JOBS]


def _place(chromosome):
    _check_length(chromosome)
    n = config.SLOTS_PER_DAY
    loads = {name: [0.0] * n for name in config.APPLIANCES}
    violations = 0
    for job, start in zip(config.JOBS, chromosome):
        if not _is_int(start):
            violations += job["duration_h"]
            continue
        violations += max(0, job["earliest_start"] - start)
        violations += max(0, start - job["latest_start"])
        row = loads[job["appliance"]]
        for slot in range(start, start + job["duration_h"]):
            if not 0 <= slot < n:
                continue
            if row[slot] > 0:
                violations += 1
            else:
                row[slot] = job["power_kw"]
    return loads, violations


def appliance_loads(chromosome):
    return _place(chromosome)[0]


def load_profile(chromosome):
    return [sum(slot) for slot in zip(*appliance_loads(chromosome).values())]


def _score(chromosome, prices=None, use_solar=None, use_base_load=None):
    n = config.SLOTS_PER_DAY
    if prices is None:
        prices = config.PRICES
    else:
        prices = list(prices)
        if len(prices) != n:
            raise ValueError(f"prices length must be {n}")
        if any(
            not isinstance(p, (int, float)) or isinstance(p, bool) or p < 0
            for p in prices
        ):
            raise ValueError("prices must be non-negative numbers")
    use_solar = config.USE_SOLAR if use_solar is None else use_solar
    use_base_load = config.USE_BASE_LOAD if use_base_load is None else use_base_load

    per_appliance, violations = _place(chromosome)
    load = [sum(slot) for slot in zip(*per_appliance.values())]
    base = config.BASE_LOAD_KW if use_base_load else [0.0] * n
    solar = config.SOLAR_KW if use_solar else [0.0] * n
    net = [max(0.0, load[s] + base[s] - solar[s]) for s in range(n)]

    cap = config.HOUSEHOLD_LIMIT_KW
    if cap is not None:
        violations += sum(1 for value in net if value > cap + 1e-9)

    cost = sum(net[s] * prices[s] for s in range(n))
    peak = max(net)
    penalty = config.W_PENALTY * violations
    return {
        "feasible": violations == 0,
        "violations": violations,
        "cost": cost,
        "peak": peak,
        "penalty": penalty,
        "objective": config.W_COST * cost + config.W_PEAK * peak + penalty,
        "net_import": net,
        "load_profile": load,
    }


def evaluate(chromosome, prices=None, use_solar=None, use_base_load=None):
    """Score one schedule (lower objective is better) and count the evaluation."""
    global _EVAL_COUNT
    result = _score(chromosome, prices, use_solar, use_base_load)
    _EVAL_COUNT += 1
    return result


def net_profile(chromosome, *, prices=None, use_solar=None, use_base_load=None):
    return _score(
        chromosome, prices=prices, use_solar=use_solar, use_base_load=use_base_load
    )["net_import"]


def before_after_profiles(
    chromosome, *, prices=None, use_solar=None, use_base_load=None
):
    return {
        "baseline": net_profile(
            baseline_chromosome(),
            prices=prices,
            use_solar=use_solar,
            use_base_load=use_base_load,
        ),
        "optimized": net_profile(
            chromosome,
            prices=prices,
            use_solar=use_solar,
            use_base_load=use_base_load,
        ),
    }


def _saved_pct(before, after):
    return (before - after) / before * 100.0 if before else 0.0


def savings(chromosome, *, prices=None, use_solar=None, use_base_load=None):
    base = _score(
        baseline_chromosome(),
        prices=prices,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )
    opt = _score(
        chromosome,
        prices=prices,
        use_solar=use_solar,
        use_base_load=use_base_load,
    )
    return {
        "baseline_cost": base["cost"],
        "optimized_cost": opt["cost"],
        "cost_savings": base["cost"] - opt["cost"],
        "cost_savings_pct": _saved_pct(base["cost"], opt["cost"]),
        "baseline_peak": base["peak"],
        "optimized_peak": opt["peak"],
        "peak_savings_pct": _saved_pct(base["peak"], opt["peak"]),
    }


def appliance_runs(chromosome):
    """Display helper: contiguous runs per appliance as [start, end_exclusive)."""
    out = []
    for name, row in appliance_loads(chromosome).items():
        runs = []
        for slot, load in enumerate(row):
            if load <= 0:
                continue
            if runs and runs[-1][1] == slot:
                runs[-1][1] = slot + 1
            else:
                runs.append([slot, slot + 1])
        label = ", ".join(f"{a:02d}-{b - 1:02d}" for a, b in runs)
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