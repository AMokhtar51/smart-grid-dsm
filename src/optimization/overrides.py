"""Small in-memory override helper for experiments and the GUI.

Nothing here writes to disk.  Job changes mutate ``config.JOBS`` in place and
everything is restored in ``finally``.
"""

from contextlib import contextmanager
from dataclasses import replace
import math

from src.optimization import config

_ALLOWED_APPLIANCE_FIELDS = {
    "power_kw",
    "duration_slots",
    "interruptible",
    "earliest_start",
    "latest_end",
}


def _baseline_objective():
    from src.optimization import evaluator

    return evaluator.evaluate(evaluator.baseline_chromosome())["objective"]


def _adjust_baseline():
    for name, appliance in config.APPLIANCES.items():
        latest_start = appliance.latest_end - appliance.duration_slots
        if not appliance.earliest_start <= config.BASELINE_START[name] <= latest_start:
            config.BASELINE_START[name] = appliance.earliest_start


def _safe_penalty_weight():
    """Return at least default W_PENALTY, scaled above max possible feasible objective."""
    max_energy = sum(
        a.power_kw * a.duration_slots for a in config.APPLIANCES.values()
    ) + sum(config.BASE_LOAD_KW)
    max_peak = sum(a.power_kw for a in config.APPLIANCES.values()) + max(
        config.BASE_LOAD_KW
    )
    if config.HOUSEHOLD_LIMIT_KW is not None:
        max_peak = min(max_peak, config.HOUSEHOLD_LIMIT_KW)
    max_feasible_obj = config.W_COST * max_energy * max(config.PRICES) + config.W_PEAK * max_peak
    return max(1000.0, math.ceil(max_feasible_obj) + 100.0)


def _refresh_derived():
    config.N_GENES = len(config.JOBS)
    size = 1
    for job in config.JOBS:
        size *= job["latest_start"] - job["earliest_start"] + 1
    config.SEARCH_SPACE_SIZE = size


@contextmanager
def overrides(w_peak=None, windows=None, appliance_params=None):
    """Temporarily override instance weights, windows or appliance fields.

    ``windows`` maps an appliance name to ``(earliest_start, latest_end)``.
    ``appliance_params`` maps an appliance name to a dict of allowed fields.
    Changing duration or interruptibility rebuilds the jobs through the same
    job builder used by ``config``.
    """
    old_jobs = [dict(job) for job in config.JOBS]
    old_appliances = dict(config.APPLIANCES)
    old_baseline = dict(config.BASELINE_START)
    old_n_genes = config.N_GENES
    old_search_space = config.SEARCH_SPACE_SIZE
    old_w_peak = config.W_PEAK
    old_w_penalty = config.W_PENALTY
    try:
        rebuild = False
        for name, fields in (appliance_params or {}).items():
            if name not in config.APPLIANCES:
                raise ValueError(f"unknown appliance: {name!r}")
            unknown = set(fields) - _ALLOWED_APPLIANCE_FIELDS
            if unknown:
                raise ValueError(f"{name}: unknown appliance fields {sorted(unknown)}")
            old = config.APPLIANCES[name]
            new = replace(old, **fields)
            if (
                new.duration_slots != old.duration_slots
                or new.interruptible != old.interruptible
            ):
                rebuild = True
            config.APPLIANCES[name] = new
        for name, (earliest_start, latest_end) in (windows or {}).items():
            if name not in config.APPLIANCES:
                raise ValueError(f"unknown appliance: {name!r}")
            config.APPLIANCES[name] = replace(
                config.APPLIANCES[name],
                earliest_start=earliest_start,
                latest_end=latest_end,
            )
        _adjust_baseline()
        new_jobs = config.build_jobs(config.APPLIANCES, config.BASELINE_START)
        if rebuild:
            config.JOBS[:] = new_jobs
        else:
            for job, replacement in zip(config.JOBS, new_jobs):
                job.clear()
                job.update(replacement)
        _refresh_derived()

        if w_peak is not None:
            new_w_peak = float(w_peak)
            if new_w_peak != old_w_peak:
                before = _baseline_objective()
                config.W_PEAK = new_w_peak
                after = _baseline_objective()
                if abs(after - before) < 1e-9:
                    raise ValueError(
                        "W_PEAK override did not change the baseline objective"
                    )
            config.W_PEAK = new_w_peak
        config.W_PENALTY = max(old_w_penalty, _safe_penalty_weight())
        yield
    finally:
        config.JOBS[:] = old_jobs
        config.APPLIANCES.clear()
        config.APPLIANCES.update(old_appliances)
        config.BASELINE_START.clear()
        config.BASELINE_START.update(old_baseline)
        config.N_GENES = old_n_genes
        config.SEARCH_SPACE_SIZE = old_search_space
        config.W_PEAK = old_w_peak
        config.W_PENALTY = old_w_penalty
