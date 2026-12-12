"""Memetic algorithm: the GA plus a budgeted hill climber on unpolished individuals."""

import time

from src.optimization import config, evaluator
from src.optimization.ga import evolve, param, to_int
from src.optimization.operators import clamp


def _shift_list(max_shift):
    return [step for k in range(1, max_shift + 1) for step in (-k, k)]


def _appliance_groups():
    groups = {}
    for index, job in enumerate(config.JOBS):
        groups.setdefault(job["appliance"], []).append(index)
    return groups


def group_shift_candidates(chromosome, bounds, groups, shifts):
    """All in-bounds whole-appliance shifts; gaps between chunks are preserved."""
    candidates = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        for step in shifts:
            if all(
                bounds[i][0] <= chromosome[i] + step <= bounds[i][1] for i in indices
            ):
                candidate = list(chromosome)
                for i in indices:
                    candidate[i] += step
                candidates.append(candidate)
    return candidates


def _hill_climb(chromosome, result, evaluate, max_evals, bounds, max_shift, group_shift):
    best, best_result = list(chromosome), result
    shifts = _shift_list(max_shift)
    groups = _appliance_groups()
    improved = True

    def attempt(candidate):
        nonlocal best, best_result, improved
        candidate_result = evaluate(candidate)
        if candidate_result["objective"] < best_result["objective"]:
            best, best_result, improved = candidate, candidate_result, True

    while improved:
        improved = False
        for index, (low, high) in enumerate(bounds):
            for step in shifts:
                if not low <= best[index] + step <= high:
                    continue
                if evaluator.eval_count() >= max_evals:
                    return best, best_result
                candidate = list(best)
                candidate[index] += step
                attempt(candidate)
        if group_shift:
            for candidate in group_shift_candidates(best, bounds, groups, shifts):
                if evaluator.eval_count() >= max_evals:
                    return best, best_result
                attempt(candidate)
    return best, best_result


def local_search(chromosome, budget=None, **params):
    """Public hill-climb helper used by tests and the GUI."""
    max_evals = param(params, "EVALUATION_BUDGET") if budget is None else budget
    bounds = [(job["earliest_start"], job["latest_start"]) for job in config.JOBS]
    start = [to_int(gene) for gene in clamp(chromosome, bounds)]
    if evaluator.eval_count() >= max_evals:
        return start
    best, _ = _hill_climb(
        start,
        evaluator.evaluate(start),
        evaluator.evaluate,
        max_evals,
        bounds,
        param(params, "LOCAL_SEARCH_MAX_SHIFT"),
        param(params, "LOCAL_SEARCH_GROUP_SHIFT"),
    )
    return best


def _make_polisher(params):
    top_k = param(params, "LOCAL_SEARCH_TOP_K")
    max_shift = param(params, "LOCAL_SEARCH_MAX_SHIFT")
    max_ls_evals = param(params, "LOCAL_SEARCH_MAX_EVALS")
    ls_budget_fraction = param(params, "LOCAL_SEARCH_BUDGET_FRACTION")
    group_shift = param(params, "LOCAL_SEARCH_GROUP_SHIFT")
    if top_k < 1:
        raise ValueError("LOCAL_SEARCH_TOP_K must be at least 1")
    if max_shift < 1:
        raise ValueError("LOCAL_SEARCH_MAX_SHIFT must be at least 1")
    if max_ls_evals < 1:
        raise ValueError("LOCAL_SEARCH_MAX_EVALS must be at least 1")
    if not 0.0 < ls_budget_fraction <= 1.0:
        raise ValueError("LOCAL_SEARCH_BUDGET_FRACTION must be in (0, 1]")

    polished = set()
    stats = {"ls_calls": 0, "ls_evaluations": 0, "ls_skips": 0, "ls_time": 0.0}

    def polish(pop, evaluate, max_evals, bounds):
        evals_before = evaluator.eval_count()
        ls_budget_cap = int(max_evals * ls_budget_fraction)
        start_time = time.perf_counter()
        done = 0
        for index, (chromosome, result) in enumerate(pop):
            remaining_ls = ls_budget_cap - stats["ls_evaluations"] - (
                evaluator.eval_count() - evals_before
            )
            if (
                done >= top_k
                or evaluator.eval_count() >= max_evals
                or remaining_ls <= 0
            ):
                break
            if tuple(chromosome) in polished:
                stats["ls_skips"] += 1
                continue
            call_budget = min(
                max_evals,
                evaluator.eval_count() + min(max_ls_evals, remaining_ls),
            )
            new_chrom, new_result = _hill_climb(
                chromosome,
                result,
                evaluate,
                call_budget,
                bounds,
                max_shift,
                group_shift,
            )
            polished.update((tuple(chromosome), tuple(new_chrom)))
            stats["ls_calls"] += 1
            done += 1
            if new_result["objective"] < result["objective"]:
                pop[index] = (new_chrom, new_result)
        evals = evaluator.eval_count() - evals_before
        seconds = time.perf_counter() - start_time
        stats["ls_evaluations"] += evals
        stats["ls_time"] += seconds
        return {"local_search_evaluations": evals, "local_search_time": seconds}

    return polish, stats


def run_memetic(seed, budget=None, record_history=False, **params):
    """Run the MA; local-search evaluations share the global budget."""
    polish, stats = _make_polisher(params)
    return {**evolve(seed, budget, record_history, params, polish), **stats}