import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.optimization import config, evaluator
from src.optimization.ga import run_ga
from src.optimization.memetic import run_memetic
from src.simulations import simulate


# --- P1: per-generation history -------------------------------------------


def test_ga_history_is_opt_in_and_well_formed():
    plain = run_ga(42, budget=200)
    assert set(plain.keys()) == {
        "best_chromosome",
        "best_result",
        "evaluations_used",
    }

    out = run_ga(42, budget=200, record_history=True)
    assert "history" in out
    history = out["history"]
    assert len(history) >= 2
    assert [row["generation"] for row in history] == list(range(len(history)))
    for row in history:
        assert row["best"] <= row["mean"] <= row["worst"]
        assert row["evaluations"] >= 1
    evaluations = [row["evaluations"] for row in history]
    assert evaluations == sorted(evaluations)
    assert history[0]["generation"] == 0
    assert history[-1]["best"] == pytest.approx(out["best_result"]["objective"])


def test_memetic_history_records_local_search_cost():
    out = run_memetic(42, budget=300, record_history=True)
    history = out["history"]
    assert len(history) >= 2
    for row in history:
        assert "local_search_evaluations" in row
        assert "local_search_time" in row
        assert row["local_search_evaluations"] >= 0
        assert row["local_search_time"] >= 0.0
    assert sum(row["local_search_evaluations"] for row in history) <= out[
        "evaluations_used"
    ]


def test_history_plots_are_written(tmp_path):
    ga_out = run_ga(7, budget=100, record_history=True)
    ma_out = run_memetic(7, budget=100, record_history=True)

    ga_path = simulate.plot_history(
        ga_out["history"], algorithm="GA", scenario="tou", out=tmp_path / "ga.png"
    )
    ma_path = simulate.plot_history(
        ma_out["history"], algorithm="MA", scenario="tou", out=tmp_path / "ma.png"
    )
    cmp_path = simulate.plot_history_comparison(
        ga_out["history"],
        ma_out["history"],
        scenario="tou",
        out=tmp_path / "compare.png",
    )
    for path in (ga_path, ma_path, cmp_path):
        assert path.exists()
        assert path.stat().st_size > 0


def test_history_plots_reject_empty_history(tmp_path):
    with pytest.raises(ValueError):
        simulate.plot_history([], out=tmp_path / "x.png")
    with pytest.raises(ValueError):
        simulate.plot_history_comparison([], [], out=tmp_path / "y.png")


# --- P6: configurable local-search top-K -----------------------------------


def test_local_search_top_k_is_configurable(monkeypatch):
    assert config.LOCAL_SEARCH_TOP_K == 2
    monkeypatch.setattr(config, "LOCAL_SEARCH_TOP_K", 1)
    out = run_memetic(3, budget=100)
    assert out["evaluations_used"] <= 100
