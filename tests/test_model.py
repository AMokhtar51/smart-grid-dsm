"""Constraints, instance shape, and evaluator golden values."""

import importlib
import json

import pytest

import src.constraints as constraints_module
from src.constraints import (
    Appliance,
    PricingTiers,
    SLOTS_PER_DAY,
    Tier,
    load_appliances,
    load_pricing,
)
from src.optimization import config, evaluator

EXPECTED_JOB_IDS = [
    "washing_machine",
    "dishwasher",
    "ev_charger_0",
    "ev_charger_1",
    "ev_charger_2",
    "ev_charger_3",
    "water_heater_0",
    "water_heater_1",
    "water_heater_2",
]
EXPECTED_BOUNDS = [
    (8, 20),
    (12, 21),
    (0, 19),
    (0, 19),
    (0, 19),
    (0, 19),
    (5, 21),
    (5, 21),
    (5, 21),
]
EXPECTED_BASELINE_LOAD = [0.0] * 16 + [
    7.0,
    7.0,
    0.369 + 7.0 + 2.0,
    0.369 + 7.0 + 2.0,
    0.747 + 2.0,
    0.747,
    0.0,
    0.0,
]
EXPECTED_BASELINE_NET = [
    0.5,
    0.5,
    0.5,
    0.5,
    0.5,
    0.5,
    0.2,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    6.0,
    6.7,
    9.569,
    9.869,
    3.247,
    1.247,
    0.5,
    0.5,
]


def test_instance_shape_and_jobs():
    assert config.APPLIANCE_ORDER == [
        "washing_machine",
        "dishwasher",
        "ev_charger",
        "water_heater",
    ]
    assert list(config.APPLIANCES) == config.APPLIANCE_ORDER
    assert config.N_GENES == 9
    assert config.SEARCH_SPACE_SIZE == 102_190_400_000
    assert config.HOUSEHOLD_LIMIT_KW == 10.0
    assert config.W_PEAK == 10.0
    assert [job["id"] for job in config.JOBS] == EXPECTED_JOB_IDS
    assert [
        (job["earliest_start"], job["latest_start"]) for job in config.JOBS
    ] == EXPECTED_BOUNDS
    assert config.BASELINE_START == {
        "washing_machine": 18,
        "dishwasher": 20,
        "ev_charger": 16,
        "water_heater": 18,
    }


def test_baseline_chromosome_and_profiles():
    chromosome = evaluator.baseline_chromosome()
    assert chromosome == [18, 20, 16, 17, 18, 19, 18, 19, 20]
    assert evaluator.load_profile(chromosome) == pytest.approx(
        EXPECTED_BASELINE_LOAD
    )
    assert evaluator.net_profile(chromosome) == pytest.approx(
        EXPECTED_BASELINE_NET
    )
    assert evaluator.before_after_profiles(chromosome)["baseline"] == pytest.approx(
        [max(0.0, load + 0.5 - solar) for load, solar in zip(
            EXPECTED_BASELINE_LOAD, config.SOLAR_KW
        )]
    )


def test_baseline_cost_peak_goldens():
    chromosome = evaluator.baseline_chromosome()
    result = evaluator.evaluate(chromosome)
    assert result["cost"] == pytest.approx(69.964)
    assert result["peak"] == pytest.approx(9.869)
    assert result["violations"] == 0
    assert result["feasible"] is True
    assert result["objective"] == pytest.approx(69.964 + 10.0 * 9.869)


def test_ev_minimum_peak_schedule_golden():
    # WM 08-09, DW 14-15, EV 10-13, WH 05-07.
    chromosome = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    result = evaluator.evaluate(chromosome)
    assert result["cost"] == pytest.approx(28.2)
    assert result["peak"] == pytest.approx(4.7)
    assert result["objective"] == pytest.approx(75.2)
    assert result["violations"] == 0

    savings = evaluator.savings(chromosome)
    assert savings["baseline_cost"] == pytest.approx(69.964)
    assert savings["optimized_cost"] == pytest.approx(28.2)
    assert savings["cost_savings"] == pytest.approx(41.764)
    assert savings["cost_savings_pct"] == pytest.approx(59.6935566863)
    assert savings["baseline_peak"] == pytest.approx(9.869)
    assert savings["optimized_peak"] == pytest.approx(4.7)
    assert savings["peak_savings_pct"] == pytest.approx(52.3761272672)

    runs = evaluator.appliance_runs(chromosome)
    assert [item["label"] for item in runs] == [
        "08-09",
        "14-15",
        "10-13",
        "05-07",
    ]
    assert [item["interruptions"] for item in runs] == [0, 0, 0, 0]

    before_after = evaluator.before_after_profiles(chromosome)
    assert set(before_after) == {"baseline", "optimized"}
    assert before_after["baseline"] == pytest.approx(EXPECTED_BASELINE_NET)
    assert before_after["optimized"][10] == pytest.approx(4.7)


def test_overlap_counts_power_once_and_is_a_violation():
    chromosome = evaluator.baseline_chromosome()
    chromosome[2] = 10  # ev_charger_0
    chromosome[3] = 10  # ev_charger_1
    result = evaluator.evaluate(chromosome)
    assert result["load_profile"][10] == pytest.approx(7.0)
    assert result["net_import"][10] == pytest.approx(4.7)
    assert result["violations"] == 1
    assert result["feasible"] is False
    assert result["penalty"] == pytest.approx(1000.0)


def test_window_violations_and_non_integer_genes():
    early = evaluator.baseline_chromosome()
    early[0] = 6
    assert evaluator.evaluate(early)["violations"] == 2

    late = evaluator.baseline_chromosome()
    late[0] = 21
    assert evaluator.evaluate(late)["violations"] == 1

    fractional = evaluator.baseline_chromosome()
    fractional[0] = 18.5
    result = evaluator.evaluate(fractional)
    assert result["violations"] == 2
    assert result["load_profile"][18] == pytest.approx(9.0)
    assert evaluator.appliance_runs(fractional)[0]["label"] == ""

    # A job pushed past midnight still counts its window violation but must
    # not index outside the 24-slot day.
    overflow = evaluator.baseline_chromosome()
    overflow[0] = 23
    result = evaluator.evaluate(overflow)
    assert result["load_profile"][23] == pytest.approx(0.369)
    assert result["violations"] >= 1


def test_interrupted_runs_are_sorted_for_display():
    chromosome = evaluator.baseline_chromosome()
    chromosome[6] = 8
    chromosome[7] = 9
    chromosome[8] = 14
    runs = evaluator.appliance_runs(chromosome)
    water_heater = runs[3]
    assert water_heater["runs"] == [[8, 10], [14, 15]]
    assert water_heater["label"] == "08-09, 14-14"
    assert water_heater["interruptions"] == 1


def test_evaluator_rejects_bad_inputs():
    chromosome = evaluator.baseline_chromosome()
    with pytest.raises(ValueError):
        evaluator.evaluate(chromosome[:-1])
    with pytest.raises(ValueError):
        evaluator.appliance_loads(chromosome[:-1])
    with pytest.raises(ValueError):
        evaluator.appliance_runs(chromosome[:-1])
    with pytest.raises(ValueError):
        evaluator.evaluate(chromosome, prices=[1.0] * 23)
    with pytest.raises(ValueError):
        evaluator.evaluate(chromosome, prices=[-1.0] * 24)
    with pytest.raises(ValueError):
        evaluator.evaluate(chromosome, prices=["x"] * 24)


def test_solar_and_base_load_can_be_disabled():
    chromosome = evaluator.baseline_chromosome()
    net = evaluator.net_profile(chromosome, use_solar=False, use_base_load=False)
    assert net == pytest.approx(evaluator.load_profile(chromosome))


def test_appliance_schema_validation():
    appliance = Appliance(
        name="test",
        power_kw=1.5,
        duration_slots=2,
        interruptible=False,
        earliest_start=4,
        latest_end=10,
    )
    assert appliance.name == "test"

    with pytest.raises(ValueError):
        Appliance("test", 0, 2, False, 4, 10)
    with pytest.raises(ValueError):
        Appliance("test", 1.5, 7, False, 4, 10)
    with pytest.raises(ValueError):
        Appliance("test", 1.5, 2, False, 10, 10)


def test_load_appliances_rejects_duplicates(tmp_path):
    payload = {
        "slots_per_day": 24,
        "appliances": [
            {
                "name": "same",
                "power_kw": 1.0,
                "duration_slots": 1,
                "interruptible": True,
                "earliest_start": 0,
                "latest_end": 24,
            },
            {
                "name": "same",
                "power_kw": 2.0,
                "duration_slots": 1,
                "interruptible": True,
                "earliest_start": 0,
                "latest_end": 24,
            },
        ],
    }
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate appliance names"):
        load_appliances(path)


def test_shipped_appliances_and_missing_file(tmp_path):
    appliances = load_appliances()
    assert [appliance.name for appliance in appliances] == config.APPLIANCE_ORDER
    assert appliances[0].power_kw == pytest.approx(0.369)
    assert appliances[2].interruptible is True
    with pytest.raises(FileNotFoundError):
        load_appliances(tmp_path / "missing.json")


def test_pricing_tiers_and_validation(tmp_path):
    pricing = load_pricing()
    assert len(pricing.tiers) == 4
    assert pricing.price_at(0) == 0.5
    assert pricing.price_at(5) == 0.5
    assert pricing.price_at(6) == 1.0
    assert pricing.price_at(16) == 1.0
    assert pricing.price_at(17) == 2.0
    assert pricing.price_at(21) == 2.0
    assert pricing.price_at(22) == 1.0
    assert pricing.price_at(23) == 1.0
    assert pricing.price_vector() == pytest.approx(
        [0.5] * 6 + [1.0] * 11 + [2.0] * 5 + [1.0] * 2
    )

    payload = {
        "tiers": [
            {
                "name": t.name,
                "start_hour": t.start_hour,
                "end_hour": t.end_hour,
                "price_per_kwh": t.price_per_kwh,
            }
            for t in pricing.tiers
        ]
    }
    path = tmp_path / "pricing.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_pricing(path).price_vector() == pricing.price_vector()

    with pytest.raises(ValueError):
        PricingTiers([])
    with pytest.raises(ValueError, match="non-negative"):
        PricingTiers([Tier("x", 0, 24, -1.0)])
    with pytest.raises(ValueError, match="0..23"):
        PricingTiers([Tier("x", 1, 24, 1.0)])
    with pytest.raises(ValueError, match="0..23"):
        PricingTiers([Tier("a", 0, 8, 1.0), Tier("b", 7, 24, 2.0)])
    with pytest.raises(ValueError, match="0..23"):
        PricingTiers([Tier("a", 0, 23, 1.0)])


def test_build_jobs_rejects_baseline_outside_the_window():
    baseline = dict(config.BASELINE_START)
    baseline["washing_machine"] = 0
    with pytest.raises(ValueError, match="invalid baseline start"):
        config.build_jobs(config.APPLIANCES, baseline)


def test_config_rejects_wrong_price_vector_length(monkeypatch):
    class FakePricing:
        def price_vector(self):
            return [1.0] * (SLOTS_PER_DAY - 1)

    monkeypatch.setattr(constraints_module, "load_pricing", FakePricing)
    try:
        with pytest.raises(ValueError, match="PRICES length"):
            importlib.reload(config)
    finally:
        # Undo the patch first, then rebuild the real module-level instance.
        monkeypatch.undo()
        importlib.reload(config)


def test_savings_handles_zero_baseline_cost():
    chromosome = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    savings = evaluator.savings(chromosome, prices=[0.0] * SLOTS_PER_DAY)
    assert savings["baseline_cost"] == 0.0
    assert savings["optimized_cost"] == 0.0
    assert savings["cost_savings_pct"] == 0.0
