"""Constraints, instance shape, and evaluator golden values."""

import json

import pytest

from src.constraints import (
    Appliance,
    PricingTiers,
    SLOTS_PER_DAY,
    load_appliances,
    load_pricing,
    validate_slot,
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
    assert evaluator.net_profile(chromosome, scenario="tou") == pytest.approx(
        EXPECTED_BASELINE_NET
    )
    assert evaluator.baseline_net_profile(scenario="flat") == pytest.approx(
        [max(0.0, load + 0.5 - solar) for load, solar in zip(
            EXPECTED_BASELINE_LOAD, config.SOLAR_KW
        )]
    )


def test_baseline_cost_peak_goldens():
    chromosome = evaluator.baseline_chromosome()
    expected = {"flat": 40.832, "tou": 69.964, "spiky": 84.952}
    for scenario, cost in expected.items():
        result = evaluator.evaluate(chromosome, scenario=scenario)
        assert result["cost"] == pytest.approx(cost)
        assert result["peak"] == pytest.approx(9.869)
        assert result["violations"] == 0
        assert result["feasible"] is True
        assert result["objective"] == pytest.approx(cost + 10.0 * 9.869)


def test_ev_minimum_peak_schedule_golden():
    # WM 08-09, DW 14-15, EV 10-13, WH 05-07.
    chromosome = [8, 14, 10, 11, 12, 13, 5, 6, 7]
    result = evaluator.evaluate(chromosome, scenario="tou")
    assert result["cost"] == pytest.approx(28.2)
    assert result["peak"] == pytest.approx(4.7)
    assert result["objective"] == pytest.approx(75.2)
    assert result["violations"] == 0

    savings = evaluator.savings(chromosome, scenario="tou")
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

    before_after = evaluator.before_after_profiles(chromosome, scenario="tou")
    assert set(before_after) == {"baseline", "optimized"}
    assert before_after["baseline"] == pytest.approx(EXPECTED_BASELINE_NET)
    assert before_after["optimized"][10] == pytest.approx(4.7)


def test_overlap_counts_power_once_and_is_a_violation():
    chromosome = evaluator.baseline_chromosome()
    chromosome[2] = 10  # ev_charger_0
    chromosome[3] = 10  # ev_charger_1
    result = evaluator.evaluate(chromosome, scenario="tou")
    assert result["load_profile"][10] == pytest.approx(7.0)
    assert result["net_import"][10] == pytest.approx(4.7)
    assert result["violations"] == 1
    assert result["feasible"] is False
    assert result["penalty"] == pytest.approx(1000.0)


def test_window_violations_and_non_integer_genes():
    early = evaluator.baseline_chromosome()
    early[0] = 6
    assert evaluator.evaluate(early, scenario="tou")["violations"] == 2

    late = evaluator.baseline_chromosome()
    late[0] = 21
    assert evaluator.evaluate(late, scenario="tou")["violations"] == 1

    fractional = evaluator.baseline_chromosome()
    fractional[0] = 18.5
    result = evaluator.evaluate(fractional, scenario="tou")
    assert result["violations"] == 2
    assert result["load_profile"][18] == pytest.approx(9.0)
    assert evaluator.appliance_runs(fractional)[0]["label"] == ""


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
    with pytest.raises(ValueError):
        evaluator.evaluate(chromosome, scenario="missing")


def test_solar_and_base_load_can_be_disabled():
    chromosome = evaluator.baseline_chromosome()
    net = evaluator.net_profile(chromosome, use_solar=False, use_base_load=False)
    assert net == pytest.approx(evaluator.load_profile(chromosome))


def test_validate_slot():
    assert validate_slot(0) == 0
    assert validate_slot(SLOTS_PER_DAY - 1) == 23
    with pytest.raises(TypeError):
        validate_slot(True)
    with pytest.raises(TypeError):
        validate_slot("4")
    with pytest.raises(ValueError):
        validate_slot(-1)
    with pytest.raises(ValueError):
        validate_slot(SLOTS_PER_DAY)


def test_appliance_schema_validation():
    good = {
        "name": "test",
        "power_kw": 1.5,
        "duration_slots": 2,
        "interruptible": False,
        "earliest_start": 4,
        "latest_end": 10,
        "assumed": True,
        "assumed_fields": ["interruptible"],
        "n_cycles": 3,
    }
    appliance = Appliance.from_dict(good)
    assert appliance.to_dict()["assumed_fields"] == ["interruptible"]
    assert appliance.to_dict()["n_cycles"] == 3

    with pytest.raises(ValueError):
        Appliance.from_dict({key: value for key, value in good.items() if key != "name"})
    with pytest.raises(ValueError):
        Appliance.from_dict({**good, "power_kw": 0})
    with pytest.raises(ValueError):
        Appliance.from_dict({**good, "duration_slots": 7})
    with pytest.raises(ValueError):
        Appliance.from_dict({**good, "earliest_start": 10})
    with pytest.raises(ValueError):
        Appliance.from_dict({**good, "assumed_fields": ["made_up"]})
    with pytest.raises(ValueError):
        Appliance.from_dict({**good, "assumed": 1})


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
    assert appliances[2].assumed is True
    assert appliances[2].assumed_fields == (
        "power_kw",
        "duration_slots",
        "interruptible",
        "earliest_start",
        "latest_end",
    )
    with pytest.raises(FileNotFoundError, match="src.data.collect"):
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

    path = tmp_path / "pricing.json"
    path.write_text(json.dumps(pricing.to_dict()), encoding="utf-8")
    assert PricingTiers.load(path).price_vector() == pricing.price_vector()

    with pytest.raises(ValueError):
        PricingTiers.from_config({"tiers": []})
    with pytest.raises(ValueError):
        PricingTiers.from_config({"slots_per_day": 12, "tiers": pricing.to_dict()["tiers"]})
    with pytest.raises(ValueError):
        PricingTiers.from_config(
            {"tiers": [{"name": "x", "start_hour": 0, "end_hour": 24, "price_per_kwh": -1}]}
        )
    with pytest.raises(ValueError, match="contiguously"):
        PricingTiers.from_config(
            {"tiers": [{"name": "x", "start_hour": 1, "end_hour": 24, "price_per_kwh": 1}]}
        )
    with pytest.raises(ValueError, match="contiguously"):
        PricingTiers.from_config(
            {
                "tiers": [
                    {"name": "a", "start_hour": 0, "end_hour": 8, "price_per_kwh": 1},
                    {"name": "b", "start_hour": 7, "end_hour": 24, "price_per_kwh": 2},
                ]
            }
        )
    with pytest.raises(ValueError, match="coverage"):
        PricingTiers.from_config(
            {"tiers": [{"name": "a", "start_hour": 0, "end_hour": 23, "price_per_kwh": 1}]}
        )
    with pytest.raises(ValueError):
        PricingTiers.from_config([])
