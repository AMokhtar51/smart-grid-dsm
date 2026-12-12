"""Appliances and time-of-use prices for the 24-slot day."""

import json
from dataclasses import dataclass
from pathlib import Path

SLOTS_PER_DAY = 24
_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Appliance:
    """Represents an appliance in the smart grid."""
    name: str
    power_kw: float
    duration_slots: int
    interruptible: bool
    earliest_start: int
    latest_end: int

    def __post_init__(self):
        if self.power_kw <= 0 or self.duration_slots <= 0:
            raise ValueError(f"{self.name}: power and duration must be positive")
        if not 0 <= self.earliest_start < self.latest_end <= SLOTS_PER_DAY:
            raise ValueError(f"{self.name}: invalid window")
        if self.duration_slots > self.latest_end - self.earliest_start:
            raise ValueError(f"{self.name}: window too short for duration")


def load_appliances(path=None):
    """Loads appliances from a JSON file."""
    path = Path(path) if path else _ROOT / "data/appliances.json"
    with open(path, encoding="utf-8") as handle:
        items = json.load(handle)["appliances"]
    appliances = [
        Appliance(**{key: item[key] for key in Appliance.__dataclass_fields__})
        for item in items
    ]
    names = [a.name for a in appliances]
    if len(set(names)) != len(names):
        raise ValueError("duplicate appliance names")
    return appliances


@dataclass
class Tier:
    """Represents a time-of-use pricing tier."""
    name: str
    start_hour: int
    end_hour: int
    price_per_kwh: float


class PricingTiers:
    """Represents a full 24-hour time-of-use pricing schedule."""
    def __init__(self, tiers):
        self.tiers = tuple(sorted(tiers, key=lambda t: t.start_hour))
        hours = [h for t in self.tiers for h in range(t.start_hour, t.end_hour)]
        if hours != list(range(SLOTS_PER_DAY)):
            raise ValueError("tiers must cover hours 0..23 exactly once")
        if any(t.price_per_kwh < 0 for t in self.tiers):
            raise ValueError("prices must be non-negative")

    def price_vector(self):
        return [t.price_per_kwh for t in self.tiers for _ in range(t.start_hour, t.end_hour)]

    def price_at(self, slot):
        return self.price_vector()[slot]


def load_pricing(path=None):
    path = Path(path) if path else _ROOT / "config/pricing.json"
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)["tiers"]
    return PricingTiers(
        [
            Tier(t["name"], t["start_hour"], t["end_hour"], float(t["price_per_kwh"]))
            for t in raw
        ]
    )
