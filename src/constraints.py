"""Appliance and pricing constraints for the 24-slot DSM instance.

This module is the single source of truth for the day grid, the appliance
schema, and the dynamic time-of-use pricing tiers.  The optimisation code
imports everything from here.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

SLOTS_PER_DAY = 24
APPLIANCES_FILE = "data/appliances.json"
PRICING_CONFIG = "config/pricing.json"
_REPO_ROOT = Path(__file__).resolve().parents[1]


def validate_slot(slot):
    """Validate one hourly slot index in ``0 .. SLOTS_PER_DAY - 1``."""
    if not isinstance(slot, int) or isinstance(slot, bool):
        raise TypeError(f"slot must be an int, got {slot!r}")
    if not 0 <= slot < SLOTS_PER_DAY:
        raise ValueError(f"slot {slot} out of range 0..{SLOTS_PER_DAY - 1}")
    return slot


def _require_number(value, field):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{field} must be a number, got {value!r}")


def _require_int(value, field):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field} must be an int, got {value!r}")


@dataclass(frozen=True)
class Appliance:
    """One shiftable appliance.

    ``duration_slots`` is the total number of hourly slots the appliance must
    run.  An uninterruptible appliance is one contiguous job; an interruptible
    appliance is split into one-slot chunk jobs by the job builder.
    """

    name: str
    power_kw: float
    duration_slots: int
    interruptible: bool = False
    earliest_start: int = 0
    latest_end: int = SLOTS_PER_DAY
    assumed: bool = False
    assumed_fields: tuple = ()
    n_cycles: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        _require_number(self.power_kw, "power_kw")
        if self.power_kw <= 0:
            raise ValueError(f"{self.name}: power_kw must be positive")
        _require_int(self.duration_slots, "duration_slots")
        if self.duration_slots <= 0:
            raise ValueError(f"{self.name}: duration_slots must be positive")
        _require_int(self.earliest_start, "earliest_start")
        _require_int(self.latest_end, "latest_end")
        if not 0 <= self.earliest_start < self.latest_end <= SLOTS_PER_DAY:
            raise ValueError(
                f"{self.name}: need 0 <= earliest_start < latest_end <= "
                f"{SLOTS_PER_DAY}, got {self.earliest_start}..{self.latest_end}"
            )
        if self.duration_slots > self.latest_end - self.earliest_start:
            raise ValueError(
                f"{self.name}: window {self.earliest_start}..{self.latest_end} "
                f"too short for duration_slots={self.duration_slots}"
            )
        if not isinstance(self.interruptible, bool):
            raise ValueError(f"{self.name}: interruptible must be a bool")
        if not isinstance(self.assumed, bool):
            raise ValueError(f"{self.name}: assumed must be a bool")
        known_fields = {
            "power_kw",
            "duration_slots",
            "interruptible",
            "earliest_start",
            "latest_end",
        }
        object.__setattr__(self, "assumed_fields", tuple(self.assumed_fields))
        unknown = set(self.assumed_fields) - known_fields
        if unknown:
            raise ValueError(f"{self.name}: unknown assumed fields {sorted(unknown)}")
        if self.n_cycles is not None:
            _require_int(self.n_cycles, "n_cycles")
            if self.n_cycles < 0:
                raise ValueError(f"{self.name}: n_cycles must be non-negative")

    @classmethod
    def from_dict(cls, data):
        required = {
            "name",
            "power_kw",
            "duration_slots",
            "interruptible",
            "earliest_start",
            "latest_end",
        }
        missing = required - set(data)
        if missing:
            raise ValueError(f"missing appliance fields: {sorted(missing)}")
        return cls(
            name=data["name"],
            power_kw=data["power_kw"],
            duration_slots=data["duration_slots"],
            interruptible=data["interruptible"],
            earliest_start=data["earliest_start"],
            latest_end=data["latest_end"],
            assumed=data.get("assumed", False),
            assumed_fields=tuple(data.get("assumed_fields", ())),
            n_cycles=data.get("n_cycles"),
        )

    def to_dict(self):
        out = asdict(self)
        out["assumed_fields"] = list(self.assumed_fields)
        if out["n_cycles"] is None:
            del out["n_cycles"]
        return out


def _default_path(filename):
    return _REPO_ROOT / filename


def load_appliances(path=None):
    """Load appliance profiles and reject duplicate appliance names."""
    path = Path(path) if path is not None else _default_path(APPLIANCES_FILE)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} not found - generate it with: python -m src.data.collect"
        )
    if payload.get("slots_per_day", SLOTS_PER_DAY) != SLOTS_PER_DAY:
        raise ValueError(f"appliances file slots_per_day != {SLOTS_PER_DAY}")
    appliances = [Appliance.from_dict(item) for item in payload["appliances"]]
    names = [appliance.name for appliance in appliances]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate appliance names: {duplicates}")
    return appliances


@dataclass(frozen=True)
class Tier:
    name: str
    start_hour: int
    end_hour: int
    price_per_kwh: float


@dataclass(frozen=True)
class PricingTiers:
    tiers: tuple

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict) or "tiers" not in config:
            raise ValueError("pricing config must be a dict with a 'tiers' list")
        if config.get("slots_per_day", SLOTS_PER_DAY) != SLOTS_PER_DAY:
            raise ValueError(f"slots_per_day must be {SLOTS_PER_DAY}")
        tiers = []
        for raw in config["tiers"]:
            tier = Tier(
                name=_require_str(raw, "name"),
                start_hour=_require_int_value(raw, "start_hour"),
                end_hour=_require_int_value(raw, "end_hour"),
                price_per_kwh=_require_price(raw),
            )
            if not 0 <= tier.start_hour < tier.end_hour <= SLOTS_PER_DAY:
                raise ValueError(
                    f"tier {tier.name}: need 0 <= start_hour < end_hour <= "
                    f"{SLOTS_PER_DAY}"
                )
            tiers.append(tier)
        tiers.sort(key=lambda tier: tier.start_hour)
        cursor = 0
        for tier in tiers:
            if tier.start_hour != cursor:
                raise ValueError(
                    f"tiers must tile 0..{SLOTS_PER_DAY} contiguously; "
                    f"gap or overlap at hour {cursor}"
                )
            cursor = tier.end_hour
        if cursor != SLOTS_PER_DAY:
            raise ValueError(
                f"tiers must cover 0..{SLOTS_PER_DAY}; coverage ends at {cursor}"
            )
        return cls(tiers=tuple(tiers))

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path is not None else _default_path(PRICING_CONFIG)
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_config(json.load(handle))

    def price_at(self, slot):
        validate_slot(slot)
        for tier in self.tiers:
            if tier.start_hour <= slot < tier.end_hour:
                return tier.price_per_kwh
        raise ValueError(f"no tier covers slot {slot}")

    def price_vector(self):
        return [self.price_at(slot) for slot in range(SLOTS_PER_DAY)]

    def to_dict(self):
        return {
            "slots_per_day": SLOTS_PER_DAY,
            "tiers": [vars(tier) for tier in self.tiers],
        }


def load_pricing(path=None):
    return PricingTiers.load(path)


def _require_str(data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"tier {data!r}: {key} must be a non-empty string")
    return value


def _require_int_value(data, key):
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"tier {data!r}: {key} must be an int")
    return value


def _require_price(data):
    value = data.get("price_per_kwh")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"tier {data!r}: price_per_kwh must be a number")
    if value < 0:
        raise ValueError(f"tier {data!r}: price_per_kwh must be non-negative")
    return float(value)
