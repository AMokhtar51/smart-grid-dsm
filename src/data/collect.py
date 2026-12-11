"""Derive REFIT appliance profiles and write data/appliances.json.

Downloads the cleaned REFIT House CSV from Zenodo 5063428 if needed, detects
ON-cycles, and derives power, duration and a first-pass interruptibility flag
for the schedulable appliances.  The shipped instance keeps hand-set values
for the EV charger and water heater and hand-set interruptibility flags; those
fields are preserved when this script is rerun.

Usage:
    python -m src.data.collect [--house 2]
"""

import argparse
import csv
import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_FILE = REPO_ROOT / "data" / "appliances.json"

COLUMNS = {
    1: "fridge_freezer",
    2: "washing_machine",
    3: "dishwasher",
    4: "television_site",
    5: "microwave",
    6: "toaster",
    7: "hifi",
    8: "kettle",
    9: "overhead_fan",
}
SCHEDULABLE = {"washing_machine", "dishwasher"}
WINDOWS = {
    "washing_machine": (8, 22),
    "dishwasher": (12, 23),
    "ev_charger": (0, 20),
    "water_heater": (5, 22),
}
HAND_SET = {
    "ev_charger": {
        "power_kw": 7.0,
        "duration_slots": 4,
        "interruptible": True,
        "earliest_start": 0,
        "latest_end": 20,
        "assumed": True,
        "assumed_fields": [
            "power_kw",
            "duration_slots",
            "interruptible",
            "earliest_start",
            "latest_end",
        ],
    },
    "water_heater": {
        "power_kw": 2.0,
        "duration_slots": 3,
        "interruptible": True,
        "earliest_start": 5,
        "latest_end": 22,
        "assumed": True,
        "assumed_fields": [
            "power_kw",
            "duration_slots",
            "interruptible",
            "earliest_start",
            "latest_end",
        ],
    },
}
ON_THRESHOLD_W = 20.0
MIN_EVENT_MINUTES = 10
MIN_PEAK_W = 50.0
GAP_TOLERANCE_MINUTES = 5
INTERRUPTIBLE_GAP_FRACTION = 0.3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house", type=int, default=2)
    args = parser.parse_args(argv)
    raw = RAW_DIR / f"CLEAN_House{args.house}.csv"
    if not raw.exists():
        _download(args.house, raw)
    derived = _derive(raw)
    merged = _merge_hand_set(derived)
    _write(merged, args.house)
    print(f"wrote {OUT_FILE}")


def _download(house, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://zenodo.org/records/5063428/files/"
        f"CLEAN_House{house}.csv?download=1"
    )
    print(f"downloading {url} -> {dest}")
    temporary = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(temporary, "wb") as handle:
        total = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            total += len(chunk)
            print(f"\r{total / 1e6:.0f} MB", end="", flush=True)
    print()
    temporary.replace(dest)


def _derive(raw):
    series = _to_minutes(raw)
    profiles = {}
    for alias, minutes in series.items():
        events = _events(minutes)
        if events:
            profiles[alias] = _profile(alias, events)
    return profiles


def _merge_hand_set(derived):
    existing = {}
    if OUT_FILE.exists():
        payload = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        existing = {item["name"]: item for item in payload["appliances"]}
    merged = {}
    for name in WINDOWS:
        if name in existing and existing[name].get("assumed"):
            merged[name] = existing[name]
            continue
        if name in derived:
            entry = derived[name]
        elif name in HAND_SET:
            entry = dict(HAND_SET[name])
        else:
            continue
        if name in existing:
            entry["interruptible"] = existing[name].get(
                "interruptible", entry["interruptible"]
            )
            entry["assumed"] = existing[name].get("assumed", False)
            entry["assumed_fields"] = existing[name].get(
                "assumed_fields", ["interruptible"]
            )
        merged[name] = entry
    return merged


def _to_minutes(raw):
    tracked = {index: name for index, name in COLUMNS.items() if name in SCHEDULABLE}
    series = {name: [] for name in tracked.values()}
    buffers = {name: [0.0, 0] for name in tracked.values()}
    base = None
    current = None
    with open(raw, "r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                minute = int(float(row[1])) // 60
            except ValueError:
                continue
            if current is None:
                current = base = minute
            elif minute != current:
                if minute < current:
                    continue
                _flush(buffers, series, current, base)
                current = minute
            for index, name in tracked.items():
                try:
                    watts = float(row[2 + index])
                except (ValueError, IndexError):
                    continue
                if 0.0 <= watts <= 4000.0:
                    buffers[name][0] += watts
                    buffers[name][1] += 1
    if current is not None:
        _flush(buffers, series, current, base)
    return series


def _flush(buffers, series, minute, base):
    index = minute - base
    for name, (total, count) in buffers.items():
        mean = total / count if count else 0.0
        values = series[name]
        while len(values) < index:
            values.append(0.0)
        values.append(mean)
        buffers[name][0] = 0.0
        buffers[name][1] = 0


def _events(minutes):
    events = []
    current, gap = [], 0
    for watts in minutes:
        if watts >= ON_THRESHOLD_W:
            if current and gap:
                current.extend([0.0] * gap)
            current.append(watts)
            gap = 0
        elif current:
            gap += 1
            if gap > GAP_TOLERANCE_MINUTES:
                _close(events, current)
                current, gap = [], 0
    _close(events, current)
    return events


def _close(events, current):
    if len(current) >= MIN_EVENT_MINUTES and max(current, default=0.0) >= MIN_PEAK_W:
        events.append(current)


def _profile(alias, events):
    cycle_means = sorted(sum(event) / len(event) for event in events)
    lengths = sorted(len(event) for event in events)
    with_gaps = sum(1 for event in events if 0.0 in event)
    earliest, latest = WINDOWS[alias]
    return {
        "name": alias,
        "power_kw": round(cycle_means[len(cycle_means) // 2] / 1000.0, 3),
        "duration_slots": max(1, round(lengths[len(lengths) // 2] / 60.0)),
        "interruptible": with_gaps / len(events) >= INTERRUPTIBLE_GAP_FRACTION,
        "earliest_start": earliest,
        "latest_end": latest,
        "assumed": False,
        "assumed_fields": ["interruptible"],
        "n_cycles": len(events),
    }


def _write(profiles, house):
    entries = [profiles[name] for name in WINDOWS if name in profiles]
    payload = {
        "slots_per_day": 24,
        "source": (
            "REFIT Electrical Load Measurements (cleaned), Zenodo 5063428, "
            f"House {house}, CC BY 4.0"
        ),
        "appliances": entries,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
