"""Whole-wave conversion with immutable unit identities and SHA256 provenance."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
import ast
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from . import PROTOCOL_VERSION

RAW_FILES = ("Customer_Order.csv", "Picking_Wave.csv", "Storage_Location.csv",
             "Support_Points_Navigation.csv")
HALF_SIZE_MAP = {str(i): str(Decimal(i) / 10)
                 for i in (35, 45, 55, 65, 75, 85, 95, 105, 115, 125)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path, delimiter=",") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        result = []
        for number, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV row {path.name}:{number}")
            result.append({key.strip(): value.strip() for key, value in row.items()})
        return result


def canonical_size(value: str, customer=False) -> str:
    value = value.strip()
    if not value:
        return "<missing>"
    if customer:
        value = HALF_SIZE_MAP.get(value, value)
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"Invalid size: {value!r}")
    return format(number.normalize(), "f")


def split_for_date(value: str) -> str:
    date = datetime.fromisoformat(value)
    if date.year != 2023:
        raise ValueError("This published-data protocol expects dates in 2023.")
    return "train" if date.month <= 6 else "validation" if date.month <= 8 else "test"


@dataclass(frozen=True)
class GridMapping:
    origin_x: int = 66
    origin_y: int = -29
    scale: int = 12
    width: int = 53
    height: int = 126
    depot_label: str = "CC-08"
    depot_x: int = 28
    depot_y: int = 55

    def project(self, x: int, y: int) -> tuple[int, int]:
        return round((x - self.origin_x) / self.scale), round((y - self.origin_y) / self.scale)


@dataclass(frozen=True)
class UnitTask:
    task_id: int
    source_row: int
    wave_number: str
    reference: str
    size: str
    location: str
    level: int
    source_x: int
    source_y: int
    pickup_x: int
    pickup_y: int
    quantity: int
    creation_date: str
    split: str


@dataclass(frozen=True)
class Wave:
    number: str
    creation_date: str
    split: str
    tasks: tuple[UnitTask, ...]


def prepare_dataset(raw: Path, output: Path, scale=12) -> dict:
    raw, output = raw.resolve(), output.resolve()
    if not isinstance(scale, int) or scale <= 0:
        raise ValueError("Grid scale must be a positive integer.")
    hashes = {name: sha256(raw / name) for name in RAW_FILES}
    request = {"version": PROTOCOL_VERSION, "source_sha256": hashes, "scale": scale,
               "half_size_mapping": HALF_SIZE_MAP, "levels": [1, 2],
               "whole_waves_only": True, "require_all_sku_quantities_equal": True,
               "unit_task_policy": "one original row, one unit; never deduplicate"}
    if output.exists():
        manifest = verify_dataset(output)
        if manifest["request"] != request:
            raise ValueError("Existing data use another protocol; choose a new output folder.")
        return manifest
    customers = read_csv(raw / RAW_FILES[0], ";")
    picks = read_csv(raw / RAW_FILES[1], ";")
    locations = read_csv(raw / RAW_FILES[2])
    navigation = read_csv(raw / RAW_FILES[3], ";")
    locs = {}
    for row in locations:
        key = row["originalLocation"]
        if key in locs:
            raise ValueError(f"Nonunique location: {key}")
        locs[key] = tuple(int(row[c]) for c in ("x", "y", "z"))
    nav = {r["labels"]: ast.literal_eval(r["points_specified"]) for r in navigation}
    if len(nav) != len(navigation) or "CC-08" not in nav:
        raise ValueError("Navigation labels must be unique and include CC-08.")
    xy = {(x, y) for x, y, z in locs.values() if z in (1, 2)}
    points = xy | {(int(v[0]), int(v[1])) for v in nav.values()}
    ox, oy = min(x for x, y in points), min(y for x, y in points)
    project = lambda x, y: (round((x-ox)/scale), round((y-oy)/scale))
    projected = {project(x, y) for x, y in xy}
    if len(projected) != len(xy):
        raise ValueError(f"Scale {scale} merges {len(xy)-len(projected)} ground locations; use a finer grid.")
    bounds = [project(x, y) for x, y in points]
    dx, dy = project(*nav["CC-08"][:2])
    grid = GridMapping(ox, oy, scale, max(x for x, y in bounds)+1,
                       max(y for x, y in bounds)+1, "CC-08", dx, dy)
    demand, pick_demand = defaultdict(dict), defaultdict(dict)
    dates, order_splits = defaultdict(set), defaultdict(set)
    for row in customers:
        number = row["waveNumber"]
        date = datetime.strptime(row["creationDate"], "%d/%m/%Y %H:%M").isoformat(timespec="minutes")
        dates[number].add(date)
        order_splits[row["orderNumber"]].add(split_for_date(date))
        q = int(row["quantity (units)"])
        if q < 0:
            raise ValueError("Negative demand requires a separate return protocol.")
        key = (row["Reference"], canonical_size(row["Size (US)"], customer=True))
        demand[number][key] = demand[number].get(key, 0) + q
    if any(len(values) != 1 for values in order_splits.values()):
        raise ValueError("Customer orders cross time splits.")
    waves = defaultdict(list)
    for source_row, row in enumerate(picks, 2):
        if int(row["quantityToPick (units)"]) != 1:
            raise ValueError("Every original pick row must have quantity 1.")
        number = row["waveNumber"]
        key = (row["reference"], canonical_size(row["Size (US)"]))
        pick_demand[number][key] = pick_demand[number].get(key, 0) + 1
        waves[number].append((source_row, row))
    audit, tasks, wave_rows = [], [], []
    counts = {"original_picking_waves": len(waves), "all_locations_mapped": 0,
              "manual_levels_only": 0, "demand_equal": 0, "accepted": 0}
    missing_counts = Counter()
    for number in sorted(waves, key=int):
        entries = waves[number]
        missing = sorted({r["locations"] for _, r in entries if r["locations"] not in locs})
        unsupported = sorted({locs[r["locations"]][2] for _, r in entries
                              if r["locations"] in locs and locs[r["locations"]][2] not in (1, 2)})
        equal = demand.get(number) == pick_demand[number]
        unique_date = len(dates.get(number, ())) == 1
        manual = not missing and not unsupported
        counts["all_locations_mapped"] += int(not missing)
        counts["manual_levels_only"] += int(manual)
        counts["demand_equal"] += int(manual and equal)
        accepted = manual and equal and unique_date
        counts["accepted"] += int(accepted)
        for _, row in entries:
            if row["locations"] not in locs:
                missing_counts[row["locations"]] += 1
        audit.append({"wave_number": number, "n_tasks": len(entries), "accepted": int(accepted),
                      "missing_locations": "|".join(missing),
                      "unsupported_levels": "|".join(map(str, unsupported)),
                      "order_quantity_match": int(equal), "unique_creation_date": int(unique_date)})
        if not accepted:
            continue
        date = next(iter(dates[number]))
        split = split_for_date(date)
        wave_rows.append({"wave_number": number, "creation_date": date, "split": split,
                          "n_tasks": len(entries), "n_locations": len({r["locations"] for _, r in entries})})
        for source_row, row in entries:
            x, y, z = locs[row["locations"]]
            gx, gy = grid.project(x, y)
            tasks.append(asdict(UnitTask(
                source_row-1, source_row, number, row["reference"],
                canonical_size(row["Size (US)"]), row["locations"], z, x, y, gx, gy,
                1, date, split)))
    if not wave_rows:
        raise ValueError("No valid whole waves remain.")
    wave_rows.sort(key=lambda r: (r["creation_date"], int(r["wave_number"])))
    tasks.sort(key=lambda r: (r["creation_date"], int(r["wave_number"]), r["source_row"]))
    summary = {
        "customer_rows": len(customers), "customer_orders": len(order_splits),
        "customer_waves": len(demand), "picking_rows": len(picks),
        "locations": len(locations), "stage_counts": counts,
        "accepted_unit_tasks": len(tasks), "max_tasks_per_wave": max(r["n_tasks"] for r in wave_rows),
        "distinct_manual_ground_locations": len(xy), "distinct_projected_ground_locations": len(projected),
        "missing_location_rows": sum(missing_counts.values()),
        "missing_locations": dict(sorted(missing_counts.items())),
        "cross_split_customer_orders": 0,
        "splits": {s: {"waves": sum(r["split"] == s for r in wave_rows),
                       "tasks": sum(r["n_tasks"] for r in wave_rows if r["split"] == s)}
                   for s in ("train", "validation", "test")},
    }
    manifest = {"request": request, "summary": summary, "grid": asdict(grid),
                "dataset_doi": "10.17632/pf2w725pw3.1", "dataset_license": "CC BY 4.0",
                "scope": "WMS-demand-driven unit transport; abstract obstacle-free grid",
                "assumptions": ["z=1,2 are manual rack levels on the same walking plane",
                                "CC-08 is the selected simulation delivery point",
                                "one AGV carries one unit task; no cart batching or replenishment",
                                "creationDate defines splits, not observed dispatch trajectories",
                                "operators and original collection order are not policy inputs"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".footwear-prepare-", dir=output.parent) as temporary:
        temp = Path(temporary) / "prepared"
        temp.mkdir()
        write_csv(temp / "tasks.csv", tasks)
        write_csv(temp / "waves.csv", wave_rows)
        write_csv(temp / "wave_audit.csv", audit)
        manifest["output_sha256"] = {name: sha256(temp / name)
                                      for name in ("tasks.csv", "waves.csv", "wave_audit.csv")}
        manifest["dataset_id"] = json_hash(manifest)
        write_json(temp / "manifest.json", manifest)
        temp.rename(output)
    return manifest


def verify_dataset(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    identity = dict(manifest)
    expected = identity.pop("dataset_id")
    if json_hash(identity) != expected:
        raise ValueError("Dataset manifest was modified.")
    for name, expected in manifest["output_sha256"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Processed dataset file changed: {name}")
    return manifest


class FootwearDataset:
    def __init__(self, folder: Path):
        self.folder = folder.resolve()
        self.manifest = verify_dataset(self.folder)
        self.identity = self.manifest["dataset_id"]
        self.grid = GridMapping(**self.manifest["grid"])
        groups, seen = defaultdict(list), set()
        numeric = {"task_id", "source_row", "level", "source_x", "source_y",
                   "pickup_x", "pickup_y", "quantity"}
        for row in read_csv(self.folder / "tasks.csv"):
            task = UnitTask(**{k: int(v) if k in numeric else v for k, v in row.items()})
            if task.task_id in seen or task.quantity != 1:
                raise ValueError("Unit task identities must be preserved.")
            seen.add(task.task_id)
            groups[task.wave_number].append(task)
        self.waves = {}
        for row in read_csv(self.folder / "waves.csv"):
            number = row["wave_number"]
            group = tuple(groups[number])
            if len(group) != int(row["n_tasks"]) or not group:
                raise ValueError(f"Broken wave membership: {number}")
            if any(t.split != row["split"] or t.creation_date != row["creation_date"] for t in group):
                raise ValueError(f"Wave metadata mismatch: {number}")
            self.waves[number] = Wave(number, row["creation_date"], row["split"], group)
        if len(self.waves) != self.manifest["summary"]["stage_counts"]["accepted"]:
            raise ValueError("Wave count mismatch.")

    def select(self, split: str, limit: int | None = None, panel_seed=20261208) -> list[Wave]:
        if split not in ("train", "validation", "test"):
            raise ValueError("Select train, validation, or test explicitly.")
        values = [w for w in self.waves.values() if w.split == split]
        if limit is not None:
            if limit < 1 or limit > len(values):
                raise ValueError(f"Requested {limit} waves; {split} has {len(values)}.")
            values.sort(key=lambda w: hashlib.sha256(f"{panel_seed}:{w.number}".encode()).hexdigest())
            values = values[:limit]
        return sorted(values, key=lambda w: (w.creation_date, int(w.number)))


def episode_seed(wave_number: str, replicate: int, base=7000000) -> int:
    if replicate < 0 or base < 0:
        raise ValueError("Replicate and seed base must be nonnegative.")
    return int.from_bytes(hashlib.sha256(f"{base}:{wave_number}:{replicate}".encode()).digest()[:4], "little")
