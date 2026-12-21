"""Export cleaned WMS tables and independently audit the algorithm's task input.

Run from any directory. Raw sources, model weights, runtime code and existing
experiment records are preserved. No training or evaluation is started.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from footwear_experiments.dataset import (
    FootwearDataset, canonical_size, read_csv, sha256, write_csv, write_json,
)


def clean_and_check():
    raw, processed, output = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/cleaned"
    dataset = FootwearDataset(processed)
    manifest = dataset.manifest
    before = {name: sha256(processed / name) for name in
              ("tasks.csv", "waves.csv", "wave_audit.csv", "manifest.json")}
    raw_hashes = {name: sha256(raw / name) for name in manifest["request"]["source_sha256"]}
    assert raw_hashes == manifest["request"]["source_sha256"], "Raw source changed"
    customers = read_csv(raw / "Customer_Order.csv", ";")
    picks = read_csv(raw / "Picking_Wave.csv", ";")
    locations = read_csv(raw / "Storage_Location.csv")
    locs = {r["originalLocation"]: tuple(int(r[c]) for c in ("x", "y", "z")) for r in locations}
    assert len(locs) == len(locations)
    customer_demand, picking_demand = defaultdict(Counter), defaultdict(Counter)
    dates, groups = defaultdict(set), defaultdict(list)
    for r in customers:
        number = r["waveNumber"]
        quantity = int(r["quantity (units)"])
        assert quantity >= 0
        customer_demand[number][(r["Reference"], canonical_size(r["Size (US)"], True))] += quantity
        dates[number].add(datetime.strptime(r["creationDate"], "%d/%m/%Y %H:%M").isoformat(timespec="minutes"))
    for source_row, r in enumerate(picks, 2):
        assert int(r["quantityToPick (units)"]) == 1
        number = r["waveNumber"]
        groups[number].append((source_row, r))
        picking_demand[number][(r["reference"], canonical_size(r["Size (US)"]))] += 1

    mapped, manual, equal, accepted = set(), set(), set(), set()
    exclusions, missing_rows = [], 0
    for number, entries in groups.items():
        missing = sorted({r["locations"] for _, r in entries if r["locations"] not in locs})
        levels = sorted({locs[r["locations"]][2] for _, r in entries
                         if r["locations"] in locs and locs[r["locations"]][2] not in (1, 2)})
        missing_count = sum(r["locations"] not in locs for _, r in entries)
        missing_rows += missing_count
        same = (number in customer_demand and
                dict(customer_demand[number]) == dict(picking_demand[number]))
        unique_date = len(dates[number]) == 1
        if not missing:
            mapped.add(number)
            if not levels:
                manual.add(number)
                if same:
                    equal.add(number)
                    if unique_date:
                        accepted.add(number)
        if number not in accepted:
            reason = ("missing_location_coordinates" if missing else
                      "outside_manual_levels" if levels else
                      "order_pick_demand_mismatch" if not same else "ambiguous_wave_date")
            exclusions.append({"wave_number": number, "removed_pick_rows": len(entries),
                               "first_exclusion_reason": reason, "missing_coordinate_rows": missing_count,
                               "missing_locations": "|".join(missing),
                               "unsupported_levels": "|".join(map(str, levels)),
                               "order_quantity_match": int(same), "unique_creation_date": int(unique_date)})
    assert accepted == set(dataset.waves), "Algorithm input disagrees with the source filter"
    tasks = {t.source_row: t for w in dataset.waves.values() for t in w.tasks}
    expected_rows = {i for number in accepted for i, _ in groups[number]}
    assert set(tasks) == expected_rows
    assert len(tasks) == sum(len(w.tasks) for w in dataset.waves.values())
    assert len({t.task_id for t in tasks.values()}) == len(tasks)
    cleaned_picks = []
    for source_row, r in enumerate(picks, 2):
        if r["waveNumber"] not in accepted:
            continue
        t = tasks[source_row]
        x, y, z = locs[r["locations"]]
        gx, gy = dataset.grid.project(x, y)
        assert (t.task_id, t.wave_number, t.reference, t.size, t.location, t.quantity) == (
            source_row - 1, r["waveNumber"], r["reference"], canonical_size(r["Size (US)"]), r["locations"], 1)
        assert (t.source_x, t.source_y, t.level, t.pickup_x, t.pickup_y) == (x, y, z, gx, gy)
        assert z in (1, 2) and 0 <= gx < dataset.grid.width and 0 <= gy < dataset.grid.height
        assert dates[t.wave_number] == {t.creation_date}
        cleaned_picks.append({**r, "source_row": source_row, "task_id": t.task_id,
                              "source_x": x, "source_y": y, "level": z,
                              "pickup_x": gx, "pickup_y": gy})
    cleaned_customers = [{**r, "source_row": i} for i, r in enumerate(customers, 2)
                         if r["waveNumber"] in accepted]
    assert sum(int(r["quantity (units)"]) for r in cleaned_customers) == len(cleaned_picks)
    assert max(len(w.tasks) for w in dataset.waves.values()) <= 80

    stages = [{"stage": name, "waves": len(numbers),
               "pick_rows": sum(len(groups[n]) for n in numbers)} for name, numbers in (
        ("original_picking_waves", set(groups)), ("all_locations_mapped", mapped),
        ("manual_levels_only", manual), ("demand_equal", equal), ("accepted", accepted))]

    # Check recorded experiment inputs, without changing logs or restarting it.
    experiment = ROOT / "results/five_seed_archive"
    run_audit = None
    if (experiment / "protocol.json").exists():
        protocol = json.loads((experiment / "protocol.json").read_text())
        assert protocol["dataset_id"] == dataset.identity


        panel = {(p["wave_number"], p["replicate"]): p for p in protocol["panel"]}
        assert set(n for n, _ in panel) == {w.number for w in dataset.select("test")}
        completed, hashes = 0, {}
        for log in sorted(experiment.glob("raw/chord_mappo/seed_*.jsonl")):
            hashes[str(log.relative_to(ROOT))] = sha256(log)
            seen = set()
            for line in log.read_text().splitlines():
                record = json.loads(line)
                key = (record["wave_number"], record["replicate"])
                assert key in panel and key not in seen
                seen.add(key)
                wave = dataset.waves[key[0]]
                assert record["dataset_id"] == dataset.identity
                assert record["episode_seed"] == panel[key]["episode_seed"]
                assert record["input_units"] == len(wave.tasks)
                assert record["completed_units"] + record["unserved_units"] == len(wave.tasks)
                assert set(record["task_completion_steps"]) == {str(t.task_id) for t in wave.tasks}
                assert key[0] in mapped
                completed += 1
        run_audit = {"dataset_matches_clean_tasks": True, "runtime_source_hashes_rechecked": False,
                     "completed_episodes_checked": completed, "missing_coordinate_episodes": 0,
                     "log_sha256": hashes, "formal_experiment_restarted": False}

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "Customer_Order.csv", cleaned_customers)
    write_csv(output / "Picking_Wave.csv", cleaned_picks)
    write_csv(output / "excluded_waves.csv", sorted(exclusions, key=lambda r: int(r["wave_number"])))
    assert all(sha256(processed / name) == digest for name, digest in before.items())
    assert all(sha256(raw / name) == digest for name, digest in raw_hashes.items())
    report = {
        "cleaning_protocol": "whole-wave-coordinate-manual-demand-filter-v1",
        "dataset_id": dataset.identity, "algorithm_input": "data/processed",
        "source_sha256": raw_hashes, "stages": stages,
        "missing_coordinate_pick_rows_in_raw": missing_rows,
        "waves_removed_for_missing_coordinates": len(groups) - len(mapped),
        "pick_rows_removed_with_those_whole_waves": sum(len(groups[n]) for n in set(groups)-mapped),
        "customer_only_waves_not_in_pick_table": len(set(customer_demand)-set(groups)),
        "cleaned_customer_rows": len(cleaned_customers), "cleaned_pick_rows": len(cleaned_picks),
        "cleaned_customer_demand_units": sum(int(r["quantity (units)"]) for r in cleaned_customers),
        "cleaned_missing_coordinate_rows": 0, "all_accepted_waves_complete": True,
        "all_source_task_identities_preserved": True, "order_pick_quantities_match_per_sku_per_wave": True,
        "unsupported_levels_in_cleaned_data": 0, "out_of_grid_tasks": 0,
        "max_tasks_per_wave": max(len(w.tasks) for w in dataset.waves.values()), "model_task_capacity": 80,
        "splits": manifest["summary"]["splits"],
        "large_size_codes": {"policy": "retain unchanged; categorical metadata, not a numeric policy feature",
                             "retained_pick_rows": sum(float(t.size) >= 200 for t in tasks.values())},
        "raw_files_unchanged": True, "algorithm_input_sha256_unchanged": before,
        "output_sha256": {name: sha256(output / name) for name in
                          ("Customer_Order.csv", "Picking_Wave.csv", "excluded_waves.csv")},
        "existing_experiment_audit": run_audit,
        "research_scope": "Recorded WMS demand and locations drive simulated AGV-picker allocation.",
        "not_observed_in_dataset": ["AGV trajectories", "joint allocation ground truth", "service durations",
                                    "failures and repairs", "AGV-picking fleet configuration"],
        "dataset_doi": "10.17632/pf2w725pw3.1", "license": "CC BY 4.0",
    }
    write_json(output / "cleaning_report.json", report)
    # Re-read exported files, rather than validating only in-memory objects.
    saved_picks = read_csv(output / "Picking_Wave.csv")
    saved_customers = read_csv(output / "Customer_Order.csv")
    assert len(saved_picks) == len(cleaned_picks) and len(saved_customers) == len(cleaned_customers)
    assert {int(r["source_row"]) for r in saved_picks} == expected_rows
    assert all(r["locations"] in locs and all(r[k] != "" for k in
               ("source_x", "source_y", "pickup_x", "pickup_y")) for r in saved_picks)
    assert sum(int(r["quantity (units)"]) for r in saved_customers) == len(saved_picks)
    print(json.dumps({k: report[k] for k in ("stages", "cleaned_customer_rows", "cleaned_pick_rows",
          "cleaned_missing_coordinate_rows", "waves_removed_for_missing_coordinates",
          "pick_rows_removed_with_those_whole_waves", "existing_experiment_audit")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    clean_and_check()
