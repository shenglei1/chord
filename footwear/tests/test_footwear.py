from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from footwear_experiments.dataset import (
    FootwearDataset, GridMapping, UnitTask, Wave, canonical_size, episode_seed,
    prepare_dataset, sha256)
from footwear_experiments.environment import ExperimentSettings, FootwearWaveEnv
from footwear_experiments.evaluation import read_log, output_lock, summarise, METRICS
from footwear_experiments.training import FootwearVectorEnv
from open_hyper_warehouse.config import EnvConfig

ROOT = Path(__file__).resolve().parents[1]


class TestFootwearData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = FootwearDataset(ROOT/"data/processed")

    def test_reproduces_real_source_counts_and_splits(self):
        m = prepare_dataset(ROOT/"data/raw", ROOT/"data/processed")
        self.assertEqual(m["summary"]["stage_counts"], {
            "original_picking_waves": 9707, "all_locations_mapped": 7323,
            "manual_levels_only": 7322, "demand_equal": 5661, "accepted": 5661})
        self.assertEqual(m["summary"]["accepted_unit_tasks"], 130690)
        self.assertEqual(m["summary"]["splits"], {
            "train": {"waves": 3275, "tasks": 75117},
            "validation": {"waves": 1258, "tasks": 29118},
            "test": {"waves": 1128, "tasks": 26455}})
        for name, expected in m["request"]["source_sha256"].items():
            self.assertEqual(sha256(ROOT/"data/raw"/name), expected)

    def test_identical_rows_are_distinct_unit_tasks(self):
        wave = self.dataset.waves["33399"]
        self.assertEqual(len(wave.tasks), 24)
        self.assertEqual(len({t.task_id for t in wave.tasks}), 24)
        quantities = {}
        for t in wave.tasks:
            quantities[t.location] = quantities.get(t.location, 0)+t.quantity
            self.assertEqual(t.source_row, t.task_id+1)
        self.assertEqual(sorted(quantities.values()), [10, 14])

    def test_sizes_are_mapped_selectively(self):
        self.assertEqual(canonical_size("105", customer=True), "10.5")
        self.assertEqual(canonical_size("85", customer=True), "8.5")
        self.assertEqual(canonical_size("215", customer=True), "215")
        self.assertEqual(canonical_size("215.0"), "215")
        self.assertEqual(canonical_size(""), "<missing>")

    def test_coordinate_projection_does_not_merge_ground_locations(self):
        m = self.dataset.manifest["summary"]
        self.assertEqual(m["distinct_manual_ground_locations"], 846)
        self.assertEqual(m["distinct_projected_ground_locations"], 846)
        self.assertEqual(self.dataset.grid.project(403, 631), (28, 55))
        self.assertEqual((self.dataset.grid.width, self.dataset.grid.height), (53, 126))

    def test_panels_are_deterministic_whole_waves(self):
        a = self.dataset.select("test", 10, 11)
        b = self.dataset.select("test", 10, 11)
        self.assertEqual([w.number for w in a], [w.number for w in b])
        self.assertTrue(all(w.split == "test" and w.tasks for w in a))
        self.assertEqual(episode_seed(a[0].number, 0), episode_seed(b[0].number, 0))
        self.assertNotEqual(episode_seed(a[0].number, 0), episode_seed(a[0].number, 1))
        with self.assertRaises(ValueError):
            self.dataset.select("test", 1129)

    def test_every_retained_task_fits_the_shared_environment(self):
        tasks = [t for w in self.dataset.waves.values() for t in w.tasks]
        self.assertEqual(len(tasks), 130690)
        self.assertEqual(max(len(w.tasks) for w in self.dataset.waves.values()), 30)
        self.assertTrue(all(0 <= t.pickup_x < 53 and 0 <= t.pickup_y < 126
                            and t.level in (1, 2) and t.quantity == 1 for t in tasks))

    def test_training_sampler_never_uses_validation_or_test(self):
        base = EnvConfig(max_agvs=24, max_pickers=12, max_tasks=80)
        vector = FootwearVectorEnv(base, self.dataset, ExperimentSettings(), 2)
        for offset in (1, 100, 999):
            vector.reset_all([offset, offset+1])
            self.assertTrue(all(e.wave.split == "train" for e in vector.envs))
            self.assertTrue(all(len(e.wave.tasks) <= 30 for e in vector.envs))


class TestFootwearEnvironment(unittest.TestCase):
    def setUp(self):
        self.grid = GridMapping()
        self.base = EnvConfig(max_agvs=24, max_pickers=12, max_tasks=80)
        self.settings = ExperimentSettings(horizon=8, agvs=2, pickers=2,
                                           initial_jitter=0, service_delay_min=0, service_delay_max=0)
        self.tasks = tuple(UnitTask(i, i+1, "1", "SKU", "9", "LOC", 1, 415, 631,
                                   29, 55, 1, "2023-01-05T07:42", "train") for i in (1, 2))
        self.wave = Wave("1", "2023-01-05T07:42", "train", self.tasks)

    def make(self, wave=None, settings=None):
        env = FootwearWaveEnv(self.base, self.grid, settings or self.settings, wave or self.wave)
        obs = env.reset(7)
        return env, obs

    def test_identical_initial_states_and_original_feature_shapes(self):
        a, x = self.make()
        b, y = self.make()
        self.assertEqual(a.initial_state_hash, b.initial_state_hash)
        self.assertEqual(x["agent_features"].shape, (36, 12))
        self.assertEqual(x["task_features"].shape, (80, 10))
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
        self.assertEqual(a.cfg.order_arrival_rate, 0)
        self.assertEqual(a.cfg.agent_leave_probability, 0)

    def test_two_identical_units_finish_without_dedup_or_off_by_one(self):
        env, obs = self.make()
        actions = np.zeros(36, dtype=np.int64)
        actions[0] = actions[24] = 1
        actions[1] = actions[25] = 2
        _, _, done, _ = env.step(actions)
        self.assertFalse(done)
        _, _, done, info = env.step(np.zeros(36, dtype=np.int64))
        self.assertTrue(done)
        result = env.result()
        self.assertEqual(result["completed_units"], 2)
        self.assertEqual(result["task_completion_steps"], {"1": 2, "2": 2})
        self.assertEqual(result["makespan_steps"], 2)
        self.assertEqual(result["mean_completed_flow_steps"], 2)
        self.assertEqual(result["travel_grid_steps"], 6)
        self.assertEqual(info["throughput_per_100_steps"], 100)
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(36, dtype=np.int64))

    def test_partial_commitment_can_be_completed_later(self):
        env, obs = self.make(replace(self.wave, tasks=self.tasks[:1]))
        actions = np.zeros(36, dtype=np.int64)
        actions[0] = 1
        obs, _, done, _ = env.step(actions)
        self.assertFalse(done)
        self.assertEqual(env.tasks[0].agv_slot, 0)
        self.assertEqual(env.tasks[0].picker_slot, -1)
        self.assertFalse(obs["action_mask"][1, 1])
        self.assertTrue(obs["action_mask"][24, 1])
        actions[:] = 0
        actions[24] = 1
        env.step(actions)
        env.step(np.zeros(36, dtype=np.int64))
        self.assertEqual(env.result()["completed_units"], 1)
        self.assertGreater(env.result()["partial_commitment_steps"], 0)

    def test_unfinished_tasks_are_censored_not_expired(self):
        env, obs = self.make(settings=replace(self.settings, horizon=3))
        for _ in range(3):
            _, _, _, info = env.step(np.zeros(36, dtype=np.int64))
        r = env.result()
        self.assertEqual(r["completion_fraction"], 0)
        self.assertIsNone(r["makespan_steps"])
        self.assertIsNone(r["mean_completed_flow_steps"])
        self.assertEqual(r["restricted_mean_flow_steps"], 3)
        self.assertEqual(r["unserved_units"], 2)
        self.assertEqual(info["deadline_misses"], 0)
        self.assertEqual(info["orders_created"], 2)
        self.assertEqual(info["orders_offered"], 2)

    def test_over_capacity_wave_is_rejected_not_dropped(self):
        oversized = replace(self.wave, tasks=tuple(replace(self.tasks[0], task_id=i+1) for i in range(81)))
        with self.assertRaisesRegex(ValueError, "whole wave"):
            self.make(oversized)

    def test_record_cannot_be_exported_before_termination(self):
        env, _ = self.make()
        with self.assertRaises(RuntimeError):
            env.result()


class TestAuditing(unittest.TestCase):
    def test_interrupted_log_tail_is_repaired(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"episodes.jsonl"
            p.write_bytes(b'{"wave": 1}\n{"wave":')
            self.assertEqual(read_log(p), [{"wave": 1}])
            self.assertEqual(p.read_bytes(), b'{"wave": 1}\n')
            p.write_bytes(b'{"wave": 1}\ninvalid\n')
            with self.assertRaises(ValueError):
                read_log(p)

    def test_concurrent_output_writer_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with output_lock(Path(temp)):
                with self.assertRaises(RuntimeError):
                    with output_lock(Path(temp)):
                        pass

    def test_seed_intervals_and_operational_reference_are_distinguished(self):
        rows = []
        for method in ("chord_mappo", "entity_mappo", "rolling_horizon"):
            for seed in ([None] if method == "rolling_horizon" else [1, 2]):
                for wave in ("11", "12"):
                    r = {"method": method, "training_seed": seed, "wave_number": wave,
                         "replicate": 0, "task_completion_steps": {"1": 2}}
                    r.update({k: 2.0 if method == "chord_mappo" else 1.0 for k in METRICS})
                    rows.append(r)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            summarise(rows, folder, 100)
            import csv
            with (folder/"summary.csv").open() as handle:
                summary = list(csv.DictReader(handle))
            operational = [r for r in summary if r["method"] == "rolling_horizon"]
            self.assertTrue(all(r["ci95_low"] == "" and r["trained_seeds"] == "0" for r in operational))
            self.assertTrue(all(r["trained_seeds"] == "2" for r in summary if r["method"] == "chord_mappo"))
            with (folder/"comparisons.csv").open() as handle:
                comparisons = list(csv.DictReader(handle))
            learned = next(r for r in comparisons if r["comparator"] == "entity_mappo")
            self.assertEqual(float(learned["mean_chord_minus_comparator"]), 1.0)
            with self.assertRaisesRegex(ValueError, "identical"):
                summarise(rows[:-1], folder, 100)


if __name__ == "__main__":
    unittest.main()
