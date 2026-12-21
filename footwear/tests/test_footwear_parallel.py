from copy import deepcopy
import json
from pathlib import Path
import unittest

from footwear_experiments.dataset import FootwearDataset
from run_footwear_parallel import cpu_groups, protocol_compatible, validate_record

ROOT = Path(__file__).resolve().parents[1]


class TestParallelResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = FootwearDataset(ROOT / "data/processed")
        cls.source = json.loads((ROOT / "results/five_seed_archive/protocol.json").read_text())
        cls.target = deepcopy(cls.source)
        cls.target["methods"] = ["chord_mappo"]
        cls.target["checkpoints"] = [r for r in cls.source["checkpoints"] if r["method"] == "chord_mappo"]
        log = ROOT / "results/five_seed_archive/raw/chord_mappo/seed_1.jsonl"
        cls.row = json.loads(log.read_text().splitlines()[0])

    def test_unchanged_completed_record_can_be_reused(self):
        protocol_compatible(self.source, self.target, "chord_mappo")
        validate_record(self.row, self.target, self.dataset, "chord_mappo", 1, set())

    def test_changed_checkpoint_is_rejected(self):
        bad = deepcopy(self.target)
        bad["checkpoints"][0]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "checkpoints differ"):
            protocol_compatible(self.source, bad, "chord_mappo")

    def test_hardware_present_on_only_one_side_is_rejected(self):
        bad = deepcopy(self.target)
        bad["hardware"] = {"runtime": "test"}
        with self.assertRaisesRegex(ValueError, "across devices"):
            protocol_compatible(self.source, bad, "chord_mappo")

    def test_changed_task_panel_or_source_is_rejected(self):
        for field in ("panel", "source_sha256", "dataset_id"):
            bad = deepcopy(self.target)
            bad[field] = None
            with self.assertRaisesRegex(ValueError, field):
                protocol_compatible(self.source, bad, "chord_mappo")

    def test_duplicate_or_missing_unit_record_is_rejected(self):
        seen = set()
        validate_record(self.row, self.target, self.dataset, "chord_mappo", 1, seen)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_record(self.row, self.target, self.dataset, "chord_mappo", 1, seen)
        bad = deepcopy(self.row)
        bad["task_completion_steps"].pop(next(iter(bad["task_completion_steps"])))
        with self.assertRaisesRegex(ValueError, "task identities"):
            validate_record(bad, self.target, self.dataset, "chord_mappo", 1, set())

    def test_wrong_training_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "another method"):
            validate_record(self.row, self.target, self.dataset, "chord_mappo", 45, set())

    def test_worker_cpu_groups_do_not_overlap(self):
        groups = [set(g) for g in cpu_groups()]
        self.assertEqual(len(groups), 4)
        for i, group in enumerate(groups):
            self.assertTrue(group)
            for other in groups[i+1:]:
                self.assertFalse(group & other)


if __name__ == "__main__":
    unittest.main()
