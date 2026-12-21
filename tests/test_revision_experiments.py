"""Behavioral checks for reused policies, frozen evaluation and honest aggregation."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from open_hyper_warehouse.buffer import to_torch
from open_hyper_warehouse.config import EnvConfig, TrainConfig, ModelConfig
from open_hyper_warehouse.env import OpenWarehouseEnv
from open_hyper_warehouse.models import build_policy
from open_hyper_warehouse.revision_experiments import (
    OUTCOMES, explain_trace, generalization_suite, summarise, select_suite, _evaluate_frozen,
)


class RevisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env_cfg = EnvConfig(max_agvs=4, max_pickers=2, max_tasks=8,
            initial_agvs_min=2, initial_agvs_max=2, initial_pickers_min=2,
            initial_pickers_max=2, initial_tasks_min=3, initial_tasks_max=3)
        self.train_cfg = TrainConfig(hidden_dim=32, encoder_layers=1, device="cpu")
        self.model_cfg = ModelConfig(coalition_top_k=2, reservation_max_rounds=3)

    def observation(self):
        env = OpenWarehouseEnv(self.env_cfg, seed=41)
        obs = env.reset(seed=41)
        return to_torch({k: v[None] for k, v in obs.items()}, torch.device("cpu"))

    def test_trace_replay_and_ppo_log_probability_for_every_control(self):
        obs = self.observation()
        for name in ("chord_mappo", "chord_no_capacity", "entity_cahr", "graph_cahr"):
            torch.manual_seed(17)
            policy = build_policy(name, self.env_cfg, self.train_cfg, self.model_cfg).eval()
            # Make non-STOP selections, so mask explanations are actually exercised.
            with torch.no_grad():
                for parameter in policy.stop_head.parameters():
                    parameter.zero_()
                policy.coalition_output.bias.fill_(10.0)
            action, log_prob, _, _, trace = policy.act(obs, deterministic=True, return_trace=True)
            replay_log_prob, entropy, values = policy.evaluate_coalition_sequence(
                obs, trace["sequence"], trace["conditional_masks"], trace["round_mask"])
            torch.testing.assert_close(log_prob, replay_log_prob)
            self.assertTrue(torch.isfinite(entropy).all())
            self.assertTrue(torch.isfinite(values).all())
            audit = explain_trace(policy, obs, trace)
            self.assertGreater(audit["excluded_alternatives"], 0)
            self.assertEqual(audit["mask_audit"], "passed")
            chosen = [r for r in audit["rounds"] if r["selection"] != "STOP"]
            for role in ("AGV", "picker", "order"):
                indexes = [r[role] for r in chosen if r[role] >= 0]
                self.assertEqual(len(indexes), len(set(indexes)))
            broken = {key: value.clone() for key, value in trace.items()}
            broken["conditional_masks"][0, 0, 1] ^= True
            with self.assertRaises(AssertionError):
                explain_trace(policy, obs, broken)

    def test_suite_isolates_factors_and_does_not_expand_padding(self):
        cfg = EnvConfig(max_agvs=24, max_pickers=12, max_tasks=80)
        before = asdict(cfg)
        suite = generalization_suite(cfg)
        anchor = suite["anchor_16x12_a12_p6_t24"]
        self.assertEqual(asdict(cfg), before)
        self.assertEqual(len(suite), 14)
        self.assertEqual((suite["geometry_24x8"].width * suite["geometry_24x8"].height), 192)
        changed = {k for k, v in asdict(suite["geometry_24x8"]).items() if asdict(anchor)[k] != v}
        self.assertEqual(changed, {"width", "height"})
        for env_cfg in suite.values():
            self.assertEqual((env_cfg.max_agvs, env_cfg.max_pickers, env_cfg.max_tasks), (24, 12, 80))
        with self.assertRaises(ValueError):
            generalization_suite(self.env_cfg)

    def test_seed_is_sampling_unit_and_unmatched_comparisons_fail(self):
        rows = []
        for method in ("chord_mappo", "chord_no_capacity"):
            for seed in (1, 2):
                for episode in range(seed * 2):
                    rows.append({"algorithm": method, "scenario": "test", "training_seed": seed,
                                 "episode_seed": episode, **{m: float(seed) for m in OUTCOMES}})
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            summarise(rows, out, 50)
            import csv
            summary = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
            self.assertEqual(float(summary[0]["mean"]), 1.5)
            self.assertEqual(summary[0]["trained_seeds"], "2")
            with self.assertRaises(ValueError):
                summarise(rows + rows[:1], out, 50)
            with self.assertRaises(ValueError):
                summarise([r for r in rows if not (r["algorithm"] == "chord_no_capacity" and r["training_seed"] == 2)], out, 50)

    def test_single_seed_does_not_fabricate_an_interval(self):
        row = {"algorithm": "chord_mappo", "scenario": "test", "training_seed": 1,
               "episode_seed": 10, **{m: 1.0 for m in OUTCOMES}}
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            summarise([row], out, 20)
            import csv
            result = next(csv.DictReader((out / "summary.csv").read_text().splitlines()))
            self.assertEqual(result["ci95_low"], "")
            self.assertEqual(result["ci95_high"], "")

    def test_operational_reference_is_not_six_trained_seeds(self):
        import csv
        rows = [{"algorithm": "chord_mappo", "scenario": "test", "training_seed": seed,
                 "episode_seed": episode, **{m: float(seed) for m in OUTCOMES}}
                for seed in (1, 2) for episode in (10, 11)]
        rows += [{"algorithm": "rolling_horizon", "scenario": "test", "training_seed": None,
                  "episode_seed": episode, **{m: 1.0 for m in OUTCOMES}} for episode in (10, 11)]
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            summarise(rows, out, 20)
            summary = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
            operational = [r for r in summary if r["algorithm"] == "rolling_horizon"]
            self.assertTrue(all(r["trained_seeds"] == "0" and r["ci95_low"] == "" for r in operational))
            contrast = next(csv.DictReader((out / "operational_comparisons.csv").read_text().splitlines()))
            self.assertEqual(float(contrast["mean_difference"]), .5)
            self.assertEqual(contrast["reference_episodes"], "2")
            broken = [dict(r) for r in rows]
            broken[-1]["episode_seed"] = 12
            with self.assertRaisesRegex(ValueError, "same test episode seeds"):
                summarise(broken, out, 20)

    def test_conditions_are_explicit_and_validated(self):
        cfg = EnvConfig(max_agvs=24, max_pickers=12, max_tasks=80)
        self.assertEqual(list(select_suite(cfg, "generalization", ["geometry_24x8"])), ["geometry_24x8"])
        for conditions in (["typo"], ["geometry_24x8", "geometry_24x8"], []):
            with self.assertRaises(ValueError):
                select_suite(cfg, "generalization", conditions)

    def test_completed_condition_is_reused_but_incomplete_cache_is_rejected(self):
        import json
        cfg = EnvConfig(max_agvs=24, max_pickers=12, max_tasks=80)
        calls = []

        def choose(obs):
            calls.append(1)
            return np.zeros(len(obs["agent_mask"]), dtype=np.int64), .1

        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            args = ("test_policy", 1, cfg, out, "generalization", 2, torch.device("cpu"),
                    choose, lambda: {}, lambda env: None, {"test_fixture": True})
            options = dict(steps=3, conditions=["geometry_24x8"])
            first = _evaluate_frozen(*args, **options)
            self.assertEqual(len(first), 2)
            self.assertTrue(all(r["transitions"] == 3 for r in first))
            count = len(calls)
            self.assertEqual(_evaluate_frozen(*args, **options), first)
            self.assertEqual(count, len(calls))
            with self.assertRaisesRegex(ValueError, "different protocol"):
                _evaluate_frozen(*args, steps=4, conditions=["geometry_24x8"])
            marker = out / "test_policy/seed_1/geometry_24x8/episodes.json"
            marker.write_text(json.dumps(first[:1]))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                _evaluate_frozen(*args, **options)


if __name__ == "__main__":
    unittest.main()
