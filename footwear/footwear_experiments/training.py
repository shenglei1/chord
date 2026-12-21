"""Optional equal-budget PPO adaptation on the January--June WMS waves only.

The original PPO updates and policy architectures are inherited unchanged.
MOHITO keeps its original off-policy identity and is supported here for frozen
evaluation only, never routed through PPO.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch

from open_hyper_warehouse.config import config_from_dict
from open_hyper_warehouse.trainer import PPOTrainer
from .dataset import FootwearDataset, sha256, write_json
from .environment import ExperimentSettings, FootwearWaveEnv, make_env_config
from .evaluation import ROOT, output_lock, source_hashes

PPO_METHODS = ("chord_mappo", "entity_mappo", "plato_faithful", "graph_mappo")


class FootwearVectorEnv:
    backend = "footwear-serial"

    def __init__(self, base, dataset, settings, count):
        self.base, self.dataset, self.settings = base, dataset, settings
        self.waves = dataset.select("train")
        self.envs = [None] * count

    def _reset(self, index, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 903]))
        wave = self.waves[int(rng.integers(len(self.waves)))]
        if self.envs[index] is None:
            self.envs[index] = FootwearWaveEnv(self.base, self.dataset.grid, self.settings, wave, seed)
        else:
            self.envs[index].wave = wave
        return self.envs[index].reset(seed)

    def reset_all(self, seeds):
        return [self._reset(i, seed) for i, seed in enumerate(seeds)]

    def reset_at(self, indexes, seeds):
        return {i: self._reset(i, seed) for i, seed in zip(indexes, seeds)}

    def step(self, actions):
        return [env.step(actions[i]) for i, env in enumerate(self.envs)]

    def close(self):
        pass


class FootwearPPOTrainer(PPOTrainer):
    def __init__(self, algorithm, config, seed, output, dataset, settings,
                 pretrained, metadata):
        super().__init__(algorithm, config, seed, output)
        # The parent constructor creates no training transitions. Substitute
        # its serial environment before the first rollout.
        self.vector_env.close()
        self.vector_env = FootwearVectorEnv(config.env, dataset, settings, config.train.num_envs)
        seeds = [self._episode_seed(i) for i in range(config.train.num_envs)]
        self.observations = self.vector_env.reset_all(seeds)
        if pretrained is not None:
            saved = torch.load(pretrained, map_location="cpu", weights_only=False)
            self.policy.load_state_dict(saved["state_dict"])
        self.policy.train()
        self.footwear_metadata = metadata
        telemetry_path = self.output_dir / "run_metadata.json"
        telemetry = json.loads(telemetry_path.read_text())
        telemetry.update(environment_backend=self.vector_env.backend,
                         dataset_id=dataset.identity, training_split="train",
                         initialization=metadata["initialization"])
        write_json(telemetry_path, telemetry)

    def save(self, path, steps, updates, wall_seconds=None, peak_memory_mb=None):
        super().save(path, steps, updates, wall_seconds, peak_memory_mb)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        saved["footwear_training"] = self.footwear_metadata
        temporary = path.with_suffix(".pt.tmp")
        torch.save(saved, temporary)
        temporary.replace(path)


def train_on_footwear(dataset: FootwearDataset, output: Path, checkpoint_root: Path,
                      methods, seeds, settings=ExperimentSettings(), device="cpu",
                      total_steps=1024000, num_envs=4, rollout_steps=128,
                      minibatch_size=256, initialization="pretrained", smoke=False):
    if not methods or len(set(methods)) != len(methods) or set(methods)-set(PPO_METHODS):
        raise ValueError(f"PPO adaptation supports exactly {PPO_METHODS}; MOHITO is frozen-only.")
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Training seeds must be unique nonnegative integers.")
    if initialization not in ("pretrained", "scratch"):
        raise ValueError("Choose pretrained or scratch initialization.")
    if min(total_steps, num_envs, rollout_steps, minibatch_size) < 1 or total_steps % num_envs:
        raise ValueError("Positive training budget must be divisible by num_envs.")
    if smoke and "smoke" not in str(output).lower():
        raise ValueError("Smoke-training output must contain 'smoke'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    results = []
    with output_lock(output):
        for method in methods:
            for seed in seeds:
                source = checkpoint_root / method / f"seed_{seed}" / "final.pt"
                saved = torch.load(source, map_location="cpu", weights_only=False)
                if (saved["algorithm"], int(saved["seed"])) != (method, seed):
                    raise ValueError("Pretrained checkpoint identity mismatch.")
                cfg = config_from_dict(saved["config"])
                if saved["steps"] != cfg.train.total_steps:
                    raise ValueError("The source checkpoint is incomplete.")
                if method == "chord_mappo" and saved.get("learner_revision") != "cahr-joint-conditional-ppo-v1":
                    raise ValueError("The source CHORD checkpoint must use CAHR.")
                cfg.env = make_env_config(cfg.env, dataset.grid, settings)
                cfg.train.device = device
                cfg.train.total_steps = total_steps
                cfg.train.num_envs = num_envs
                cfg.train.parallel_env_workers = 0
                cfg.train.rollout_steps = rollout_steps
                cfg.train.minibatch_size = minibatch_size
                cfg.train.checkpoint_interval = max(total_steps//10, num_envs)
                cfg.evaluation.scenario_names = []
                metadata = {
                    "dataset_id": dataset.identity, "training_split": "train",
                    "training_waves": len(dataset.select("train")),
                    "settings": asdict(settings), "grid": asdict(dataset.grid),
                    "initialization": initialization,
                    "source_checkpoint_sha256": sha256(source) if initialization == "pretrained" else None,
                    "prior_training_steps": saved["steps"] if initialization == "pretrained" else 0,
                    "new_training_steps": total_steps, "optimizer": "fresh Adam for every method",
                    "smoke": smoke, "source_sha256": source_hashes(),
                }
                run = output / method / f"seed_{seed}"
                protocol = {"method": method, "training_seed": seed,
                            "config": cfg.to_dict(), "footwear_training": metadata}
                if run.exists():
                    manifest = run / "training_protocol.json"
                    complete = run / "TRAINING_COMPLETED.json"
                    if not manifest.exists() or json.loads(manifest.read_text()) != protocol:
                        raise ValueError(f"Training output differs: {run}")
                    if complete.exists():
                        marker = json.loads(complete.read_text())
                        if sha256(run/"final.pt") != marker["checkpoint_sha256"]:
                            raise ValueError("Adapted checkpoint changed.")
                        results.append(run/"final.pt")
                        print(f"Reusing completed footwear training: {method} seed={seed}", flush=True)
                        continue
                    raise ValueError(f"Incomplete training exists at {run}; use a new output root.")
                write_json(run / "training_protocol.json", protocol)
                trainer = FootwearPPOTrainer(method, cfg, seed, run, dataset, settings,
                                             source if initialization == "pretrained" else None, metadata)
                try:
                    result = trainer.train()
                finally:
                    trainer.close()
                if result.steps != total_steps:
                    raise AssertionError("Training budget was not fully consumed.")
                write_json(run / "TRAINING_COMPLETED.json", {
                    "checkpoint_sha256": sha256(result.checkpoint), "steps": result.steps,
                    "dataset_id": dataset.identity, "training_split": "train", "smoke": smoke})
                results.append(result.checkpoint)
    return results
