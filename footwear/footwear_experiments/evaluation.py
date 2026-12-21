"""Paired frozen-policy evaluation, resumable logs, and seed-level summaries."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from open_hyper_warehouse.config import config_from_dict
from open_hyper_warehouse.evaluation import load_policy
from open_hyper_warehouse.heuristics import rolling_horizon_actions
from open_hyper_warehouse.revision_experiments import _choose, hardware
from . import PROTOCOL_VERSION
from .dataset import FootwearDataset, episode_seed, json_hash, sha256, write_csv, write_json
from .environment import ExperimentSettings, FootwearWaveEnv, make_env_config

ROOT = Path(__file__).resolve().parents[1]
LEARNED = ("chord_mappo", "entity_mappo", "plato_faithful", "graph_mappo", "mohito_official")
METHODS = (*LEARNED, "rolling_horizon")
DEFAULT_METHODS = ("chord_mappo", "entity_mappo", "plato_faithful", "rolling_horizon")
SEEDS = (1, 45, 789, 2027, 4096, 8191)
METRICS = ("completion_fraction", "all_completed", "restricted_mean_flow_steps",
           "capped_makespan_steps", "makespan_steps", "mean_completed_flow_steps",
           "travel_grid_steps", "travel_per_completed_unit", "contentions",
           "throughput_per_100_steps", "policy_latency_mean_ms", "policy_latency_p95_ms")
PAIR_METRICS = ("completion_fraction", "all_completed", "restricted_mean_flow_steps",
                "capped_makespan_steps", "travel_grid_steps", "contentions",
                "policy_latency_mean_ms", "policy_latency_p95_ms")
LOWER_IS_BETTER = set(METRICS) - {"completion_fraction", "all_completed", "throughput_per_100_steps"}


def source_hashes():
    files = list((ROOT / "footwear_experiments").glob("*.py"))
    files += list((ROOT.parent / "open_hyper_warehouse").rglob("*.py"))
    files += list((ROOT.parent / "external").rglob("*.py"))
    files += list((ROOT / "scripts").glob("*.py"))
    hashed = {}
    for path in sorted(files):


        if path.is_relative_to(ROOT):
            key = str(path.relative_to(ROOT))
        else:
            key = str(path.relative_to(ROOT.parent))
        hashed[key] = sha256(path)
    return hashed


def state_hash(policy):
    import hashlib
    h = hashlib.sha256()
    for key, value in sorted(policy.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {folder}") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_log(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows, valid = [], []
    repair = False
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i == len(lines)-1 and not line.endswith(b"\n"):
                repair = True
                break
            raise ValueError(f"Corrupt complete log record in {path}:{i+1}")
        rows.append(row)
        valid.append(line.rstrip(b"\r\n")+b"\n")
        repair |= not line.endswith(b"\n")
    if repair:
        temporary = path.with_suffix(".repair")
        temporary.write_bytes(b"".join(valid))
        temporary.replace(path)
    return rows


def audit_checkpoints(checkpoint_root, methods, seeds, dataset, allow_smoke=False):
    inventory, reference, domain = [], None, None
    for method in methods:
        if method == "rolling_horizon":
            continue
        for seed in seeds:
            path = checkpoint_root / method / f"seed_{seed}" / "final.pt"
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if (saved["algorithm"], int(saved["seed"])) != (method, seed):
                raise ValueError(f"Checkpoint identity mismatch: {path}")
            cfg = config_from_dict(saved["config"])
            if saved["steps"] != cfg.train.total_steps:
                raise ValueError(f"Incomplete checkpoint: {path}")
            if method == "chord_mappo" and saved.get("learner_revision") != "cahr-joint-conditional-ppo-v1":
                raise ValueError("CHORD requires the joint CAHR checkpoint.")
            if reference is None:
                reference = cfg.env
            elif asdict(reference) != asdict(cfg.env):
                raise ValueError("Comparator checkpoints have different training environments.")
            adaptation = saved.get("footwear_training")
            if adaptation and adaptation.get("smoke") and not allow_smoke:
                raise ValueError("Smoke-training checkpoints cannot be used as formal experiment models.")
            current_domain = ({"dataset_id": adaptation["dataset_id"],
                               "settings": adaptation["settings"],
                               "initialization": adaptation["initialization"],
                               "training_split": adaptation["training_split"],
                               "new_training_steps": saved["steps"]} if adaptation else "original_synthetic")
            if adaptation and (adaptation["dataset_id"] != dataset.identity or adaptation["training_split"] != "train"):
                raise ValueError("Adapted checkpoint used another dataset or a non-training split.")
            if domain is None:
                domain = current_domain
            elif domain != current_domain:
                raise ValueError("Do not mix different training domains or adaptation budgets.")
            inventory.append({"method": method, "training_seed": seed,
                              "checkpoint": str(path.resolve()), "sha256": sha256(path),
                              "training_steps": saved["steps"], "training_domain": current_domain})
    if reference is None:
        cfg = config_from_dict(torch.load(ROOT.parent / "results/main_comparison/chord_mappo/seed_1/final.pt",
                                           map_location="cpu", weights_only=False)["config"])
        reference = cfg.env
    return inventory, reference


def _interval(values, samples, seed=20261208):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    estimates = rng.choice(values, size=(samples, len(values)), replace=True).mean(1)
    return tuple(float(x) for x in np.quantile(estimates, [.025, .975]))


def summarise(rows, folder, samples):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["training_seed"])].append(row)
    seed_rows, statistics = [], {}
    panels = []
    for (method, seed), group in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        panel = {(r["wave_number"], r["replicate"]) for r in group}
        if len(panel) != len(group):
            raise ValueError("Duplicate wave/replicate in summary.")
        panels.append(panel)
        statistics[(method, seed)] = {}
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            mean = float(np.mean(values)) if values else None
            statistics[(method, seed)][metric] = mean
            seed_rows.append({"method": method, "training_seed": seed, "metric": metric,
                              "mean": mean, "valid_episodes": len(values), "panel_episodes": len(group)})
    if any(p != panels[0] for p in panels):
        raise ValueError("All methods must finish the identical wave/replicate panel before aggregation.")
    summary = []
    for method in sorted({r["method"] for r in rows}):
        for metric in METRICS:
            values = [v[metric] for (m, _), v in statistics.items() if m == method and v[metric] is not None]
            learned = method != "rolling_horizon"
            lo, hi = _interval(values, samples) if learned else (None, None)
            summary.append({"method": method, "metric": metric,
                            "mean": float(np.mean(values)) if values else None,
                            "ci95_low": lo, "ci95_high": hi,
                            "trained_seeds": sum(m == method for m, s in statistics) if learned else 0,
                            "valid_seed_means": len(values) if learned else 0,
                            "sampling_unit": "trained_seed_on_fixed_wave_panel" if learned else "fixed_wave_panel",
                            "direction": "lower" if metric in LOWER_IS_BETTER else "higher"})
    comparisons = []
    chord_seeds = sorted(s for m, s in statistics if m == "chord_mappo")
    for other in sorted({r["method"] for r in rows} - {"chord_mappo"}):
        if not chord_seeds:
            continue
        for metric in PAIR_METRICS:
            if other == "rolling_horizon":
                diffs = [statistics[("chord_mappo", s)][metric] - statistics[(other, None)][metric]
                         for s in chord_seeds]
                lo, hi = None, None
                inference = "descriptive; operational comparator has no training seed"
            else:
                other_seeds = sorted(s for m, s in statistics if m == other)
                if other_seeds != chord_seeds:
                    raise ValueError("Learned comparisons require identical training seeds.")
                diffs = [statistics[("chord_mappo", s)][metric] - statistics[(other, s)][metric]
                         for s in chord_seeds]
                lo, hi = _interval(diffs, samples)
                inference = "paired trained-seed differences conditional on fixed wave panel"
            comparisons.append({"reference": "chord_mappo", "comparator": other, "metric": metric,
                                "mean_chord_minus_comparator": float(np.mean(diffs)),
                                "ci95_low": lo, "ci95_high": hi,
                                "chord_better_when": "negative" if metric in LOWER_IS_BETTER else "positive",
                                "inference": inference})
    write_csv(folder / "seed_summary.csv", seed_rows)
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "comparisons.csv", comparisons,
              fields=list(comparisons[0]) if comparisons else
              ["reference", "comparator", "metric", "mean_chord_minus_comparator",
               "ci95_low", "ci95_high", "chord_better_when", "inference"])
    flat = [{k: v for k, v in r.items() if k != "task_completion_steps"} for r in rows]
    write_csv(folder / "episodes.csv", flat)
    unit_rows = [{"method": r["method"], "training_seed": r["training_seed"],
                  "wave_number": r["wave_number"], "replicate": r["replicate"],
                  "task_id": task, "completion_step": done, "censored": int(done is None)}
                 for r in rows for task, done in r["task_completion_steps"].items()]
    write_csv(folder / "unit_completion.csv", unit_rows)


def evaluate(dataset: FootwearDataset, output: Path, checkpoint_root: Path,
             methods=DEFAULT_METHODS, seeds=SEEDS, split="test", limit=None,
             panel_seed=20261208, replicates=1, episode_seed_base=7000000,
             settings=ExperimentSettings(), device="cpu", bootstrap_samples=10000,
             smoke=False, check_only=False):
    methods, seeds = tuple(methods), tuple(seeds)
    if not methods or len(set(methods)) != len(methods) or set(methods)-set(METHODS):
        raise ValueError("Methods must be nonempty, unique, and supported.")
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError("Training seeds must be nonempty, unique, and nonnegative.")
    if replicates < 1 or bootstrap_samples < 1:
        raise ValueError("Replicates and bootstrap samples must be positive.")
    if smoke and (split == "test" or "smoke" not in str(output).lower()):
        raise ValueError("Smoke runs must use train/validation and a 'smoke' output folder.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    waves = dataset.select(split, limit, panel_seed)
    inventory, base = audit_checkpoints(checkpoint_root, methods, seeds, dataset, allow_smoke=smoke)
    cfg = make_env_config(base, dataset.grid, settings)
    if max(len(w.tasks) for w in waves) > cfg.max_tasks:
        raise ValueError("A complete wave exceeds the checkpoint's task capacity.")
    # Check optional dependencies before beginning a long experiment.
    if "mohito_official" in methods:
        from open_hyper_warehouse.mohito_official import build_official_mohito_policy
    if "rolling_horizon" in methods:
        from scipy.optimize import milp
    resolved = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                            else "cpu" if device == "auto" else device)
    panel = [{"wave_number": w.number, "creation_date": w.creation_date, "split": w.split,
              "input_units": len(w.tasks), "replicate": rep,
              "episode_seed": episode_seed(w.number, rep, episode_seed_base)}
             for w in waves for rep in range(replicates)]
    plan = {"version": PROTOCOL_VERSION, "dataset_id": dataset.identity,
            "grid": asdict(dataset.grid), "settings": asdict(settings), "environment": asdict(cfg),
            "methods": list(methods), "training_seeds": list(seeds), "checkpoints": inventory,
            "panel": panel, "panel_seed": panel_seed, "smoke": smoke,
            "bootstrap_samples": bootstrap_samples, "hardware": hardware(resolved),
            "source_sha256": source_hashes(), "new_training_transitions": 0,
            "action_protocol": "unchanged pretrained decoders and common per-agent action masks",
            "initial_layout": "all agents independently jittered near CC-08; common episode seeds",
            "service_process": "original event RNG keyed by episode seed and original unit identity",
            "metric_scope": "simulation steps and grid travel; no measured due dates or physical speed"}
    inventory_by_key = {(r["method"], r["training_seed"]): r for r in inventory}
    all_rows, initial_hashes = [], {}
    expected_total = len(panel) * sum(1 if m == "rolling_horizon" else len(seeds) for m in methods)
    started = time.perf_counter()
    with output_lock(output):
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("Output protocol differs; use a new output folder.")
        write_json(manifest, plan)
        write_csv(output / "panel.csv", panel)
        if check_only:
            print(f"Audit passed: {len(waves)} waves, {len(inventory)} checkpoints, {expected_total} episodes.", flush=True)
            return []
        for method in methods:
            for training_seed in ([None] if method == "rolling_horizon" else seeds):
                run = output / "evaluation" / method / ("fixed" if training_seed is None else f"seed_{training_seed}")
                run.mkdir(parents=True, exist_ok=True)
                log = run / "episodes.jsonl"
                cached = read_log(log)
                cached_by_id = {}
                expected = {(p["wave_number"], p["replicate"]): p for p in panel}
                for row in cached:
                    key = (row["wave_number"], row["replicate"])
                    if key not in expected or key in cached_by_id:
                        raise ValueError("Log has duplicate or unexpected episodes.")
                    p = expected[key]
                    if (row["method"], row["training_seed"], row["episode_seed"], row["input_units"]) != (
                            method, training_seed, p["episode_seed"], p["input_units"]):
                        raise ValueError("Cached episode identity differs.")
                    if row["dataset_id"] != dataset.identity or row["horizon"] != settings.horizon:
                        raise ValueError("Cached episode uses another dataset/horizon.")
                    ids = {str(t.task_id) for t in dataset.waves[row["wave_number"]].tasks}
                    if set(row["task_completion_steps"]) != ids:
                        raise ValueError("Cached episode has missing task identities.")
                    if row["completed_units"]+row["unserved_units"] != row["input_units"]:
                        raise ValueError("Cached episode violates demand conservation.")
                    cached_by_id[key] = row
                policy = None
                if len(cached_by_id) < len(panel) and method != "rolling_horizon":
                    item = inventory_by_key[(method, training_seed)]
                    policy, _, _, _ = load_policy(item["checkpoint"], str(resolved))
                    policy.env_cfg = cfg
                    if hasattr(policy, "cfg"):
                        policy.cfg.env = cfg
                    original_state = state_hash(policy)
                    warm = FootwearWaveEnv(base, dataset.grid, settings, waves[0], seed=0).reset(0)
                    for _ in range(3):
                        _choose(policy, warm, resolved)
                with log.open("a", encoding="utf-8") as handle:
                    for index, p in enumerate(panel):
                        key = (p["wave_number"], p["replicate"])
                        if key in cached_by_id:
                            row = cached_by_id[key]
                        else:
                            env = FootwearWaveEnv(base, dataset.grid, settings, dataset.waves[p["wave_number"]],
                                                  seed=p["episode_seed"])
                            obs = env.reset(p["episode_seed"])
                            times, diagnostics = [], defaultdict(list)
                            while not env.finished:
                                if policy is None:
                                    t0 = time.perf_counter()
                                    actions = rolling_horizon_actions(obs)
                                    duration = (time.perf_counter()-t0)*1000
                                else:
                                    actions, duration = _choose(policy, obs, resolved)
                                    for name, value in getattr(policy, "last_action_diagnostics", {}).items():
                                        diagnostics[name].append(float(value.to(torch.float32).mean().detach().cpu()))
                                obs, _, _, _ = env.step(actions)
                                times.append(duration)
                            row = {"method": method, "training_seed": training_seed,
                                   "replicate": p["replicate"], "dataset_id": dataset.identity,
                                   "smoke": smoke, **env.result(),
                                   "policy_latency_mean_ms": float(np.mean(times)),
                                   "policy_latency_p95_ms": float(np.quantile(times, .95))}
                            row["mean_selected_coalitions"] = (
                                float(np.mean(diagnostics["selected_coalitions"]))
                                if diagnostics["selected_coalitions"] else None)
                            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                            handle.flush()
                        if key in initial_hashes and initial_hashes[key] != row["initial_state_hash"]:
                            raise ValueError("Methods did not receive identical initial states.")
                        initial_hashes[key] = row["initial_state_hash"]
                        all_rows.append(row)
                        write_json(output / "progress.json", {
                            "finished_episodes": len(all_rows), "planned_episodes": expected_total,
                            "method": method, "training_seed": training_seed,
                            "last_wave": p["wave_number"], "wall_seconds_this_invocation": time.perf_counter()-started})
                        if index == 0 or (index+1) % 10 == 0 or index+1 == len(panel):
                            print(f"{method} seed={training_seed}: {index+1}/{len(panel)} waves; "
                                  f"completed {row['completed_units']}/{row['input_units']} units", flush=True)
                if policy is not None:
                    if state_hash(policy) != original_state:
                        raise AssertionError("Policy weights changed during frozen evaluation.")
                    del policy
                    if resolved.type == "cuda":
                        torch.cuda.empty_cache()
        summarise(all_rows, output, bootstrap_samples)
        write_json(output / "COMPLETED.json", {"dataset_id": dataset.identity,
                   "protocol_sha256": sha256(manifest), "episodes": len(all_rows),
                   "smoke": smoke, "frozen_weights_verified": True,
                   "identical_initial_states_verified": True,
                   "result_sha256": {name: sha256(output/name) for name in
                                     ("episodes.csv", "summary.csv", "comparisons.csv", "unit_completion.csv")}})
    return all_rows
