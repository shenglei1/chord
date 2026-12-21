"""Frozen-policy generalisation of existing baselines and trace audits.

No values produced here replace archived study results. Confidence intervals use
independently trained seeds as the sampling unit; episodes are averaged first.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .buffer import to_torch
from .config import EnvConfig, config_from_dict
from .env import OpenWarehouseEnv
from .evaluation import METRICS, bootstrap_interval, load_policy
from .heuristics import rolling_horizon_actions
from .scenarios import make_scenario

MAIN_LEARNED = ("chord_mappo", "plato_faithful", "mohito_official",
                "entity_mappo", "graph_mappo")
TRAINING_SEEDS = (1, 45, 789, 2027, 4096, 8191)
CORE6 = ("in_distribution", "unseen_small", "unseen_large", "agv_heavy_ratio",
         "fixed_team_dynamic_orders", "robot_breakdown")
OUTCOMES = ("service_level", "throughput_per_100_steps", "deadline_miss_rate",
            "mean_flow_time", "orders_offered", "unserved_orders", "contentions",
            "policy_latency_mean_ms", "policy_latency_p50_ms", "policy_latency_p95_ms")
PROTOCOL_VERSION = "frozen-main-baselines-20261206-v2"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    result = {path.name: file_hash(path) for path in sorted(root.glob("*.py"))}
    upstream = root.parent / "external/mohito-public/wildfire/mohito/mohito/mohito_layers"
    for path in sorted(upstream.rglob("*.py")):
        result[str(path.relative_to(root.parent))] = file_hash(path)
    return result


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        if path.exists():
            path.unlink()  # Do not leave a stale contrast table on a rerun.
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generalization_suite(base: EnvConfig) -> dict[str, EnvConfig]:
    """Isolate geometry, spatial distribution, team size and offered load.

    Padding, feature dimensions and decoder round cap are never enlarged.
    The fixed-team anchor removes population turnover from these comparisons.
    Grid geometry has no obstacles; it is not an aisle-layout benchmark.
    """
    if base.max_agvs < 24 or base.max_pickers < 12 or base.max_tasks < 80:
        raise ValueError("This suite requires the formal 24/12/80 capacities; no implicit padding expansion.")
    anchor = replace(
        base, width=16, height=12,
        initial_agvs_min=12, initial_agvs_max=12,
        initial_pickers_min=6, initial_pickers_max=6,
        initial_tasks_min=24, initial_tasks_max=24,
        agent_join_probability=0.0, agent_leave_probability=0.0,
        order_arrival_rate=0.20, arrival_profile="stationary",
        task_hotspot_probability=0.0, agent_spawn_mode="uniform_depot",
        scheduled_breakdown_step=-1, scheduled_breakdown_count=0,
        scheduled_repair_step=-1, scheduled_repair_count=0,
    )
    suite = {"anchor_16x12_a12_p6_t24": anchor}
    for width, height in ((24, 8), (8, 24), (12, 16)):
        suite[f"geometry_{width}x{height}"] = replace(anchor, width=width, height=height)
    for mode in ("left_depot", "split_depot"):
        suite[f"spatial_{mode}"] = replace(anchor, agent_spawn_mode=mode)
    suite["spatial_hotspot_080"] = replace(anchor, task_hotspot_probability=0.8)
    for agvs, pickers in ((4, 2), (8, 4), (18, 9), (24, 12)):
        suite[f"resources_a{agvs}_p{pickers}_fixed_load"] = replace(
            anchor, initial_agvs_min=agvs, initial_agvs_max=agvs,
            initial_pickers_min=pickers, initial_pickers_max=pickers)
    for multiplier in (0.5, 2.0, 3.0):
        tasks = int(24 * multiplier)
        suite[f"load_{multiplier:g}x_fixed_team"] = replace(
            anchor, initial_tasks_min=tasks, initial_tasks_max=tasks,
            order_arrival_rate=0.20 * multiplier)
    for cfg in suite.values():
        cfg.validate()
    return suite


def select_suite(base: EnvConfig, suite_name: str, conditions=None,
                 steps: int | None = None) -> dict[str, EnvConfig]:
    if suite_name == "generalization":
        suite = generalization_suite(base)
    elif suite_name == "core6":
        suite = {name: make_scenario(base, name) for name in CORE6}
    else:
        raise ValueError(suite_name)
    if conditions is not None:
        if not conditions or len(set(conditions)) != len(conditions):
            raise ValueError("Conditions must be nonempty and unique.")
        unknown = set(conditions) - set(suite)
        if unknown:
            raise ValueError(f"Unknown conditions: {sorted(unknown)}; available: {list(suite)}")
        suite = {name: suite[name] for name in conditions}
    if steps is not None:
        if steps < 1:
            raise ValueError("Episode length must be positive.")
        suite = {name: replace(env, episode_steps=steps) for name, env in suite.items()}
    return suite


def audit_checkpoints(checkpoints: list[Path]) -> tuple[list[dict], EnvConfig]:
    """Check identities, budget and common training environment before inference."""
    if not checkpoints:
        raise ValueError("At least one checkpoint is required.")
    inventory, identities, reference = [], set(), None
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        cfg = config_from_dict(saved["config"])
        key = (saved["algorithm"], int(saved["seed"]))
        if key in identities:
            raise ValueError(f"Duplicate algorithm/training seed: {key}")
        identities.add(key)
        if reference is None:
            reference = cfg.env
        elif asdict(reference) != asdict(cfg.env):
            raise ValueError(f"Training environments differ: {path}")
        if saved.get("steps") != cfg.train.total_steps:
            raise ValueError(f"Incomplete training checkpoint: {path}")
        if key[0] == "chord_mappo" and saved.get("learner_revision") != "cahr-joint-conditional-ppo-v1":
            raise ValueError(f"The main CHORD comparison requires the joint-CAHR checkpoint: {path}")
        inventory.append({"algorithm": key[0], "training_seed": key[1],
                          "checkpoint": str(path.resolve()), "sha256": file_hash(path),
                          "completed_training_transitions": saved["steps"],
                          "learner_revision": saved.get("learner_revision"),
                          "action": "reuse frozen weights; no retraining"})
    seed_sets = [{seed for method, seed in identities if method == name}
                 for name in sorted({method for method, _ in identities})]
    if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError("All learned comparators must have the same training seeds.")
    return inventory, reference


def hardware(device: torch.device) -> dict:
    versions = {}
    for package in ("scipy", "torch-geometric"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"platform": platform.platform(), "processor": platform.processor(),
            "torch": str(torch.__version__), "numpy": np.__version__,
            "dependencies": versions,
            "device": str(device), "torch_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _tensor_observation(obs, device):
    return to_torch({key: value[None] for key, value in obs.items()}, device)


def _choose(policy, obs, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        actions = policy.act(_tensor_observation(obs, device), deterministic=True)[0]
        action_array = actions[0].cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    # Observation conversion + encoder + decoder + host action transfer;
    # environment stepping and trace explanation export are excluded.
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return action_array, elapsed_ms


def _evaluate_frozen(algorithm, training_seed, base, output, suite_name, episodes,
                     resolved, choose, diagnostics, configure, metadata,
                     episode_seed=7_000_000, steps=None, conditions=None):
    if episodes < 1:
        raise ValueError("At least one episode is required.")
    suite = select_suite(base, suite_name, conditions, steps)
    learned = training_seed is not None
    collected = []
    for name, env_cfg in suite.items():
        env_cfg.validate()
        configure(env_cfg)
        run_name = f"seed_{training_seed}" if learned else "fixed_test_panel"
        destination = output / algorithm / run_name / name
        protocol = {"version": PROTOCOL_VERSION, **metadata,
                    "algorithm": algorithm, "training_seed": training_seed,
                    "method_kind": "learned" if learned else "operational",
                    "suite": suite_name, "scenario": name, "episodes": episodes,
                    "episode_seed_base": episode_seed, "environment": asdict(env_cfg),
                    "frozen_weights": learned, "deterministic": True,
                    "smoke_steps_override": steps, "hardware": hardware(resolved),
                    "source_sha256": source_hashes(),
                    "latency_scope": ("observation conversion, encoder, decoder, CPU action transfer; batch=1"
                                      if learned else "complete rolling_horizon_actions call on CPU, including MILP solve")}
        manifest = destination / "protocol.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != protocol:
                raise ValueError(f"Existing evaluation has a different protocol: {destination}; use a new output folder.")
            if (destination / "episodes.json").exists():
                cached = json.loads((destination / "episodes.json").read_text())
                expected_seeds = list(range(episode_seed, episode_seed + episodes))
                if (sorted(r["episode_seed"] for r in cached) != expected_seeds or
                    any(r["algorithm"] != algorithm or r["training_seed"] != training_seed or
                        r["scenario"] != name or r["transitions"] != env_cfg.episode_steps for r in cached) or
                    not (destination / "decision_times.csv").is_file()):
                    raise ValueError(f"Incomplete or incompatible cached records: {destination}")
                collected.extend(cached)
                print(f"reuse {algorithm} {run_name}: {name}", flush=True)
                continue
        write_json(manifest, protocol)
        warm_env = OpenWarehouseEnv(env_cfg, seed=episode_seed - 1)
        warm_obs = warm_env.reset(seed=episode_seed - 1)
        for _ in range(10 if learned else 1):
            choose(warm_obs)
        records = []
        with (destination / "decision_times.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=(
                "episode_seed", "transition", "active_agents", "active_tasks", "policy_latency_ms",
                "candidate_coalitions", "selected_coalitions", "masked_coalitions", "reservation_rounds"))
            writer.writeheader()
            for episode in range(episodes):
                seed = episode_seed + episode
                env = OpenWarehouseEnv(env_cfg, seed=seed)
                obs = env.reset(seed=seed)
                done, elapsed, diag_history = False, [], []
                transition = 0
                while not done:
                    action, duration = choose(obs)
                    diag = diagnostics()
                    writer.writerow({"episode_seed": seed, "transition": transition,
                                     "active_agents": int(obs["agent_mask"].sum()),
                                     "active_tasks": int(obs["task_mask"].sum()),
                                     "policy_latency_ms": duration,
                                     **{key: diag.get(key, "") for key in writer.fieldnames[5:]}})
                    elapsed.append(duration)
                    diag_history.append(diag)
                    obs, _, done, info = env.step(action)
                    transition += 1
                row = {"algorithm": algorithm, "training_seed": training_seed,
                       "method_kind": "learned" if learned else "operational",
                       "scenario": name, "episode_seed": seed, "transitions": transition,
                       **{key: float(info[key]) for key in METRICS if key in info},
                       "policy_latency_mean_ms": float(np.mean(elapsed)),
                       "policy_latency_p50_ms": float(np.quantile(elapsed, .5)),
                       "policy_latency_p95_ms": float(np.quantile(elapsed, .95))}
                for key in diag_history[0]:
                    row[f"{key}_per_step"] = float(np.mean([d[key] for d in diag_history]))
                records.append(row)
        write_csv(destination / "episodes.csv", records)
        # Completion marker written last, so interrupted runs can be rerun safely.
        write_json(destination / "episodes.json", records)
        collected.extend(records)
        print(f"evaluated {algorithm} {run_name}: {name} ({episodes} episodes)", flush=True)
    return collected


def evaluate_revision(checkpoint: Path, output: Path, suite_name: str, episodes: int,
                      device: str, episode_seed: int = 7_000_000,
                      steps: int | None = None, conditions=None) -> list[dict]:
    policy, cfg, saved, resolved = load_policy(checkpoint, device)

    def configure(env_cfg):
        # All policies retain the trained parameters and original padded sizes.
        policy.env_cfg = env_cfg
        if hasattr(policy, "cfg"):
            policy.cfg.env = env_cfg  # MOHITO's adapter also reads this config.

    def diagnostics():
        return {key: float(value.float().mean().cpu())
                for key, value in getattr(policy, "last_action_diagnostics", {}).items()}

    return _evaluate_frozen(
        saved["algorithm"], int(saved["seed"]), cfg.env, output, suite_name, episodes,
        resolved, lambda obs: _choose(policy, obs, resolved), diagnostics, configure,
        {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_hash(checkpoint)},
        episode_seed, steps, conditions)


def evaluate_operational(base: EnvConfig, output: Path, suite_name: str, episodes: int,
                         episode_seed: int = 7_000_000, steps: int | None = None,
                         conditions=None) -> list[dict]:
    """Run the existing MILP once per test seed, without fictitious training seeds."""
    import scipy

    def choose(obs):
        start = time.perf_counter()
        actions = rolling_horizon_actions(obs)
        return actions, (time.perf_counter() - start) * 1000.0

    return _evaluate_frozen(
        "rolling_horizon", None, base, output, suite_name, episodes,
        torch.device("cpu"), choose, lambda: {}, lambda env: None,
        {"solver": "existing scipy.optimize.milp rolling_horizon_actions",
         "scipy_version": scipy.__version__, "horizon": 4,
         "candidate_limit": 12, "time_limit_seconds": 1.0},
        episode_seed, steps, conditions)


def summarise(records: list[dict], output: Path, bootstrap_samples: int = 5000) -> None:
    if not records:
        raise ValueError("No evaluation records to summarise.")
    groups = defaultdict(list)
    identifiers = set()
    for row in records:
        key = (row["algorithm"], row["scenario"], row["training_seed"])
        ident = (*key, row["episode_seed"])
        if ident in identifiers:
            raise ValueError(f"Duplicate episode in aggregation: {ident}")
        identifiers.add(ident)
        groups[key].append(row)
    means, seed_rows = {}, []
    for (method, scenario, seed), rows in sorted(groups.items()):
        values = {metric: float(np.mean([r[metric] for r in rows])) for metric in OUTCOMES}
        means[(method, scenario, seed)] = values
        seed_rows.append({"algorithm": method, "scenario": scenario, "training_seed": seed,
                          "episodes": len(rows), **values})
    write_csv(output / "seed_means.csv", seed_rows)
    summaries, contrasts = [], []

    def estimate(values, learned=True):
        values = np.asarray(values, dtype=float)
        low, high = bootstrap_interval(values, bootstrap_samples, seed=20261206) if learned and len(values) >= 2 else (None, None)
        return {"trained_seeds": len(values) if learned else 0,
                "sampling_unit": "trained_seed" if learned else "fixed_episode_panel",
                "mean": float(values.mean()), "ci95_low": low, "ci95_high": high}

    for method, scenario in sorted({(m, s) for m, s, _ in means}):
        seeds = sorted(k for m, s, k in means if (m, s) == (method, scenario))
        for metric in OUTCOMES:
            summaries.append({"algorithm": method, "scenario": scenario, "metric": metric,
                              **estimate([means[(method, scenario, seed)][metric] for seed in seeds],
                                         learned=seeds != [None])})
    methods = sorted({m for m, _, seed in means if seed is not None})
    comparisons = [("chord_mappo", m) for m in methods if m != "chord_mappo"]
    operational_contrasts = []
    for scenario in sorted({s for _, s, _ in means}):
        for first, second in comparisons:
            first_seeds = {k for m, s, k in means if (m, s) == (first, scenario)}
            second_seeds = {k for m, s, k in means if (m, s) == (second, scenario)}
            if not first_seeds or not second_seeds:
                continue
            if first_seeds != second_seeds:
                raise ValueError(f"Unmatched trained seeds: {first}, {second}, {scenario}")
            seeds = sorted(first_seeds)
            for seed in seeds:
                ids = lambda method: sorted(r["episode_seed"] for r in groups[(method, scenario, seed)])
                if ids(first) != ids(second):
                    raise ValueError("Paired comparisons require the same episode seeds.")
            for metric in OUTCOMES:
                differences = [means[(first, scenario, k)][metric] - means[(second, scenario, k)][metric] for k in seeds]
                contrasts.append({"contrast": f"{first} minus {second}", "scenario": scenario,
                                  "metric": metric, **estimate(differences)})
        if ("rolling_horizon", scenario, None) in means:
            reference = means[("rolling_horizon", scenario, None)]
            panel = sorted(r["episode_seed"] for r in groups[("rolling_horizon", scenario, None)])
            chord_seeds = sorted(k for m, s, k in means if m == "chord_mappo" and s == scenario)
            for seed in chord_seeds:
                if panel != sorted(r["episode_seed"] for r in groups[("chord_mappo", scenario, seed)]):
                    raise ValueError("Operational comparisons require the same test episode seeds.")
            for metric in OUTCOMES:
                if chord_seeds:
                    difference = np.mean([means[("chord_mappo", scenario, k)][metric] for k in chord_seeds]) - reference[metric]
                    operational_contrasts.append({"contrast": "chord_mappo minus rolling_horizon",
                        "scenario": scenario, "metric": metric, "mean_difference": float(difference),
                        "trained_chord_seeds": len(chord_seeds), "reference_episodes": len(panel),
                        "inference": "descriptive contrast on a common episode panel; no seed-paired CI"})
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "operational_comparisons.csv", operational_contrasts)
    write_json(output / "aggregation.json", {
        "sampling_unit": "independent trained seed; average episodes within each seed first",
        "interval": "percentile bootstrap, 95%, unadjusted for multiple comparisons",
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": 20261206,
        "single_seed_interval": "not estimated (empty CSV cells)",
        "operational_reference": "rolling_horizon is run once per test episode, has no training seed, and reports descriptive means without trained-seed intervals",
        "operational_contrasts": "mean differences only; no replication of the reference as six independent trained models",
        "contrast_sign": "first minus second; positive favours first for service and throughput, negative for miss rate and latency",
        "latency_quantiles": "p50/p95 per episode, averaged within seed; pooled quantiles can be recomputed from decision_times.csv",
    })


def explain_trace(policy, obs: dict, trace: dict) -> dict:
    """Audit the actual stored masks against typed resource/order conflicts.

    Returns local why-not explanations. It does not infer the learned score's
    causes or the long-term outcome of an unchosen assignment.
    """
    with torch.inference_mode():
        scores, stop, candidates, _, _ = policy._reservation_components(obs)
    if scores.shape[0] != 1:
        raise ValueError("Trace export expects a single decision.")
    agv, picker, task = [getattr(candidates, name)[0].cpu().tolist() for name in ("agv", "picker", "task")]
    available = candidates.mask[0].cpu().numpy().copy()
    initial = available.copy()
    logits = np.concatenate(([float(stop[0].cpu())], scores[0].cpu().numpy()))
    rounds, excluded, selected_ids = [], set(), []
    for r in range(trace["sequence"].shape[1]):
        active = bool(trace["round_mask"][0, r])
        actual = trace["conditional_masks"][0, r].cpu().numpy()
        expected = np.r_[True, available if active else np.zeros_like(available)]
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Stored conditional mask disagrees with reconstructed exclusions at round {r}.")
        if not active:
            continue
        choice = int(trace["sequence"][0, r])
        if not actual[choice]:
            raise AssertionError("Trace selected a masked candidate.")
        if choice == 0:
            rounds.append({"round": r, "selection": "STOP", "available_candidates": int(available.sum())})
            continue
        index = choice - 1
        removed = []
        for other in np.flatnonzero(available):
            if other == index:
                continue
            reasons = []
            if task[other] == task[index]:
                reasons.append({"type": "order", "id": task[index]})
            if agv[index] >= 0 and agv[other] == agv[index]:
                reasons.append({"type": "AGV", "id": agv[index]})
            if picker[index] >= 0 and picker[other] == picker[index]:
                reasons.append({"type": "picker", "id": picker[index]})
            if reasons:
                removed.append({"candidate_id": int(other), "reasons": reasons})
                excluded.add(int(other))
        legal_logits = logits[actual]
        competitors = logits[actual & (np.arange(len(logits)) != choice)]
        margin = float(logits[choice] - competitors.max()) if len(competitors) else None
        rounds.append({"round": r, "selection": index,
                       "AGV": agv[index], "picker": picker[index], "order": task[index],
                       "available_candidates": int(available.sum()),
                       "score_margin_to_best_other_legal_option": margin,
                       "selected_probability": float(np.exp(logits[choice] - legal_logits.max()) /
                                                     np.exp(legal_logits - legal_logits.max()).sum()),
                       "excluded_alternatives": removed})
        selected_ids.append(index)
        available[index] = False
        for item in removed:
            available[item["candidate_id"]] = False
    counts = defaultdict(int)
    for index in np.flatnonzero(initial):
        counts[task[index]] += 1
    return {"initial_candidates": int(initial.sum()), "selected_candidates": len(selected_ids),
            "candidate_identities": [{"candidate_id": int(i), "AGV": agv[i],
                                      "picker": picker[i], "order": task[i]}
                                     for i in np.flatnonzero(initial)],
            "excluded_alternatives": len(excluded),
            "exclusion_share_of_initial_candidates": len(excluded) / max(int(initial.sum()), 1),
            "candidate_count_by_order": dict(counts), "rounds": rounds,
            "mask_audit": "passed",
            "scope": "why-not explanations of exclusivity exclusions; score margins are diagnostics, not causal attributions"}


def export_traces(checkpoint: Path, output: Path, scenario: str, max_steps: int,
                  device: str, episode_seed: int = 8_000_000) -> None:
    if output.exists():
        raise FileExistsError(f"Trace output already exists: {output}; choose another path.")
    policy, cfg, saved, resolved = load_policy(checkpoint, device)
    if not getattr(policy, "uses_coalition_reservation", False):
        raise ValueError("Constraint explanations require a coalition decoder checkpoint.")
    env = OpenWarehouseEnv(make_scenario(cfg.env, scenario), seed=episode_seed)
    obs = env.reset(seed=episode_seed)
    records = []
    for step in range(min(max_steps, env.cfg.episode_steps)):
        tensor_obs = _tensor_observation(obs, resolved)
        with torch.inference_mode():
            action, _, _, _, trace = policy.act(tensor_obs, deterministic=True, return_trace=True)
        explanation = explain_trace(policy, tensor_obs, trace)
        explanation.update({"transition": step, "simulator_time": env.time,
                            "selected_order_ids": {str(task): env.tasks[task].order_id
                                                   for task in explanation["candidate_count_by_order"]},
                            "sequence": trace["sequence"][0].cpu().tolist(),
                            "round_mask": trace["round_mask"][0].cpu().tolist(),
                            "candidate_tensor_size": int(trace["conditional_masks"].shape[-1] - 1),
                            "legal_option_ids_by_round": [torch.nonzero(mask, as_tuple=False).flatten().cpu().tolist()
                                                          for mask in trace["conditional_masks"][0]]})
        records.append(explanation)
        obs, _, done, _ = env.step(action[0].cpu().numpy())
        if done:
            break
    write_json(output, {"version": PROTOCOL_VERSION, "checkpoint_sha256": file_hash(checkpoint),
                        "algorithm": saved["algorithm"], "training_seed": int(saved["seed"]),
                        "episode_seed": episode_seed, "scenario": scenario,
                        "environment": asdict(env.cfg), "decisions": records,
                        "mask_encoding": "Each round lists true option IDs; STOP=0, candidate_id=option_id-1. Unlisted options are false.",
                        "source_sha256": source_hashes()})
