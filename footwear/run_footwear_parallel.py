#!/usr/bin/env python3
"""Resume the four-method footwear comparison with isolated worker outputs.

The original evaluation and policy code are unchanged. This coordinator checks
the old protocol before copying complete logs, and merges only complete,
identical evaluation panels. Shared-device latency is diagnostic, not a paired
performance claim. No new training is performed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHODS = ("chord_mappo", "entity_mappo", "plato_faithful", "rolling_horizon")
SEEDS = (1, 45, 789, 2027, 4096, 8191)
from footwear_experiments.dataset import FootwearDataset, sha256, write_csv, write_json


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is using {path.parent}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def process_identity(pid):
    path = Path(f"/proc/{pid}/stat")
    try:
        fields = path.read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] not in ("Z", "X") else None
    except FileNotFoundError:
        return None


def cpu_groups():
    # Keep SMT siblings with the same worker, so the MILP solver does not share
    # physical cores with the neural-policy workers.
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = ((topology / "physical_package_id").read_text().strip(),
               (topology / "core_id").read_text().strip())
        cores.setdefault(key, []).append(cpu)
    if len(cores) < 4:
        raise RuntimeError("Four disjoint physical-core groups are required for this protocol.")
    groups = [[] for _ in METHODS]
    for index, siblings in enumerate(cores.values()):
        groups[index % 4].extend(siblings)
    return [sorted(group) for group in groups]


def worker_command(args, method, affinity):
    command = [shutil.which("taskset") or "taskset", "-c", ",".join(map(str, affinity)),
               sys.executable, "-u", str(ROOT / "scripts/run_footwear_experiments.py"), "evaluate",
               "--methods", method, "--seeds", *map(str, args.seeds),
               "--dataset", str(args.dataset), "--checkpoints", str(args.checkpoints),
               "--split", args.split, "--device", "cpu" if method == "rolling_horizon" else args.device,
               "--threads", "1", "--bootstrap-samples", str(args.bootstrap_samples),
               "--output", str(args.output / "workers" / method)]
    if args.limit is not None:
        command += ["--limit", str(args.limit)]
    if args.smoke:
        command.append("--smoke")
    return command


def terminate_children(active):
    for child, _ in active.values():
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
    deadline = time.monotonic() + 20
    for child, handle in active.values():
        try:
            child.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        handle.close()


def run_workers(args, commands, check_only=False):
    queue, active = list(commands), {}
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    label = "preflight" if check_only else "evaluation"
    try:
        while queue or active:
            while queue and len(active) < args.workers:
                method = queue.pop(0)
                command = commands[method] + (["--check-only"] if check_only else [])
                log = args.output / "logs" / f"{method}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                handle = log.open("a", encoding="utf-8")
                handle.write(f"\n{label}: {json.dumps(command)}\n")
                handle.flush()
                try:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    handle.close()
                    raise
                active[method] = (child, handle)
                print(f"{label}: {method}, pid={child.pid}", flush=True)
            write_json(args.output / "workers_running.json", {
                "phase": label, "active": {m: {"pid": p.pid, "start_ticks": process_identity(p.pid)}
                                            for m, (p, _) in active.items()}})
            for method, (child, handle) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                handle.close()
                del active[method]
                if code:
                    raise RuntimeError(f"{method} {label} exited {code}; see logs/{method}.log")
                print(f"{label} finished: {method}", flush=True)
            if active:
                time.sleep(1)
    finally:
        terminate_children(active)
        write_json(args.output / "workers_running.json", {"phase": label, "active": {}})


def validate_record(row, protocol, dataset, method, seed, seen):
    key = (row["wave_number"], row["replicate"])
    panel = {(p["wave_number"], p["replicate"]): p for p in protocol["panel"]}
    if key in seen or key not in panel:
        raise ValueError("Duplicate or unexpected episode")
    seen.add(key)
    p, wave = panel[key], dataset.waves[key[0]]
    if (row["method"], row["training_seed"], row["dataset_id"], row["episode_seed"],
        row["input_units"], row["horizon"], row["smoke"], row["split"]) != (
            method, seed, dataset.identity, p["episode_seed"], len(wave.tasks),
            protocol["settings"]["horizon"], protocol["smoke"], wave.split):
        raise ValueError("Cached record uses another method, seed, dataset, panel or setting")
    if set(row["task_completion_steps"]) != {str(t.task_id) for t in wave.tasks}:
        raise ValueError("Cached record lost original task identities")
    if row["completed_units"] + row["unserved_units"] != len(wave.tasks):
        raise ValueError("Cached record violates demand conservation")
    if sum(v is not None for v in row["task_completion_steps"].values()) != row["completed_units"]:
        raise ValueError("Completion records disagree with the reported unit count")


def protocol_compatible(source, target, method):
    fields = ("version", "dataset_id", "grid", "settings", "environment", "training_seeds",
              "panel", "panel_seed", "smoke", "bootstrap_samples", "source_sha256",
              "new_training_transitions", "action_protocol", "initial_layout", "service_process", "metric_scope")
    for key in fields:
        if source[key] != target[key]:
            raise ValueError(f"Cannot reuse logs: protocol field {key} differs")
    if method not in source["methods"]:
        raise ValueError("Requested method was absent from the source protocol")
    prior_models = [m for m in source["checkpoints"] if m["method"] == method]
    if prior_models != target["checkpoints"]:
        raise ValueError("Cannot reuse logs: checkpoints differ")
    if method != "rolling_horizon" and source.get("hardware") != target.get("hardware"):
        raise ValueError("Cannot reuse learned-policy logs across devices or software environments")


def import_completed(args, dataset):
    note = args.output / "reused_episodes.json"
    if note.exists():
        record = json.loads(note.read_text())
        for name, digest in record["source_log_sha256"].items():
            if sha256(Path(name)) != digest:
                raise ValueError("The original log changed after migration")
        return record
    record = {"source": str(args.resume_from) if args.resume_from else None,
              "episodes": 0, "by_method": {}, "source_log_sha256": {}, "keys": []}
    if args.resume_from is None:
        write_json(note, record)
        return record
    source = args.resume_from
    with lock(source / ".run.lock"):
        old = json.loads((source / "protocol.json").read_text())
        for method in METHODS:
            worker = args.output / "workers" / method
            target = json.loads((worker / "protocol.json").read_text())
            protocol_compatible(old, target, method)
            count = 0
            for seed in ([None] if method == "rolling_horizon" else args.seeds):
                relative = Path("evaluation") / method / ("fixed" if seed is None else f"seed_{seed}") / "episodes.jsonl"
                original, destination = source / relative, worker / relative
                if not original.exists():
                    continue
                data, seen = original.read_bytes(), set()
                if data and not data.endswith(b"\n"):
                    raise ValueError("Source log has an incomplete tail; refusing to alter it")
                for line in data.splitlines():
                    row = json.loads(line)
                    validate_record(row, target, dataset, method, seed, seen)
                    record["keys"].append([method, seed, row["wave_number"], row["replicate"]])
                    count += 1
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if not destination.read_bytes().startswith(data):
                        raise ValueError("Destination log conflicts with the original completed prefix")
                else:
                    temp = destination.with_suffix(".import.tmp")
                    temp.write_bytes(data)
                    temp.replace(destination)
                record["source_log_sha256"][str(original)] = sha256(original)
            record["by_method"][method] = count
            record["episodes"] += count
    write_json(note, record)
    return record


def merge_completed(args, dataset, reused):
    import footwear_experiments.evaluation as evaluation
    rows, initial_states, reference = [], {}, None
    imported = {tuple(key) for key in reused["keys"]}
    for method in METHODS:
        folder = args.output / "workers" / method
        completion = json.loads((folder / "COMPLETED.json").read_text())
        protocol = json.loads((folder / "protocol.json").read_text())
        if completion["dataset_id"] != dataset.identity or completion["protocol_sha256"] != sha256(folder / "protocol.json"):
            raise ValueError("Worker completion stamp disagrees with its protocol")
        for name, digest in completion["result_sha256"].items():
            if sha256(folder / name) != digest:
                raise ValueError("Worker output changed after completion")
        common = {k: protocol[k] for k in ("dataset_id", "panel", "environment", "settings", "training_seeds", "source_sha256")}
        if reference is not None and common != reference:
            raise ValueError("Workers were evaluated on different panels or configurations")
        reference = common
        method_rows = 0
        for seed in ([None] if method == "rolling_horizon" else args.seeds):
            path = folder / "evaluation" / method / ("fixed" if seed is None else f"seed_{seed}") / "episodes.jsonl"
            seen = set()
            for line in path.read_text().splitlines():
                row = json.loads(line)
                validate_record(row, protocol, dataset, method, seed, seen)
                key = (row["wave_number"], row["replicate"])
                if key in initial_states and initial_states[key] != row["initial_state_hash"]:
                    raise ValueError("Methods did not receive identical initial states")
                initial_states[key] = row["initial_state_hash"]
                row["latency_measurement_regime"] = (
                    "original_serial" if (method, seed, *key) in imported else "parallel_shared_hardware")
                rows.append(row)
                method_rows += 1
            if len(seen) != len(protocol["panel"]):
                raise ValueError("Cannot aggregate an unfinished seed panel")
        if method_rows != completion["episodes"]:
            raise ValueError("Worker completion count differs from logs")
    # Do not turn shared-hardware wall times into an algorithm speed comparison.
    metrics, pair_metrics = evaluation.METRICS, evaluation.PAIR_METRICS
    try:
        evaluation.METRICS = tuple(m for m in metrics if not m.startswith("policy_latency_"))
        evaluation.PAIR_METRICS = tuple(m for m in pair_metrics if not m.startswith("policy_latency_"))
        evaluation.summarise(rows, args.output, args.bootstrap_samples)
    finally:
        evaluation.METRICS, evaluation.PAIR_METRICS = metrics, pair_metrics
    latency_fields = ("method", "training_seed", "wave_number", "replicate", "latency_measurement_regime",
                      "policy_latency_mean_ms", "policy_latency_p95_ms")
    write_csv(args.output / "latency_diagnostics.csv", [{k: r[k] for k in latency_fields} for r in rows])
    write_json(args.output / "COMPLETED.json", {
        "dataset_id": dataset.identity, "episodes": len(rows), "reused_episodes": reused["episodes"],
        "identical_initial_states_verified": True, "smoke": args.smoke,
        "latency_excluded_from_comparative_statistics": True,
        "output_sha256": {name: sha256(args.output / name) for name in
                          ("summary.csv", "comparisons.csv", "episodes.csv", "unit_completion.csv", "latency_diagnostics.csv")}})
    print(f"Completed and merged {len(rows)} episodes; reused {reused['episodes']}.", flush=True)


def run(args):
    def interrupt(_number, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with lock(args.output / ".parallel.lock"):
        running = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()), "state": "preflight"}
        write_json(args.output / "coordinator.json", running)
        try:
            dataset = FootwearDataset(args.dataset)
            affinities = cpu_groups()
            commands = {m: worker_command(args, m, affinities[i]) for i, m in enumerate(METHODS)}
            plan = {"coordinator_version": 1, "coordinator_sha256": sha256(Path(__file__)),
                    "dataset_id": dataset.identity, "workers": args.workers, "commands": commands,
                    "cpu_affinities": dict(zip(METHODS, affinities)),
                    "resume_from": str(args.resume_from) if args.resume_from else None,
                    "latency_scope": "diagnostic only; excluded from comparative statistics",
                    "milp_time_limit_seconds": 1.0, "original_policy_and_solver_code_unchanged": True}
            workload = args.output / "parallel_protocol.json"
            if workload.exists() and json.loads(workload.read_text()) != plan:
                raise ValueError("Parallel workload changed; use a new output directory")
            write_json(workload, plan)
            if (args.output / "COMPLETED.json").exists():
                print("This parallel experiment is already complete.", flush=True)
            else:
                run_workers(args, commands, check_only=True)
                reused = import_completed(args, dataset)
                print(f"Verified and reused {reused['episodes']} complete episodes.", flush=True)
                running["state"] = "running"
                write_json(args.output / "coordinator.json", running)
                run_workers(args, commands)
                running["state"] = "merging"
                write_json(args.output / "coordinator.json", running)
                merge_completed(args, dataset, reused)
            running["state"] = "completed"
        except KeyboardInterrupt:
            running["state"] = "interrupted"
            raise
        except BaseException as exc:
            running.update(state="failed", error=str(exc))
            raise
        finally:
            write_json(args.output / "coordinator.json", running)


def status(args):
    path = args.output / "coordinator.json"
    coordinator = json.loads(path.read_text()) if path.exists() else {}
    alive = (coordinator.get("start_ticks") is not None and
             process_identity(coordinator["pid"]) == coordinator["start_ticks"])
    print(f"Coordinator: {coordinator.get('state', 'not started')}; process alive: {alive}")
    if coordinator.get("error"):
        print(coordinator["error"])
    total, planned_total = 0, 0
    for method in METHODS:
        folder = args.output / "workers" / method
        protocol = folder / "protocol.json"
        if not protocol.exists():
            print(f"{method}: preflight pending")
            continue
        p = json.loads(protocol.read_text())
        planned = len(p["panel"]) * (1 if method == "rolling_horizon" else len(p["training_seeds"]))
        finished = sum(sum(1 for line in f.read_bytes().splitlines() if line.strip())
                       for f in folder.glob("evaluation/**/episodes.jsonl"))
        total, planned_total = total + finished, planned_total + planned
        print(f"{method}: {finished}/{planned}; complete: {(folder/'COMPLETED.json').exists()}")
    print(f"Total: {total}/{planned_total}; merged: {(args.output/'COMPLETED.json').exists()}")


def start(args):
    with lock(args.output / ".launch.lock"):
        if (args.output / "COMPLETED.json").exists():
            print("This output already contains a completed experiment; no workers started.")
            status(args)
            return
        existing = args.output / "coordinator.json"
        if existing.exists():
            old = json.loads(existing.read_text())
            if old.get("start_ticks") and process_identity(old["pid"]) == old["start_ticks"]:
                print("Experiment is already running; no duplicate workers started.")
                status(args)
                return
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "coordinator.log").open("a", encoding="utf-8") as log:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "run", *sys.argv[2:]]
            child = subprocess.Popen(command, cwd=Path.cwd(), stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, stdin=subprocess.DEVNULL)
        for _ in range(100):
            if child.poll() is not None:
                raise RuntimeError(f"Coordinator exited {child.returncode}; inspect {args.output/'coordinator.log'}")
            if existing.exists() and json.loads(existing.read_text()).get("pid") == child.pid:
                print(f"Started background coordinator pid={child.pid}; log={args.output/'coordinator.log'}")
                return
            time.sleep(0.1)
        raise RuntimeError(f"Coordinator pid={child.pid} has not acknowledged startup; inspect its log before retrying")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "run", "status"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/frozen_test_parallel_v1")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--checkpoints", type=Path, default=ROOT.parent / "results/main_comparison")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for key in ("output", "dataset", "checkpoints", "resume_from"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if args.resume_from == args.output:
        parser.error("Use a separate parallel output folder; keep the original experiment intact")
    if args.command == "status":
        status(args)
    elif args.command == "start":
        start(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
