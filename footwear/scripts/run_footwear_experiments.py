#!/usr/bin/env python3
"""Prepare WMS tasks, compare frozen policies, or adapt PPO policies on train waves."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from footwear_experiments.dataset import FootwearDataset, prepare_dataset
from footwear_experiments.environment import ExperimentSettings
from footwear_experiments.evaluation import DEFAULT_METHODS, LEARNED, METHODS, SEEDS, evaluate


def common(parser):
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/processed")
    parser.add_argument("--checkpoints", type=Path, default=ROOT.parent/"results/main_comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=1024)
    parser.add_argument("--agvs", type=int, default=12)
    parser.add_argument("--pickers", type=int, default=6)
    parser.add_argument("--initial-jitter", type=int, default=2)
    parser.add_argument("--service-delay-min", type=int, default=0)
    parser.add_argument("--service-delay-max", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Mark as pipeline verification, never formal results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Filter whole waves and derive unit tasks; never alter raw files")
    prepare.add_argument("--raw-dir", type=Path, default=ROOT/"data/raw")
    prepare.add_argument("--output", type=Path, default=ROOT/"data/processed")
    prepare.add_argument("--grid-scale", type=int, default=12)
    ev = sub.add_parser("evaluate", help="Evaluate a common wave panel with frozen weights; resumable")
    common(ev)
    ev.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    ev.add_argument("--split", choices=("train", "validation", "test"), default="test")
    ev.add_argument("--limit", type=int, help="Optional fixed, outcome-independent subset of whole waves")
    ev.add_argument("--panel-seed", type=int, default=20261208)
    ev.add_argument("--replicates", type=int, default=1)
    ev.add_argument("--episode-seed-base", type=int, default=7000000)
    ev.add_argument("--bootstrap-samples", type=int, default=10000)
    ev.add_argument("--check-only", action="store_true")
    tr = sub.add_parser("train", help="Equal-budget PPO adaptation on January--June waves only")
    common(tr)
    tr.add_argument("--methods", nargs="+", choices=tuple(m for m in LEARNED if m != "mohito_official"),
                    default=["chord_mappo", "entity_mappo", "plato_faithful"])
    tr.add_argument("--initialization", choices=("pretrained", "scratch"), default="pretrained")
    tr.add_argument("--total-steps", type=int, default=1024000)
    tr.add_argument("--num-envs", type=int, default=4)
    tr.add_argument("--rollout-steps", type=int, default=128)
    tr.add_argument("--minibatch-size", type=int, default=256)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare_dataset(args.raw_dir, args.output, args.grid_scale)
        print(json.dumps({"dataset_id": manifest["dataset_id"], "summary": manifest["summary"],
                          "grid": manifest["grid"]}, ensure_ascii=False, indent=2))
        return
    import torch
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dataset = FootwearDataset(args.dataset)
    settings = ExperimentSettings(args.horizon, args.agvs, args.pickers, args.initial_jitter,
                                  args.service_delay_min, args.service_delay_max)
    settings.validate()
    if args.command == "evaluate":
        rows = evaluate(dataset, args.output.resolve(), args.checkpoints.resolve(),
                        args.methods, args.seeds, args.split, args.limit,
                        args.panel_seed, args.replicates, args.episode_seed_base,
                        settings, args.device, args.bootstrap_samples, args.smoke, args.check_only)
        if not args.check_only:
            print(f"Finished {len(rows)} episodes. Results: {args.output.resolve()}", flush=True)
    else:
        from footwear_experiments.training import train_on_footwear
        results = train_on_footwear(dataset, args.output.resolve(), args.checkpoints.resolve(),
                                   args.methods, args.seeds, settings, args.device,
                                   args.total_steps, args.num_envs, args.rollout_steps,
                                   args.minibatch_size, args.initialization, args.smoke)
        print(f"Finished {len(results)} training runs. Checkpoints: {args.output.resolve()}", flush=True)
    if args.smoke:
        print("PIPELINE VERIFICATION ONLY: these results are not the formal test experiment.", flush=True)


if __name__ == "__main__":
    main()
