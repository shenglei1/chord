#!/usr/bin/env python3
"""Evaluate five frozen Graph-MAPPO checkpoints with isolated, resumable workers.

No training is performed. Shared-device latency is diagnostic only.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parent
SEEDS = (1, 45, 789, 2027, 4096)
from run_footwear_parallel import lock, run_workers, validate_record
from footwear_experiments.dataset import FootwearDataset, sha256, write_csv, write_json


def five_seed_summary(rows, output):
    """Use the same six reported measures and exact seed bootstrap as the studys."""
    import itertools
    import numpy as np
    metrics = ('reward', 'completion_fraction', 'all_completed',
               'capped_makespan_steps', 'throughput_per_100_steps', 'contentions')
    indices = np.array(list(itertools.product(range(5), repeat=5)))
    details, summary = [], []
    for metric in metrics:
        values = []
        for seed in SEEDS:
            group = [r for r in rows if r['training_seed'] == seed]
            value = float(np.mean([r[metric] for r in group]))
            values.append(value)
            details.append(dict(method='graph_mappo', training_seed=seed, metric=metric,
                                mean=value, waves=len(group)))
        values = np.asarray(values)
        lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
        summary.append(dict(method='graph_mappo', metric=metric, mean=float(values.mean()),
                            seed_sd=float(values.std(ddof=1)), ci95_low=float(lo), ci95_high=float(hi),
                            trained_seeds=5, bootstrap='exact_5_power_5_seed_resamples'))
    write_csv(output/'five_seed_means.csv', details)
    write_csv(output/'five_seed_summary.csv', summary)


def merge(args):
    from footwear_experiments.evaluation import read_log, summarise
    dataset = FootwearDataset(args.dataset)
    reference, rows, initials, workers = None, [], {}, []
    shared = ('version', 'dataset_id', 'grid', 'settings', 'environment', 'methods',
              'panel', 'panel_seed', 'smoke', 'bootstrap_samples', 'source_sha256',
              'new_training_transitions', 'action_protocol', 'initial_layout', 'service_process')
    for seed in args.seeds:
        folder = args.output / 'workers' / f'seed_{seed}'
        plan = json.loads((folder / 'protocol.json').read_text())
        done = json.loads((folder / 'COMPLETED.json').read_text())
        if done['protocol_sha256'] != sha256(folder / 'protocol.json'):
            raise ValueError('Worker protocol changed after completion')
        if not done['frozen_weights_verified'] or not done['identical_initial_states_verified']:
            raise ValueError('Worker verification incomplete')
        for name, digest in done['result_sha256'].items():
            if sha256(folder / name) != digest:
                raise ValueError(f'Worker result changed: {folder / name}')
        if plan['training_seeds'] != [seed] or plan['methods'] != ['graph_mappo']:
            raise ValueError('Wrong worker identity')
        if reference is None:
            reference = plan
        elif any(reference[k] != plan[k] for k in shared):
            raise ValueError('Worker protocols differ')
        log = folder / 'evaluation/graph_mappo' / f'seed_{seed}/episodes.jsonl'
        group = read_log(log)
        if len(group) != len(plan['panel']) or done['episodes'] != len(group):
            raise ValueError('Partial wave panel cannot be aggregated')
        seen = set()
        for row in group:
            validate_record(row, plan, dataset, 'graph_mappo', seed, seen)
            key = (row['wave_number'], row['replicate'])
            if key in initials and initials[key] != row['initial_state_hash']:
                raise ValueError('Seeds did not receive identical initial conditions')
            initials[key] = row['initial_state_hash']
        rows.extend(group)
        workers.append({'seed': seed, 'protocol_sha256': sha256(folder/'protocol.json'),
                        'log_sha256': sha256(log)})
    summarise(rows, args.output, args.bootstrap_samples)
    five_seed_summary(rows, args.output)
    write_json(args.output / 'COMPLETED.json', {
        'method': 'graph_mappo', 'seeds': args.seeds, 'episodes': len(rows),
        'waves_per_seed': len(reference['panel']), 'smoke': args.smoke,
        'dataset_id': dataset.identity, 'new_training_transitions': 0,
        'frozen_weights_verified': True, 'identical_initial_states_verified': True,
        'workers': workers, 'latency_scope': 'shared device; diagnostic only',
        'result_sha256': {name: sha256(args.output/name) for name in
                         ('episodes.csv', 'seed_summary.csv', 'summary.csv', 'unit_completion.csv',
                          'five_seed_summary.csv', 'five_seed_means.csv')}})
    print(f'Complete: {len(rows)} episodes, {len(args.seeds)} seeds; {args.output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--workers', type=int, choices=range(1, 6), default=5)
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cuda')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=ROOT/'data/processed')
    p.add_argument('--checkpoints', type=Path, default=ROOT.parent/'results/main_comparison')
    p.add_argument('--bootstrap-samples', type=int, default=10000)
    p.add_argument('--split', choices=('validation', 'test'), default='test')
    p.add_argument('--limit', type=int)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if sorted(a.seeds) != sorted(SEEDS):
        p.error('This comparison uses exactly seeds 1 45 789 2027 4096.')
    if a.smoke:
        if a.split != 'validation' or 'smoke' not in str(a.output).lower():
            p.error('Smoke checks require --split validation and a smoke output path.')
    elif a.split != 'test' or a.limit is not None:
        p.error('Formal evaluation requires the complete test panel (no --limit).')
    if a.bootstrap_samples < 1:
        p.error('--bootstrap-samples must be positive.')
    a.output = a.output.resolve()
    a.dataset, a.checkpoints = a.dataset.resolve(), a.checkpoints.resolve()
    commands = {}
    for seed in a.seeds:
        cmd = [sys.executable, '-u', str(ROOT/'scripts/run_footwear_experiments.py'),
               'evaluate', '--methods', 'graph_mappo', '--seeds', str(seed),
               '--dataset', str(a.dataset), '--checkpoints', str(a.checkpoints),
               '--output', str(a.output/'workers'/f'seed_{seed}'), '--device', a.device,
               '--threads', '1', '--split', a.split,
               '--bootstrap-samples', str(a.bootstrap_samples)]
        if a.limit is not None:
            cmd += ['--limit', str(a.limit)]
        if a.smoke:
            cmd += ['--smoke']
        commands[f'seed_{seed}'] = cmd
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    with lock(a.output/'.coordinator.lock'):
        write_json(a.output/'coordinator.json', {
            'method': 'graph_mappo', 'seeds': a.seeds, 'workers': a.workers,
            'commands': commands, 'launcher_sha256': sha256(Path(__file__)),
            'worker_launcher_sha256': sha256(ROOT/'run_footwear_parallel.py')})
        run_workers(a, commands, check_only=True)
        if a.check_only:
            print('All five checkpoint/panel preflights passed; no episodes run.')
            return
        (a.output/'COMPLETED.json').unlink(missing_ok=True)
        run_workers(a, commands)
        merge(a)


if __name__ == '__main__':
    main()
