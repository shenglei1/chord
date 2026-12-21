# CHORD--CAHR: code and data for *Hypergraph reinforcement learning for constrained joint assignment in collaborative order picking*

## 1. Description

This repository contains the simulator, policies, training and evaluation code,
configuration files, trained checkpoints, and archived numerical results for the
study "Hypergraph reinforcement learning for constrained joint assignment in
collaborative order picking".

The method, CHORD--CAHR, is a centralised reinforcement-learning policy for
jointly assigning automated guided vehicles (AGVs) and pickers to order-picking
tasks. A task-centred hypergraph encoder represents task--coalition and
shared-zone relations. A capacity-aware assignment head (CAHR) scores complete
and one-sided resource--task assignments and then reserves the selected
resources and tasks so that assignments remain exclusive within a dispatch
decision. Proximal policy optimisation (PPO) learns the assignment priorities
and when to stop selecting.

The repository has two experiment tracks:

- `open_hyper_warehouse/`, `scripts/`, `configs/`, `results/`: the six-scenario
  collaborative-warehouse simulation experiments (RQ1--RQ5 in the study).
- `footwear/`: the public WMS-derived footwear-warehouse experiments (RQ6).
  It reuses the same algorithms and checkpoints without retraining. The
  checkpoints are stored once under `results/main_comparison/` and are shared
  by both tracks.

## 2. Repository layout

```text
chord/
  open_hyper_warehouse/         simulator, policies, PPO training, evaluation,
                                 baselines, MILP comparator, analysis helpers
  configs/                      locked experiment configurations
  scripts/                      training/evaluation/plotting entry points
  tests/                        behavioural and protocol tests
  external/mohito-public/       pinned MOHITO runtime package (AGPL-3.0-or-later)
  results/
    main_comparison/            six-seed Core-6 comparison and final.pt checkpoints
    mechanism_controls/         Entity+CAHR and Graph+CAHR controls
    mechanism_ablations/        decoder/capacity mechanism variants
    sensitivity/chord/          breakdown and demand sweep results
    semantic_analysis/          relation-masking evidence
  footwear/                     WMS-derived experiment track
    footwear_experiments/       dataset conversion, environment, evaluation, training
    scripts/run_footwear_experiments.py
    run_footwear_parallel.py    resumable parallel evaluation coordinator
    run_graph_wms_parallel.py   separate five-seed Graph-MAPPO WMS evaluation
    data/raw/                   four unmodified source CSV files
    data/cleaned/               cleaned order/picking tables and audit
    data/processed/             derived unit tasks, waves, and manifest
    provenance/                 source-table cleaning and validation script
    results/five_seed_archive/   published five-seed WMS panel, raw episodes and analyses
```

This README covers the experiment code and the archived experimental results.

## 3. Dataset Information

The WMS experiment uses the public dataset:

> Rodrigo Furlan de Assis. (2024). *Order Picking Dataset from a Warehouse of a
> Footwear Manufacturing Company* (Version 1). Mendeley Data.
> DOI: 10.17632/pf2w725pw3.1

- Landing page: https://data.mendeley.com/datasets/pf2w725pw3/1
- DOI: https://doi.org/10.17632/pf2w725pw3.1
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)

The four source CSV files used here are preserved unchanged in
`footwear/data/raw/`: `Customer_Order.csv`, `Picking_Wave.csv`,
`Storage_Location.csv`, and `Support_Points_Navigation.csv`. A data dictionary
is included in `footwear/data/raw/README.txt`.

The dataset supplies demand, picking waves, storage locations, and warehouse
layout. Resource counts, AGV--picker execution, service delay, the delivery
point, and grid travel are simulation settings; the dataset does not contain
observed robot--picker execution traces.

### WMS preprocessing

The preprocessing is implemented in `footwear/footwear_experiments/dataset.py`
and was re-audited by `footwear/provenance/clean_footwear_data.py`. Whole waves
were retained only when every picking location had coordinates, all tasks were
on manual rack levels 1 or 2, and item-level demand matched the order table
after known half-size size codes were harmonised. Repeated picking rows were
retained as distinct unit tasks. The resulting data contain 5,661 waves and
130,690 unit tasks:

| Split | Period | Waves | Unit tasks |
|---|---|---:|---:|
| train | January--June 2023 | 3,275 | 75,117 |
| validation | July--August 2023 | 1,258 | 29,118 |
| test | September--October 2023 | 1,128 | 26,455 |

The final processed tables, per-wave audit, and SHA-256 manifest are in
`footwear/data/processed/`. The cleaned source tables and exclusion reasons are
in `footwear/data/cleaned/`. No customer order spans the time splits.

## 4. Code Information

- `open_hyper_warehouse/env.py`: collaborative picking environment and task
  dynamics.
- `open_hyper_warehouse/hypergraph.py`: task-centred hypergraph encoder.
- `open_hyper_warehouse/models.py` and `coalition.py`: CAHR scoring, candidate
  construction, and reservation decoding.
- `open_hyper_warehouse/trainer.py` and `train.py`: PPO training.
- `open_hyper_warehouse/evaluation.py`, `heuristics.py`, and
  `revision_experiments.py`: deterministic evaluation, rolling-horizon MILP,
  and shared baseline helpers.
- `open_hyper_warehouse/mohito_official.py`: adapter for the pinned external
  MOHITO implementation.
- `footwear/footwear_experiments/dataset.py`: WMS filtering and unit-task
  construction.
- `footwear/footwear_experiments/environment.py`: injection of complete WMS
  waves into the shared environment.
- `footwear/footwear_experiments/evaluation.py`: frozen-policy evaluation,
  resumable episode logs, paired statistics, and seed-level summaries.
- `footwear/footwear_experiments/training.py`: optional equal-budget PPO
  adaptation on the training split.

Checkpoints are stored under `results/main_comparison/<method>/seed_<seed>/final.pt`.
The WMS code reads them from that single location; no second checkpoint copy is
kept.

## 5. Requirements

Reproduction software environment:

- Python 3.10.20
- PyTorch 2.9.1 with CUDA 12.6
- PyTorch Geometric 2.6.1
- NumPy 2.2.6 and SciPy 1.15.3
- gymnasium 0.29.1, networkx 3.2.1, and six 1.16.0
- For figure generation: matplotlib >= 3.8,<4 and pandas >= 2,<4

The raw WMS data, processed inputs, trained checkpoints, and archived results
are included in this repository.

Using Python 3.10.20, install the dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[plot]"
```

`requirements.txt` lists the same pinned core dependencies. The PyTorch CUDA
package follows the [official installation instructions](https://pytorch.org/get-started/previous-versions/#v291). The WMS subproject uses
the parent `open_hyper_warehouse` package directly; install the root project
once.

## 6. Usage Instructions

All commands below are run from the repository root unless a `cd` is shown.
Paths are relative. The scripts create their own output directories.

### 6.1 Simulation: Core-6 main comparison

```bash
python -u scripts/run_core6_suite.py \
  --config configs/core6_cuda.toml \
  --scenario-set core6 \
  --seeds 1 45 789 2027 4096 8191 \
  --section main \
  --output results/main_comparison
```

MOHITO-512 uses the same settings with its compute-adapted configuration:

```bash
python -u scripts/run_core6_suite.py \
  --config configs/core6_cuda_mohito_512.toml \
  --scenario-set core6 \
  --seeds 1 45 789 2027 4096 8191 \
  --section main \
  --algorithms mohito_official \
  --output results/main_comparison
```

Mechanism ablations and the CHORD sensitivity sweep:

```bash
python -u scripts/run_ablation3.py \
  --config configs/core6_cuda.toml \
  --seeds 1 45 789 2027 4096 8191 \
  --algorithms chord_no_reservation chord_capacity_factorized chord_no_capacity \
  --output results/mechanism_ablations

python -u scripts/run_chord_sensitivity.py \
  --checkpoints-root results/main_comparison/chord_mappo \
  --config configs/core6_sensitivity.toml \
  --output results/sensitivity/chord
```

The reported simulation protocol uses six training seeds (1, 45, 789, 2027,
4096, 8191), 1,024,000 environment interactions per learned policy, and 100
deterministic episodes per seed and scenario. The trained seed is the
independent statistical unit.

### 6.2 WMS data preparation

```bash
cd footwear
python scripts/run_footwear_experiments.py prepare \
  --raw-dir data/raw \
  --output data/processed
```

This reproduces the 5,661-wave / 130,690-task dataset without starting an
experiment. The audit script for the cleaned tables is:

```bash
python provenance/clean_footwear_data.py
```

### 6.3 WMS frozen-policy evaluation

The archived WMS results are in `footwear/results/`. The main comparison can be
re-run into a new output directory:

```bash
cd footwear
python scripts/run_footwear_experiments.py evaluate \
  --methods chord_mappo entity_mappo plato_faithful rolling_horizon \
  --seeds 1 45 789 2027 4096 8191 \
  --checkpoints ../results/main_comparison \
  --split test --device cuda \
  --output results/reproduction_test
```

For the five-seed panel used in the archived comparison (matching Graph-MAPPO),
use `--seeds 1 45 789 2027 4096`. The separate Graph-MAPPO run is:

```bash
python run_graph_wms_parallel.py \
  --seeds 1 45 789 2027 4096 \
  --device cuda \
  --checkpoints ../results/main_comparison \
  --output results/reproduction_graph
```

A resumable parallel version of the four-method comparison is available as:

```bash
python run_footwear_parallel.py start \
  --workers 4 --device cuda \
  --checkpoints ../results/main_comparison \
  --output results/reproduction_parallel
```

During a new evaluation, `COMPLETED.json` marks a finished run. The published
archive uses `protocol.json`, record counts and `provenance.json` checksums
to identify its complete analysis panel.
Smoke/validation outputs must not be mixed with formal test results.

### 6.4 Figure generation and tests

The plotting dependencies are listed in `requirements-figures.txt`.
Generate the simulation figures and WMS figures/tables from the archived data:

```bash
python scripts/generate_all_figures.py --output figs/simulation
python scripts/plot_wms_results.py --output figs/wms
```

The simulation command accepts `--group all`, `figure3` through `figure9`,
`appendix-b`, `appendix-d`, and `appendix-j`. The WMS command checks all 360
archived mean/SD/interval records and writes six figure panels and their tables.
Both commands work from this repository without the manuscript directory.

Run the behavioural tests:

```bash
python -m unittest discover -s tests -v

cd footwear
python -m unittest discover -s tests -v
```

The tests check environment dynamics, action masking, checkpoint identity,
reservation behaviour, WMS data counts, episode conservation, resumption, and
protocol consistency. They do not require a GPU.

## 7. Methodology (reproduction summary)

1. **Simulation training.** Each learned method is trained for 1,024,000
   environment interactions with shared scenario definitions and seeds. Six
   independent training seeds are used. Final checkpoints are evaluated
   deterministically.
2. **Simulation evaluation.** The six frozen scenarios are evaluated with 100
   episodes per training seed and scenario. Seed-level means are aggregated;
   intervals use 10,000 seed-level bootstrap resamples. Paired contrasts match
   training seeds.
3. **WMS transfer.** The four raw WMS tables are filtered as described above.
   Each complete wave is one episode, with all tasks released at step 0 and a
   1,024-transition cap. All learned policies and the MILP comparator receive
   the same waves, task identities, coordinates, initial states, episode seeds,
   and resource settings (12 AGVs, six pickers). The 18-resource configuration
   and abstract Manhattan grid travel are simulation settings.
4. **Statistics.** For the WMS five-seed comparison, the seed is the
   independent unit; the reported intervals are descriptive bootstrap intervals
   conditional on the fixed 1,128-wave test panel. The MILP is a deterministic
   point estimate and is not replicated as six seeds.
5. **Reporting.** Results include incomplete episodes at the horizon. Capped
   wave time, completion fraction, throughput, and rejected duplicate
   proposals are reported together.

## 8. Archived results

Console `*.log` files are excluded from version control and release archives.
Structured training and evaluation records (`.csv`, `.json`, `.jsonl`) and
checkpoints are included.

`results/main_comparison/` contains the six-seed Core-6 results used in the
study, including `final.pt` checkpoints, structured training metrics, and evaluation episode
records. `results/mechanism_controls/`, `results/mechanism_ablations/`,
`results/sensitivity/chord/`, and `results/semantic_analysis/` contain the
controls and diagnostics reported in the study. `results/README.md` describes
the simulation result layout.

`footwear/results/five_seed_archive/` contains all 23,688 evaluations used
in the study: the common five-seed panel for four learned methods and one
fixed MILP evaluation, each over 1,128 test waves. The `raw/` subdirectory
retains per-episode and per-task records; the CSV files contain the published
analysis panel, seed summaries, input strata, paired contrasts and reward
decomposition. The original seed-selection rule is recorded in `provenance.json`.

No new training was performed for the WMS transfer results. WMS evaluation
uses the final simulation checkpoints in `results/main_comparison/`.
The combined `protocol.json` records both original evaluation-file hashes and
the hashes of the portable checkpoints supplied here. Their model and optimiser
tensors are unchanged. Runtime state and execution-machine metadata are omitted
from archived results. Use a new output directory for reruns.

## 9. Citations

If you use this code or data, please cite the dataset and the baseline methods:

- Furlan de Assis, R. (2024). *Order Picking Dataset from a Warehouse of a
  Footwear Manufacturing Company* (Version 1). Mendeley Data.
  https://doi.org/10.17632/pf2w725pw3.1
- Krnjaic, A., et al. (2024). Scalable multi-agent reinforcement learning for
  warehouse logistics with robotic and human co-workers. IROS 2024.
- Papoudakis, G., et al. (2021). Benchmarking multi-agent deep reinforcement
  learning algorithms in cooperative tasks. NeurIPS Datasets and Benchmarks.

## 10. Licence and contribution guidelines

- The project code is released under the MIT Licence, as declared in
  `pyproject.toml`; see `LICENSE`.
- The external MOHITO runtime in `external/mohito-public/` is pinned from its
  authors' public implementation and is distributed under
  AGPL-3.0-or-later. It is a separate external component and is not relicensed
  under MIT. Its upstream revision is recorded in
  `external/mohito-public/UPSTREAM_SOURCE.txt`; its licence text is in
  `external/mohito-public/LICENSE-AGPL-3.0.txt`.
- The WMS dataset is provided by its original authors under CC BY 4.0. The
  copies in `footwear/data/raw/` retain the original attribution and licence.
  The derived tables in `footwear/data/processed/` and
  `footwear/data/cleaned/` are derivatives of that dataset and should be cited
  accordingly. See `LICENSE-DATA-CC-BY-4.0.txt` for the full data licence.
- This is a research artifact. Issues, reproducibility reports, and pull
  requests that include a clear description and, where possible, a minimal
  reproducing example are welcome. Authors should not alter archived results
  in place; new experiments should use new output directories.
