# WMS evaluation results

This archive contains the 23,688 evaluations used in the manuscript: five
training seeds (1, 45, 789, 2027, 4096) for CHORD–CAHR, Entity-MAPPO,
Graph-MAPPO and PLATO-faithful, plus one deterministic MILP evaluation,
each on the same 1,128 waves. Incomplete waves remain in the analysis.

- `raw/<method>/`: complete episode records, including per-task completion times.
- `episodes_5seeds.csv`: the episode metrics used for the published analyses.
- `wave_input_strata.csv`: wave identifiers and input-derived group assignments.
- `seed_by_stratum.csv`, `stratified_summary.csv`: seed means and group summaries.
- `paired_comparisons.csv`: paired method contrasts.
- `reward_decomposition.csv`: time, delivery and contention contributions.
- `unfinished_waves.csv`: incomplete-wave results.
- `protocol.json`: environment, wave panel, methods and checkpoint identifiers.
- `provenance.json`: the original panel-selection rule and current raw-file checksums.

The five-seed panel was fixed at the recorded analysis cutoff; seed 8191 was
excluded consistently across learned methods. The selection rule is retained
in `provenance.json`. Runtime logs, process state, execution-machine metadata
and duplicate worker exports are excluded. Simulation results and competition
analyses are in `../../../results/`.

Checkpoint `sha256` values identify the portable files supplied with this
release; `original_sha256` values identify the files used for evaluation.
Model and optimiser tensor values are unchanged.

From the repository root, regenerate the WMS figures and analysis tables with:

```bash
python scripts/plot_wms_results.py --output figs/wms
```
