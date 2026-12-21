# Mechanism ablation results

This directory combines the six-seed full CHORD result already stored under `../main_comparison/chord_mappo` with three six-seed decoder/capacity ablations:

- `chord_no_reservation`: no capacity context and no joint reservation;
- `chord_capacity_factorized`: capacity context with independent actions;
- `chord_no_capacity`: joint reservation with capacity descriptors removed.

The locked evaluation scenarios are `in_distribution`, `agv_heavy_ratio`, and `robot_breakdown`. Use `summary_tables/ablation_comparison.csv` for the summary table and `aggregate/` for seed-level uncertainty and paired tests. Original experiment folders remain unchanged.
