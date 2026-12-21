# Third-party baseline runtime

`mohito-public/` contains the MOHITO runtime used by the warehouse adapter.
The upstream repository and pinned revision are recorded in
`mohito-public/UPSTREAM_SOURCE.txt`. The package declares AGPL-3.0-or-later;
its licence text is in `mohito-public/LICENSE-AGPL-3.0.txt`.

`open_hyper_warehouse/mohito_official.py` imports the upstream Actor, Critic
and GNN implementation and supplies the warehouse observation and inactive-slot
adapter. The upstream dependency lockfile is retained for reproducibility.
