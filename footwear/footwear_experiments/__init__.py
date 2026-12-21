"""WMS-demand-driven simulation experiments; original algorithms are reused."""

# The footwear experiment is a subproject of the main chord repository. The
# CHORD models, environment, and MILP helpers are shared with the parent
# package; add the repository root so `open_hyper_warehouse` resolves when
# scripts or tests are launched from this subdirectory.
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

PROTOCOL_VERSION = "footwear-unit-wave-v1"
