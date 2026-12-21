from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Core6Block:
    name: str
    scenarios: tuple[str, ...]
    engineering_question: str


# Locked six-scenario protocol used by the study and production-scale runs.
CORE6_BLOCKS = (
    Core6Block(
        "nominal_and_cardinality_transfer",
        ("in_distribution", "unseen_small", "unseen_large"),
        "Can one released controller operate at unseen team and backlog sizes?",
    ),
    Core6Block(
        "typed_resource_imbalance",
        ("agv_heavy_ratio",),
        "Can dispatch account for a picker-scarce team composition?",
    ),
    Core6Block(
        "task_set_dynamics",
        ("fixed_team_dynamic_orders",),
        "Can dispatch handle a changing task set under a fixed team?",
    ),
    Core6Block(
        "coalition_reconfiguration",
        ("robot_breakdown",),
        "Does the service coalition reconfigure after interruption and restoration?",
    ),
)


CORE6_PRELIMINARY_SEEDS = (1, 45, 789)
CORE6_FORMAL_SEEDS = (1, 45, 789, 2027, 4096, 8191)


# Values are simulator regimes, not claims that one step equals a universal
# physical unit.  A study must cite the source used to calibrate each range.
REALISM_ASSUMPTIONS = {
    "order_process": {
        "implementation": "stochastic arrivals and cancellations within the selected regimes",
        "reporting_obligation": "report the chosen step-to-minute mapping and cite the order-log source",
    },
    "robot_availability": {
        "implementation": "stochastic joins/leaves plus scheduled AGV failure and later repair",
        "reporting_obligation": "map probabilities and repair duration to maintenance/charging records",
    },
    "human_service": {
        "implementation": "bounded stochastic pick delay",
        "reporting_obligation": "justify delay ranges with time-study data or literature",
    },
    "order_cancellation": {
        "implementation": "per-step cancellation hazard before pickup",
        "reporting_obligation": "report sensitivity and the implied episode-level cancellation rate",
    },
    "layout": {
        "implementation": "the configured warehouse grid used by the six evaluation regimes",
        "reporting_obligation": "publish the map dimensions and depot rules",
    },
}


PRIMARY_METRICS = (
    "service_level",
    "throughput_per_100_steps",
    "deadline_miss_rate",
    "mean_flow_time",
)

SECONDARY_METRICS = (
    "travel_per_delivery",
    "utilization",
    "contention_per_delivery",
    "unserved_orders",
    "agent_joins",
    "agent_leaves",
    "forced_failures",
    "repairs",
    "candidate_coalitions_per_step",
    "selected_coalitions_per_step",
    "masked_coalitions_per_step",
    "reservation_rounds_per_step",
    "decoder_latency_ms_per_step",
)


def all_core6_scenarios() -> list[str]:
    return [scenario for block in CORE6_BLOCKS for scenario in block.scenarios]


def core6_core6_scenarios() -> list[str]:
    return all_core6_scenarios()


def protocol_scenarios(name: str) -> list[str]:
    if name == "core6":
        return core6_core6_scenarios()
    raise KeyError(f"unknown CORE6 scenario set {name!r}")


def protocol_blocks(name: str) -> tuple[Core6Block, ...]:
    if name == "core6":
        return CORE6_BLOCKS
    raise KeyError(f"unknown CORE6 scenario set {name!r}")


def infer_protocol(scenarios: list[str]) -> str:
    if scenarios == core6_core6_scenarios():
        return "core6"
    raise ValueError("evaluation scenarios must exactly match the locked Core-6 order")


def validate_core6_protocol() -> None:
    scenarios = all_core6_scenarios()
    if len(scenarios) != len(set(scenarios)):
        raise ValueError("CORE6 scenario blocks must be disjoint")
    required = {
        "in_distribution",
        "unseen_small",
        "unseen_large",
        "agv_heavy_ratio",
        "fixed_team_dynamic_orders",
        "robot_breakdown",
    }
    if len(scenarios) != 6 or set(scenarios) != required:
        raise ValueError("CORE6 Core-6 protocol drifted from the locked scenario set")
