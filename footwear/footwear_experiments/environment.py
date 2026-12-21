"""Inject recorded unit tasks while preserving the original assignment dynamics."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import numpy as np

from open_hyper_warehouse.config import EnvConfig
from open_hyper_warehouse.env import OpenWarehouseEnv, TaskState, TaskStage
from .dataset import GridMapping, Wave, json_hash


@dataclass(frozen=True)
class ExperimentSettings:
    horizon: int = 1024
    agvs: int = 12
    pickers: int = 6
    initial_jitter: int = 2
    service_delay_min: int = 0
    service_delay_max: int = 1

    def validate(self):
        if self.horizon < 1 or self.agvs < 1 or self.pickers < 1 or self.initial_jitter < 0:
            raise ValueError("Invalid horizon, resource counts, or starting-position jitter.")
        if not 0 <= self.service_delay_min <= self.service_delay_max:
            raise ValueError("Invalid service-delay interval.")


def make_env_config(base: EnvConfig, grid: GridMapping, settings: ExperimentSettings) -> EnvConfig:
    settings.validate()
    if settings.agvs > base.max_agvs or settings.pickers > base.max_pickers:
        raise ValueError("Resource counts cannot expand checkpoint padding capacities.")
    cfg = replace(base, width=grid.width, height=grid.height,
                  initial_agvs_min=settings.agvs, initial_agvs_max=settings.agvs,
                  initial_pickers_min=settings.pickers, initial_pickers_max=settings.pickers,
                  initial_tasks_min=0, initial_tasks_max=0, episode_steps=settings.horizon,
                  order_arrival_rate=0.0, order_cancel_probability=0.0,
                  agent_join_probability=0.0, agent_leave_probability=0.0,
                  deadline_min=settings.horizon+1, deadline_max=settings.horizon+1,
                  picker_service_delay_min=settings.service_delay_min,
                  picker_service_delay_max=settings.service_delay_max,
                  arrival_profile="stationary", task_hotspot_probability=0.0,
                  scheduled_breakdown_step=-1, scheduled_breakdown_count=0,
                  scheduled_repair_step=-1, scheduled_repair_count=0)
    cfg.validate()
    return cfg


class FootwearWaveEnv(OpenWarehouseEnv):
    def __init__(self, base: EnvConfig, grid: GridMapping, settings: ExperimentSettings,
                 wave: Wave, seed=0):
        self.grid, self.settings, self.wave = grid, settings, wave
        super().__init__(make_env_config(base, grid, settings), seed)
        self.finished = False

    def reset(self, seed=None):
        if not self.wave.tasks or len(self.wave.tasks) > self.cfg.max_tasks:
            raise ValueError("A whole wave must fit; no silent truncation or task dropping.")
        identities = [t.task_id for t in self.wave.tasks]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate task identities.")
        for t in self.wave.tasks:
            if t.quantity != 1 or t.level not in (1, 2):
                raise ValueError("Wave is outside the manual unit-task protocol.")
            if not (0 <= t.pickup_x < self.cfg.width and 0 <= t.pickup_y < self.cfg.height):
                raise ValueError("Task coordinate is outside the grid.")
        super().reset(seed)
        # Give all policies the same reproducible, non-degenerate initial layout.
        for slot, agent in enumerate(self.agents):
            if agent.active:
                rng = self._event_rng(900, slot)
                radius = self.settings.initial_jitter
                dx, dy = rng.integers(-radius, radius+1, size=2)
                agent.x = int(np.clip(self.grid.depot_x+dx, 0, self.cfg.width-1))
                agent.y = int(np.clip(self.grid.depot_y+dy, 0, self.cfg.height-1))
        ordered = [self.wave.tasks[int(i)] for i in self._event_rng(901).permutation(len(self.wave.tasks))]
        for slot, unit in enumerate(ordered):
            self.tasks[slot] = TaskState(
                active=True, x=unit.pickup_x, y=unit.pickup_y,
                goal_x=self.grid.depot_x, goal_y=self.grid.depot_y,
                priority=1.0, deadline=self.settings.horizon+1, created_at=0,
                order_id=unit.task_id)
        n = len(ordered)
        self.next_order_id = max(identities)+1
        self.episode_metrics.update(orders_created=float(n), orders_offered=float(n), max_backlog=float(n))
        self.completed_at = {}
        self.partial_commitment_steps = 0
        self.finished = False
        self.initial_state_hash = json_hash({
            "wave": self.wave.number, "seed": self.seed_value,
            "environment": asdict(self.cfg),
            "agents": [asdict(a) for a in self.agents],
            "tasks": [asdict(t) for t in self.tasks]})
        return self.observe()

    def step(self, actions):
        if self.finished:
            raise RuntimeError("Episode has terminated; call reset before stepping again.")
        before = {t.order_id for t in self.tasks if t.active}
        obs, reward, horizon_done, info = super().step(actions)
        after = {t.order_id for t in self.tasks if t.active}
        for task_id in before-after:
            if task_id in self.completed_at:
                raise AssertionError("A unit task was counted twice.")
            self.completed_at[task_id] = self.time
        n, completed = len(self.wave.tasks), len(self.completed_at)
        if any(info[k] != 0 for k in ("deadline_misses", "cancellations", "agent_joins", "agent_leaves")):
            raise AssertionError("Unexpected synthetic event in recorded-wave experiment.")
        if completed != int(info["deliveries"]) or completed+len(after) != n:
            raise AssertionError("Input demand is not conserved.")
        self.partial_commitment_steps += sum(
            t.active and t.stage == TaskStage.WAITING and ((t.agv_slot >= 0) != (t.picker_slot >= 0))
            for t in self.tasks)
        self.finished = horizon_done or completed == n

        info.update(completion_ratio=completed/n, service_level=completed/n,
                    throughput_per_100_steps=100.0*completed/self.time,
                    mean_active_agents=info["active_agent_steps"]/self.time,
                    mean_flow_time=sum(self.completed_at.values())/max(completed, 1),
                    unserved_orders=float(n-completed), partial_commitment_steps=self.partial_commitment_steps)
        return obs, reward, self.finished, info

    def result(self) -> dict:
        if not self.finished:
            raise RuntimeError("Only complete or horizon-censored episodes may be recorded.")
        n, k = len(self.wave.tasks), len(self.completed_at)
        flow = sum(self.completed_at.values())
        metrics = self.episode_metrics
        return {
            "wave_number": self.wave.number, "creation_date": self.wave.creation_date,
            "split": self.wave.split, "episode_seed": self.seed_value,
            "initial_state_hash": self.initial_state_hash,
            "input_units": n, "completed_units": k, "unserved_units": n-k,
            "completion_fraction": k/n, "all_completed": int(k == n),
            "transitions": self.time, "horizon": self.settings.horizon,
            "makespan_steps": self.time if k == n else None,
            "capped_makespan_steps": self.time,
            "mean_completed_flow_steps": flow/k if k else None,
            "restricted_mean_flow_steps": (flow+(n-k)*self.time)/n,
            "throughput_per_100_steps": 100.0*k/self.time,
            "travel_grid_steps": metrics["travel"],
            "travel_per_completed_unit": metrics["travel"]/k if k else None,
            "contentions": metrics["contentions"],
            "partial_commitment_steps": self.partial_commitment_steps,
            "utilization": metrics["busy_agent_steps"]/max(metrics["active_agent_steps"], 1),
            "reward": metrics["return"],
            "task_completion_steps": {
                str(t.task_id): self.completed_at.get(t.task_id) for t in self.wave.tasks},
        }
