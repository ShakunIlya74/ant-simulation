from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ant_agents.config import SimulationConfig


@dataclass(slots=True)
class ColonyState:
    food_store: float
    queen_present: bool
    worker_reproduction_mode: str
    egg_queue: deque[int] = field(default_factory=deque, repr=False)
    larva_queue: deque[int] = field(default_factory=deque, repr=False)
    pupa_queue: deque[int] = field(default_factory=deque, repr=False)
    eggs: int = 0
    larvae: int = 0
    pupae: int = 0
    starvation_ticks: int = 0
    nursing_actions: int = 0
    pending_worker_eggs: int = 0
    total_food_collected: float = 0.0
    total_adults_emerged: int = 0
    total_worker_deaths: int = 0
    total_queen_eggs: int = 0
    total_worker_reproduction_events: int = 0

    @classmethod
    def from_config(cls, config: SimulationConfig) -> "ColonyState":
        egg_queue = deque([0] * config.colony.egg_duration)
        larva_queue = deque([0] * config.colony.larva_duration)
        pupa_queue = deque([0] * config.colony.pupa_duration)
        return cls(
            food_store=config.colony.initial_food_store,
            queen_present=config.colony.queen_present,
            worker_reproduction_mode=config.colony.worker_reproduction_mode,
            egg_queue=egg_queue,
            larva_queue=larva_queue,
            pupa_queue=pupa_queue,
        )

    def refresh_counts(self) -> None:
        self.eggs = int(sum(self.egg_queue))
        self.larvae = int(sum(self.larva_queue))
        self.pupae = int(sum(self.pupa_queue))

    def brood_total(self) -> int:
        return self.eggs + self.larvae + self.pupae


@dataclass(slots=True)
class RunSummary:
    config_name: str
    seed: int
    steps_completed: int
    collapsed: bool
    collapse_step: int | None
    final_workers: int
    final_food_store: float
    total_food_collected: float
    adults_emerged: int
    communication_success_rate: float
    recruitment_success_rate: float
    path_inefficiency: float
    mean_worker_count: float
    mean_food_store: float
    comm_eff: float
    colony_priority: float
    output_dir: str

    def to_dict(self) -> dict[str, object]:
        return {
            "config_name": self.config_name,
            "seed": self.seed,
            "steps_completed": self.steps_completed,
            "collapsed": self.collapsed,
            "collapse_step": self.collapse_step,
            "final_workers": self.final_workers,
            "final_food_store": self.final_food_store,
            "total_food_collected": self.total_food_collected,
            "adults_emerged": self.adults_emerged,
            "communication_success_rate": self.communication_success_rate,
            "recruitment_success_rate": self.recruitment_success_rate,
            "path_inefficiency": self.path_inefficiency,
            "mean_worker_count": self.mean_worker_count,
            "mean_food_store": self.mean_food_store,
            "comm_eff": self.comm_eff,
            "colony_priority": self.colony_priority,
            "output_dir": self.output_dir,
        }

    @classmethod
    def empty(cls, config_name: str, seed: int, output_dir: Path) -> "RunSummary":
        return cls(
            config_name=config_name,
            seed=seed,
            steps_completed=0,
            collapsed=False,
            collapse_step=None,
            final_workers=0,
            final_food_store=0.0,
            total_food_collected=0.0,
            adults_emerged=0,
            communication_success_rate=0.0,
            recruitment_success_rate=0.0,
            path_inefficiency=0.0,
            mean_worker_count=0.0,
            mean_food_store=0.0,
            comm_eff=0.0,
            colony_priority=0.0,
            output_dir=str(output_dir),
        )
