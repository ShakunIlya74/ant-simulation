from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
import tomllib


@dataclass(slots=True)
class WorldConfig:
    width: int = 40
    height: int = 40
    nest_radius: int = 2
    food_patch_count: int = 3
    food_patch_radius: int = 2
    food_patch_amount: float = 60.0
    food_regeneration: float = 0.2

    def __post_init__(self) -> None:
        if self.width <= 4 or self.height <= 4:
            raise ValueError("world dimensions must be larger than 4x4")
        if self.nest_radius < 1:
            raise ValueError("nest_radius must be >= 1")
        if self.food_patch_count < 1:
            raise ValueError("food_patch_count must be >= 1")


@dataclass(slots=True)
class ColonyConfig:
    initial_workers: int = 30
    initial_food_store: float = 45.0
    queen_present: bool = True
    worker_reproduction_mode: str = "edge_case"
    egg_laying_rate: float = 2.4
    egg_food_cost: float = 0.2
    egg_half_saturation: float = 25.0
    egg_duration: int = 20
    larva_duration: int = 25
    pupa_duration: int = 20
    egg_mortality: float = 0.03
    larva_mortality: float = 0.08
    pupa_mortality: float = 0.04
    nursing_food_cost: float = 0.15
    nursing_effectiveness: float = 0.6
    worker_max_age: int = 500
    worker_base_mortality: float = 0.002
    starvation_collapse_ticks: int = 30

    def __post_init__(self) -> None:
        if self.initial_workers < 1:
            raise ValueError("initial_workers must be >= 1")
        if self.worker_reproduction_mode not in {"off", "edge_case"}:
            raise ValueError("worker_reproduction_mode must be 'off' or 'edge_case'")


@dataclass(slots=True)
class WorkersConfig:
    initial_energy: float = 18.0
    max_energy: float = 30.0
    metabolic_cost: float = 0.45
    rest_gain: float = 0.35
    eat_gain: float = 6.0
    food_pickup_amount: float = 1.0
    role_bias_sigma: float = 0.12
    low_energy_threshold: float = 9.0
    reproduction_energy_threshold: float = 24.0
    reproduction_food_threshold: float = 35.0
    reproduction_cost: float = 8.0
    reproduction_egg_yield: int = 1

    def __post_init__(self) -> None:
        if self.max_energy <= 0:
            raise ValueError("max_energy must be > 0")
        if self.initial_energy <= 0:
            raise ValueError("initial_energy must be > 0")


@dataclass(slots=True)
class CommunicationConfig:
    comm_eff: float = 0.85
    trail_deposit: float = 3.0
    trail_evaporation: float = 0.04
    trail_evaporation_penalty: float = 0.18
    trail_diffusion: float = 0.12
    trail_noise: float = 0.4
    recruitment_deposit: float = 4.5
    recruitment_evaporation: float = 0.2
    recruitment_diffusion: float = 0.04
    recruitment_radius: int = 2

    def __post_init__(self) -> None:
        if not 0.0 <= self.comm_eff <= 1.0:
            raise ValueError("comm_eff must be between 0 and 1")


@dataclass(slots=True)
class DecisionConfig:
    colony_priority: float = 0.72
    decision_noise: float = 0.2
    food_store_target: float = 60.0
    brood_priority_weight: float = 0.7
    energy_emergency_bias: float = 1.4

    def __post_init__(self) -> None:
        if not 0.0 <= self.colony_priority <= 1.0:
            raise ValueError("colony_priority must be between 0 and 1")


@dataclass(slots=True)
class ExperimentConfig:
    seed: int = 7
    max_steps: int = 400
    record_step_metrics: bool = True
    runs_per_combo: int = 3
    sweep_comm_eff: list[float] | None = None
    sweep_colony_priority: list[float] | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.runs_per_combo < 1:
            raise ValueError("runs_per_combo must be >= 1")


@dataclass(slots=True)
class SimulationConfig:
    world: WorldConfig
    colony: ColonyConfig
    workers: WorkersConfig
    communication: CommunicationConfig
    decision: DecisionConfig
    experiment: ExperimentConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_overrides(
        self,
        *,
        seed: int | None = None,
        comm_eff: float | None = None,
        colony_priority: float | None = None,
    ) -> "SimulationConfig":
        experiment = self.experiment if seed is None else replace(self.experiment, seed=seed)
        communication = (
            self.communication
            if comm_eff is None
            else replace(self.communication, comm_eff=comm_eff)
        )
        decision = (
            self.decision
            if colony_priority is None
            else replace(self.decision, colony_priority=colony_priority)
        )
        return SimulationConfig(
            world=replace(self.world),
            colony=replace(self.colony),
            workers=replace(self.workers),
            communication=communication,
            decision=decision,
            experiment=experiment,
        )

    def iter_sweep_cases(self) -> list[dict[str, Any]]:
        comm_values = self.experiment.sweep_comm_eff or [self.communication.comm_eff]
        priority_values = self.experiment.sweep_colony_priority or [
            self.decision.colony_priority
        ]
        cases: list[dict[str, Any]] = []
        seed_base = self.experiment.seed
        for comm_index, comm_eff in enumerate(comm_values):
            for priority_index, colony_priority in enumerate(priority_values):
                combo_offset = (comm_index * len(priority_values) + priority_index) * 1000
                for run_index in range(self.experiment.runs_per_combo):
                    seed = seed_base + combo_offset + run_index
                    cases.append(
                        {
                            "comm_eff": comm_eff,
                            "colony_priority": colony_priority,
                            "seed": seed,
                            "config": self.with_overrides(
                                seed=seed,
                                comm_eff=comm_eff,
                                colony_priority=colony_priority,
                            ),
                        }
                    )
        return cases


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "default.toml"


def load_config(path: str | Path | None = None) -> SimulationConfig:
    config_path = default_config_path() if path is None else Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    config = SimulationConfig(
        world=_load_section(raw, "world", WorldConfig),
        colony=_load_section(raw, "colony", ColonyConfig),
        workers=_load_section(raw, "workers", WorkersConfig),
        communication=_load_section(raw, "communication", CommunicationConfig),
        decision=_load_section(raw, "decision", DecisionConfig),
        experiment=_load_section(raw, "experiment", ExperimentConfig),
    )
    return _apply_sweep_defaults(config)


def _load_section(raw: dict[str, Any], name: str, cls: type[Any]) -> Any:
    return cls(**raw.get(name, {}))


def _apply_sweep_defaults(config: SimulationConfig) -> SimulationConfig:
    comm_eff = config.experiment.sweep_comm_eff[0] if config.experiment.sweep_comm_eff else config.communication.comm_eff
    colony_priority = (
        config.experiment.sweep_colony_priority[0]
        if config.experiment.sweep_colony_priority
        else config.decision.colony_priority
    )
    if (
        comm_eff == config.communication.comm_eff
        and colony_priority == config.decision.colony_priority
    ):
        return config
    return config.with_overrides(
        comm_eff=comm_eff,
        colony_priority=colony_priority,
    )
