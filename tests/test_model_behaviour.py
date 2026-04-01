from __future__ import annotations

from dataclasses import replace

from ant_agents.config import SimulationConfig
from ant_agents.model import AntColonyModel


def test_lifecycle_advances_to_new_adults(base_config: SimulationConfig) -> None:
    colony = replace(
        base_config.colony,
        initial_workers=4,
        initial_food_store=120.0,
        egg_laying_rate=4.0,
        egg_duration=1,
        larva_duration=1,
        pupa_duration=1,
    )
    experiment = replace(base_config.experiment, max_steps=5, record_step_metrics=False)
    config = SimulationConfig(
        world=base_config.world,
        colony=colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    model = AntColonyModel(config)
    initial_workers = model.worker_count()
    for _ in range(4):
        model.step()
    assert model.colony.total_adults_emerged > 0
    assert model.worker_count() > initial_workers


def test_low_energy_prefers_self_maintenance(base_config: SimulationConfig) -> None:
    model = AntColonyModel(base_config)
    worker = model.workers()[0]
    worker.energy = 1.0
    utilities = worker.action_utilities()
    assert utilities["eat"] > utilities["forage"]
    assert utilities["rest"] > utilities["follow_signal"]


def test_high_colony_priority_favors_colony_tasks(base_config: SimulationConfig) -> None:
    decision = replace(base_config.decision, colony_priority=1.0, decision_noise=0.0)
    colony = replace(base_config.colony, initial_food_store=1.0)
    config = SimulationConfig(
        world=base_config.world,
        colony=colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=decision,
        experiment=base_config.experiment,
    )
    model = AntColonyModel(config)
    worker = model.workers()[0]
    worker.energy = model.config.workers.max_energy
    utilities = worker.action_utilities()
    assert utilities["forage"] > utilities["eat"]


def test_communication_extremes_behave_as_expected(base_config: SimulationConfig) -> None:
    coord = (base_config.world.width // 2, base_config.world.height // 2)

    model_good = AntColonyModel(base_config)
    assert model_good.emit_signal(coord, 3.0, "trail")
    assert model_good.trail_at(coord) > 0
    assert model_good.perceive_signal(5.0) == 5.0

    communication = replace(base_config.communication, comm_eff=0.0)
    config_bad = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=communication,
        decision=base_config.decision,
        experiment=base_config.experiment,
    )
    model_bad = AntColonyModel(config_bad)
    assert not model_bad.emit_signal(coord, 3.0, "trail")
    assert model_bad.trail_at(coord) == 0.0
    assert model_bad.perceive_signal(5.0) == 0.0


def test_model_respects_max_steps_inside_step_loop(base_config: SimulationConfig) -> None:
    experiment = replace(base_config.experiment, max_steps=3)
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    model = AntColonyModel(config)
    while model.running:
        model.step()
    assert model.steps == 3
    assert not model.running
