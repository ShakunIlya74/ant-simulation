from __future__ import annotations

import pytest

from ant_agents.config import (
    ColonyConfig,
    CommunicationConfig,
    DecisionConfig,
    ExperimentConfig,
    SimulationConfig,
    WorkersConfig,
    WorldConfig,
)


@pytest.fixture
def base_config() -> SimulationConfig:
    return SimulationConfig(
        world=WorldConfig(
            width=20,
            height=20,
            nest_radius=2,
            food_patch_count=2,
            food_patch_radius=1,
            food_patch_amount=20.0,
            food_regeneration=0.0,
        ),
        colony=ColonyConfig(
            initial_workers=6,
            initial_food_store=40.0,
            queen_present=True,
            worker_reproduction_mode="edge_case",
            egg_laying_rate=1.2,
            egg_food_cost=0.1,
            egg_half_saturation=20.0,
            egg_duration=3,
            larva_duration=3,
            pupa_duration=3,
            egg_mortality=0.0,
            larva_mortality=0.0,
            pupa_mortality=0.0,
            nursing_food_cost=0.05,
            nursing_effectiveness=1.0,
            worker_max_age=1000,
            worker_base_mortality=0.0,
            starvation_collapse_ticks=100,
        ),
        workers=WorkersConfig(
            initial_energy=18.0,
            max_energy=30.0,
            metabolic_cost=0.2,
            rest_gain=0.4,
            eat_gain=5.0,
            food_pickup_amount=1.0,
            role_bias_sigma=0.0,
            low_energy_threshold=9.0,
            reproduction_energy_threshold=24.0,
            reproduction_food_threshold=25.0,
            reproduction_cost=7.0,
            reproduction_egg_yield=1,
        ),
        communication=CommunicationConfig(
            comm_eff=1.0,
            trail_deposit=2.0,
            trail_evaporation=0.02,
            trail_evaporation_penalty=0.0,
            trail_diffusion=0.05,
            trail_noise=0.0,
            recruitment_deposit=3.0,
            recruitment_evaporation=0.05,
            recruitment_diffusion=0.02,
            recruitment_radius=1,
        ),
        decision=DecisionConfig(
            colony_priority=0.7,
            decision_noise=0.0,
            food_store_target=50.0,
            brood_priority_weight=0.8,
            energy_emergency_bias=1.2,
        ),
        experiment=ExperimentConfig(
            seed=17,
            max_steps=20,
            record_step_metrics=True,
            runs_per_combo=1,
            sweep_comm_eff=[1.0, 0.0],
            sweep_colony_priority=[1.0, 0.0],
        ),
    )
