from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from mesa import Model
from mesa.discrete_space import OrthogonalMooreGrid

from ant_agents.agents import BroodMarkerAgent, QueenAgent, WorkerAgent
from ant_agents.config import SimulationConfig, load_config
from ant_agents.metrics import TASK_NAMES, build_datacollector
from ant_agents.state import ColonyState


class AntColonyModel(Model):
    """Simplified 2D ant colony model with communication and cooperation controls."""

    def __init__(
        self,
        config: SimulationConfig | str | Path | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        self.config = load_config(config) if isinstance(config, (str, Path)) or config is None else config
        seed_value = self.config.experiment.seed if seed is None else seed
        super().__init__(rng=seed_value)
        self.seed_value = seed_value
        self.running = True
        self.collapsed = False
        self.collapse_step: int | None = None

        self.grid = OrthogonalMooreGrid(
            (self.config.world.width, self.config.world.height),
            torus=False,
            random=self.random,
        )
        self.grid.create_property_layer("nest", default_value=0.0)
        self.grid.create_property_layer("food", default_value=0.0)
        self.grid.create_property_layer("trail", default_value=0.0)
        self.grid.create_property_layer("recruitment", default_value=0.0)
        self.nest_layer = self.grid.nest
        self.food_layer = self.grid.food
        self.trail_layer = self.grid.trail
        self.recruitment_layer = self.grid.recruitment

        self.food_capacity = np.zeros_like(self.food_layer.data, dtype=float)
        self.nest_center = (
            self.config.world.width // 2,
            self.config.world.height // 2,
        )
        self.nest_coords: set[tuple[int, int]] = set()
        self.signal_attempts = 0
        self.signal_successes = 0
        self.signal_detection_attempts = 0
        self.signal_detection_successes = 0
        self.recruitment_follow_attempts = 0
        self.recruitment_follow_successes = 0
        self.food_return_events = 0
        self.total_return_path = 0.0
        self.colony = ColonyState.from_config(self.config)
        self.datacollector = build_datacollector()
        self.queen_agent: QueenAgent | None = None
        self.brood_markers: dict[str, BroodMarkerAgent] = {}

        self._initialize_environment()
        self._spawn_colony_markers()
        self._spawn_initial_workers()
        self.colony.refresh_counts()
        self._sync_colony_markers()
        self.datacollector.collect(self)

    def step(self) -> None:
        if not self.running:
            return
        self.colony.nursing_actions = 0
        workers = list(self.workers())
        self.random.shuffle(workers)
        for worker in workers:
            worker.sense()
        workers = list(self.workers())
        self.random.shuffle(workers)
        for worker in workers:
            worker.decide()
        workers = list(self.workers())
        self.random.shuffle(workers)
        for worker in workers:
            worker.act()
        self._update_environment()
        self._update_demography()
        self._update_collapse_state()
        self.datacollector.collect(self)
        if not self.collapsed and self.steps >= self.config.experiment.max_steps:
            self.running = False

    def workers(self) -> list[WorkerAgent]:
        return [agent for agent in self.agents if isinstance(agent, WorkerAgent)]

    def worker_count(self) -> int:
        return len(self.workers())

    def mean_worker_energy(self) -> float:
        workers = self.workers()
        if not workers:
            return 0.0
        return float(sum(worker.energy for worker in workers) / len(workers))

    def food_need(self) -> float:
        target = max(self.config.decision.food_store_target, 1.0)
        return max(0.0, min(1.5, (target - self.colony.food_store) / target))

    def brood_need(self) -> float:
        baseline = max(1, self.config.colony.initial_workers)
        return min(1.5, self.colony.brood_total() / baseline)

    def energy_need(self, energy: float) -> float:
        return max(0.0, min(1.5, 1.0 - energy / self.config.workers.max_energy))

    def cell_for(self, coord: tuple[int, int]):
        return self.grid._cells[coord]

    def neighbor_coords(
        self,
        coord: tuple[int, int],
        *,
        include_center: bool = False,
        radius: int = 1,
    ) -> list[tuple[int, int]]:
        cells = self.cell_for(coord).get_neighborhood(radius=radius, include_center=include_center)
        return [cell.coordinate for cell in cells.cells]

    def chebyshev_distance(self, left: tuple[int, int], right: tuple[int, int]) -> int:
        return max(abs(left[0] - right[0]), abs(left[1] - right[1]))

    def is_nest(self, coord: tuple[int, int]) -> bool:
        return coord in self.nest_coords

    def food_at(self, coord: tuple[int, int]) -> float:
        return float(self.food_layer.data[coord])

    def trail_at(self, coord: tuple[int, int]) -> float:
        return float(self.trail_layer.data[coord])

    def recruitment_at(self, coord: tuple[int, int]) -> float:
        return float(self.recruitment_layer.data[coord])

    def signal_strength(self, coord: tuple[int, int]) -> float:
        return self.trail_at(coord) + self.recruitment_at(coord)

    def perceive_signal(self, value: float) -> float:
        self.signal_detection_attempts += 1
        if self.random.random() > self.config.communication.comm_eff:
            return 0.0
        self.signal_detection_successes += 1
        noise_scale = self.config.communication.trail_noise * (1.0 - self.config.communication.comm_eff)
        noisy = value + self.random.gauss(0.0, noise_scale)
        return max(0.0, noisy)

    def emit_signal(
        self,
        coord: tuple[int, int],
        amount: float,
        channel: str,
        *,
        radius: int = 0,
    ) -> bool:
        self.signal_attempts += 1
        if self.random.random() > self.config.communication.comm_eff:
            return False
        self.signal_successes += 1
        layer = self.trail_layer if channel == "trail" else self.recruitment_layer
        coords = self._coords_within_radius(coord, radius)
        for target in coords:
            layer.data[target] += amount / max(1, len(coords))
        return True

    def harvest_food(self, coord: tuple[int, int], amount: float) -> float:
        available = float(self.food_layer.data[coord])
        harvested = min(available, amount)
        if harvested > 0:
            self.food_layer.data[coord] = available - harvested
        return harvested

    def best_signal_coord(self, origin: tuple[int, int]) -> tuple[int, int] | None:
        best_coord = None
        best_value = 0.0
        for coord in self.neighbor_coords(origin, include_center=True):
            value = self.signal_strength(coord)
            if value > best_value:
                best_value = value
                best_coord = coord
        return best_coord

    def best_food_coord(self, origin: tuple[int, int]) -> tuple[int, int] | None:
        best_coord = None
        best_value = 0.0
        for coord in self.neighbor_coords(origin, include_center=True):
            value = self.food_at(coord)
            if value > best_value:
                best_value = value
                best_coord = coord
        return best_coord

    def communication_success_rate(self) -> float:
        total = self.signal_attempts + self.signal_detection_attempts
        if total == 0:
            return 0.0
        return (self.signal_successes + self.signal_detection_successes) / total

    def recruitment_success_rate(self) -> float:
        if self.recruitment_follow_attempts == 0:
            return 0.0
        return self.recruitment_follow_successes / self.recruitment_follow_attempts

    def path_inefficiency(self) -> float:
        if self.food_return_events == 0:
            return 0.0
        return self.total_return_path / self.food_return_events

    def task_distribution(self) -> dict[str, int]:
        distribution = {task: 0 for task in TASK_NAMES}
        for worker in self.workers():
            distribution[worker.task_state] = distribution.get(worker.task_state, 0) + 1
        return distribution

    def task_share_distribution(self) -> dict[str, float]:
        distribution = self.task_distribution()
        worker_count = max(1, self.worker_count())
        return {
            task: round(100.0 * count / worker_count, 4)
            for task, count in distribution.items()
        }

    def _initialize_environment(self) -> None:
        self._initialize_nest()
        self._initialize_food_patches()

    def _initialize_nest(self) -> None:
        radius = self.config.world.nest_radius
        for x in range(self.nest_center[0] - radius, self.nest_center[0] + radius + 1):
            for y in range(self.nest_center[1] - radius, self.nest_center[1] + radius + 1):
                if 0 <= x < self.config.world.width and 0 <= y < self.config.world.height:
                    coord = (x, y)
                    self.nest_layer.data[coord] = 1.0
                    self.nest_coords.add(coord)

    def _initialize_food_patches(self) -> None:
        centers: list[tuple[int, int]] = []
        attempts = 0
        while len(centers) < self.config.world.food_patch_count and attempts < 1000:
            attempts += 1
            candidate = (
                self.random.randrange(self.config.world.width),
                self.random.randrange(self.config.world.height),
            )
            if self.chebyshev_distance(candidate, self.nest_center) <= (
                self.config.world.nest_radius + self.config.world.food_patch_radius + 4
            ):
                continue
            if any(self.chebyshev_distance(candidate, center) < self.config.world.food_patch_radius * 2 + 3 for center in centers):
                continue
            centers.append(candidate)

        patch_radius = self.config.world.food_patch_radius
        for center in centers:
            for coord in self._coords_within_radius(center, patch_radius):
                distance = self.chebyshev_distance(coord, center)
                multiplier = max(0.25, 1.0 - 0.2 * distance)
                amount = self.config.world.food_patch_amount * multiplier
                self.food_layer.data[coord] += amount
                self.food_capacity[coord] += amount

    def _spawn_initial_workers(self) -> None:
        nest_cells = [self.cell_for(coord) for coord in self.nest_coords]
        for _ in range(self.config.colony.initial_workers):
            cell = self.random.choice(nest_cells)
            energy = self.config.workers.initial_energy + self.random.uniform(-1.0, 1.0)
            role_bias = self.random.gauss(0.0, self.config.workers.role_bias_sigma)
            WorkerAgent(self, cell, energy=energy, role_bias=role_bias)

    def _spawn_colony_markers(self) -> None:
        if self.colony.queen_present:
            self.queen_agent = QueenAgent(self, self.cell_for(self.nest_center))
        marker_positions = {
            "egg": (self.nest_center[0] - 1, self.nest_center[1]),
            "larva": (self.nest_center[0], self.nest_center[1] - 1),
            "pupa": (self.nest_center[0] + 1, self.nest_center[1]),
        }
        for stage, coord in marker_positions.items():
            clamped_coord = (
                min(max(coord[0], 0), self.config.world.width - 1),
                min(max(coord[1], 0), self.config.world.height - 1),
            )
            self.brood_markers[stage] = BroodMarkerAgent(
                self,
                self.cell_for(clamped_coord),
                stage=stage,
            )

    def _sync_colony_markers(self) -> None:
        counts = {
            "egg": self.colony.eggs,
            "larva": self.colony.larvae,
            "pupa": self.colony.pupae,
        }
        for stage, marker in self.brood_markers.items():
            marker.count = counts.get(stage, 0)

    def _update_environment(self) -> None:
        self._diffuse_and_decay(self.trail_layer.data, is_trail=True)
        self._diffuse_and_decay(self.recruitment_layer.data, is_trail=False)
        if self.config.world.food_regeneration > 0:
            regenerated = np.minimum(
                self.food_capacity,
                self.food_layer.data + self.config.world.food_regeneration,
            )
            self.food_layer.data[:] = regenerated

    def _diffuse_and_decay(self, layer: np.ndarray, *, is_trail: bool) -> None:
        if layer.size == 0:
            return
        base_diffusion = (
            self.config.communication.trail_diffusion
            if is_trail
            else self.config.communication.recruitment_diffusion
        )
        base_evaporation = (
            self.config.communication.trail_evaporation
            if is_trail
            else self.config.communication.recruitment_evaporation
        )
        if is_trail:
            base_evaporation += self.config.communication.trail_evaporation_penalty * (
                1.0 - self.config.communication.comm_eff
            )
        padded = np.pad(layer, 1, mode="constant", constant_values=0.0)
        neighborhood_sum = np.zeros_like(layer)
        for x_offset in range(3):
            for y_offset in range(3):
                neighborhood_sum += padded[x_offset : x_offset + layer.shape[0], y_offset : y_offset + layer.shape[1]]
        neighborhood_average = neighborhood_sum / 9.0
        layer[:] = (1.0 - base_diffusion) * layer + base_diffusion * neighborhood_average
        layer *= max(0.0, 1.0 - base_evaporation)
        if is_trail and self.config.communication.comm_eff < 1.0:
            layer += np.random.default_rng(self.seed_value + self.steps).normal(
                0.0,
                self.config.communication.trail_noise * (1.0 - self.config.communication.comm_eff) * 0.02,
                size=layer.shape,
            )
            layer[:] = np.clip(layer, 0.0, None)

    def _update_demography(self) -> None:
        new_eggs = self._queen_egg_laying()
        new_eggs += self.colony.pending_worker_eggs
        self.colony.pending_worker_eggs = 0
        self.colony.egg_queue.append(new_eggs)
        eggs_to_larvae = self.colony.egg_queue.popleft()
        larvae_added = self._apply_stage_survival(eggs_to_larvae, self.config.colony.egg_mortality)
        self.colony.larva_queue.append(larvae_added)
        larvae_to_pupae = self.colony.larva_queue.popleft()
        care_ratio = min(
            1.0,
            self.colony.nursing_actions / max(1, self.colony.larvae or larvae_to_pupae),
        )
        larva_mortality = max(
            0.0,
            self.config.colony.larva_mortality
            * (1.0 - care_ratio * self.config.colony.nursing_effectiveness),
        )
        pupae_added = self._apply_stage_survival(larvae_to_pupae, larva_mortality)
        self.colony.pupa_queue.append(pupae_added)
        pupae_to_adults = self.colony.pupa_queue.popleft()
        adults = self._apply_stage_survival(pupae_to_adults, self.config.colony.pupa_mortality)
        if adults > 0:
            self._spawn_workers(adults)
        self.colony.total_adults_emerged += adults
        self.colony.refresh_counts()
        self._sync_colony_markers()

    def _queen_egg_laying(self) -> int:
        if not self.colony.queen_present or self.config.colony.egg_laying_rate <= 0:
            return 0
        food_store = max(self.colony.food_store, 0.0)
        half_sat = max(self.config.colony.egg_half_saturation, 1e-6)
        laying_rate = self.config.colony.egg_laying_rate * food_store / (food_store + half_sat)
        eggs = int(laying_rate)
        if self.random.random() < laying_rate - eggs:
            eggs += 1
        if eggs > 0:
            self.colony.food_store = max(
                0.0,
                self.colony.food_store - eggs * self.config.colony.egg_food_cost,
            )
            self.colony.total_queen_eggs += eggs
        return eggs

    def _apply_stage_survival(self, count: int, mortality: float) -> int:
        survivors = 0
        for _ in range(max(0, count)):
            if self.random.random() >= mortality:
                survivors += 1
        return survivors

    def _spawn_workers(self, count: int) -> None:
        nest_cells = [self.cell_for(coord) for coord in self.nest_coords]
        for _ in range(count):
            cell = self.random.choice(nest_cells)
            role_bias = self.random.gauss(0.0, self.config.workers.role_bias_sigma)
            energy = self.config.workers.initial_energy
            WorkerAgent(self, cell, energy=energy, role_bias=role_bias)

    def _update_collapse_state(self) -> None:
        if self.colony.food_store <= 0:
            self.colony.starvation_ticks += 1
        else:
            self.colony.starvation_ticks = 0
        workers_gone = self.worker_count() == 0
        brood_gone = self.colony.brood_total() == 0
        starved_out = self.colony.starvation_ticks >= self.config.colony.starvation_collapse_ticks
        if (workers_gone and brood_gone) or starved_out:
            self.running = False
            self.collapsed = True
            self.collapse_step = self.steps

    def _coords_within_radius(
        self, center: tuple[int, int], radius: int
    ) -> list[tuple[int, int]]:
        coords: list[tuple[int, int]] = []
        for x in range(center[0] - radius, center[0] + radius + 1):
            for y in range(center[1] - radius, center[1] + radius + 1):
                if 0 <= x < self.config.world.width and 0 <= y < self.config.world.height:
                    coords.append((x, y))
        return coords

    def model_dump(self) -> dict[str, Any]:
        return {
            "seed": self.seed_value,
            "steps": self.steps,
            "collapsed": self.collapsed,
            "collapse_step": self.collapse_step,
            "worker_count": self.worker_count(),
            "food_store": self.colony.food_store,
            "brood": {
                "eggs": self.colony.eggs,
                "larvae": self.colony.larvae,
                "pupae": self.colony.pupae,
            },
        }
