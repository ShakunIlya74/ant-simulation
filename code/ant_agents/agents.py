from __future__ import annotations

from typing import TYPE_CHECKING

from mesa.discrete_space import CellAgent

from ant_agents.metrics import TASK_NAMES

if TYPE_CHECKING:
    from ant_agents.model import AntColonyModel


class QueenAgent(CellAgent):
    """Static queen marker used for visualization."""

    def __init__(self, model: "AntColonyModel", cell) -> None:
        super().__init__(model)
        self.cell = cell
        self.display_kind = "queen"


class BroodMarkerAgent(CellAgent):
    """Static brood stage marker used for visualization."""

    def __init__(self, model: "AntColonyModel", cell, stage: str) -> None:
        super().__init__(model)
        self.cell = cell
        self.stage = stage
        self.display_kind = stage
        self.count = 0


class WorkerAgent(CellAgent):
    """Simplified ant worker with utility-based task selection."""

    def __init__(self, model: "AntColonyModel", cell, energy: float, role_bias: float) -> None:
        super().__init__(model)
        self.cell = cell
        self.energy = energy
        self.age = 0
        self.role_bias = role_bias
        self.task_state = "idle"
        self.planned_action = "rest"
        self.last_utilities: dict[str, float] = {task: 0.0 for task in TASK_NAMES}
        self.carrying_food = 0.0
        self.distance_since_return = 0
        self.perceived_trail = 0.0
        self.perceived_recruitment = 0.0
        self.perceived_food = 0.0
        self.display_kind = "worker"

    @property
    def position(self) -> tuple[int, int]:
        if self.cell is None:
            raise RuntimeError("worker has no cell")
        return self.cell.coordinate

    def sense(self) -> None:
        if self.cell is None:
            return
        workers = self.model.config.workers
        self.age += 1
        self.energy = max(0.0, self.energy - workers.metabolic_cost)
        self.perceived_food = self.model.food_at(self.position)
        self.perceived_trail = self.model.perceive_signal(
            max(self.model.trail_at(coord) for coord in self.model.neighbor_coords(self.position, include_center=True))
        )
        self.perceived_recruitment = self.model.perceive_signal(
            max(
                self.model.recruitment_at(coord)
                for coord in self.model.neighbor_coords(self.position, include_center=True)
            )
        )
        if self.energy <= 0 or self._should_die():
            self.task_state = "idle"
            self.remove()
            self.model.colony.total_worker_deaths += 1

    def decide(self) -> None:
        if self.cell is None:
            return
        self.last_utilities = self.action_utilities()
        self.planned_action = max(self.last_utilities, key=self.last_utilities.get)

    def act(self) -> None:
        if self.cell is None:
            return
        action = self.planned_action
        self.task_state = action
        if action == "forage":
            self._act_forage()
        elif action == "follow_signal":
            self._act_follow_signal()
        elif action == "return_food":
            self._act_return_food()
        elif action == "nurse":
            self._act_nurse()
        elif action == "eat":
            self._act_eat()
        elif action == "rest":
            self._act_rest()
        elif action == "reproduce":
            self._act_reproduce()
        else:
            self._act_rest()

    def action_utilities(self) -> dict[str, float]:
        colony_priority = self.model.config.decision.colony_priority
        food_need = self.model.food_need()
        brood_need = self.model.brood_need()
        energy_need = self.model.energy_need(self.energy)
        at_nest = self.model.is_nest(self.position)
        on_food = self.model.food_at(self.position) > 0.0
        carrying = 1.0 if self.carrying_food > 0 else 0.0
        signal_strength = max(self.perceived_trail, self.perceived_recruitment)

        colony_scores = {
            "forage": 0.35 + food_need + max(self.role_bias, -0.15),
            "follow_signal": 0.2 + food_need + 1.1 * signal_strength + max(self.role_bias, -0.1),
            "return_food": 1.5 * carrying + 0.5 * food_need,
            "nurse": 0.25 + brood_need * self.model.config.decision.brood_priority_weight - 0.4 * carrying,
            "eat": 0.15 * energy_need,
            "rest": 0.1 * energy_need,
            "reproduce": -0.2 + 0.05 * brood_need,
            "idle": 0.0,
        }
        self_scores = {
            "forage": 0.1 - 0.6 * energy_need,
            "follow_signal": 0.12 - 0.55 * energy_need + 0.1 * signal_strength,
            "return_food": 0.15 + 0.1 * at_nest,
            "nurse": 0.05 - 0.35 * energy_need + 0.1 * at_nest,
            "eat": 1.2 * energy_need + 0.3 * at_nest + 0.35 * on_food,
            "rest": 0.95 * energy_need + 0.15 * at_nest,
            "reproduce": 0.8 if self._can_reproduce() else -1.0,
            "idle": 0.05,
        }
        role_adjustment = {
            "forage": self.role_bias,
            "follow_signal": 0.7 * self.role_bias,
            "return_food": 0.15 * self.role_bias,
            "nurse": -0.8 * self.role_bias,
            "eat": 0.0,
            "rest": 0.0,
            "reproduce": 0.0,
            "idle": 0.0,
        }

        totals: dict[str, float] = {}
        for action in TASK_NAMES:
            if action == "idle":
                continue
            total = (
                colony_priority * colony_scores[action]
                + (1.0 - colony_priority) * self_scores[action]
                + role_adjustment[action]
                + self.model.random.gauss(0.0, self.model.config.decision.decision_noise)
            )
            totals[action] = total

        emergency_bias = self.model.config.decision.energy_emergency_bias * energy_need
        totals["eat"] += emergency_bias
        totals["rest"] += emergency_bias * 0.6
        if self.carrying_food <= 0.0:
            totals["return_food"] -= 4.0
        if not at_nest:
            totals["nurse"] -= 0.6
        if not self._can_eat_here():
            totals["eat"] -= 1.1
        if not self._can_reproduce():
            totals["reproduce"] = -10.0
        if self.carrying_food > 0.0:
            totals["forage"] -= 2.0
            totals["follow_signal"] -= 2.2
            totals["nurse"] -= 1.0
            totals["reproduce"] -= 2.0
        return totals

    def _act_forage(self) -> None:
        if self.carrying_food > 0:
            self._act_return_food()
            return
        if self._harvest_food():
            return
        visible_food = self.model.best_food_coord(self.position)
        if visible_food is not None:
            self._move_toward(visible_food)
        else:
            self._move_exploratory()

    def _act_follow_signal(self) -> None:
        if self.carrying_food > 0:
            self._act_return_food()
            return
        self.model.recruitment_follow_attempts += 1
        target = self.model.best_signal_coord(self.position)
        if target is None:
            self._act_forage()
            return
        prior_strength = self.model.signal_strength(self.position)
        self._move_toward(target)
        if self._harvest_food():
            self.model.recruitment_follow_successes += 1
            return
        if self.model.signal_strength(self.position) >= prior_strength:
            self.model.recruitment_follow_successes += 1

    def _act_return_food(self) -> None:
        if self.carrying_food <= 0:
            self._act_forage()
            return
        self.model.emit_signal(self.position, self.model.config.communication.trail_deposit, "trail")
        if self.model.is_nest(self.position):
            self.model.colony.food_store += self.carrying_food
            self.model.colony.total_food_collected += self.carrying_food
            self.model.total_return_path += self.distance_since_return
            self.model.food_return_events += 1
            self.model.emit_signal(
                self.position,
                self.model.config.communication.recruitment_deposit,
                "recruitment",
                radius=self.model.config.communication.recruitment_radius,
            )
            self.carrying_food = 0.0
            self.distance_since_return = 0
            return
        self._move_toward(self.model.nest_center)
        if self.model.is_nest(self.position):
            self._act_return_food()

    def _act_nurse(self) -> None:
        if not self.model.is_nest(self.position):
            self._move_toward(self.model.nest_center)
            return
        if self.model.colony.larvae > 0 and self.model.colony.food_store >= self.model.config.colony.nursing_food_cost:
            self.model.colony.food_store -= self.model.config.colony.nursing_food_cost
            self.model.colony.nursing_actions += 1
        else:
            self._act_rest()

    def _act_eat(self) -> None:
        workers = self.model.config.workers
        if self.model.food_at(self.position) > 0.0 and self.carrying_food <= 0.0:
            consumed = self.model.harvest_food(self.position, workers.food_pickup_amount)
            if consumed > 0:
                self.energy = min(workers.max_energy, self.energy + workers.eat_gain)
                return
        if self.model.is_nest(self.position) and self.model.colony.food_store > 0:
            self.model.colony.food_store = max(0.0, self.model.colony.food_store - 1.0)
            self.energy = min(workers.max_energy, self.energy + workers.eat_gain)
            return
        self._move_toward(self.model.nest_center)

    def _act_rest(self) -> None:
        gain = self.model.config.workers.rest_gain
        if self.model.is_nest(self.position):
            self.energy = min(self.model.config.workers.max_energy, self.energy + gain)
        else:
            self.energy = min(self.model.config.workers.max_energy, self.energy + gain * 0.5)

    def _act_reproduce(self) -> None:
        if not self._can_reproduce():
            self._act_rest()
            return
        if not self.model.is_nest(self.position):
            self._move_toward(self.model.nest_center)
            return
        self.energy = max(0.0, self.energy - self.model.config.workers.reproduction_cost)
        self.model.colony.pending_worker_eggs += self.model.config.workers.reproduction_egg_yield
        self.model.colony.total_worker_reproduction_events += 1

    def _move_toward(self, target: tuple[int, int]) -> None:
        if self.cell is None:
            return
        if self.position == target:
            return
        candidates = self.model.neighbor_coords(self.position, include_center=False)
        best_distance = None
        best_coords: list[tuple[int, int]] = []
        for coord in candidates:
            distance = self.model.chebyshev_distance(coord, target)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_coords = [coord]
            elif distance == best_distance:
                best_coords.append(coord)
        if not best_coords:
            return
        chosen = self.model.random.choice(best_coords)
        self.cell = self.model.cell_for(chosen)
        self.distance_since_return += 1

    def _move_exploratory(self) -> None:
        candidates = self.model.neighbor_coords(self.position, include_center=False)
        if not candidates:
            return
        best_score = None
        best_coords: list[tuple[int, int]] = []
        for coord in candidates:
            score = (
                self.model.chebyshev_distance(coord, self.model.nest_center)
                + self.model.random.random()
                - 0.2 * self.model.signal_strength(coord)
            )
            if best_score is None or score > best_score:
                best_score = score
                best_coords = [coord]
            elif score == best_score:
                best_coords.append(coord)
        chosen = self.model.random.choice(best_coords)
        self.cell = self.model.cell_for(chosen)
        self.distance_since_return += 1

    def _harvest_food(self) -> bool:
        if self.carrying_food > 0.0:
            return False
        amount = self.model.harvest_food(self.position, self.model.config.workers.food_pickup_amount)
        if amount <= 0.0:
            return False
        self.carrying_food = amount
        self.model.emit_signal(
            self.position,
            self.model.config.communication.recruitment_deposit * 0.5,
            "recruitment",
        )
        return True

    def _should_die(self) -> bool:
        if self.age >= self.model.config.colony.worker_max_age:
            return True
        energy_need = self.model.energy_need(self.energy)
        age_risk = self.age / self.model.config.colony.worker_max_age
        probability = self.model.config.colony.worker_base_mortality * (
            1.0 + 2.5 * age_risk + 1.4 * energy_need
        )
        return self.model.random.random() < probability

    def _can_eat_here(self) -> bool:
        return self.model.food_at(self.position) > 0.0 or (
            self.model.is_nest(self.position) and self.model.colony.food_store > 0
        )

    def _can_reproduce(self) -> bool:
        workers = self.model.config.workers
        colony = self.model.colony
        return (
            colony.worker_reproduction_mode == "edge_case"
            and not colony.queen_present
            and self.model.is_nest(self.position)
            and self.energy >= workers.reproduction_energy_threshold
            and colony.food_store >= workers.reproduction_food_threshold
        )
