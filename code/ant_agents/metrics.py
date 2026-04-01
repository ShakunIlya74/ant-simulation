from __future__ import annotations

from pathlib import Path

from mesa.datacollection import DataCollector

from ant_agents.state import RunSummary

TASK_NAMES = (
    "forage",
    "follow_signal",
    "return_food",
    "nurse",
    "eat",
    "rest",
    "reproduce",
    "idle",
)


def build_datacollector() -> DataCollector:
    model_reporters = {
        "step": lambda model: model.steps,
        "worker_count": lambda model: model.worker_count(),
        "food_store": lambda model: round(model.colony.food_store, 4),
        "eggs": lambda model: model.colony.eggs,
        "larvae": lambda model: model.colony.larvae,
        "pupae": lambda model: model.colony.pupae,
        "total_food_collected": lambda model: round(model.colony.total_food_collected, 4),
        "mean_energy": lambda model: round(model.mean_worker_energy(), 4),
        "communication_success_rate": lambda model: round(
            model.communication_success_rate(), 4
        ),
        "recruitment_success_rate": lambda model: round(
            model.recruitment_success_rate(), 4
        ),
        "path_inefficiency": lambda model: round(model.path_inefficiency(), 4),
    }
    for task in TASK_NAMES:
        model_reporters[f"task_{task}"] = (
            lambda model, task_name=task: model.task_distribution().get(task_name, 0)
        )
        model_reporters[f"task_share_{task}"] = (
            lambda model, task_name=task: model.task_share_distribution().get(task_name, 0.0)
        )
    return DataCollector(model_reporters=model_reporters)


def summarize_model(model, output_dir: Path, config_name: str) -> RunSummary:
    frame = model.datacollector.get_model_vars_dataframe()
    if frame.empty:
        return RunSummary.empty(config_name=config_name, seed=model.seed_value, output_dir=output_dir)
    return RunSummary(
        config_name=config_name,
        seed=model.seed_value,
        steps_completed=int(model.steps),
        collapsed=model.collapsed,
        collapse_step=model.collapse_step,
        final_workers=model.worker_count(),
        final_food_store=round(model.colony.food_store, 4),
        total_food_collected=round(model.colony.total_food_collected, 4),
        adults_emerged=model.colony.total_adults_emerged,
        communication_success_rate=round(model.communication_success_rate(), 4),
        recruitment_success_rate=round(model.recruitment_success_rate(), 4),
        path_inefficiency=round(model.path_inefficiency(), 4),
        mean_worker_count=round(float(frame["worker_count"].mean()), 4),
        mean_food_store=round(float(frame["food_store"].mean()), 4),
        comm_eff=model.config.communication.comm_eff,
        colony_priority=model.config.decision.colony_priority,
        output_dir=str(output_dir),
    )
