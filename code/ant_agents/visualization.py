from __future__ import annotations

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ant_agents.config import load_config
from ant_agents.model import AntColonyModel


def agent_portrayal(agent):
    state_colors = {
        "worker": "#5d4037",
        "queen": "#d4a017",
        "egg": "#f5f0d7",
        "larva": "#4caf50",
        "pupa": "#a23e48",
    }
    display_kind = getattr(agent, "display_kind", "worker")
    if display_kind == "queen":
        return {"color": state_colors["queen"], "size": 90, "marker": "*"}
    if display_kind in {"egg", "larva", "pupa"}:
        count = getattr(agent, "count", 0)
        return {
            "color": state_colors[display_kind],
            "size": 25 + min(count, 40) * 2.0,
            "marker": "s",
            "alpha": 0.25 if count == 0 else 0.85,
        }
    return {
        "color": state_colors["worker"],
        "size": 40 if agent.carrying_food <= 0 else 55,
        "marker": "o",
    }


def relabel_plot_legend(ax, label_map: dict[str, str]) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    mapped_labels = [label_map.get(label, label) for label in labels]
    ax.legend(handles, mapped_labels, loc="best")


def post_process_factory(
    *,
    title: str,
    ylabel: str,
    label_map: dict[str, str] | None = None,
):
    def _post_process(ax):
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        if label_map:
            relabel_plot_legend(ax, label_map)

    return _post_process


def build_page(config_path: str | Path | None = None):
    from mesa.visualization import SolaraViz, make_plot_component, make_space_component
    from mesa.visualization.components import PropertyLayerStyle

    config = load_config(config_path)
    model = AntColonyModel(config=config, seed=config.experiment.seed)

    def propertylayer_portrayal(layer):
        if layer.name == "nest":
            return PropertyLayerStyle(color="#f2dfc6", alpha=0.15, colorbar=False)
        if layer.name == "food":
            return PropertyLayerStyle(
                colormap="Greens",
                alpha=0.7,
                colorbar=False,
                vmin=0.0,
                vmax=max(1.0, config.world.food_patch_amount),
            )
        if layer.name == "trail":
            return PropertyLayerStyle(
                colormap="Blues",
                alpha=0.5,
                colorbar=False,
                vmin=0.0,
                vmax=max(0.35, config.communication.trail_deposit * 0.15),
            )
        if layer.name == "recruitment":
            return PropertyLayerStyle(
                colormap="Oranges",
                alpha=0.5,
                colorbar=False,
                vmin=0.0,
                vmax=max(0.015, config.communication.recruitment_deposit * 0.0035),
            )
        return None

    def space_post_process(ax):
        ax.set_title("Colony state, food, and signals")
        ax.set_xlabel("X coordinate")
        ax.set_ylabel("Y coordinate")
        ax.figure.subplots_adjust(right=0.76)
        handles = [
            Line2D([], [], marker="o", linestyle="None", color="#5d4037", markersize=7, label="Worker"),
            Line2D([], [], marker="*", linestyle="None", color="#d4a017", markersize=10, label="Queen"),
            Line2D([], [], marker="s", linestyle="None", color="#f5f0d7", markersize=7, label="Egg pool marker"),
            Line2D([], [], marker="s", linestyle="None", color="#4caf50", markersize=7, label="Larva pool marker"),
            Line2D([], [], marker="s", linestyle="None", color="#a23e48", markersize=7, label="Pupa pool marker"),
            Patch(facecolor="#f2dfc6", alpha=0.35, label="Nest area"),
            Patch(facecolor="#2e7d32", alpha=0.35, label="Food amount"),
            Patch(facecolor="#1565c0", alpha=0.6, label="Trail intensity"),
            Patch(facecolor="#ef6c00", alpha=0.7, label="Recruitment signal"),
        ]
        ax.legend(
            handles=handles,
            fontsize=7,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            framealpha=0.95,
        )
    food_label_map = {"food_store": "Food store"}
    population_label_map = {
        "worker_count": "Workers",
        "eggs": "Eggs",
        "larvae": "Larvae",
        "pupae": "Pupae (cocoon stage)",
    }
    task_share_label_map = {
        "task_share_forage": "Forage",
        "task_share_follow_signal": "Follow signal",
        "task_share_return_food": "Return food",
        "task_share_nurse": "Nurse",
        "task_share_eat": "Eat",
        "task_share_rest": "Rest",
    }

    components = [
        make_space_component(
            agent_portrayal,
            propertylayer_portrayal=propertylayer_portrayal,
            post_process=space_post_process,
            draw_grid=False,
        ),
        make_plot_component(
            ["food_store"],
            post_process=post_process_factory(
                title="Colony food store",
                ylabel="Food units",
                label_map=food_label_map,
            ),
        ),
        make_plot_component(
            ["worker_count", "eggs", "larvae", "pupae"],
            post_process=post_process_factory(
                title="Adults and brood counts",
                ylabel="Count",
                label_map=population_label_map,
            ),
        ),
        make_plot_component(
            [
                "task_share_forage",
                "task_share_follow_signal",
                "task_share_return_food",
                "task_share_nurse",
                "task_share_eat",
                "task_share_rest",
            ],
            post_process=post_process_factory(
                title="Worker task shares",
                ylabel="Workers (%)",
                label_map=task_share_label_map,
            ),
        ),
    ]
    return SolaraViz(model, components=components, name="Ant Colony ABM")
