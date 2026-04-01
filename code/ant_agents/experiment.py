from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ant-agents-mplconfig"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ant_agents.config import SimulationConfig, load_config
from ant_agents.metrics import summarize_model
from ant_agents.model import AntColonyModel
from ant_agents.state import RunSummary


def run_headless(
    config: SimulationConfig | str | Path | None = None,
    *,
    output_root: str | Path | None = None,
    config_name: str | None = None,
) -> tuple[AntColonyModel, RunSummary, Path]:
    resolved_config = load_config(config) if isinstance(config, (str, Path)) or config is None else config
    label = config_name or _config_label(config)
    output_dir = _make_output_dir(_resolve_output_root(output_root), label, resolved_config.experiment.seed)
    model = AntColonyModel(resolved_config, seed=resolved_config.experiment.seed)
    while model.running and model.steps < resolved_config.experiment.max_steps:
        model.step()
    summary = _write_outputs(model, output_dir, resolved_config, label)
    return model, summary, output_dir


def run_sweep(
    config: SimulationConfig | str | Path,
    *,
    jobs: int | None = None,
    output_root: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    base_config = load_config(config) if isinstance(config, (str, Path)) else config
    label = _config_label(config)
    root_dir = _make_output_dir(
        _resolve_output_root(output_root),
        f"{label}-sweep",
        base_config.experiment.seed,
    )
    summaries: list[dict[str, object]] = []
    comm_values = base_config.experiment.sweep_comm_eff or [base_config.communication.comm_eff]
    priority_values = base_config.experiment.sweep_colony_priority or [base_config.decision.colony_priority]
    for comm_index, comm_eff in enumerate(comm_values):
        for priority_index, colony_priority in enumerate(priority_values):
            combo_offset = (comm_index * len(priority_values) + priority_index) * 1000
            combo_seed = base_config.experiment.seed + combo_offset
            combo_config = base_config.with_overrides(
                seed=combo_seed,
                comm_eff=comm_eff,
                colony_priority=colony_priority,
            )
            combo_label = _sweep_combo_label(comm_eff, colony_priority)
            combo_dir = root_dir / combo_label
            summary_frame, aggregate_frame = _run_batch_to_dir(
                combo_config,
                runs=base_config.experiment.runs_per_combo,
                jobs=jobs,
                root_dir=combo_dir,
                label=combo_label,
                plot_context_label=_plot_context_label(comm_eff, colony_priority),
            )
            collapse_steps = summary_frame["collapse_step"].dropna()
            summaries.append(
                {
                    "comm_eff": comm_eff,
                    "colony_priority": colony_priority,
                    "seed_base": combo_seed,
                    "runs": len(summary_frame),
                    "collapse_step_mean": float(collapse_steps.mean()) if not collapse_steps.empty else np.nan,
                    "collapse_step_std": float(collapse_steps.std(ddof=1)) if len(collapse_steps) > 1 else 0.0,
                    "collapse_step_min": int(collapse_steps.min()) if not collapse_steps.empty else np.nan,
                    "collapse_step_max": int(collapse_steps.max()) if not collapse_steps.empty else np.nan,
                    "final_alive_fraction": float(aggregate_frame["alive_mean"].iloc[-1]) if "alive_mean" in aggregate_frame.columns else np.nan,
                    "output_dir": str(combo_dir),
                }
            )
    frame = pd.DataFrame(summaries).sort_values(["comm_eff", "colony_priority"], ascending=[False, False]).reset_index(drop=True)
    frame.to_csv(_meta_dir(root_dir) / "sweep_summary.csv", index=False)
    _write_sweep_plot_collages(root_dir)
    return frame, root_dir


def run_batch(
    config: SimulationConfig | str | Path | None = None,
    *,
    runs: int = 50,
    jobs: int | None = None,
    output_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    base_config = load_config(config) if isinstance(config, (str, Path)) or config is None else config
    label = _config_label(config)
    root_dir = _make_output_dir(
        _resolve_output_root(output_root),
        f"{label}-batch",
        base_config.experiment.seed,
    )
    summary_frame, aggregate_frame = _run_batch_to_dir(
        base_config,
        runs=runs,
        jobs=jobs,
        root_dir=root_dir,
        label=label,
    )
    return summary_frame, aggregate_frame, root_dir


def _run_batch_to_dir(
    base_config: SimulationConfig,
    *,
    runs: int,
    jobs: int | None,
    root_dir: Path,
    label: str,
    plot_context_label: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    step_frames: list[pd.DataFrame] = []
    cases = _build_batch_cases(base_config, runs=runs, root_dir=root_dir, label=label)
    max_workers = _resolve_parallel_jobs(jobs, task_count=len(cases))
    if max_workers == 1:
        results = [_run_batch_case(case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_run_batch_case, cases))

    for case, result in zip(cases, results, strict=True):
        summaries.append(result["summary"])
        step_frame = pd.read_csv(Path(result["run_dir"]) / "step_metrics.csv")
        step_frames.append(
            _normalize_step_frame(
                step_frame,
                seed=case["seed"],
                max_steps=case["config"].experiment.max_steps,
                collapsed=bool(result["summary"]["collapsed"]),
            )
        )

    summary_frame = pd.DataFrame(summaries)
    meta_dir = _meta_dir(root_dir)
    summary_frame.to_csv(meta_dir / "batch_summary.csv", index=False)
    all_steps = pd.concat(step_frames, ignore_index=True)
    all_steps.to_csv(meta_dir / "all_step_metrics.csv", index=False)
    aggregate_frame = _aggregate_step_metrics(all_steps)
    aggregate_frame.to_csv(meta_dir / "aggregate_step_metrics.csv", index=False)
    _aggregate_summary_metrics(summary_frame).to_csv(meta_dir / "summary_mean_std.csv", index=False)
    _write_batch_plots(
        aggregate_frame,
        root_dir,
        context_label=plot_context_label,
    )
    _write_directory_plot_collage(root_dir)
    return summary_frame, aggregate_frame


def _build_batch_cases(
    base_config: SimulationConfig,
    *,
    runs: int,
    root_dir: Path,
    label: str,
) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    runs_root = _meta_dir(root_dir)
    for run_index in range(runs):
        seed = base_config.experiment.seed + run_index
        run_config = base_config.with_overrides(seed=seed)
        run_dir = runs_root / f"run-{run_index + 1:03d}-seed-{seed}"
        cases.append(
            {
                "seed": seed,
                "label": label,
                "config": run_config,
                "run_dir": run_dir,
            }
        )
    return cases


def _run_batch_case(case: dict[str, object]) -> dict[str, object]:
    run_config = case["config"]
    run_dir = case["run_dir"]
    label = case["label"]
    if not isinstance(run_config, SimulationConfig):
        raise TypeError("batch case config must be a SimulationConfig")
    if not isinstance(run_dir, Path):
        raise TypeError("batch case run_dir must be a Path")
    if not isinstance(label, str):
        raise TypeError("batch case label must be a string")

    model = AntColonyModel(run_config, seed=run_config.experiment.seed)
    while model.running:
        model.step()
    summary = _write_outputs(
        model,
        run_dir,
        run_config,
        label,
        force_step_metrics=True,
        use_meta_subdir=False,
    )
    return {
        "summary": summary.to_dict(),
        "run_dir": str(run_dir),
    }


def _write_outputs(
    model: AntColonyModel,
    output_dir: Path,
    config: SimulationConfig,
    config_name: str,
    *,
    force_step_metrics: bool = False,
    use_meta_subdir: bool = True,
) -> RunSummary:
    meta_dir = _meta_dir(output_dir) if use_meta_subdir else output_dir
    meta_dir.mkdir(parents=True, exist_ok=True)
    if config.experiment.record_step_metrics or force_step_metrics:
        model.datacollector.get_model_vars_dataframe().to_csv(
            meta_dir / "step_metrics.csv",
            index=False,
        )
    summary = summarize_model(model, output_dir, config_name)
    pd.DataFrame([summary.to_dict()]).to_csv(meta_dir / "summary.csv", index=False)
    with (meta_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, sort_keys=True)
    with (meta_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(model.model_dump(), handle, indent=2, sort_keys=True)
    return summary


def _make_output_dir(output_root: Path, label: str, seed: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return output_root / f"{timestamp}-{label}-seed-{seed}"


def default_output_root() -> Path:
    return Path(__file__).resolve().parents[2] / "tmp"


def _resolve_output_root(output_root: str | Path | None) -> Path:
    if output_root is None:
        return default_output_root()
    return Path(output_root)


def _meta_dir(path: Path) -> Path:
    meta_path = path / "meta"
    meta_path.mkdir(parents=True, exist_ok=True)
    return meta_path


def _resolve_parallel_jobs(jobs: int | None, *, task_count: int) -> int:
    if task_count <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    if jobs is None or jobs <= 0:
        return max(1, min(cpu_count, task_count))
    return max(1, min(jobs, task_count))


def _config_label(config: SimulationConfig | str | Path | None) -> str:
    if isinstance(config, SimulationConfig) or config is None:
        return "default"
    return Path(config).stem


def _sweep_combo_label(comm_eff: float, colony_priority: float) -> str:
    return (
        f"comm-eff-{_format_float(comm_eff)}"
        f"__colony-priority-{_format_float(colony_priority)}"
    )


def _format_float(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def _plot_context_label(comm_eff: float, colony_priority: float) -> str:
    return f"CE={comm_eff:.2f} | CP={colony_priority:.2f}"


def _aggregate_step_metrics(all_steps: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        column
        for column in all_steps.columns
        if column not in {"seed", "step"} and pd.api.types.is_numeric_dtype(all_steps[column])
    ]
    grouped = all_steps.groupby("step")[numeric_columns].agg(["mean", "std", "count"])
    grouped.columns = [f"{column}_{stat}" for column, stat in grouped.columns]
    return grouped.reset_index()


def _aggregate_summary_metrics(summary_frame: pd.DataFrame) -> pd.DataFrame:
    numeric = summary_frame.select_dtypes(include=["number", "bool"]).copy()
    numeric["collapsed"] = numeric["collapsed"].astype(float)
    aggregate = numeric.agg(["mean", "std"]).transpose().reset_index()
    aggregate.columns = ["metric", "mean", "std"]
    return aggregate


def _normalize_step_frame(
    step_frame: pd.DataFrame,
    *,
    seed: int,
    max_steps: int,
    collapsed: bool,
) -> pd.DataFrame:
    indexed = step_frame.set_index("step").sort_index()
    full_index = pd.Index(range(0, max_steps + 1), name="step")
    normalized = indexed.reindex(full_index).ffill()
    normalized["alive"] = 1.0

    if collapsed:
        last_step = int(step_frame["step"].max())
        padded_mask = normalized.index > last_step
        collapsed_mask = normalized.index >= last_step
        normalized.loc[collapsed_mask, "alive"] = 0.0
        zero_columns = [
            column
            for column in normalized.columns
            if column == "worker_count"
            or column in {"eggs", "larvae", "pupae", "mean_energy"}
            or column.startswith("task_")
        ]
        for column in zero_columns:
            normalized.loc[padded_mask, column] = 0.0

    normalized = normalized.reset_index()
    normalized["seed"] = seed
    return normalized


def _write_batch_plots(
    aggregate_frame: pd.DataFrame,
    output_dir: Path,
    *,
    context_label: str | None = None,
) -> None:
    plot_frame = aggregate_frame
    max_step = int(plot_frame["step"].max()) if not plot_frame.empty else 0
    _plot_mean_std(
        plot_frame,
        metric_specs=[
            ("food_store_mean", "food_store_std", "Food store"),
            ("total_food_collected_mean", "total_food_collected_std", "Total food collected"),
        ],
        ylabel="Food units",
        title="Food dynamics across repeated runs",
        output_path=output_dir / "food_mean_std.png",
        x_max=max_step,
        legend_title=context_label,
    )
    _plot_mean_std(
        plot_frame,
        metric_specs=[
            ("worker_count_mean", "worker_count_std", "Workers"),
            ("eggs_mean", "eggs_std", "Eggs"),
            ("larvae_mean", "larvae_std", "Larvae"),
            ("pupae_mean", "pupae_std", "Pupae (cocoon stage)"),
        ],
        ylabel="Count",
        title="Population and brood counts across repeated runs",
        output_path=output_dir / "population_mean_std.png",
        x_max=max_step,
        legend_title=context_label,
    )
    _plot_mean_std(
        plot_frame,
        metric_specs=[
            ("task_share_forage_mean", "task_share_forage_std", "Forage"),
            ("task_share_follow_signal_mean", "task_share_follow_signal_std", "Follow signal"),
            ("task_share_return_food_mean", "task_share_return_food_std", "Return food"),
            ("task_share_nurse_mean", "task_share_nurse_std", "Nurse"),
            ("task_share_eat_mean", "task_share_eat_std", "Eat"),
            ("task_share_rest_mean", "task_share_rest_std", "Rest"),
        ],
        ylabel="Workers (%)",
        title="Task preference shares across repeated runs",
        output_path=output_dir / "task_share_mean_std.png",
        x_max=max_step,
        legend_title=context_label,
    )
    _plot_mean_std(
        plot_frame,
        metric_specs=[
            ("alive_mean", "alive_std", "Alive fraction"),
        ],
        ylabel="Fraction of runs alive",
        title="Colony survival fraction across repeated runs",
        output_path=output_dir / "survival_fraction_mean_std.png",
        x_max=max_step,
        legend_title=context_label,
    )


def _plot_mean_std(
    aggregate_frame: pd.DataFrame,
    *,
    metric_specs: list[tuple[str, str, str]],
    ylabel: str,
    title: str,
    output_path: Path,
    x_max: int,
    legend_title: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    steps = aggregate_frame["step"].to_numpy()
    for mean_column, std_column, label in metric_specs:
        if mean_column not in aggregate_frame.columns:
            continue
        mean_values = aggregate_frame[mean_column].fillna(0.0).to_numpy(dtype=float)
        std_values = aggregate_frame.get(std_column, pd.Series(np.zeros(len(aggregate_frame)))).fillna(0.0).to_numpy(dtype=float)
        ax.plot(steps, mean_values, label=label)
        ax.fill_between(steps, mean_values - std_values, mean_values + std_values, alpha=0.2)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, x_max)
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    if legend_title:
        handles.append(Line2D([], [], color="none"))
        labels.append("")
    ax.legend(handles, labels, loc="best", title=legend_title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _write_directory_plot_collage(output_dir: Path) -> None:
    plot_paths = [
        output_dir / "food_mean_std.png",
        output_dir / "population_mean_std.png",
        output_dir / "task_share_mean_std.png",
        output_dir / "survival_fraction_mean_std.png",
    ]
    existing = [path for path in plot_paths if path.exists()]
    if not existing:
        return
    _write_plot_collage(
        existing,
        output_dir / "all_plots_collage.png",
        title="Summary plots",
    )


def _write_sweep_plot_collages(root_dir: Path) -> None:
    combo_dirs = [path for path in sorted(root_dir.iterdir()) if path.is_dir() and path.name != "meta"]
    if not combo_dirs:
        return
    plot_specs = [
        ("food_mean_std.png", "Food dynamics by sweep combination", "food_mean_std_collage.png"),
        ("population_mean_std.png", "Population and brood by sweep combination", "population_mean_std_collage.png"),
        ("task_share_mean_std.png", "Task shares by sweep combination", "task_share_mean_std_collage.png"),
        ("survival_fraction_mean_std.png", "Survival fraction by sweep combination", "survival_fraction_mean_std_collage.png"),
    ]
    for plot_name, title, collage_name in plot_specs:
        plot_paths = [combo_dir / plot_name for combo_dir in combo_dirs if (combo_dir / plot_name).exists()]
        if plot_paths:
            _write_plot_collage(plot_paths, root_dir / collage_name, title=title)


def _write_plot_collage(
    image_paths: list[Path],
    output_path: Path,
    *,
    title: str,
) -> None:
    if not image_paths:
        return
    count = len(image_paths)
    cols = 3 if count > 4 else 2
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4))
    axes_array = np.atleast_1d(axes).ravel()
    for ax in axes_array:
        ax.axis("off")
    for ax, image_path in zip(axes_array, image_paths, strict=False):
        image = plt.imread(image_path)
        ax.imshow(image)
        ax.set_title(image_path.parent.name, fontsize=10)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
