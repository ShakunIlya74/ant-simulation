from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from ant_agents.config import SimulationConfig
from ant_agents.experiment import default_output_root, run_batch, run_headless, run_sweep


def test_headless_run_is_reproducible(base_config: SimulationConfig, tmp_path) -> None:
    config = SimulationConfig(
        world=base_config.world,
        colony=replace(base_config.colony, worker_base_mortality=0.0),
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=replace(base_config.experiment, seed=21, max_steps=12, record_step_metrics=True),
    )
    _, summary_one, out_one = run_headless(config, output_root=tmp_path / "first", config_name="repro")
    _, summary_two, out_two = run_headless(config, output_root=tmp_path / "second", config_name="repro")

    row_one = summary_one.to_dict()
    row_two = summary_two.to_dict()
    row_one.pop("output_dir")
    row_two.pop("output_dir")
    assert row_one == row_two

    steps_one = pd.read_csv(out_one / "meta" / "step_metrics.csv")
    steps_two = pd.read_csv(out_two / "meta" / "step_metrics.csv")
    pd.testing.assert_frame_equal(steps_one, steps_two)


def test_sweep_writes_expected_summary_schema(base_config: SimulationConfig, tmp_path) -> None:
    experiment = replace(
        base_config.experiment,
        runs_per_combo=1,
        max_steps=8,
        record_step_metrics=False,
        sweep_comm_eff=[1.0, 0.0],
        sweep_colony_priority=[1.0, 0.0],
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    frame, output_dir = run_sweep(config, output_root=tmp_path / "sweep")
    assert len(frame) == 4
    saved = pd.read_csv(output_dir / "meta" / "sweep_summary.csv")
    assert "collapse_step_mean" in saved.columns
    assert "colony_priority" in saved.columns
    combo_dirs = [path for path in output_dir.iterdir() if path.is_dir() and path.name != "meta"]
    assert combo_dirs
    first_combo = combo_dirs[0]
    assert (first_combo / "meta" / "batch_summary.csv").exists()
    assert (first_combo / "meta" / "aggregate_step_metrics.csv").exists()
    assert (first_combo / "survival_fraction_mean_std.png").exists()
    assert (first_combo / "all_plots_collage.png").exists()
    assert (output_dir / "food_mean_std_collage.png").exists()
    assert (output_dir / "population_mean_std_collage.png").exists()
    assert (output_dir / "task_share_mean_std_collage.png").exists()
    assert (output_dir / "survival_fraction_mean_std_collage.png").exists()


def test_batch_writes_aggregate_outputs(base_config: SimulationConfig, tmp_path) -> None:
    experiment = replace(
        base_config.experiment,
        max_steps=8,
        record_step_metrics=False,
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    summary_frame, aggregate_frame, output_dir = run_batch(
        config,
        runs=3,
        output_root=tmp_path / "batch",
    )
    assert len(summary_frame) == 3
    assert "food_store_mean" in aggregate_frame.columns
    assert "alive_mean" in aggregate_frame.columns
    assert (output_dir / "meta" / "aggregate_step_metrics.csv").exists()
    assert (output_dir / "task_share_mean_std.png").exists()
    assert (output_dir / "survival_fraction_mean_std.png").exists()
    assert (output_dir / "all_plots_collage.png").exists()


def test_batch_supports_parallel_jobs(base_config: SimulationConfig, tmp_path) -> None:
    experiment = replace(
        base_config.experiment,
        max_steps=6,
        record_step_metrics=False,
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    summary_frame, aggregate_frame, output_dir = run_batch(
        config,
        runs=2,
        jobs=2,
        output_root=tmp_path / "batch-parallel",
    )
    assert len(summary_frame) == 2
    assert int(aggregate_frame["step"].max()) == 6
    assert (output_dir / "meta" / "batch_summary.csv").exists()


def test_sweep_runs_repeated_batches_per_parameter_combo(
    base_config: SimulationConfig,
    tmp_path,
) -> None:
    experiment = replace(
        base_config.experiment,
        max_steps=6,
        record_step_metrics=False,
        runs_per_combo=2,
        sweep_comm_eff=[1.0, 0.5],
        sweep_colony_priority=[0.9],
        seed=11,
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    summary_frame, output_dir = run_sweep(config, output_root=tmp_path / "sweep-batch")
    assert len(summary_frame) == 2
    for _, row in summary_frame.iterrows():
        combo_dir = Path(row["output_dir"])
        batch_summary = pd.read_csv(combo_dir / "meta" / "batch_summary.csv")
        assert len(batch_summary) == 2
        assert (combo_dir / "population_mean_std.png").exists()
        assert (combo_dir / "all_plots_collage.png").exists()


def test_default_output_root_uses_repo_tmp_dir() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert default_output_root() == repo_root / "tmp"


def test_batch_aggregation_keeps_full_step_horizon(base_config: SimulationConfig, tmp_path) -> None:
    colony = replace(
        base_config.colony,
        initial_workers=1,
        initial_food_store=0.0,
        queen_present=False,
        egg_laying_rate=0.0,
        starvation_collapse_ticks=1,
    )
    experiment = replace(
        base_config.experiment,
        max_steps=5,
        record_step_metrics=False,
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )
    _, aggregate_frame, _ = run_batch(config, runs=1, output_root=tmp_path / "batch-horizon")
    assert int(aggregate_frame["step"].max()) == 5
    final_row = aggregate_frame.loc[aggregate_frame["step"] == 5].iloc[0]
    assert final_row["worker_count_mean"] == 0.0
    assert final_row["alive_mean"] == 0.0


def test_batch_single_run_matches_headless_for_same_seed(
    base_config: SimulationConfig,
    tmp_path,
) -> None:
    experiment = replace(
        base_config.experiment,
        max_steps=40,
        record_step_metrics=False,
        seed=23,
    )
    config = SimulationConfig(
        world=base_config.world,
        colony=base_config.colony,
        workers=base_config.workers,
        communication=base_config.communication,
        decision=base_config.decision,
        experiment=experiment,
    )

    _, headless_summary, _ = run_headless(
        config,
        output_root=tmp_path / "single",
        config_name="default",
    )
    batch_summary, _, _ = run_batch(
        config,
        runs=1,
        output_root=tmp_path / "batch-single",
    )

    batch_row = batch_summary.iloc[0].to_dict()
    for key in ("output_dir", "config_name"):
        batch_row.pop(key, None)
    headless_row = headless_summary.to_dict()
    for key in ("output_dir", "config_name"):
        headless_row.pop(key, None)
    assert batch_row == headless_row
