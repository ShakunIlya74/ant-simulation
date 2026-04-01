from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ant_agents.experiment import default_output_root, run_batch, run_headless, run_sweep


def main() -> int:
    parser = argparse.ArgumentParser(description="Ant colony ABM experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    default_out = str(default_output_root())

    run_parser = subparsers.add_parser("run", help="Run one headless simulation")
    run_parser.add_argument("--config", required=False, help="Path to TOML config file")
    run_parser.add_argument("--out", default=default_out, help="Output directory root")

    sweep_parser = subparsers.add_parser("sweep", help="Run a parameter sweep")
    sweep_parser.add_argument("--config", required=True, help="Path to TOML config file")
    sweep_parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel worker processes inside each sweep combination batch; 0 means auto",
    )
    sweep_parser.add_argument("--out", default=default_out, help="Output directory root")

    batch_parser = subparsers.add_parser(
        "batch",
        help="Run repeated simulations and save mean/std plots",
    )
    batch_parser.add_argument("--config", required=False, help="Path to TOML config file")
    batch_parser.add_argument("--runs", type=int, default=50, help="Number of repeated runs")
    batch_parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel worker processes for batch runs; 0 means auto",
    )
    batch_parser.add_argument("--out", default=default_out, help="Output directory root")

    viz_parser = subparsers.add_parser("viz", help="Launch the Solara visualization")
    viz_parser.add_argument("--config", required=False, help="Path to TOML config file")

    args = parser.parse_args()
    if args.command == "run":
        _, summary, output_dir = run_headless(args.config, output_root=args.out)
        print(f"run complete: {output_dir}")
        print(
            f"workers={summary.final_workers} food_store={summary.final_food_store:.2f} "
            f"collapsed={summary.collapsed}"
        )
        return 0
    if args.command == "sweep":
        frame, output_dir = run_sweep(args.config, jobs=args.jobs, output_root=args.out)
        print(f"sweep complete: {output_dir}")
        print(f"combinations={len(frame)}")
        print("each combination metadata is under: meta/")
        print("each combination plots: food_mean_std.png, population_mean_std.png, task_share_mean_std.png, survival_fraction_mean_std.png")
        print("each combination collage: all_plots_collage.png")
        print("sweep collages: food_mean_std_collage.png, population_mean_std_collage.png, task_share_mean_std_collage.png, survival_fraction_mean_std_collage.png")
        return 0
    if args.command == "batch":
        summary_frame, _, output_dir = run_batch(
            args.config,
            runs=args.runs,
            jobs=args.jobs,
            output_root=args.out,
        )
        collapse_steps = summary_frame["collapse_step"].dropna()
        print(f"batch complete: {output_dir}")
        print(f"runs={len(summary_frame)}")
        print("metadata saved under: meta/")
        print(
            "plots: food_mean_std.png, population_mean_std.png, "
            "task_share_mean_std.png, survival_fraction_mean_std.png"
        )
        print("plot collage: all_plots_collage.png")
        if not collapse_steps.empty:
            print(
                "collapse_step stats: "
                f"min={int(collapse_steps.min())} "
                f"median={float(collapse_steps.median()):.1f} "
                f"mean={float(collapse_steps.mean()):.1f} "
                f"max={int(collapse_steps.max())}"
            )
        return 0
    return _launch_visualization(args.config)


def _launch_visualization(config_path: str | None) -> int:
    env = os.environ.copy()
    if config_path:
        env["ANT_AGENTS_CONFIG"] = str(Path(config_path).resolve())
    env.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "ant-agents-mplconfig"),
    )
    env.setdefault(
        "IPYTHONDIR",
        str(Path(tempfile.gettempdir()) / "ant-agents-ipython"),
    )
    print(
        "Visualization does not save run outputs by itself. "
        f"Use `ant-agents run` or `ant-agents batch`; default output root is {default_output_root()}"
    )
    app_path = Path(__file__).with_name("solara_app.py")
    command = [sys.executable, "-m", "solara", "run", str(app_path)]
    subprocess.run(command, check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
