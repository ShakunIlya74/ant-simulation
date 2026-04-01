# ant-agents

2D ant-colony agent-based model scaffold for studying communication efficiency and colony-over-self prioritization.

## Quickstart

```bash
bash scripts/bootstrap_conda.sh
conda activate ant-agents
ant-agents run --config code/configs/default.toml
```

The bootstrap script:

- creates or updates the `ant-agents` Conda environment,
- installs the package in editable mode with pip,
- installs Conda activation hooks so `code/` is added to `PYTHONPATH`.

## CLI

```bash
ant-agents run --config code/configs/default.toml --jobs 10
ant-agents sweep --config code/configs/default.toml --jobs 10
ant-agents viz --config code/configs/default.toml --jobs 10
```

Outputs are written to `results/` with step metrics, run summaries, and resolved config metadata.
For `batch` and `sweep`, plot images stay at the top level of each output folder and all CSV/JSON metadata plus per-run folders are placed under `meta/`.
Batch outputs also include `all_plots_collage.png`, and sweep outputs include one `all_plots_collage.png` per combination plus top-level category collages across combinations.

## Configs

- `code/configs/default.toml`
- `code/configs/worker_reproduction_edge_case.toml`
- `code/configs/comm_vs_priority_sweep.toml`

## Model Notes

- Environment and communication design notes are in `code/ODD.md`.
- The package root is `code/ant_agents/`.
