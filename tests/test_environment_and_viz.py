from __future__ import annotations

from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ant_agents.visualization import build_page, relabel_plot_legend


def test_conda_hooks_add_and_remove_pythonpath(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prefix = tmp_path / "fake-env"
    activate_dir = prefix / "etc/conda/activate.d"
    deactivate_dir = prefix / "etc/conda/deactivate.d"
    activate_dir.mkdir(parents=True)
    deactivate_dir.mkdir(parents=True)

    activate_link = activate_dir / "ant_agents_pythonpath.sh"
    deactivate_link = deactivate_dir / "ant_agents_pythonpath.sh"
    activate_link.symlink_to(repo_root / "conda-hooks/activate.d/ant_agents_pythonpath.sh")
    deactivate_link.symlink_to(repo_root / "conda-hooks/deactivate.d/ant_agents_pythonpath.sh")

    command = f"""
set -euo pipefail
unset PYTHONPATH
source "{activate_link}"
python - <<'PY'
import ant_agents
print(ant_agents.__name__)
PY
source "{deactivate_link}"
test "${{PYTHONPATH-unset}}" = "unset"
"""
    result = subprocess.run(
        ["bash", "-lc", command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ant_agents" in result.stdout


def test_visualization_page_builds() -> None:
    page = build_page()
    assert page is not None


def test_relabel_plot_legend_changes_labels() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 2], label="task_share_forage")
    ax.legend()
    relabel_plot_legend(ax, {"task_share_forage": "Forage"})
    _, labels = ax.get_legend_handles_labels()
    assert labels == ["task_share_forage"]
    legend_text = [text.get_text() for text in ax.get_legend().get_texts()]
    assert legend_text == ["Forage"]
    plt.close(fig)


def test_solara_starlette_server_imports() -> None:
    result = subprocess.run(
        [
            "bash",
            "-lc",
            'eval "$(conda shell.bash hook)" && conda activate ant-agents && python -c "import solara.server.starlette"',
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
