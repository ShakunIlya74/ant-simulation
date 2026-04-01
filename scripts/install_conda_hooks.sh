#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "CONDA_PREFIX is not set. Activate the target conda environment first." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ACTIVATE_DIR="${CONDA_PREFIX}/etc/conda/activate.d"
DEACTIVATE_DIR="${CONDA_PREFIX}/etc/conda/deactivate.d"

mkdir -p "${ACTIVATE_DIR}" "${DEACTIVATE_DIR}"
ln -sfn "${REPO_ROOT}/conda-hooks/activate.d/ant_agents_pythonpath.sh" "${ACTIVATE_DIR}/ant_agents_pythonpath.sh"
ln -sfn "${REPO_ROOT}/conda-hooks/deactivate.d/ant_agents_pythonpath.sh" "${DEACTIVATE_DIR}/ant_agents_pythonpath.sh"

echo "Installed ant-agents conda hooks into ${CONDA_PREFIX}"
