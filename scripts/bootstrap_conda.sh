#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-ant-agents}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found in PATH" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  echo "Updating conda environment: ${ENV_NAME}"
  conda env update --name "${ENV_NAME}" --file "${REPO_ROOT}/environment.yml" --prune
else
  echo "Creating conda environment: ${ENV_NAME}"
  conda env create --name "${ENV_NAME}" --file "${REPO_ROOT}/environment.yml"
fi

conda activate "${ENV_NAME}"
python -m pip install --upgrade pip
python -m pip install -e "${REPO_ROOT}[dev]"
"${REPO_ROOT}/scripts/install_conda_hooks.sh"

echo
echo "Environment ready."
echo "Activate it with: conda activate ${ENV_NAME}"
echo "The activation hook will prepend ${REPO_ROOT}/code to PYTHONPATH automatically."
