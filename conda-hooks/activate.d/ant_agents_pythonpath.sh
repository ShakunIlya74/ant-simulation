#!/usr/bin/env bash

_ANT_AGENTS_HOOK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_ANT_AGENTS_REPO_ROOT="$(cd "${_ANT_AGENTS_HOOK_DIR}/../.." && pwd -P)"
_ANT_AGENTS_CODE_DIR="${_ANT_AGENTS_REPO_ROOT}/code"

export _ANT_AGENTS_OLD_PYTHONPATH="${PYTHONPATH-__UNSET__}"
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${_ANT_AGENTS_CODE_DIR}:${PYTHONPATH}"
else
  export PYTHONPATH="${_ANT_AGENTS_CODE_DIR}"
fi

export ANT_AGENTS_REPO_ROOT="${_ANT_AGENTS_REPO_ROOT}"
