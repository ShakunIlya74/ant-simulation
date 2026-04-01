#!/usr/bin/env bash

if [[ "${_ANT_AGENTS_OLD_PYTHONPATH:-__UNSET__}" == "__UNSET__" ]]; then
  unset PYTHONPATH
else
  export PYTHONPATH="${_ANT_AGENTS_OLD_PYTHONPATH}"
fi

unset _ANT_AGENTS_OLD_PYTHONPATH
unset ANT_AGENTS_REPO_ROOT
