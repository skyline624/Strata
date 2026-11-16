#!/bin/sh
# Strata artifact. See build-artifact-llm.sh.
exec "$(dirname -- "$0")/build-artifact-llm.sh" strata "$@"
