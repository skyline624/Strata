#!/bin/sh
# Maya artifact. See build-artifact-llm.sh.
exec "$(dirname -- "$0")/build-artifact-llm.sh" maya "$@"
