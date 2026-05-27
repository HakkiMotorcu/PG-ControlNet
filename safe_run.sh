#!/bin/bash
# safe_run.sh — runs setup.sh, then train.sh.
# MODE=local (default) or MODE=hpc. See scripts/_pgcn_env.sh for path resolution.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defer activation: the env may not exist yet; setup.sh will create it.
# Non-exported so child shells (bash train.sh) re-source and activate normally.
PGCN_DEFER_ACTIVATE=1 source "$SCRIPT_DIR/scripts/_pgcn_env.sh"

echo "Mode       : $MODE"
echo "Project    : $PGCN_PROJECT_ROOT"
echo "Data       : $PGCN_DATA_ROOT/data"
echo "Weights    : $PGCN_WEIGHTS_ROOT/weights"
echo "Experiments: $PGCN_EXP_DIR"
echo "Conda env  : $ENV_DIR"

bash "$SCRIPT_DIR/setup.sh"
bash "$SCRIPT_DIR/train.sh"
