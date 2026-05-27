#!/bin/bash
# train.sh — activate env, run src/main_PG_Control.py.
#
# Knobs:
#   PGCN_PROFILE=simple|pytorch  Lightning SimpleProfiler / full torch trace
#   PGCN_PROFILE_STEPS=1         per-step component timing → wandb
#   VALIDATE_ONLY=1              run scripts/validate_gpu_assembly.py and exit
#   VALIDATE=1                   validate first, then train

# Clean up direct python children only (pkill -P $$ targets THIS shell's
# children, so parallel safe_run.sh invocations elsewhere are unaffected).
trap 'pkill -P $$ -f "python.*main_PG_Control" 2>/dev/null; true' EXIT INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/scripts/_pgcn_env.sh"

echo "Mode       : $MODE"
echo "Project    : $PGCN_PROJECT_ROOT"
echo "Env        : $ENV_DIR"
echo "Data       : $PGCN_DATA_ROOT/data"
echo "Weights    : $PGCN_WEIGHTS_ROOT/weights"
echo "Experiments: $PGCN_EXP_DIR"

# Silence wandb's "anonymous setting has no effect" nag — we authenticate via WANDB_API_KEY.
export WANDB_ANONYMOUS=never

[ -n "$PGCN_PROFILE" ]       && echo "PGCN_PROFILE=$PGCN_PROFILE"
[ -n "$PGCN_PROFILE_STEPS" ] && echo "PGCN_PROFILE_STEPS=$PGCN_PROFILE_STEPS"

if [ -n "$VALIDATE_ONLY" ] || [ -n "$VALIDATE" ]; then
    echo "Running scripts/validate_gpu_assembly.py..."
    cd "$PGCN_PROJECT_ROOT"
    $PYTHON_BIN scripts/validate_gpu_assembly.py
    VAL_EXIT=$?
    if [ $VAL_EXIT -ne 0 ]; then
        echo "Validation failed (exit $VAL_EXIT). Aborting."
        exit $VAL_EXIT
    fi
    if [ -n "$VALIDATE_ONLY" ]; then
        exit 0
    fi
fi

cd "$PGCN_PROJECT_ROOT"
$PYTHON_BIN src/main_PG_Control.py
