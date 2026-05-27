#!/bin/bash
# infer.sh — activate env, forward CLI args to inference.py.
#
# Examples:
#   bash infer.sh --coco --sample-idx 7 --output out/coco7.png --save-condition
#   bash infer.sh --input my_blur.jpg --psf path/to/kernel.mat --output out.png

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/scripts/_pgcn_env.sh"

echo "Mode    : $MODE"
echo "Env     : $ENV_DIR"
echo "Weights : $PGCN_WEIGHTS_ROOT/weights"
echo "Args    : $*"

cd "$PGCN_PROJECT_ROOT"
exec $PYTHON_BIN inference.py "$@"
