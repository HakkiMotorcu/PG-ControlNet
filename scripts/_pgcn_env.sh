# scripts/_pgcn_env.sh — Shared environment bootstrap. SOURCED (not executed)
# by safe_run.sh / setup.sh / train.sh / infer.sh.
#
# Sets every PGCN_* path according to $MODE, loads the HPC module stack,
# wires `conda activate`, and (unless the caller sets PGCN_DEFER_ACTIVATE=1)
# activates the project conda env. After sourcing, $PYTHON_BIN points at the
# env's python.
#
# Why one shared file: previously setup.sh / train.sh / infer.sh each duplicated
# this block, which drifts over time. A single helper keeps them in sync.
#
# Knobs honored:
#   MODE                  — "local" (default) or "hpc"
#   PGCN_PROJECT_ROOT     — overrides repo-root autodetection
#   PGCN_ENV_DIR          — overrides default conda env path
#   PGCN_{DATA,WEIGHTS,EXP,PRETRAINED_CTRL}_ROOT — override any PGCN_* path
#   PGCN_DEFER_ACTIVATE=1 — skip `conda activate` (setup.sh uses this so it
#                           can create the env first, then activate manually)

# Guard against double-sourcing within the SAME shell. The flag must stay
# unexported — exporting it would suppress re-sourcing in `bash subscript.sh`
# subshells (which need to re-evaluate the conda hook in their own scope).
[ -n "${_PGCN_ENV_SOURCED}" ] && return 0
_PGCN_ENV_SOURCED=1

export MODE="${MODE:-local}"

# Resolve project root from the SCRIPT THAT SOURCED US (BASH_SOURCE[1]).
# Fallback to this helper's parent dir if sourced from an unusual context.
if [ -n "${BASH_SOURCE[1]}" ]; then
    _CALLER_DIR="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
else
    _CALLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
export PGCN_PROJECT_ROOT="${PGCN_PROJECT_ROOT:-$_CALLER_DIR}"
PROJECT_ROOT="$PGCN_PROJECT_ROOT"

# ── Mode-specific path resolution ──────────────────────────────────────────
if [ "$MODE" = "hpc" ]; then
    # HPC mode does NOT carry hardcoded cluster/lab defaults — every site has
    # a different /scratch layout. The caller MUST export the four paths
    # below before invoking any launcher. Recommended pattern: put them in a
    # personal `~/.pgcn_hpc.env` and `source` it.
    : "${PGCN_WEIGHTS_ROOT:?Set this to your persistent assets dir, e.g. /scratch/<your_lab>/$USER/PG_ControlNet_assets}"
    : "${PGCN_EXP_DIR:?Set this to where checkpoints should live, e.g. /scratch/$USER/Experiments_PG_Control}"
    : "${PGCN_PRETRAINED_CTRL:?Set this to where the pretrained 131-ch ControlNet lives, e.g. \$PGCN_WEIGHTS_ROOT/weights/pretrained_controlnet}"
    : "${PGCN_ENV_DIR:?Set this to where the conda env should live, e.g. /scratch/$USER/pgcn_env}"
    export ENV_DIR="$PGCN_ENV_DIR"

    # Per-job NVMe scratch (typical SLURM cluster convention).
    if [ -z "$SLURM_JOB_ID" ]; then
        SLURM_JOB_ID=$(squeue -u $USER -h -t R -o %i 2>/dev/null | head -n 1)
        export SLURM_JOB_ID
    fi
    export LOCAL_DATA_DIR="/local_scratch/$SLURM_JOB_ID"
    export PGCN_DATA_ROOT="${PGCN_DATA_ROOT:-$LOCAL_DATA_DIR}"

    # HF caches → the same persistent scratch as the weights (HPC personal
    # scratch is usually too small for the SD-1.5 download).
    export HF_HOME="${HF_HOME:-$PGCN_WEIGHTS_ROOT/.cache/huggingface}"
    export TRANSFORMERS_CACHE="$HF_HOME/transformers"
    export HF_DATASETS_CACHE="$HF_HOME/datasets"
    mkdir -p "$HF_HOME"
else
    # Local mode — everything inside the repo by default.
    export ENV_DIR="${PGCN_ENV_DIR:-$PROJECT_ROOT/pgcn_env}"
    export PGCN_DATA_ROOT="${PGCN_DATA_ROOT:-$PROJECT_ROOT}"
    export PGCN_WEIGHTS_ROOT="${PGCN_WEIGHTS_ROOT:-$PROJECT_ROOT}"
    export PGCN_EXP_DIR="${PGCN_EXP_DIR:-$PROJECT_ROOT/experiments}"
    export PGCN_PRETRAINED_CTRL="${PGCN_PRETRAINED_CTRL:-$PROJECT_ROOT/weights/pretrained_controlnet}"
fi

# Useful for setup.sh — derived once, here.
if [ "$MODE" = "hpc" ]; then
    export PGCN_SETUP_LOCK="$LOCAL_DATA_DIR/SETUP_OK.lock"
else
    export PGCN_SETUP_LOCK="$PROJECT_ROOT/.setup_ok.lock"
fi

# ── HPC module stack ───────────────────────────────────────────────────────
if [ "$MODE" = "hpc" ]; then
    module load miniforge3/25.11.0-1 2>/dev/null || true
fi

# ── Conda hook ─────────────────────────────────────────────────────────────
if ! command -v conda >/dev/null 2>&1; then
    echo "FATAL: 'conda' not found in PATH."
    [ "$MODE" = "local" ] && echo "Install Miniconda or Miniforge first: https://github.com/conda-forge/miniforge#install"
    return 1 2>/dev/null || exit 1
fi
eval "$(conda shell.bash hook)"

# Activate (unless caller defers). setup.sh sets PGCN_DEFER_ACTIVATE=1 so it
# can create the env from environment.yml first; all other entrypoints
# activate immediately.
if [ "${PGCN_DEFER_ACTIVATE:-0}" != "1" ]; then
    if [ ! -d "$ENV_DIR" ]; then
        echo "Conda env not found at $ENV_DIR. Run \`bash safe_run.sh\` first."
        return 1 2>/dev/null || exit 1
    fi
    conda activate "$ENV_DIR"
    unset PYTHONPATH
    export PYTHONNOUSERSITE=1
    export PATH="$ENV_DIR/bin:$PATH"
    export PYTHONPATH="$PROJECT_ROOT"
fi

export PYTHON_BIN="$ENV_DIR/bin/python"
