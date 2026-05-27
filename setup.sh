#!/bin/bash
# setup.sh — PG-ControlNet environment + assets + data setup. Idempotent.
#
# Path/mode/conda logic lives in scripts/_pgcn_env.sh. This script only does
# the side-effecting work: create env, install pip packages, download shared
# weights, prepare datasets.
#
# FORCE_SETUP=1 re-runs verification even if the lock file is present.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Defer activation — we may need to create the env before activating it.
PGCN_DEFER_ACTIVATE=1 source "$SCRIPT_DIR/scripts/_pgcn_env.sh"

echo "Setup (mode=$MODE)"

check_err() { if [ $? -ne 0 ]; then echo "FATAL: $1 failed."; exit 1; fi; }

# Clean Python env vars so `conda env create`'s pip subprocess can't see the
# host miniforge's site-packages (otherwise it tries to "upgrade" host-owned
# packages like tqdm in /<miniforge>/bin/ and hits Permission denied).
unset PYTHONPATH
unset PYTHONUSERBASE
export PYTHONNOUSERSITE=1
conda deactivate 2>/dev/null || true

if [ ! -d "$ENV_DIR" ]; then
    if [ -f "$PGCN_PROJECT_ROOT/environment.yml" ]; then
        echo "Creating env from environment.yml at $ENV_DIR..."
        conda env create -p "$ENV_DIR" -f "$PGCN_PROJECT_ROOT/environment.yml" -y
        check_err "conda env create -f environment.yml"
        # environment.yml is source-of-truth — skip the pip-install fallback below.
        touch "$ENV_DIR/packages_installed.lock"
    else
        echo "Creating bare env at $ENV_DIR (no environment.yml found)..."
        conda create -p "$ENV_DIR" python=3.10 pip -y
        check_err "conda create"
    fi
fi
conda activate "$ENV_DIR"
check_err "conda activate"

if [ -f "$PGCN_SETUP_LOCK" ] && [ "${FORCE_SETUP:-0}" != "1" ]; then
    echo "Setup already verified."
    cat "$PGCN_SETUP_LOCK"
    echo "(FORCE_SETUP=1 bash safe_run.sh to re-verify.)"
    exit 0
fi

if [ "$MODE" = "hpc" ]; then
    echo "NVMe hygiene on $LOCAL_DATA_DIR..."
    PURGE_PATTERNS=(
        "$LOCAL_DATA_DIR/temp_build_*"
        "$LOCAL_DATA_DIR/data/temp_build_*"
        "$LOCAL_DATA_DIR/data/kaggle_raw"
        "$LOCAL_DATA_DIR/data/RealWorld/raw"
        "$LOCAL_DATA_DIR/*.zip"
        "$LOCAL_DATA_DIR/data/*.zip"
        "$LOCAL_DATA_DIR/data/*.tar"
    )
    for pat in "${PURGE_PATTERNS[@]}"; do
        for path in $pat; do
            if [ -e "$path" ]; then
                sz=$(du -sh "$path" 2>/dev/null | cut -f1)
                echo "  removing $path ($sz)"
                rm -rf "$path"
            fi
        done
    done
fi

# Python packages (fallback when environment.yml is absent or skipped).
if [ ! -f "$ENV_DIR/packages_installed.lock" ]; then
    echo "Installing Python packages (one-time)..."
    unset PYTHONPATH
    export PYTHONNOUSERSITE=1
    export PATH="$ENV_DIR/bin:$PATH"

    if [ "$MODE" = "hpc" ]; then
        export TMPDIR="$HEAVY_DIR/pip_tmp"
    else
        export TMPDIR="${TMPDIR:-/tmp/pgcn_pip_tmp}"
    fi
    mkdir -p "$TMPDIR"

    $PYTHON_BIN -m pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 \
        --index-url https://download.pytorch.org/whl/cu118
    check_err "torch install"

    $PYTHON_BIN -m pip install \
        wandb gdown pycocotools opencv-python-headless scipy scikit-image \
        matplotlib tqdm rich prodigyopt lightning peft einops -q
    $PYTHON_BIN -m pip install -q --upgrade torchmetrics[image]
    $PYTHON_BIN -m pip install scikit-learn==1.6.1 -q

    # Pinned transformers (prevents schema crashes); diffusers from main branch.
    $PYTHON_BIN -m pip install \
        -U https://github.com/huggingface/diffusers/archive/refs/heads/main.zip \
        "transformers==4.46.3" accelerate safetensors -q
    check_err "pip installs"

    rm -rf "$TMPDIR"
    touch "$ENV_DIR/packages_installed.lock"
fi

# GPU availability.
GPU_COUNT=$($PYTHON_BIN -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
if [ "$GPU_COUNT" -eq 0 ]; then
    echo "FATAL: no CUDA GPUs visible."
    exit 1
fi
for i in $(seq 0 $((GPU_COUNT - 1))); do
    GPU_NAME=$($PYTHON_BIN -c "import torch; print(torch.cuda.get_device_name($i))" 2>/dev/null)
    GPU_MEM=$($PYTHON_BIN -c "import torch; print(round(torch.cuda.get_device_properties($i).total_memory / 1e9, 1))" 2>/dev/null)
    echo "GPU $i: $GPU_NAME (${GPU_MEM} GB)"
done

# Env smoke test.
$PYTHON_BIN - <<'PYEOF'
import sys
checks = {
    "torch":        "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(f'  torch {torch.__version__} (CUDA OK)')",
    "lightning":    "import lightning; print(f'  lightning {lightning.__version__}')",
    "diffusers":    "from diffusers import ControlNetModel; print('  diffusers: ControlNetModel OK')",
    "transformers": "from transformers import CLIPTokenizer; print('  transformers: CLIPTokenizer OK')",
    "sklearn":      "import sklearn; print(f'  scikit-learn {sklearn.__version__}')",
}
failed = []
for name, stmt in checks.items():
    try:
        exec(stmt)
    except Exception as e:
        print(f"  {name}: {e}")
        failed.append(name)
if failed:
    print(f"\n{len(failed)} package(s) failed smoke test: {failed}")
    sys.exit(1)
PYEOF
check_err "env smoke test"

# Shared weights.
WEIGHTS_DIR="$PGCN_WEIGHTS_ROOT/weights"
mkdir -p "$WEIGHTS_DIR"
cd "$WEIGHTS_DIR"
if [ ! -f "pca_model_33x33_128comp.pkl" ]; then
    echo "Downloading PCA model..."
    $PYTHON_BIN -m gdown 1TwDCPZf-eebh0zyiQtdQLsJymmFOCjM5 -O pca_model_33x33_128comp.pkl
    check_err "PCA download"
fi
if [ ! -f "custom_blur_centered.mat" ]; then
    echo "Downloading blur kernels..."
    $PYTHON_BIN -m gdown 1o1ruvDSbR9R12DzjA-2KIps7cqy4544v -O custom_blur_centered.mat
    check_err "Kernel download"
fi

# Pretrained 131-channel ControlNet.
if [ ! -f "$PGCN_PRETRAINED_CTRL/config.json" ]; then
    echo "Downloading pretrained 131-channel ControlNet..."
    mkdir -p "$PGCN_PRETRAINED_CTRL"
    cd "$PGCN_PRETRAINED_CTRL"
    $PYTHON_BIN -m gdown --folder \
        https://drive.google.com/drive/folders/1nCjIZ33JB7ILcgTBbZiuBqdz9Z24sl5m -O .
    check_err "ControlNet download"
fi

# Dataset preparation (COCO mandatory; DIV2K optional).
cd "$PGCN_PROJECT_ROOT"
if [ ! -f "$PGCN_DATA_ROOT/DATA_READY.lock" ]; then
    $PYTHON_BIN "$PGCN_PROJECT_ROOT/scripts/prepare_dataset.py"
    check_err "prepare_dataset.py"
    if [ ! -f "$PGCN_DATA_ROOT/DATA_READY.lock" ]; then
        echo "FATAL: DATA_READY.lock missing after prepare_dataset.py."
        exit 1
    fi
fi

TRAIN_COUNT=$(find "$PGCN_DATA_ROOT/data/coco_dataset_2017/train2017" -type f 2>/dev/null | wc -l)
DIV2K_COUNT=$(find "$PGCN_DATA_ROOT/data/DIV2K/DIV2K_train_HR" -type f -name "*.png" 2>/dev/null | wc -l)
echo "COCO train: $TRAIN_COUNT / 118287 (required)"
echo "DIV2K     : $DIV2K_COUNT / 800 (optional)"
if [ "$TRAIN_COUNT" -ne 118287 ]; then
    echo "FATAL: COCO incomplete at $PGCN_DATA_ROOT/data/coco_dataset_2017/train2017"
    exit 1
fi

CKPT_COUNT=$(find "$PGCN_EXP_DIR" -name "*.ckpt" 2>/dev/null | wc -l)
LAST_CKPT=$(find "$PGCN_EXP_DIR" -name "last.ckpt" 2>/dev/null | head -1)

{
    printf "  %-22s %s\n" "Mode:"               "$MODE"
    printf "  %-22s %s\n" "COCO train images:"  "$TRAIN_COUNT / 118287"
    printf "  %-22s %s\n" "DIV2K HR images:"    "$DIV2K_COUNT / 800"
    printf "  %-22s %s\n" "Saved checkpoints:"  "$CKPT_COUNT"
    printf "  %-22s %s\n" "Resume checkpoint:"  "${LAST_CKPT:-none found}"
    echo
    echo "  Env    : $ENV_DIR"
    echo "  Data   : $PGCN_DATA_ROOT/data"
    echo "  Weights: $PGCN_WEIGHTS_ROOT/weights"
    echo "  Exp    : $PGCN_EXP_DIR"
} | tee "$PGCN_SETUP_LOCK"

echo "Ready to train."
