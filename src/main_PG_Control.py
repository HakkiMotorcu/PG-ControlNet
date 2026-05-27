# src/main_PG_Control.py
import os
import warnings

# Credentials are read from the standard locations:
#   - HF_TOKEN env var, OR ~/.cache/huggingface/token  (run `huggingface-cli login` once)
#   - WANDB_API_KEY env var, OR ~/.netrc              (run `wandb login` once)
# GPU selection is controlled via CUDA_VISIBLE_DEVICES in your shell
# (e.g. `CUDA_VISIBLE_DEVICES=0 bash safe_run.sh`).

# Silence known third-party deprecations
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*anonymous.*has no effect.*")

import torch
from huggingface_hub import login

# login() with no args uses HF_TOKEN env var if set, else the cached token
# from `huggingface-cli login`. If neither is present it will prompt
# (interactive) or raise (headless) with a clear message.
login()

from torch.utils.data import ConcatDataset

from src.utils import get_rank
from lightning import seed_everything   # Lightning's version supports workers=True
from src.dataset import Dataset_COCO, Dataset_DIV2K
from src.models_PG_Control import PGControlNetModel
from src.trainer_PG_Control import launch_train

USER = os.environ.get("USER", "user")
JOB_ID = os.environ.get("SLURM_JOB_ID", "local")

# Project root = parent of src/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Path roots (env-var-driven; PGCN_ prefix avoids collisions with other tools) ──
# Defaults are repo-local so a fresh clone runs out of the box. The HPC launcher
# (safe_run.sh MODE=hpc) overrides these with /scratch and /local_scratch paths.
#
#   PGCN_DATA_ROOT       — parent of `data/` (e.g. data/coco_dataset_2017/...)
#   PGCN_WEIGHTS_ROOT    — parent of `weights/` (PCA pkl, kernel mat, etc.)
#   PGCN_EXP_DIR         — where training writes checkpoints / wandb / samples
#   PGCN_PRETRAINED_CTRL — pretrained 131-ch ControlNet folder (full path)
#
# Legacy LOCAL_DIR / HEAVY_DIR names retained so the config dict below is unchanged.
LOCAL_DIR     = os.environ.get("PGCN_DATA_ROOT",       _PROJECT_ROOT)
HEAVY_DIR     = os.environ.get("PGCN_WEIGHTS_ROOT",    _PROJECT_ROOT)
EXP_DIR       = os.environ.get("PGCN_EXP_DIR",         os.path.join(_PROJECT_ROOT, "experiments"))
PRETRAINED_CTRL_DIR = os.environ.get(
    "PGCN_PRETRAINED_CTRL",
    os.path.join(_PROJECT_ROOT, "weights", "pretrained_controlnet"),
)

# Per-run name — used for both the wandb run identifier and the filesystem
# directory under $PGCN_EXP_DIR. Override per training run by exporting
# PGCN_RUN_NAME=my_experiment before launching train.sh.
RUN_NAME = os.environ.get("PGCN_RUN_NAME", "pg_controlnet")

# THE MASTER CONFIG FOR PG_CONTROL (SD 1.5)
config = {
    "base_model_id": "runwayml/stable-diffusion-v1-5",
    "train": {
        "run_name": RUN_NAME,
        "precision": "bf16-mixed",

        # --- STREAMLINED PATHS ---
        # Override via PGCN_PRETRAINED_CTRL / PGCN_EXP_DIR / PGCN_RUN_NAME env vars.
        "pretrained_weights_path": PRETRAINED_CTRL_DIR,
        # "pretrained_weights_path": None,
        "save_path": f"{EXP_DIR}/{RUN_NAME}",
        # Specific .ckpt path to force-resume from, or None to auto-detect last.ckpt from save_path.
        "resume_ckpt_path": f"{EXP_DIR}/{RUN_NAME}/checkpoints/last.ckpt",
        
        # Bridge training phase (PGControlNetModel inherits this).
        #   "bridges_only" — freeze ControlNet, warm up bridges for 1-2K steps first
        #   "full"         — train ControlNet + bridges jointly (default for fine-tuning)
        "bridge_train_phase": "full",

        # Batching: effective batch = batch_size * accumulate_grad_batches.
        "batch_size": 21,
        "accumulate_grad_batches": 2,

        # 0 = single-process loading. Raising this multiplies host-RAM use
        # by workers × ranks (fork cost), so bump carefully.
        "dataloader_workers": 0,
        
        # Steps & Logging
        "max_steps": 1000000,
        "save_interval": 500,
        # ModelCheckpoint keeps `keep_top_k` best + `last.ckpt` (3 files total at k=2).
        # Each ckpt is ~4 GB (361M ControlNet + 4M bridge + AdamW moments).
        # Drop to 1 if personal scratch quota gets tight again.
        "keep_top_k": 2,
        # Validation sampling pauses rank 0 (full SD pipeline runs) and barriers
        # rank 1. Setting this to 10 is useful for rapid validation-path checks.
        "sample_interval": 120,
        "seed": 7,

        # Gradient clipping.  0.5 was too aggressive for a 365M-param model
        # immediately after a fresh-optimizer reset (silently truncates the
        # warmup gradients and produces a deceptively flat early loss curve).
        "gradient_clip_val": 1.0,
        
        # Which datasets to load. Must match a "type" key in data.train.datasets below.
        # Default: 100% COCO. To add DIV2K, uncomment the DIV2K entry in datasets and
        # add "DIV2K" here + give it a weight in dataset_weights below.
        "active_datasets": ["COCO"],

        # Per-dataset sampling weights for WeightedRandomSampler.
        # Keys must match active_datasets entries exactly.
        # If this dict is empty or absent, all active datasets are sampled uniformly.
        "dataset_weights": {
            "COCO":  1.0,
            # "DIV2K": 0.1,   # example: mix in 10% DIV2K (also uncomment in datasets below + active_datasets)
        },
        # Optimization
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": 5e-5, "weight_decay": 1e-2}
        },
        "lr_warmup_steps": 500,
        "wandb": {"project": "pg-controlnet-deblur"},
        
        "test_settings": {
            "inference_steps": 28,
            "guidance_scale": 3.5,
            "height": 512,
            "width": 512
        }
    },
    "data": {
            "train": {
                "datasets": [
                    {
                        "type": "COCO",
                        "phase": "train",
                        "dataroot_H": f"{LOCAL_DIR}/data/coco_dataset_2017/train2017",
                        "coco_annotation_path": f"{LOCAL_DIR}/data/coco_dataset_2017/annotations/instances_train2017.json",
                        "coco_caption_path": f"{LOCAL_DIR}/data/coco_dataset_2017/annotations/captions_train2017.json",
                        "H_size": 512,
                        "pca_path": f"{HEAVY_DIR}/weights/pca_model_33x33_128comp.pkl",
                        "motion_ker_path": f"{HEAVY_DIR}/weights/custom_blur_centered.mat",
                        "sigma": [5, 10],
                        "no_aug_prob": 0.05,
                        "use_raw_kernels": False,
                        "kernel_zoom_in_prob": 0.5,
                        "p_drop_psf": 0.1
                    },
                    # ── Example: add DIV2K alongside COCO ──────────────────────────
                    # 1. Uncomment the block below.
                    # 2. Add "DIV2K" to "active_datasets" in the train block above.
                    # 3. Give it a weight in "dataset_weights" (e.g. "DIV2K": 0.1).
                    # {
                    #     "type": "DIV2K",
                    #     "phase": "train",
                    #     "dataroot_H": f"{LOCAL_DIR}/data/DIV2K/DIV2K_train_HR",
                    #     "H_size": 512,
                    #     "pca_path": f"{HEAVY_DIR}/weights/pca_model_33x33_128comp.pkl",
                    #     "motion_ker_path": f"{HEAVY_DIR}/weights/custom_blur_centered.mat",
                    #     "sigma": [5, 10],
                    #     "no_aug_prob": 0.05,
                    #     "use_raw_kernels": False,
                    #     "kernel_zoom_in_prob": 0.5,
                    #     "p_drop_psf": 0.1
                    # },
                ]
            },
            "val": {
                "type": "COCO", 
                "phase": "val",
                "dataroot_H": f"{LOCAL_DIR}/data/coco_dataset_2017/val2017",
                "coco_annotation_path": f"{LOCAL_DIR}/data/coco_dataset_2017/annotations/instances_val2017.json",
                "coco_caption_path": f"{LOCAL_DIR}/data/coco_dataset_2017/annotations/captions_val2017.json",
                "H_size": 512,
                "pca_path": f"{HEAVY_DIR}/weights/pca_model_33x33_128comp.pkl",
                "motion_ker_path": f"{HEAVY_DIR}/weights/custom_blur_centered.mat",
                "sigma": [5, 5], 
                "use_raw_kernels": True, 
                "kernel_zoom_in_prob": 0.0
            }
        }
}

if __name__ == "__main__":
    torch.set_float32_matmul_precision('high')  
    torch.backends.cudnn.benchmark = True
    # Removed: set_warn_on_accumulate_grad_stream_mismatch was dropped in PyTorch 2.4+
    
 
    
    is_main, rank = get_rank()
    # workers=True propagates the seed into DataLoader worker processes via
    # Lightning's worker_init_fn.  Without it, every epoch's RNG state in the
    # workers is correlated, producing repeated augmentation patterns.
    seed_everything(config["train"]["seed"], workers=True)

    active_datasets = list(config["train"]["active_datasets"])
    if is_main: print(f"Active datasets (requested): {active_datasets}")

    ds_builders = {
        "COCO":  lambda opt: Dataset_COCO(opt),
        "DIV2K": lambda opt: Dataset_DIV2K(opt),
    }

    # Defensive pre-flight: drop any dataset whose dataroot_H is missing/empty.
    # Prevents an opaque FileNotFoundError deep inside the dataset constructor
    # and lets training proceed with whatever data is actually on disk.
    pruned = []
    for ds_opt in config["data"]["train"]["datasets"]:
        ds_type = ds_opt["type"]
        if ds_type not in active_datasets:
            continue
        root = ds_opt.get("dataroot_H")
        if not root or not os.path.isdir(root) or not os.listdir(root):
            if is_main:
                print(f"Skipping {ds_type}: dataroot_H missing or empty -> {root}")
                print(f"  (run setup.sh / PREPARE_{ds_type}=1, or remove from active_datasets)")
            pruned.append(ds_type)
    if pruned:
        active_datasets = [d for d in active_datasets if d not in pruned]
        weights = config["train"].get("dataset_weights", {})
        if weights:
            kept = {k: v for k, v in weights.items() if k in active_datasets}
            total = sum(kept.values()) or 1.0
            kept = {k: v / total for k, v in kept.items()}
            config["train"]["dataset_weights"] = kept
            if is_main:
                print(f"Renormalized dataset_weights: {kept}")
        config["train"]["active_datasets"] = active_datasets
        if is_main:
            print(f"Active datasets (final):    {active_datasets}")
    if not active_datasets:
        raise RuntimeError("No usable datasets remain after filtering. Aborting.")

    train_datasets = []
    active_ds_opts = []  # track filtered opts so labels stay aligned with train_datasets
    for ds_opt in config["data"]["train"]["datasets"]:
        ds_type = ds_opt["type"]
        if ds_type not in active_datasets:
            continue
        if ds_type not in ds_builders:
            raise ValueError(f"Unknown dataset type: '{ds_type}'")
        train_datasets.append(ds_builders[ds_type](ds_opt))
        active_ds_opts.append(ds_opt)
        if is_main: print(f"Loaded {ds_type}: {ds_opt['dataroot_H']}")
    if is_main:
        print("\n--- Dataset Lengths ---")
        for ds, ds_opt in zip(train_datasets, active_ds_opts):
            print(f"  {ds_opt['type']:8s}: {len(ds):>7,} images  ({ds_opt['dataroot_H']})")
        print("-----------------------\n")
    train_ds = ConcatDataset(train_datasets)
    val_ds = Dataset_COCO(config["data"]["val"])

    if is_main:
        print(f"Total training images: {len(train_ds)}")
        print(f"Building PGControlNetModel (131-ch ControlNet + bridges)")
    model = PGControlNetModel(config)

    launch_train(train_ds, model, config, val_dataset=val_ds)
