import os
import sys
import shutil
import time
import subprocess
from pathlib import Path

# --- 1. Environment & Paths ---
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
JOB_ID = os.environ.get("SLURM_JOB_ID", "local")
USER = os.environ.get("USER", "user")

# Path resolution (PGCN_* env vars override the HPC defaults).
#   PGCN_DATA_ROOT     — parent of `data/` (final destination for extracted images)
#   PGCN_WEIGHTS_ROOT  — parent of `weights/` (workbench root; also where the
#                        persistent tar cache lives so re-runs skip re-download)
#
# HPC defaults:
#   LOCAL_BASE     = /local_scratch/$SLURM_JOB_ID/data    (per-job NVMe)
#   PERSISTENT_DIR = $PGCN_WEIGHTS_ROOT/data/dataset_tars
#   HEAVY_WORKBENCH= $PGCN_WEIGHTS_ROOT/workbench
DATA_ROOT    = os.environ.get("PGCN_DATA_ROOT", f"/local_scratch/{JOB_ID}")
WEIGHTS_ROOT = os.environ.get("PGCN_WEIGHTS_ROOT") or os.getcwd()

LOCAL_BASE      = Path(DATA_ROOT) / "data"
LOCK_FILE       = Path(DATA_ROOT) / "DATA_READY.lock"
PERSISTENT_DIR  = Path(WEIGHTS_ROOT) / "data" / "dataset_tars"
HEAVY_BASE_DIR  = Path(WEIGHTS_ROOT) / "data"
HEAVY_WORKBENCH = Path(WEIGHTS_ROOT) / "workbench"

# =========================================================
# Dataset registry
# =========================================================
# Optional per-entry fields:
#   zip_folder      : folder name inside the zip when it differs from the dict key.
#                     The loop will rename the extracted folder to match the key.
#   use_local_ssd   : if False the dataset is extracted once to a persistent location
#                     (persistent_extract_base / extract_dir / key) and never copied
#                     to the ephemeral NVMe.  Suitable for very large datasets (>20 GB).
#   persistent_extract_base : root for use_local_ssd=False extraction.
#                     Defaults to HEAVY_DIR/data.
DATASETS = {
    "train2017": {
        "url": "http://images.cocodataset.org/zips/train2017.zip",
        "tar_name": "train2017.tar",
        "extract_dir": "coco_dataset_2017"
    },
    "val2017": {
        "url": "http://images.cocodataset.org/zips/val2017.zip",
        "tar_name": "val2017.tar",
        "extract_dir": "coco_dataset_2017"
    },
    "annotations": {
        "url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "tar_name": "annotations_trainval2017.tar",
        "extract_dir": "coco_dataset_2017"
    },
    "DIV2K_train_HR": {
        "url": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
        "tar_name": "DIV2K_train_HR.tar",
        "extract_dir": "DIV2K"
    },
}

def run(cmd):
    print(f"Executing: {cmd}")
    return subprocess.run(cmd, shell=True)


# Only rank 0 downloads / unpacks. Other ranks wait on LOCK_FILE below.
if LOCAL_RANK == 0:
    print(f"Rank 0: preparing data (job {JOB_ID})")
    PERSISTENT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_BASE.mkdir(parents=True, exist_ok=True)
    HEAVY_WORKBENCH.mkdir(parents=True, exist_ok=True)

    for name, info in DATASETS.items():
        use_local_ssd = info.get("use_local_ssd", True)
        zip_folder    = info.get("zip_folder", name)

        if use_local_ssd:
            target_root = LOCAL_BASE / info["extract_dir"]
        else:
            persistent_base = Path(info.get("persistent_extract_base", str(HEAVY_BASE_DIR)))
            target_root = persistent_base / info["extract_dir"]

        target_root.mkdir(parents=True, exist_ok=True)
        final_path = target_root / name

        if final_path.exists() and any(final_path.iterdir()):
            n = sum(1 for _ in final_path.glob("*") if not _.is_dir())
            tier = "local NVMe" if use_local_ssd else "lab scratch"
            print(f"  {name}: {n} files already on {tier} ({final_path}). Skipping.")
            continue

        # Workbench (download + unzip). NVMe is ~20 GB so >5 GB workbenches go to lab scratch.
        if use_local_ssd:
            workbench = Path(f"/local_scratch/{JOB_ID}/temp_build_{name}")
        else:
            workbench = HEAVY_WORKBENCH / f"temp_build_{name}"
        workbench.mkdir(parents=True, exist_ok=True)

        # Persistent archive (only for NVMe-backed datasets, so future jobs skip the download).
        tar_path = PERSISTENT_DIR / info["tar_name"] if use_local_ssd else None

        # Large datasets require explicit opt-in.
        if not use_local_ssd:
            env_flag       = f"PREPARE_{name.upper()}"
            env_flag_short = "PREPARE_" + name.upper().split("_")[0]
            if (os.environ.get(env_flag, "0") != "1"
                    and os.environ.get(env_flag_short, "0") != "1"):
                print(f"  {name} not prepared. Set {env_flag_short}=1 to download.")
                continue

        # Path A: small dataset — build tar once, extract to NVMe each job.
        if use_local_ssd:
            if not tar_path.exists():
                zip_file = workbench / os.path.basename(info["url"])
                if not zip_file.exists():
                    print(f"  Downloading {name} -> {zip_file}")
                    run(f"wget -c '{info['url']}' -O '{zip_file}'")

                print(f"  Unzipping {name} -> {workbench}")
                run(f"unzip -nq '{zip_file}' -d '{workbench}'")

                extracted = workbench / zip_folder
                desired   = workbench / name
                if zip_folder != name and extracted.exists() and not desired.exists():
                    extracted.rename(desired)

                tar_folder = "annotations" if "annotations" in name else name
                print(f"  Creating {info['tar_name']}")
                run(f"tar -cf '{tar_path}' -C '{workbench}' '{tar_folder}'")
                shutil.rmtree(workbench, ignore_errors=True)

            print(f"  Extracting {info['tar_name']} -> {target_root}")
            run(f"tar -xf '{tar_path}' -C '{target_root}'")

        # Path B: large dataset — download + unzip directly into the persistent location.
        else:
            zip_file = workbench / os.path.basename(info["url"])
            if not zip_file.exists():
                print(f"  Downloading {name} -> {zip_file}")
                run(f"wget -c '{info['url']}' -O '{zip_file}'")
                if not (zip_file.exists() and zip_file.stat().st_size > 1024**3):
                    print(f"  {name}: download incomplete ({zip_file}). Skipping.")
                    continue

            print(f"  Unzipping {name} -> {workbench}")
            run(f"unzip -nq '{zip_file}' -d '{workbench}'")

            candidate_paths = [workbench / zip_folder]
            if not candidate_paths[0].exists():
                candidate_paths = [
                    p for p in workbench.iterdir()
                    if p.is_dir() and sum(1 for _ in p.rglob("*.png")) > 100
                ]
                if not candidate_paths:
                    for sub in workbench.rglob(zip_folder):
                        if sub.is_dir():
                            candidate_paths = [sub]
                            break

            if not candidate_paths:
                print(f"  {name}: could not find image folder inside zip. Workbench: {workbench}")
                continue

            src = candidate_paths[0]
            print(f"  Moving {src} -> {final_path}")
            final_path.parent.mkdir(parents=True, exist_ok=True)
            if final_path.exists():
                shutil.rmtree(final_path)
            shutil.move(str(src), str(final_path))
            shutil.rmtree(workbench, ignore_errors=True)

        n = sum(1 for _ in final_path.glob("*") if not _.is_dir()) if final_path.exists() else 0
        tier = "local NVMe" if use_local_ssd else "lab scratch"
        print(f"  {name}: {n} files on {tier} ({final_path})")

    print("Data preparation complete.")
    LOCK_FILE.touch()
else:
    print(f"Rank {LOCAL_RANK}: waiting for rank 0...")
    while not LOCK_FILE.exists():
        time.sleep(10)