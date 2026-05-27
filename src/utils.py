import os
import yaml


def get_rank():
    """Return (is_main_process, local_rank). LOCAL_RANK is set by torchrun/SLURM."""
    try:
        rank = int(os.environ.get("LOCAL_RANK", 0))
    except (TypeError, ValueError):
        rank = 0
    return (rank == 0), rank


def get_config():
    config_path = os.environ.get("PGCN_CONFIG")
    assert config_path is not None, "Please set the PGCN_CONFIG environment variable"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def init_wandb(wandb_config, run_name):
    import wandb
    try:
        assert os.environ.get("WANDB_API_KEY") is not None
        wandb.init(project=wandb_config["project"], name=run_name, config={})
    except Exception as e:
        print("Failed to initialize wandb:", e)
