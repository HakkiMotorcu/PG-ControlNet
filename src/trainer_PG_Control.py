import os
import sys
import warnings
from torch.utils.data._utils.collate import default_collate

# Suppress known Lightning/wandb/hf warnings that carry no diagnostic value
# for this project.  Each filter is targeted to a specific message so genuine
# new warnings are still surfaced.
warnings.filterwarnings(
    "ignore",
    message=".*The `srun` command is available on your system but is not used.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*Found.*module.*in eval mode at the start of training.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*You're resuming from a checkpoint that ended before the epoch ended.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*Checkpoint directory.*exists and is not empty.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*Precision bf16-mixed is not supported by the model summary.*",
)

import time
import random
import json
import yaml
import torch
import lightning as L
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, WeightedRandomSampler, ConcatDataset
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar, LearningRateMonitor
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.profilers import PyTorchProfiler, SimpleProfiler

import wandb
from diffusers import StableDiffusionControlNetPipeline

from src.models_PG_Control import PGControlNetModel

class TrainingCallback(L.Callback):
    def __init__(self, run_name, training_config: dict, test_function=None, val_dataset=None):
        self.run_name = run_name
        self.config = training_config
        self.sample_interval = self.config.get("sample_interval", 1000)
        self.save_path = self.config.get("save_path", "./output")
        self.test_function = test_function
        self.val_dataset = val_dataset
        self.total_steps = 0

    def on_exception(self, trainer, pl_module, exception):
        if trainer.is_global_zero:
            print(f"Training interrupted by exception: {exception}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Stack all per-tensor grad norms and sync once for mean+max — the
        # naive per-tensor .item() loop was ~500 device→host syncs per step.
        per_tensor_norms = [
            param.grad.detach().norm(2)
            for param in pl_module.parameters()
            if param.grad is not None
        ]
        if per_tensor_norms:
            stacked = torch.stack(per_tensor_norms)
            pl_module.log("train/gradient_norm_avg", stacked.mean().item(), on_step=True)
            pl_module.log("train/gradient_norm_max", stacked.max().item(),  on_step=True)

        mem_gb = torch.cuda.memory_allocated() / 1e9
        pl_module.log("debug/gpu_mem_gb", mem_gb, on_step=True, logger=True, sync_dist=True)

        optimizer = trainer.optimizers[0]
        if 'd' in optimizer.param_groups[0]:
            pl_module.log("train/prodigy_d_engine", optimizer.param_groups[0]['d'], on_step=True, logger=True)

        # Bridge health: confirms zero-init parameters are actually moving.
        if hasattr(pl_module, "bridge") and self.total_steps % 10 == 0:
            with torch.no_grad():
                w_stats = []
                nz_stats = []
                g_stats = []
                for proj in pl_module.bridge.projs:
                    w = proj.weight.detach()
                    w_stats.append(w.norm(2))
                    nz_stats.append((w.abs() > 1e-8).float().mean())
                    if proj.weight.grad is not None:
                        g_stats.append(proj.weight.grad.detach().norm(2))

                if w_stats:
                    w_stack = torch.stack(w_stats)
                    nz_stack = torch.stack(nz_stats)
                    pl_module.log("bridge/weight_norm_mean", w_stack.mean().item(),
                                  on_step=True, logger=True, rank_zero_only=True)
                    pl_module.log("bridge/weight_norm_max", w_stack.max().item(),
                                  on_step=True, logger=True, rank_zero_only=True)
                    pl_module.log("bridge/nonzero_ratio_mean", nz_stack.mean().item(),
                                  on_step=True, logger=True, rank_zero_only=True)
                if g_stats:
                    g_stack = torch.stack(g_stats)
                    pl_module.log("bridge/grad_norm_mean", g_stack.mean().item(),
                                  on_step=True, logger=True, rank_zero_only=True)
                    pl_module.log("bridge/grad_norm_max", g_stack.max().item(),
                                  on_step=True, logger=True, rank_zero_only=True)

        if self.total_steps % self.sample_interval == 0 and self.total_steps > 0:
            if trainer.is_global_zero and self.test_function:
                print(f"Step {self.total_steps}: running validation...")
                pl_module.eval()
                torch.cuda.empty_cache()

                self.test_function(
                    pl_module,
                    self.save_path,
                    f"val_step_{trainer.global_step}",
                    self.val_dataset,
                    self.config.get("test_settings", {})
                )

                # Re-enter training mode, but ONLY for the trainable submodules.
                # `pl_module.train()` would flip every child (vae/unet/text_encoder)
                # back into train mode, defeating the eval-mode pin done in
                # PGControlNetModel.on_train_start.  Toggle them explicitly instead.
                pl_module.controlnet.train()
                if hasattr(pl_module, "bridge"):
                    pl_module.bridge.train()
                pl_module.vae.eval()
                pl_module.unet.eval()
                pl_module.text_encoder.eval()

            # Multi-GPU Barrier to prevent out-of-sync hangs
            trainer.strategy.barrier("val_sync_barrier")

        self.total_steps += 1

def _compute_image_metrics(pred: torch.Tensor, target: torch.Tensor):
    """
    Compute MSE / PSNR / SSIM for tensors in [0,1], shape (3,H,W).
    Uses a lightweight SSIM implementation with local avg pooling.
    """
    pred = pred.clamp(0, 1).float()
    target = target.clamp(0, 1).float()

    mse = torch.mean((pred - target) ** 2).item()
    psnr = 20.0 * torch.log10(torch.tensor(1.0)) - 10.0 * torch.log10(
        torch.tensor(max(mse, 1e-12))
    )
    psnr = psnr.item()

    x = pred.unsqueeze(0)
    y = target.unsqueeze(0)
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu_x = torch.nn.functional.avg_pool2d(x, kernel_size=11, stride=1, padding=5)
    mu_y = torch.nn.functional.avg_pool2d(y, kernel_size=11, stride=1, padding=5)
    sigma_x = torch.nn.functional.avg_pool2d(x * x, 11, 1, 5) - mu_x * mu_x
    sigma_y = torch.nn.functional.avg_pool2d(y * y, 11, 1, 5) - mu_y * mu_y
    sigma_xy = torch.nn.functional.avg_pool2d(x * y, 11, 1, 5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2)
    )
    ssim = ssim_map.mean().item()
    return {"mse": float(mse), "psnr": float(psnr), "ssim": float(ssim)}

def _make_validation_panel(blurry_pil: Image.Image, pred_pil: Image.Image, sharp_pil: Image.Image, metrics: dict):
    """Create a side-by-side panel with metric text overlay for professional logs."""
    w, h = pred_pil.size
    panel_h = h + 52
    panel = Image.new("RGB", (w * 3, panel_h), color=(20, 20, 20))
    panel.paste(blurry_pil, (0, 52))
    panel.paste(pred_pil, (w, 52))
    panel.paste(sharp_pil, (2 * w, 52))

    draw = ImageDraw.Draw(panel)
    draw.text((12, 8), "Input Blur", fill=(230, 230, 230))
    draw.text((w + 12, 8), "Prediction", fill=(230, 230, 230))
    draw.text((2 * w + 12, 8), "Ground Truth", fill=(230, 230, 230))
    metric_text = f"MSE: {metrics['mse']:.6f}   PSNR: {metrics['psnr']:.3f} dB   SSIM: {metrics['ssim']:.4f}"
    draw.text((12, 30), metric_text, fill=(140, 220, 140))
    return panel

@torch.no_grad()
def test_deblurring(model, save_path, file_name, val_dataset, test_config):
    model.eval()
    save_path = os.path.join(save_path, file_name)
    os.makedirs(save_path, exist_ok=True)
    
    sample_idx = random.randint(0, len(val_dataset) - 1)
    sample = val_dataset[sample_idx]

    prompt = sample['description']

    # COCO/DIV2K validation samples now carry tiny placeholders for condition_0/1.
    # Reconstruct full conditions on GPU when assemble_on_gpu is set.
    assemble_flag = bool(sample.get("assemble_on_gpu", torch.tensor(0.0)).item())
    if assemble_flag:
        cond_0, cond_1 = model._assemble_blur_gpu(
            img_patches=sample["img_patch"].unsqueeze(0).to(model.device).to(model.dtype),
            blur_kernels=sample["blur_kernels"].unsqueeze(0).to(model.device).to(model.dtype),
            blur_masks=sample["blur_masks"].unsqueeze(0).to(model.device).to(model.dtype),
            blur_pca=sample["blur_pca"].unsqueeze(0).to(model.device).to(model.dtype),
            noise_sigmas=sample["noise_sigma"].reshape(1).to(model.device).to(model.dtype),
        )
    else:
        cond_0 = sample['condition_0'].unsqueeze(0).to(model.device).to(model.dtype)
        cond_1 = sample['condition_1'].unsqueeze(0).to(model.device).to(model.dtype)
    
    control_condition = torch.cat([cond_0, cond_1], dim=1)
    control_condition[:, :3] = (control_condition[:, :3] * 2.0) - 1.0

    pipeline = StableDiffusionControlNetPipeline(
        vae=model.vae,
        text_encoder=model.text_encoder,
        tokenizer=model.tokenizer,
        unet=model.unet,
        controlnet=model.controlnet,
        scheduler=model.noise_scheduler,
        safety_checker=None,
        feature_extractor=None
    ).to(model.device)
    
    pipeline.set_progress_bar_config(disable=True)
    print(f"Generating validation sample for: {prompt}")

    result = pipeline(
        prompt=prompt,
        image=control_condition, 
        height=test_config.get("height", 512),
        width=test_config.get("width", 512),
        num_inference_steps=test_config.get("inference_steps", 25),
        guidance_scale=test_config.get("guidance_scale", 7.5),
        generator=torch.Generator(device=model.device).manual_seed(42 + model.global_rank)
    )
    
    prediction_pil = result.images[0]
    blurry_pil = TF.to_pil_image(cond_0.squeeze(0).float().clamp(0, 1).cpu())
    sharp_pil = TF.to_pil_image(sample['image'].float().clamp(0, 1))

    pred_tensor = TF.to_tensor(prediction_pil)
    sharp_tensor = sample['image'].float().cpu().clamp(0, 1)
    metrics = _compute_image_metrics(pred_tensor, sharp_tensor)

    panel = _make_validation_panel(blurry_pil, prediction_pil, sharp_pil, metrics)

    prediction_pil.save(os.path.join(save_path, "prediction.jpg"))
    blurry_pil.save(os.path.join(save_path, "input_blur.jpg"))
    sharp_pil.save(os.path.join(save_path, "gt_sharp.jpg"))
    panel.save(os.path.join(save_path, "comparison_with_metrics.jpg"))
    with open(os.path.join(save_path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Validation: MSE={metrics['mse']:.6f}  "
          f"PSNR={metrics['psnr']:.3f}dB  SSIM={metrics['ssim']:.4f}")

    if getattr(model, "logger", None) and isinstance(model.logger, WandbLogger):
        model.logger.experiment.log({
            "Validation Images": [
                wandb.Image(blurry_pil, caption="1. Input (Blurry)"),
                wandb.Image(prediction_pil, caption="2. Prediction"),
                wandb.Image(sharp_pil, caption="3. Ground Truth")
            ],
            "Validation Comparison": wandb.Image(
                panel,
                caption=f"MSE={metrics['mse']:.6f} | PSNR={metrics['psnr']:.3f} dB | SSIM={metrics['ssim']:.4f}"
            ),
            "val/mse": metrics["mse"],
            "val/psnr": metrics["psnr"],
            "val/ssim": metrics["ssim"],
            "global_step": model.global_step
        })

    del pipeline
    torch.cuda.empty_cache()
    # Don't call model.train() — it would flip the frozen vae/unet/text_encoder
    # back into train mode.  The caller (TrainingCallback) is responsible for
    # restoring per-submodule modes.

def _gpu_assembly_collate(batch):
    """Custom collate that handles shape mismatch in condition_0 / condition_1.

    COCO and DIV2K samples return tiny placeholder tensors:
        condition_0 : zeros(1)          — 4 bytes, never read (GPU-assembled)
        condition_1 : zeros(1)          — 4 bytes, never read (GPU-assembled)

    GoPro / DBlur samples return real tensors:
        condition_0 : (3,   H, W)       — blurred image
        condition_1 : (128, H, W)       — PCA map

    When the two datasets appear in the same batch torch.stack() would fail on
    mismatched shapes, so we handle condition_0/1 separately: non-GPU samples
    get their tensors stacked normally; GPU-assembled samples get zeros of the
    right shape (filled in later by _assemble_blur_gpu in training_step).
    All other fields have consistent shapes across datasets and use default_collate.
    """
    import torch

    # Pop the two variable-shape fields before default_collate sees them.
    cond0_list = [s.pop("condition_0") for s in batch]
    cond1_list = [s.pop("condition_1") for s in batch]

    # Collate everything else normally.
    result = default_collate(batch)

    flags = result["assemble_on_gpu"]          # (B,) float tensor

    # Determine the real spatial shape from non-GPU samples, or from the
    # batch image shape if all samples are GPU-assembled.
    H = result["image"].shape[-2]
    W = result["image"].shape[-1]
    nc = None                                  # number of PCA channels

    # Find a non-GPU sample to get the real condition shapes.
    for i, f in enumerate(flags.tolist()):
        if f == 0.0:
            nc = cond1_list[i].shape[0]        # e.g. 128
            break

    # Fall back: use first cond1 that has more than 1 element.
    if nc is None:
        for t in cond1_list:
            if t.numel() > 1:
                nc = t.shape[0]; break

    # If still None (entire batch is GPU-assembled), use placeholder channels.
    # training_step will overwrite these entirely with _assemble_blur_gpu output.
    if nc is None:
        nc = cond1_list[0].numel()             # stays 1 — training_step handles it

    # Build output tensors: real shape for all positions; overwrite GPU slots
    # with zeros (cheap, since training_step replaces them immediately).
    C0 = torch.zeros(len(batch), 3,  H, W)
    C1 = torch.zeros(len(batch), nc, H, W)

    for i, (c0, c1, f) in enumerate(zip(cond0_list, cond1_list, flags.tolist())):
        if f == 0.0:                            # pre-computed: copy real data
            C0[i] = c0
            C1[i] = c1
        # GPU-assembled (f == 1.0): leave as zero — overwritten in training_step

    result["condition_0"] = C0
    result["condition_1"] = C1
    return result


def launch_train(dataset, model, config, val_dataset=None):
    train_cfg = config["train"]
    run_name = train_cfg.get("run_name", "pg-controlnet")

    # Only the global-zero rank should write the YAML backup.
    # `Trainer.is_global_zero` is an instance property — accessing it on the
    # class returns the descriptor (always truthy), so previously every DDP
    # rank wrote the same file simultaneously.  Use the env var DDP sets
    # before any Lightning Trainer instance exists.
    is_rank_zero = (
        os.environ.get("LOCAL_RANK", "0") == "0"
        and os.environ.get("NODE_RANK", "0") == "0"
    )
    if is_rank_zero:
        os.makedirs(train_cfg["save_path"], exist_ok=True)
        with open(os.path.join(train_cfg["save_path"], "config_backup.yaml"), "w") as f:
            yaml.dump(config, f)

    # Build weighted sampler from dict (preferred) or legacy list
    weight_dict = train_cfg.get("dataset_weights", {})
    active_list = train_cfg.get("active_datasets", [])
    legacy_weights = train_cfg.get("sampling_weights", [])

    # Guard: verify no active dataset is empty
    if isinstance(dataset, ConcatDataset):
        for i, ds in enumerate(dataset.datasets):
            ds_name = active_list[i] if i < len(active_list) else f"Dataset_{i}"
            if len(ds) == 0:
                raise ValueError(
                    f"Dataset '{ds_name}' (index {i}) has 0 samples. "
                    f"Check its data directory or remove it from 'active_datasets'."
                )

    if isinstance(dataset, ConcatDataset) and (weight_dict or legacy_weights):
        all_weights = []
        if weight_dict:
            print(f"Dataset weights: {weight_dict}")
            for i, ds in enumerate(dataset.datasets):
                ds_name = active_list[i] if i < len(active_list) else f"Dataset_{i}"
                w = weight_dict.get(ds_name)
                if w is None:
                    raise ValueError(
                        f"Dataset '{ds_name}' not found in 'dataset_weights'. "
                        f"Add it or remove it from 'active_datasets'."
                    )
                all_weights.extend([w / len(ds)] * len(ds))
        else:
            print(f"Dataset weights (legacy list): {legacy_weights}")
            for i, ds in enumerate(dataset.datasets):
                all_weights.extend([legacy_weights[i] / len(ds)] * len(ds))

        weights = torch.DoubleTensor(all_weights)
        sampler = WeightedRandomSampler(weights, num_samples=len(all_weights), replacement=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    _nw = train_cfg.get("dataloader_workers", 4)
    train_loader = DataLoader(
        dataset,
        batch_size=train_cfg.get("batch_size", 1),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=_nw,
        pin_memory=True,
        drop_last=True,
        collate_fn=_gpu_assembly_collate,
        # Workers stay alive between epochs: amortises the fork+model-copy cost
        # that was causing OOM kills when 12 workers × 2 DDP ranks were spawned.
        persistent_workers=_nw > 0,
        # Each worker prefetches `prefetch_factor` batches in the background.
        # Default is 2; bumping to 4 gives a deeper pipeline so a slow worker
        # (e.g. one that just hit a heavy COCO ndimage.convolve) cannot stall
        # the GPU.  Costs ~2x batch RAM per worker — fine at our worker count.
        # prefetch_factor: each worker queues this many samples ahead.
        # After GPU-assembly, each COCO sample carries ~160 MB (condition_1 zeros
        # + blur_masks + img_patch).  At prefetch=4, 6 workers × 4 = 24 buffered
        # samples × 160 MB ≈ 3.8 GB pinned host RAM just for the prefetch queue.
        # With workers now reduced to 2, prefetch=2 is enough (4 buffered samples
        # × 160 MB ≈ 640 MB) and gives the GPU plenty of lead time.
        prefetch_factor=train_cfg.get("prefetch_factor", 2) if _nw > 0 else None,
    )

    logger = WandbLogger(
        project=train_cfg["wandb"]["project"],
        name=run_name,
        save_dir=train_cfg["save_path"]
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=os.path.join(train_cfg["save_path"], "checkpoints"),
            filename=f"{run_name}-{{step}}",
            every_n_train_steps=train_cfg.get("save_interval", 500),
            save_top_k=train_cfg.get("keep_top_k", 2),
            save_last=True,
            monitor="step",
            mode="max",
        ),
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(
            refresh_rate=1,
            theme=RichProgressBarTheme(
                description="green_yellow", progress_bar="green1",
                progress_bar_finished="green1", metrics="grey82", metrics_format=".6f",
            )
        ),
        TrainingCallback(run_name, train_cfg, test_function=test_deblurring, val_dataset=val_dataset)
    ]

    # ----------------------------------------------------------------------
    # Profiling (opt-in via env var — zero overhead when off)
    # ----------------------------------------------------------------------
    #   PGCN_PROFILE=simple   → cheap; per-callback / per-Lightning-stage wall
    #                            times printed at end of run.  Always safe.
    #   PGCN_PROFILE=pytorch  → full torch.profiler trace on rank 0 for a
    #                            short window (wait=2, warmup=2, active=10).
    #                            Produces a chrome trace JSON in
    #                            <save_path>/profiling/.  Adds ~20 % overhead
    #                            during the active window; auto-stops after.
    #   (unset / "0" / "off")  → no profiler, no overhead.
    profile_mode = os.environ.get("PGCN_PROFILE", "0").lower()
    profiler = None
    if profile_mode in ("simple", "1", "true"):
        profiler = SimpleProfiler(
            dirpath=os.path.join(train_cfg["save_path"], "profiling"),
            filename="simple_profile",
        )
        print("SimpleProfiler enabled.")
    elif profile_mode in ("pytorch", "torch"):
        # Only rank 0 writes traces to avoid two ranks racing on the same file.
        is_rank_zero = int(os.environ.get("LOCAL_RANK", "0")) == 0 and \
                       int(os.environ.get("NODE_RANK", "0")) == 0
        if is_rank_zero:
            profiler = PyTorchProfiler(
                dirpath=os.path.join(train_cfg["save_path"], "profiling"),
                filename="torch_trace",
                # 2 wait + 2 warmup + 10 active steps; repeat=1 stops afterward.
                schedule=torch.profiler.schedule(wait=2, warmup=2, active=10, repeat=1),
                record_module_names=True,
                with_stack=False,
                profile_memory=False,
            )
            print("PyTorchProfiler enabled (capturing steps 4-14).")

    trainer = L.Trainer(
        accelerator="gpu",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=False, gradient_as_bucket_view=True),
        precision=train_cfg.get("precision", "bf16-mixed"),
        accumulate_grad_batches=train_cfg.get("accumulate_grad_batches", 1),
        max_steps=train_cfg.get("max_steps", -1),
        gradient_clip_val=train_cfg.get("gradient_clip_val", 1.0),
        logger=logger,
        callbacks=callbacks,
        # Was log_every_n_steps=1 — every step paid a log-flush cost (and a
        # wandb HTTP queue insert).  At ~1 it/s that's negligible, but at the
        # ~3-5 it/s we want it begins to matter.  Per-step train/loss is still
        # captured for the wandb chart via on_step=True; this only changes
        # how often Lightning *flushes* the local metric file.
        log_every_n_steps=train_cfg.get("log_every_n_steps", 5),
        profiler=profiler,
    )

    # ----------------------------------------------------------------------
    # Resume logic
    # ----------------------------------------------------------------------
    # Three cases:
    #   (a) No checkpoint                  → fresh run.
    #   (b) Bridge ckpt → bridge model, OR
    #       base ckpt   → base model       → standard Lightning resume (optimizer +
    #                                        scheduler + global_step all restored).
    #   (c) Base ckpt → bridge model       → manual weight load, fresh optimizer.
    #       Lightning cannot restore the old optimizer state because the bridge
    #       model has 4M extra trainable params, which would either raise
    #       "parameter group size mismatch" or — if we strip optimizer_states
    #       from the checkpoint — "checkpoint contains only the model". So we
    #       sidestep ckpt_path entirely and copy the compatible weights
    #       ourselves. ControlNet weights are fully preserved; only AdamW
    #       moments and global_step reset to zero.
    # ----------------------------------------------------------------------
    ckpt_path = train_cfg.get("resume_ckpt_path")
    if not ckpt_path or not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(train_cfg["save_path"], "checkpoints", "last.ckpt")

    def _ckpt_lacks_bridges(path: str) -> bool:
        """True iff `path` is a checkpoint without any bridge.* keys.

        Checkpoints saved before the bridges existed lack them entirely;
        we load them manually and start with a fresh optimizer because the
        saved optimizer's parameter-group size won't match. The legacy
        `xs_bridge.` prefix is also accepted (remapped in on_load_checkpoint).
        """
        try:
            peek = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"Could not peek into {path} ({e}). Falling back to standard resume.")
            return False
        sd = peek.get("state_dict", {})
        return not any(k.startswith("bridge.") or k.startswith("xs_bridge.") for k in sd)

    if os.path.exists(ckpt_path):
        if _ckpt_lacks_bridges(ckpt_path):
            print(f"Detected pre-bridge checkpoint at {ckpt_path}; manual weight load, fresh optimizer.")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
            non_bridge_missing = [k for k in missing if not k.startswith("bridge.")]
            if non_bridge_missing:
                print(f"  Unexpected missing keys (first 5): {non_bridge_missing[:5]}")
            if unexpected:
                print(f"  Unexpected unused keys (first 5): {unexpected[:5]}")
            n_bridge = sum(1 for k in missing if k.startswith("bridge."))
            print(f"  Loaded {len(ckpt['state_dict'])} weights from base ckpt; "
                  f"{n_bridge} bridge.* tensors zero-initialised.")
            trainer.fit(model, train_loader)
        else:
            print(f"Resuming from {ckpt_path}")
            trainer.fit(model, train_loader, ckpt_path=ckpt_path)
    else:
        print(f"Starting fresh run '{run_name}'")
        trainer.fit(model, train_loader)