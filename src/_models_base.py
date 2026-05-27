"""
Internal base class for PGControlNetModel.

This file is private (leading underscore) — users of the public API only need
`from src.models_PG_Control import PGControlNetModel`. The public model
inherits from _PGControlNetBase here and adds learnable bridges that
inject ControlNet-encoder features back into the UNet-encoder.

Kept here purely to separate the standard ControlNet plumbing (loading,
freezing, GPU blur assembly, training step, optimizer) from the bridge logic.
"""

import os
import time
import random

import torch
import torch.nn.functional as F
import lightning as L

from diffusers import AutoencoderKL, UNet2DConditionModel, ControlNetModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers.optimization import get_cosine_schedule_with_warmup

# Per-step component timing — opt-in via env var so it costs zero when off.
# Each True doubles synchronisation cost; only enable while diagnosing.
_STEP_PROFILE = os.environ.get("PGCN_PROFILE_STEPS", "0").lower() in ("1", "true", "on")


class _PGControlNetBase(L.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.base_model_id = config.get("base_model_id", "runwayml/stable-diffusion-v1-5")

        # --- 1. Load Pretrained Components ---
        self.tokenizer = CLIPTokenizer.from_pretrained(self.base_model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.base_model_id, subfolder="text_encoder")
        self.vae = AutoencoderKL.from_pretrained(self.base_model_id, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(self.base_model_id, subfolder="unet")
        self.noise_scheduler = DDPMScheduler.from_pretrained(self.base_model_id, subfolder="scheduler")


        pretrained_path = self.config["train"]["pretrained_weights_path"]
        print(f"Loading pretrained ControlNet from {pretrained_path}")
        # Override the pretrained config.json to expect 131 input channels.
        self.controlnet = ControlNetModel.from_pretrained(
            pretrained_path,
            conditioning_channels=131,
            use_safetensors=True
        )

        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.controlnet.train()

        # Gradient checkpointing trades activation memory for ~30% extra compute.
        gc_cfg = config.get("train", config).get("gradient_checkpointing",
                                                 config.get("gradient_checkpointing", False))
        if gc_cfg:
            self.controlnet.enable_gradient_checkpointing()
    def on_train_start(self):
        """Keep frozen backbone modules in eval mode throughout training.

        Lightning may toggle modules back to train() when resuming from a
        checkpoint or after validation.  Pinning them here guarantees that
        BatchNorm / Dropout layers in the frozen VAE/UNet/text-encoder always
        use inference statistics and never accumulate gradients.
        """
        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()

    def on_validation_start(self):
        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()

    def on_load_checkpoint(self, checkpoint):
        # Re-inject the frozen weights from memory so strict loading passes.
        current_state = self.state_dict()
        for key in current_state.keys():
            if key.startswith('unet.') or key.startswith('vae.') or key.startswith('text_encoder.'):
                checkpoint['state_dict'][key] = current_state[key]

    def on_save_checkpoint(self, checkpoint):
        # Drop frozen weights from the saved file (~12 GB -> ~3 GB per ckpt).
        keys_to_remove = [k for k in checkpoint['state_dict'].keys()
                          if k.startswith('unet.') or k.startswith('vae.') or k.startswith('text_encoder.')]
        for key in keys_to_remove:
            del checkpoint['state_dict'][key]

    @staticmethod
    def _assemble_blur_gpu(
        img_patches:  torch.Tensor,   # (B, 3, padded_H, padded_W)
        blur_kernels: torch.Tensor,   # (B, P, kH, kW) — pre-flipped 180°
        blur_masks:   torch.Tensor,   # (B, P, padded_H, padded_W)
        blur_pca:     torch.Tensor,   # (B, P, n_comp)
        noise_sigmas: torch.Tensor,   # (B,)
        pad: int = 24,
    ):
        """
        Assemble condition_0 (blurred image) and condition_1 (PCA map) on GPU.

        Replaces the per-sample CPU convolution loop in Dataset_COCO.__getitem__.
        Uses two grouped conv2d calls that process the full batch×pca_size tensor
        in a single CUDA dispatch — empirically 10-30× faster than the equivalent
        MKL CPU path.

        Memory peak (bf16, B=32, P=15, 33×33 kernel, 560×560 padded patch):
          imgs_rep tensor:  ~1 GB  (halved vs fp32 by Lightning's autocast)
          masks_flat:       ~350 MB
          Both are transient and freed after accumulation.

        Returns
        -------
        condition_0 : (B, 3, H, W)       blurred image, clamped [0, 1]
        condition_1 : (B, n_comp, H, W)  weighted PCA map
        """
        B, P, kH, kW = blur_kernels.shape
        C   = img_patches.shape[1]   # 3
        nc  = blur_pca.shape[2]      # 128
        kp  = kH // 2                # replicate-pad radius (16 for kH=33)

        # ── 1. Blur all masks: (B*P) parallel depthwise convolutions ──────────
        m_pad  = F.pad(blur_masks, (kp,)*4, mode='replicate')     # (B,P,H+2kp,W+2kp)
        m_flat = m_pad.view(1, B*P, *m_pad.shape[2:])             # (1,B*P,H+2kp,W+2kp)
        k_flat = blur_kernels.reshape(B*P, 1, kH, kW)
        bm     = F.conv2d(m_flat, k_flat, groups=B*P).squeeze(0)  # (B*P,H,W)
        bm     = bm.view(B, P, *bm.shape[1:])                     # (B,P,H,W)

        # ── 2. Blur image with every kernel: (B*P*3) parallel convolutions ────
        # Each of the B images is expanded P times (one per kernel), then the
        # full (B×P×3) batch is processed in a single conv2d call.
        i_pad  = F.pad(img_patches, (kp,)*4, mode='replicate')              # (B,3,H+2kp,W+2kp)
        i_rep  = i_pad.unsqueeze(1).expand(-1,P,-1,-1,-1).contiguous()      # (B,P,3,H+2kp,W+2kp)
        i_flat = i_rep.view(1, B*P*C, *i_rep.shape[3:])                     # (1,B*P*3,...)
        k_rgb  = k_flat.repeat_interleave(C, dim=0)                          # (B*P*3,1,kH,kW)
        bi     = F.conv2d(i_flat, k_rgb, groups=B*P*C)                      # (1,B*P*3,H,W)
        bi     = bi.view(B, P, C, *bi.shape[2:])                            # (B,P,3,H,W)

        # ── 3. Weighted RGB accumulation (avoid huge broadcast tensors) ───────
        # Equivalent to: (bi * bm.unsqueeze(2)).sum(dim=1), but without creating
        # a (B,P,C,H,W) temporary.  C=3, so three small einsums are cheap.
        rgb_acc = torch.stack(
            [torch.einsum("bphw,bphw->bhw", bi[:, :, c], bm) for c in range(C)],
            dim=1,
        )  # (B,3,H,W)
        mask_sum = bm.sum(dim=1, keepdim=True).clamp(min=1e-6)    # (B,1,H,W)
        c0_raw = rgb_acc / mask_sum

        # ── 4. PCA map via batched GEMM (avoid (B,P,nc,H,W) temporary) ───────
        # c1[b,n,h,w] = sum_p blur_pca[b,p,n] * bm[b,p,h,w]
        Hm, Wm = bm.shape[-2], bm.shape[-1]
        bm_flat = bm.reshape(B, P, Hm * Wm)                        # (B,P,HW)
        c1_raw = torch.bmm(blur_pca.transpose(1, 2).contiguous(),  # (B,nc,P)
                           bm_flat)                                 # (B,P,HW)
        c1_raw = c1_raw.view(B, nc, Hm, Wm) / mask_sum             # (B,nc,H,W)

        # ── 5. Per-sample noise ────────────────────────────────────────────────
        if noise_sigmas.max().item() > 0:
            sig    = noise_sigmas.to(c0_raw.dtype).view(B, 1, 1, 1)
            c0_raw = (c0_raw + torch.randn_like(c0_raw) * sig).clamp(0, 1)

        # ── 6. Crop the conv-border padding ────────────────────────────────────
        return c0_raw[..., pad:-pad, pad:-pad], c1_raw[..., pad:-pad, pad:-pad]

    def forward(self, noisy_latents, timesteps, encoder_hidden_states, control_condition):
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states, controlnet_cond=control_condition, return_dict=False
        )
        return self.unet(
            noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_res_samples, mid_block_additional_residual=mid_block_res_sample, return_dict=False
        )[0]

    # ------------------------------------------------------------------
    # Per-step timing helpers
    # ------------------------------------------------------------------
    # Adds < 5 µs overhead when _STEP_PROFILE is False (one boolean check +
    # one early return).  When True, every component's wall-time is logged
    # to wandb so you can plot e.g. `train/timing/forward_ms` over steps.
    # The torch.cuda.synchronize() calls are necessary — without them you'd
    # only measure kernel *launch* time, not GPU work.
    def _tic(self):
        if _STEP_PROFILE and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _toc(self, name: str, start: float, batch_size: int):
        if not _STEP_PROFILE:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # rank_zero_only=True keeps one number per metric; sync_dist would
        # add an all_reduce that itself becomes a sync barrier.
        self.log(f"train/timing/{name}_ms", elapsed_ms,
                 on_step=True, on_epoch=False, rank_zero_only=True,
                 batch_size=batch_size)

    def training_step(self, batch, batch_idx):
        t_step = self._tic()
        sharp_images = batch['image']
        prompts      = list(batch['description'])
        B            = sharp_images.shape[0]

        if random.random() < 0.2:
            prompts = [""] * len(prompts)

        # `assemble_on_gpu` is a (B,) float tensor: 1.0 = raw-component sample
        # (assembled here), 0.0 = pre-computed condition tensors in the batch.
        flags    = batch.get('assemble_on_gpu')
        raw_idx  = None
        if flags is not None:
            raw_mask = flags.bool()
            raw_idx  = raw_mask.nonzero(as_tuple=True)[0]

        if raw_idx is not None and raw_idx.numel() == B:
            # Fast path: entire batch is GPU-assembled. Skip reading/cloning
            # batch['condition_0/1'] (zero placeholders, ~4 GB to clone).
            t = self._tic()
            with torch.no_grad():
                cond_0, cond_1 = self._assemble_blur_gpu(
                    img_patches  = batch['img_patch'],
                    blur_kernels = batch['blur_kernels'],
                    blur_masks   = batch['blur_masks'],
                    blur_pca     = batch['blur_pca'],
                    noise_sigmas = batch['noise_sigma'],
                )
            self._toc("gpu_assemble", t, B)
        elif raw_idx is not None and raw_idx.numel() > 0:
            # Mixed batch: clone the pre-computed slots; assembly fills the raw ones.
            cond_0 = batch['condition_0'].clone()
            cond_1 = batch['condition_1'].clone()
            t = self._tic()
            with torch.no_grad():
                c0, c1 = self._assemble_blur_gpu(
                    img_patches  = batch['img_patch'][raw_idx],
                    blur_kernels = batch['blur_kernels'][raw_idx],
                    blur_masks   = batch['blur_masks'][raw_idx],
                    blur_pca     = batch['blur_pca'][raw_idx],
                    noise_sigmas = batch['noise_sigma'][raw_idx],
                )
            cond_0[raw_idx] = c0
            cond_1[raw_idx] = c1
            self._toc("gpu_assemble", t, B)
        else:
            cond_0 = batch['condition_0']
            cond_1 = batch['condition_1']

        control_condition = torch.cat([cond_0, cond_1], dim=1)
        sharp_images = (sharp_images * 2.0) - 1.0
        control_condition[:, :3] = (control_condition[:, :3] * 2.0) - 1.0

        t = self._tic()
        text_inputs = self.tokenizer(prompts, padding="max_length",
                                     max_length=self.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt").to(self.device)
        encoder_hidden_states = self.text_encoder(text_inputs.input_ids)[0]
        self._toc("text_encode", t, B)

        t = self._tic()
        latents = self.vae.encode(sharp_images).latent_dist.sample() * self.vae.config.scaling_factor
        self._toc("vae_encode", t, B)

        noise          = torch.randn_like(latents)
        timesteps_     = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                       (B,), device=self.device).long()
        noisy_latents  = self.noise_scheduler.add_noise(latents, noise, timesteps_)

        t = self._tic()
        model_pred = self(noisy_latents, timesteps_, encoder_hidden_states, control_condition)
        loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
        self._toc("forward", t, B)

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True,
                 sync_dist=True, batch_size=B)
        self._toc("step_total", t_step, B)
        return loss

    def configure_optimizers(self):
        train_cfg = self.config.get("train", self.config)
        optimizer_cfg = train_cfg.get("optimizer", {"type": "AdamW", "params": {"lr": 1e-5}})
        optimizer = torch.optim.AdamW(self.controlnet.parameters(), **optimizer_cfg["params"])
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=train_cfg.get("lr_warmup_steps", 1000),
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
