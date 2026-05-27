"""
PG ControlNet model — 131-channel ControlNet for image deblurring.

The conditioning signal has 131 channels:
    3   RGB blurred image
    128 PCA coefficients of the per-pixel blur kernel

In addition to the standard ControlNet residuals on the UNet decoder side,
the model adds learnable 1×1 projections from the ControlNet encoder
outputs into the UNet encoder inputs. All projections are zero-initialised,
so at step 0 the model is equivalent to a plain ControlNet and the extra
links come online gradually during training.

Channel alignment (SD 1.5):
    ctrl_down_block[0] → unet_down_block[1]   (320 → 320 ch,  32×32)
    ctrl_down_block[1] → unet_down_block[2]   (640 → 640 ch,  16×16)
    ctrl_down_block[2] → unet_down_block[3]  (1280 →1280 ch,   8×8)
    ctrl_mid_block     → unet_mid_block      (1280 →1280 ch,   4×4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any

from diffusers.optimization import get_cosine_schedule_with_warmup

from src._models_base import _PGControlNetBase


# ---------------------------------------------------------------------------
# Learnable bridge projections
# ---------------------------------------------------------------------------

class _Bridge(nn.Module):
    """
    Four zero-initialised 1×1 conv projections — one per staggered connection.

    Connections for SD 1.5 (block_out_channels = [320, 640, 1280, 1280]):
        projs[0]: 320 → 320   ctrl_block[0] → unet_block[1]
        projs[1]: 640 → 640   ctrl_block[1] → unet_block[2]
        projs[2]: 1280→ 1280  ctrl_block[2] → unet_block[3]
        projs[3]: 1280→ 1280  ctrl_mid      → unet_mid
    """

    def __init__(self, channel_dims: List[int]):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Conv2d(c, c, kernel_size=1, bias=True) for c in channel_dims
        ])
        # Zero-init: at step 0 the bridge contributes nothing (delta = 0).
        # Training gradually brings the bridges online.
        for proj in self.projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def project(self, level: int, feat: torch.Tensor) -> torch.Tensor:
        """Apply bridge projection at `level`."""
        return self.projs[level](feat)


# ---------------------------------------------------------------------------
# Public model — _PGControlNetBase + bridges
# ---------------------------------------------------------------------------

class PGControlNetModel(_PGControlNetBase):
    """
    131-channel ControlNet + bridges into the UNet encoder.

    Inherits standard ControlNet plumbing from _PGControlNetBase (init,
    checkpointing, GPU blur assembly, training step) and adds:
      - bridge   : learnable 1×1 conv projections (one per bridge level)
      - hook plumbing : injects ctrl-encoder outputs into unet-encoder inputs
      - configure_optimizers : optional bridges-only warmup phase
      - on_load_checkpoint  : graceful load from a checkpoint that pre-dates
        the bridges (missing bridge.* keys are zero-initialised).

    Config keys (optional, under config["train"]):
        bridge_train_phase : "bridges_only" | "full"  (default "full")
            "bridges_only"  → freeze ControlNet, train only the bridges (~1-2K
                              steps to stabilise the connections).
            "full"          → train ControlNet + bridges jointly.
    """

    # Channel dimensions for SD 1.5 ControlNet down blocks (staggered offset=1)
    # ctrl_block[i] output ch == unet_block[i+1] input ch for SD 1.5
    BRIDGE_CHANNELS: List[int] = [320, 640, 1280, 1280]

    def __init__(self, config: dict):
        super().__init__(config)

        # Bridge modules: ctrl encoder → unet encoder
        self.bridge = _Bridge(self.BRIDGE_CHANNELS)

        # Runtime cache filled by ControlNet hooks, consumed by UNet hooks
        self._ctrl_cache: Dict[Any, torch.Tensor] = {}
        self._hooks: List = []

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------

    def _register_bridge_hooks(self):
        """
        Register forward hooks that implement the bridges.

        Hook ordering (guaranteed by our forward() call order):
          1. ControlNet forward runs → ctrl down_block hooks fill _ctrl_cache.
          2. UNet forward runs → unet down_block pre-hooks read from _ctrl_cache.

        All hooks are idempotent: if _ctrl_cache is empty the pre-hooks are no-ops.
        """
        self._remove_bridge_hooks()   # clean slate (safe to call if no hooks registered)

        # --- A: Capture ControlNet down_block[i] output ---
        for i, block in enumerate(self.controlnet.down_blocks):
            def _make_ctrl_hook(level: int):
                def hook(module, inputs, output):
                    # CrossAttnDownBlock2D returns (hidden_states, res_samples)
                    hs = output[0] if isinstance(output, tuple) else output
                    self._ctrl_cache[level] = hs
                return hook
            h = block.register_forward_hook(_make_ctrl_hook(i))
            self._hooks.append(h)

        # --- B: Capture ControlNet mid_block output ---
        def _ctrl_mid_hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            self._ctrl_cache["mid"] = hs
        self._hooks.append(
            self.controlnet.mid_block.register_forward_hook(_ctrl_mid_hook)
        )

        # --- C: Inject into UNet down_block[i+1] input (staggered offset=1) ---
        # down_blocks[0] receives no injection (no ctrl block precedes it).
        for j, block in enumerate(self.unet.down_blocks):
            ctrl_level = j - 1   # ctrl block index that feeds into this unet block
            bridge_idx = j - 1   # bridge index (0..2)
            if ctrl_level < 0:
                continue          # skip unet_block[0]

            def _make_unet_pre_hook(c_level: int, b_idx: int):
                def hook(module, args, kwargs):
                    if c_level not in self._ctrl_cache:
                        return args, kwargs
                    ctrl_feat = self._ctrl_cache[c_level]
                    delta = self.bridge.project(b_idx, ctrl_feat)

                    # Diffusers passes hidden_states as a kwarg
                    if "hidden_states" in kwargs:
                        hs = kwargs["hidden_states"]
                        if delta.shape[-2:] != hs.shape[-2:]:
                            delta = F.interpolate(
                                delta, size=hs.shape[-2:],
                                mode="bilinear", align_corners=False
                            )
                        kwargs = {**kwargs, "hidden_states": hs + delta}
                    elif len(args) > 0:
                        hs = args[0]
                        if delta.shape[-2:] != hs.shape[-2:]:
                            delta = F.interpolate(
                                delta, size=hs.shape[-2:],
                                mode="bilinear", align_corners=False
                            )
                        args = (hs + delta,) + args[1:]
                    return args, kwargs
                return hook

            h = block.register_forward_pre_hook(
                _make_unet_pre_hook(ctrl_level, bridge_idx),
                with_kwargs=True
            )
            self._hooks.append(h)

        # --- D: Inject into UNet mid_block input ---
        def _unet_mid_pre_hook(module, args, kwargs):
            if "mid" not in self._ctrl_cache:
                return args, kwargs
            ctrl_feat = self._ctrl_cache["mid"]
            delta = self.bridge.project(3, ctrl_feat)   # bridge index 3 for mid

            if "hidden_states" in kwargs:
                hs = kwargs["hidden_states"]
                if delta.shape[-2:] != hs.shape[-2:]:
                    delta = F.interpolate(
                        delta, size=hs.shape[-2:],
                        mode="bilinear", align_corners=False
                    )
                kwargs = {**kwargs, "hidden_states": hs + delta}
            elif len(args) > 0:
                hs = args[0]
                if delta.shape[-2:] != hs.shape[-2:]:
                    delta = F.interpolate(
                        delta, size=hs.shape[-2:],
                        mode="bilinear", align_corners=False
                    )
                args = (hs + delta,) + args[1:]
            return args, kwargs

        self._hooks.append(
            self.unet.mid_block.register_forward_pre_hook(
                _unet_mid_pre_hook, with_kwargs=True
            )
        )

    def _remove_bridge_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._ctrl_cache.clear()

    # ------------------------------------------------------------------
    # Lightning lifecycle hooks
    # ------------------------------------------------------------------

    def on_train_start(self):
        super().on_train_start()      # pins frozen modules to eval()
        self._register_bridge_hooks()
        n_bridge = sum(p.numel() for p in self.bridge.parameters())
        phase = self.config["train"].get("bridge_train_phase", "full")
        print(f"Bridges registered (phase={phase}, params={n_bridge:,})")

    def on_validation_start(self):
        super().on_validation_start()
        if not self._hooks:
            self._register_bridge_hooks()

    def on_train_end(self):
        self._remove_bridge_hooks()

    # ------------------------------------------------------------------
    # Checkpoint compatibility
    # ------------------------------------------------------------------

    def on_load_checkpoint(self, checkpoint):
        """
        Extends parent checkpoint loading with bridge compatibility.

        Three cases reach this hook (Lightning's resume path):
          - Legacy: state_dict has keys with the old `xs_bridge.` prefix; remap
            them to `bridge.` so strict-load matches the current module names.
          - Standard resume: state_dict already has bridge.* keys; nothing to do.
          - Forwards-compat: inject any missing bridge.* keys from the current
            model state so strict-load doesn't fail.

        The pre-bridge case (resuming from a vanilla ControlNet checkpoint with
        no bridge.* keys at all) is NOT handled here. It is intercepted in
        trainer_PG_Control.launch_train() which loads the weights manually and
        starts trainer.fit() without ckpt_path, because the saved optimizer
        state has a different parameter-group size and Lightning has no way to
        reconcile that on its own.
        """
        sd = checkpoint["state_dict"]
        legacy = [k for k in list(sd.keys()) if k.startswith("xs_bridge.")]
        for k in legacy:
            sd["bridge." + k[len("xs_bridge."):]] = sd.pop(k)

        super().on_load_checkpoint(checkpoint)   # handles frozen unet/vae/text_encoder
        current = self.state_dict()
        for key in current:
            if key.startswith("bridge.") and key not in checkpoint["state_dict"]:
                checkpoint["state_dict"][key] = current[key]

    def on_save_checkpoint(self, checkpoint):
        """
        Extends parent checkpoint saving.

        Parent removes frozen keys (unet/vae/text_encoder).
        bridge.* keys are trainable and remain in the state_dict automatically.
        """
        super().on_save_checkpoint(checkpoint)
        # Verify bridge weights are present (sanity check)
        bridge_keys = [k for k in checkpoint["state_dict"] if k.startswith("bridge.")]
        if not bridge_keys:
            # Fallback: manually add them
            current = self.state_dict()
            for key in current:
                if key.startswith("bridge."):
                    checkpoint["state_dict"][key] = current[key]

    # ------------------------------------------------------------------
    # Optimiser — respects bridge_train_phase
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        """
        Phase-aware optimiser.

        bridge_train_phase = "bridges_only":
            Freeze ControlNet entirely.  Train only the 4 bridge convolutions
            (~0.5M params).  Use this for 1-2K steps to stabilise the connections
            before unlocking the full ControlNet.

        bridge_train_phase = "full" (default):
            Train ControlNet + bridges jointly.  Start here if resuming from a
            well-converged ControlNet checkpoint (bridges are zero-init so early
            steps are identical to vanilla ControlNet training).
        """
        phase = self.config["train"].get("bridge_train_phase", "full")
        opt_cfg = self.config["train"].get(
            "optimizer", {"type": "AdamW", "params": {"lr": 1e-5}}
        )

        if phase == "bridges_only":
            self.controlnet.requires_grad_(False)
            self.bridge.requires_grad_(True)
            trainable = list(self.bridge.parameters())
            print(f"phase=bridges_only: ControlNet frozen, "
                  f"training {sum(p.numel() for p in trainable):,} bridge params.")
        else:
            self.controlnet.requires_grad_(True)
            self.bridge.requires_grad_(True)
            trainable = list(self.controlnet.parameters()) + list(self.bridge.parameters())
            print(f"phase=full: training ControlNet + bridges "
                  f"({sum(p.numel() for p in trainable):,} params).")

        optimizer = torch.optim.AdamW(trainable, **opt_cfg["params"])
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=self.config["train"].get("lr_warmup_steps", 1000),
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
