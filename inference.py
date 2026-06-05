"""
inference.py — deblur an image with PG-ControlNet.

Modes:
  --coco                          sample from COCO val (uses its own caption + descriptor field).
  --input <img> --psf <desc>      your image plus a precomputed PSF descriptor field.

The PSF descriptor field is a 3D array of shape (128, H, W) — the
per-pixel, PCA-compressed kernel encoding the model was trained on.
Format: .npy or .pt; leading batch dim and (H, W, 128) layouts are
auto-handled. The descriptor is resized to match the image grid.

512x512 is the recommended resolution (matches training). The
pipeline accepts any size whose height and width are multiples of 64;
quality and speed both degrade away from the training resolution.
Upload-mode inputs are rounded down to the nearest multiple of 64.

See `inference.py --help` for the full flag list.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models_PG_Control import PGControlNetModel

from diffusers import (
    StableDiffusionControlNetPipeline,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    UniPCMultistepScheduler,
    DDIMScheduler,
    DDPMScheduler,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    HeunDiscreteScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)


# Scheduler menu — keys are CLI names, values are the diffusers classes.
# Set lifted from the inference notebook (dpm/unipc/ddim) plus the usual
# diffusers extras so users have a real menu to A/B with.
SCHEDULERS = {
    "dpm":        DPMSolverMultistepScheduler,
    "dpm-single": DPMSolverSinglestepScheduler,
    "unipc":      UniPCMultistepScheduler,
    "ddim":       DDIMScheduler,
    "ddpm":       DDPMScheduler,
    "euler":      EulerDiscreteScheduler,
    "euler-a":    EulerAncestralDiscreteScheduler,
    "heun":       HeunDiscreteScheduler,
    "lms":        LMSDiscreteScheduler,
    "pndm":       PNDMScheduler,
}


# ── Path resolution (driven by PGCN_* env vars set by safe_run.sh) ─────────
_REPO_ROOT      = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT       = Path(os.environ.get("PGCN_DATA_ROOT", str(_REPO_ROOT)))
WEIGHTS_ROOT    = Path(os.environ.get("PGCN_WEIGHTS_ROOT", str(_REPO_ROOT)))
EXP_DIR         = Path(os.environ.get("PGCN_EXP_DIR", str(_REPO_ROOT / "experiments")))
PRETRAINED_CTRL = os.environ.get("PGCN_PRETRAINED_CTRL", str(_REPO_ROOT / "weights" / "pretrained_controlnet"))
DEFAULT_CKPT    = os.environ.get("PGCN_CKPT", str(WEIGHTS_ROOT / "weights" / "pg_controlnet.ckpt"))
PCA_PATH        = WEIGHTS_ROOT / "weights" / "pca_model_33x33_128comp.pkl"
KERNEL_MAT      = WEIGHTS_ROOT / "weights" / "custom_blur_centered.mat"

PCA_DIM   = 128   # descriptor channels (matches the 131 = 3 + 128 control input)
IMG_SIZE  = 512   # SD-1.5 native; used for the COCO dataset and as the recommended upload size

MIN_CONFIG = {
    "base_model_id": "runwayml/stable-diffusion-v1-5",
    "train": {
        "pretrained_weights_path": PRETRAINED_CTRL,
        "gradient_checkpointing": False,
    },
}


# ── Image I/O ───────────────────────────────────────────────────────────────
def load_image(path: Path, multiple_of: int = 64) -> Image.Image:
    """
    Open an RGB image at its native size, rounded DOWN to the nearest multiple
    of `multiple_of` per side (default 64 — SD-1.5's latent stride). No
    center-cropping. 512x512 input passes through unchanged.
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size
    nw = max(multiple_of, (w // multiple_of) * multiple_of)
    nh = max(multiple_of, (h // multiple_of) * multiple_of)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    return img


# ── PSF descriptor field loading ────────────────────────────────────────────
def load_descriptor(path: Path) -> np.ndarray:
    """
    Load a 3D PSF descriptor field from .npy or .pt.

    Returns an array of shape (128, H, W), channels-first. Common variations
    are accepted: a leading batch dim (1, 128, H, W) is squeezed, and a
    channels-last layout (H, W, 128) is transposed. Spatial size is
    interpolated to match the image inside `build_control`.
    """
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(str(path))
    elif ext in (".pt", ".pth"):
        t = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(t, dict):
            for k in ("descriptor", "psf", "blur_pca", "cond_1"):
                if k in t:
                    t = t[k]
                    break
            else:
                raise ValueError(
                    f"Descriptor file {path} is a dict; expected one of "
                    f"keys ('descriptor', 'psf', 'blur_pca', 'cond_1')."
                )
        arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    else:
        raise ValueError(f"Unsupported descriptor extension: {ext} (expected .npy or .pt).")

    arr = arr.astype(np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Descriptor must be 3D, got shape {arr.shape}.")
    if arr.shape[0] != PCA_DIM and arr.shape[-1] == PCA_DIM:
        arr = arr.transpose(2, 0, 1)
    if arr.shape[0] != PCA_DIM:
        raise ValueError(
            f"Descriptor must have {PCA_DIM} channels (channels-first or last); "
            f"got shape {arr.shape}."
        )
    return arr


# ── Build the 131-channel control signal (3ch blurry RGB + 128ch descriptor) ─
def build_control(image_pil: Image.Image, desc_np: np.ndarray, device, dtype):
    """
    image_pil : RGB blurry observation (any size whose dims are multiples of 64).
    desc_np   : (128, H, W) PSF descriptor field. Resized to the image grid if needed.

    Returns: (blur_tensor [1,3,H,W] in [0,1], control_tensor [1,131,H,W]) for the pipeline.
    """
    img = TF.to_tensor(image_pil).to(device=device, dtype=dtype)  # (3, H, W) in [0, 1]
    _, H, W = img.shape

    desc = torch.from_numpy(desc_np).to(device=device, dtype=dtype)  # (128, dH, dW)
    if desc.shape[-2:] != (H, W):
        desc = F.interpolate(desc.unsqueeze(0), size=(H, W),
                             mode="bilinear", align_corners=False).squeeze(0)

    cond_0 = img.unsqueeze(0)                                      # (1, 3, H, W)
    control = torch.cat([cond_0, desc.unsqueeze(0)], dim=1)        # (1, 131, H, W)
    control[:, :3] = control[:, :3] * 2.0 - 1.0                    # match training scaling
    return cond_0, control


# ── COCO sample loader ──────────────────────────────────────────────────────
def load_coco_sample(sample_idx=None):
    """Pull one sample from COCO val (uses its caption + pre-computed kernel)."""
    from src.dataset import Dataset_COCO
    opt = {
        "type": "COCO", "phase": "val",
        "dataroot_H":           f"{DATA_ROOT}/data/coco_dataset_2017/val2017",
        "coco_annotation_path": f"{DATA_ROOT}/data/coco_dataset_2017/annotations/instances_val2017.json",
        "coco_caption_path":    f"{DATA_ROOT}/data/coco_dataset_2017/annotations/captions_val2017.json",
        "H_size": IMG_SIZE,
        "pca_path": str(PCA_PATH),
        "motion_ker_path": str(KERNEL_MAT),
        "sigma": [5, 5],
        "use_raw_kernels": True,
        "kernel_zoom_in_prob": 0.0,
    }
    for k in ("dataroot_H", "coco_annotation_path", "coco_caption_path"):
        if not os.path.exists(opt[k]):
            raise FileNotFoundError(
                f"COCO val asset missing: {opt[k]}\n"
                f"Hint: set PGCN_DATA_ROOT to the dir containing data/coco_dataset_2017/, "
                f"or run safe_run.sh once to auto-download."
            )
    ds = Dataset_COCO(opt)
    idx = sample_idx if sample_idx is not None else int(np.random.randint(0, len(ds)))
    print(f"   COCO val: {len(ds)} samples, picked idx={idx}")
    return ds[idx], idx


def build_control_from_coco(model, sample, device, dtype):
    """Use the dataset's pre-computed kernels + masks through _assemble_blur_gpu."""
    cond_0, cond_1 = model._assemble_blur_gpu(
        img_patches  = sample["img_patch"].unsqueeze(0).to(device=device, dtype=dtype),
        blur_kernels = sample["blur_kernels"].unsqueeze(0).to(device=device, dtype=dtype),
        blur_masks   = sample["blur_masks"].unsqueeze(0).to(device=device, dtype=dtype),
        blur_pca     = sample["blur_pca"].unsqueeze(0).to(device=device, dtype=dtype),
        noise_sigmas = sample["noise_sigma"].reshape(1).to(device=device, dtype=dtype),
    )
    control = torch.cat([cond_0, cond_1], dim=1)
    control[:, :3] = control[:, :3] * 2.0 - 1.0
    return cond_0, control


# ── Metrics ─────────────────────────────────────────────────────────────────
def compute_psnr(pred: np.ndarray, ref: np.ndarray) -> float:
    mse = float(np.mean((pred - ref) ** 2))
    return float(20.0 * np.log10(1.0 / np.sqrt(max(mse, 1e-12))))


def compute_ssim(pred: np.ndarray, ref: np.ndarray):
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        return None
    return float(ssim(ref, pred, channel_axis=-1, data_range=1.0))


# ── Pipeline build ──────────────────────────────────────────────────────────
def build_pipeline(ckpt_path: str, scheduler_name: str, device: str, dtype):
    model = PGControlNetModel(MIN_CONFIG)

    if ckpt_path and os.path.exists(ckpt_path):
        size_gb = os.path.getsize(ckpt_path) / 1e9
        print(f"Loading checkpoint ({size_gb:.1f} GB)...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        # Legacy checkpoints used the prefix `xs_bridge.`; remap to the current `bridge.` names.
        for k in [k for k in list(state.keys()) if k.startswith("xs_bridge.")]:
            state["bridge." + k[len("xs_bridge."):]] = state.pop(k)
        missing, unexpected = model.load_state_dict(state, strict=False)
        non_frozen_missing = [k for k in missing if not (
            k.startswith("vae.") or k.startswith("unet.") or k.startswith("text_encoder.")
        )]
        print(f"missing non-frozen: {len(non_frozen_missing)}, unexpected: {len(unexpected)}")
    else:
        print(f"No checkpoint found at {ckpt_path!r}; using random init (will produce noise).")

    model = model.to(device=device, dtype=dtype).eval()
    # Wire the bridge forward hooks. They're normally installed by Lightning's
    # on_train_start / on_validation_start, which never fire in standalone
    # inference. Without this call the loaded bridge weights would never
    # contribute to the forward pass and the model would behave like a
    # vanilla ControlNet.
    model._register_bridge_hooks()

    pipe = StableDiffusionControlNetPipeline(
        vae=model.vae, text_encoder=model.text_encoder, tokenizer=model.tokenizer,
        unet=model.unet, controlnet=model.controlnet, scheduler=model.noise_scheduler,
        safety_checker=None, feature_extractor=None,
    ).to(device)
    pipe.scheduler = SCHEDULERS[scheduler_name].from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=False)
    return model, pipe


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="PG-ControlNet inference (deblurring).")
    # Source — mutually exclusive: COCO sample vs. user upload.
    ap.add_argument("--coco", action="store_true",
                    help="Use a random COCO val sample (with its caption + pre-computed kernel).")
    ap.add_argument("--sample-idx", type=int, default=None,
                    help="COCO val index (default: random). Only used with --coco.")
    ap.add_argument("--input", default=None,
                    help="Upload-mode: path to your (blurry) input image.")
    ap.add_argument("--prompt", default="a high quality image",
                    help='Text descriptor for the image. Defaults to a generic '
                         '"a high quality image". A short scene-specific caption '
                         '(e.g. "a portrait of a man", "a city skyline at night") '
                         'matches the training distribution (COCO captions) and '
                         'usually produces sharper output.')
    ap.add_argument("--psf", default=None,
                    help="3D PSF descriptor field for the input image, shape (128, H, W). "
                         "Accepted formats: .npy, .pt. Required in upload mode.")
    # Output + extras
    ap.add_argument("--output", required=True, help="Output image path.")
    ap.add_argument("--reference", default=None, help="Clean reference image for PSNR/SSIM.")
    ap.add_argument("--save-condition", action="store_true",
                    help="Also save <name>_blur.png (the blurry input) next to the output.")
    # Model / sampler
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help=f"Checkpoint path (default: {DEFAULT_CKPT}).")
    ap.add_argument("--scheduler", choices=list(SCHEDULERS.keys()), default="dpm",
                    help="Diffusion scheduler. Choices: " + ", ".join(SCHEDULERS.keys()))
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # Validate mode
    if args.coco and args.input:
        ap.error("--coco and --input are mutually exclusive.")
    if not args.coco and not args.input:
        ap.error("Provide either --coco or --input <image>.")
    if args.input and not args.psf:
        ap.error("--input requires --psf <descriptor> (3D field, .npy or .pt).")

    assert torch.cuda.is_available(), "No CUDA device visible."
    device, dtype = args.device, torch.bfloat16
    mode = "coco" if args.coco else "upload"
    print(f"device={device}  dtype={dtype}  mode={mode}  scheduler={args.scheduler}  "
          f"steps={args.steps}  cfg={args.guidance}  seed={args.seed}")
    print(f"ckpt           = {args.ckpt}")
    print(f"pretrained_ctrl= {PRETRAINED_CTRL}")
    print(f"weights_root   = {WEIGHTS_ROOT}")

    model, pipe = build_pipeline(args.ckpt, args.scheduler, device, dtype)

    # Build the conditioning, depending on mode.
    if args.coco:
        sample, idx = load_coco_sample(args.sample_idx)
        gt_pil = TF.to_pil_image(sample["image"].float().clamp(0, 1))
        cond_0, control = build_control_from_coco(model, sample, device, dtype)
        prompt = sample["description"]
        ref_pil = gt_pil  # COCO mode has built-in ground truth
        print(f"   prompt: {prompt!r}")
    else:
        img_pil = load_image(Path(args.input))
        desc = load_descriptor(Path(args.psf))
        cond_0, control = build_control(img_pil, desc, device, dtype)
        prompt = args.prompt
        ref_pil = load_image(Path(args.reference)) if args.reference else None

    H, W = control.shape[-2], control.shape[-1]
    if (H, W) != (IMG_SIZE, IMG_SIZE):
        print(f"note: running at {H}x{W} (recommended is {IMG_SIZE}x{IMG_SIZE}; "
              "quality and speed may degrade away from training resolution).")

    t0 = time.perf_counter()
    with torch.no_grad():
        out = pipe(
            prompt=prompt, image=control,
            height=H, width=W,
            num_inference_steps=args.steps, guidance_scale=args.guidance,
            generator=torch.Generator(device=device).manual_seed(args.seed),
        ).images[0]
    print(f"inference: {time.perf_counter() - t0:.1f}s")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    print(f"wrote {out_path}")

    if args.save_condition:
        blur_pil = TF.to_pil_image(cond_0[0].float().clamp(0, 1).cpu())
        blur_pil.save(out_path.with_name(out_path.stem + "_blur.png"))

    # Metrics.
    if ref_pil is not None:
        if ref_pil.size != out.size:
            ref_pil = ref_pil.resize(out.size, Image.LANCZOS)
        pred_np = np.asarray(out).astype(np.float32) / 255.0
        ref_np  = np.asarray(ref_pil).astype(np.float32) / 255.0
        psnr = compute_psnr(pred_np, ref_np)
        ssim = compute_ssim(pred_np, ref_np)
        line = f"PSNR={psnr:.2f} dB"
        if ssim is not None:
            line += f"  SSIM={ssim:.3f}"
        print(line)


if __name__ == "__main__":
    main()
