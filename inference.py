"""
inference.py — deblur an image with PG-ControlNet.

Modes:
  --coco                            sample from COCO val (uses its own caption + kernel).
  --input <img> [--psf <kernel>]    your image; with --psf, use an external PSF.

All inference runs at 512×512 (the SD-1.5 resolution the model was trained
on). Inputs are center-cropped square and resized — aspect ratios are
preserved.

See `inference.py --help` for the full flag list.
"""

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

# Allow caller to pick the GPU via CUDA_VISIBLE_DEVICES; otherwise default to 0.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import gen_kernel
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

KERNEL_SIZE = 33    # the PCA model was trained on 33×33 kernels
IMG_SIZE    = 512   # SD-1.5 native — all inference runs at this resolution

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

MIN_CONFIG = {
    "base_model_id": "runwayml/stable-diffusion-v1-5",
    "train": {
        "pretrained_weights_path": PRETRAINED_CTRL,
        "gradient_checkpointing": False,
    },
}


# ── Image I/O ───────────────────────────────────────────────────────────────
def load_image_512(path: Path) -> Image.Image:
    """Open an image, center-crop to a square, resize to 512x512 (preserves aspect ratio)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top  = (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)


# ── PSF loading / synthesis ─────────────────────────────────────────────────
def load_psf(path: Path) -> np.ndarray:
    """Load a PSF from .mat / .npy / image — return a normalized (K,K) float32 array summing to 1."""
    ext = path.suffix.lower()
    if ext == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as e:
            raise RuntimeError("Reading .mat PSFs requires scipy — `pip install scipy`.") from e
        md = loadmat(str(path))
        arrays = [v for k, v in md.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2]
        if not arrays:
            raise ValueError(f"No 2D array found inside {path}")
        kernel = arrays[0].astype(np.float32)
    elif ext == ".npy":
        kernel = np.load(str(path)).astype(np.float32)
        if kernel.ndim != 2:
            raise ValueError(f"PSF in {path} must be 2D, got shape {kernel.shape}")
    elif ext in IMG_EXTS:
        kernel = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported PSF extension: {ext} (expected .mat/.npy/image)")

    if kernel.shape != (KERNEL_SIZE, KERNEL_SIZE):
        kernel = np.asarray(
            Image.fromarray(kernel).resize((KERNEL_SIZE, KERNEL_SIZE), Image.BILINEAR),
            dtype=np.float32,
        )
    s = kernel.sum()
    if s <= 0:
        raise ValueError(f"PSF in {path} sums to {s} — must be positive.")
    return kernel / s


def synth_psf(seed: int) -> np.ndarray:
    """Plausible random motion blur via the vendored gen_kernel."""
    np.random.seed(seed)
    k = gen_kernel(k_size=np.array([KERNEL_SIZE, KERNEL_SIZE]), scale_factor=np.array([1, 1]))
    return k.astype(np.float32)


# ── Build the 131-channel control signal (3ch blur RGB + 128ch PCA-kernel map) ─
def build_control(image_pil: Image.Image, kernel_np: np.ndarray, pca_model,
                  device, dtype, blur_input: bool):
    """
    image_pil   : 512×512 RGB. If `blur_input` is True we convolve it with
                  `kernel_np` first; otherwise we trust it is the observed blurry image.
    Returns: (blur_tensor, control_tensor) for the pipeline.
    """
    img = TF.to_tensor(image_pil).to(device=device, dtype=dtype)  # (3,H,W) ∈ [0,1]
    C, H, W = img.shape

    k = torch.from_numpy(kernel_np).to(device=device, dtype=dtype)
    kH, _ = k.shape
    pad = kH // 2
    # depthwise conv2d: flip for true convolution; replicate-pad to avoid edge halos.
    k_dw = k.flip(-2, -1).unsqueeze(0).unsqueeze(0).expand(C, 1, kH, kH).contiguous()

    if blur_input:
        blur = F.conv2d(F.pad(img.unsqueeze(0), (pad,) * 4, mode="replicate"),
                        k_dw, groups=C).squeeze(0).clamp(0, 1)
    else:
        blur = img

    coeffs = pca_model.transform(kernel_np.reshape(1, -1).astype(np.float32)).astype(np.float32).reshape(-1)
    pca_map = torch.from_numpy(coeffs).to(device=device, dtype=dtype).view(-1, 1, 1).expand(-1, H, W)

    cond_0 = blur.unsqueeze(0)                                # (1,3,H,W)
    control = torch.cat([cond_0, pca_map.unsqueeze(0)], dim=1)  # (1,131,H,W)
    control[:, :3] = control[:, :3] * 2.0 - 1.0  # match training convention for the RGB block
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
                    help="PSF descriptor for the input image. "
                         "Generate one with e.g. "
                         "https://github.com/GuillermoCarbajal/NonUniformBlurKernelEstimation. "
                         "If omitted, falls back to a synthesized kernel (smoke-test only).")
    ap.add_argument("--blur-input", action="store_true",
                    help="Upload-mode eval/demo: pre-blur a clean input with the PSF before deblurring.")
    # Output + extras
    ap.add_argument("--output", required=True, help="Output image path.")
    ap.add_argument("--reference", default=None, help="Clean reference image for PSNR/SSIM.")
    ap.add_argument("--save-condition", action="store_true",
                    help="Also save <name>_blur.png + <name>_psf.png next to the output.")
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

    assert torch.cuda.is_available(), "No CUDA device visible."
    device, dtype = args.device, torch.bfloat16
    mode = "coco" if args.coco else "upload"
    print(f"device={device}  dtype={dtype}  mode={mode}  scheduler={args.scheduler}  "
          f"steps={args.steps}  cfg={args.guidance}  seed={args.seed}")
    print(f"ckpt           = {args.ckpt}")
    print(f"pretrained_ctrl= {PRETRAINED_CTRL}")
    print(f"weights_root   = {WEIGHTS_ROOT}")

    if not PCA_PATH.exists():
        raise FileNotFoundError(
            f"PCA model not found at {PCA_PATH}.\n"
            f"Hint: set PGCN_WEIGHTS_ROOT to the dir containing weights/pca_model_33x33_128comp.pkl, "
            f"or run safe_run.sh once to auto-download the weights bundle."
        )
    with open(PCA_PATH, "rb") as f:
        pca = pickle.load(f)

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
        img_pil = load_image_512(Path(args.input))
        kernel = load_psf(Path(args.psf)) if args.psf else synth_psf(args.seed)
        cond_0, control = build_control(img_pil, kernel, pca, device, dtype, blur_input=args.blur_input)
        prompt = args.prompt
        ref_pil = load_image_512(Path(args.reference)) if args.reference else None

    t0 = time.perf_counter()
    with torch.no_grad():
        out = pipe(
            prompt=prompt, image=control,
            height=IMG_SIZE, width=IMG_SIZE,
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
        if not args.coco:  # only have a 2D kernel handle in upload mode
            psf_vis = (kernel / kernel.max() * 255).astype(np.uint8)
            Image.fromarray(psf_vis).save(out_path.with_name(out_path.stem + "_psf.png"))

    # Metrics.
    if ref_pil is not None:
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
