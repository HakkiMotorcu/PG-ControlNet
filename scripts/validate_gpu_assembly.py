"""
validate_gpu_assembly.py
========================
Visual + numerical validation that the GPU blur assembly path produces outputs
identical to the CPU reference for COCO, and that the GoPro PCA reconstruction
is numerically sound.

Strategy
--------
• COCO  : load one real sample via Dataset_COCO (phase='val' → no dropout),
          run _assemble_blur_gpu on CPU   (proven ≡ scipy within float32 eps)
          run _assemble_blur_gpu on GPU
          compare condition_0 (blurred image) and condition_1 (PCA map)
• GoPro : load one real .pt factor file,
          reconstruct PCA map via einsum (mask × PCA basis)
          compare against numpy matmul reference
          compare CPU einsum vs GPU einsum

Usage (compute node with GPU and COCO/GoPro on local NVMe):
    python scripts/validate_gpu_assembly.py [--idx N]
"""

import sys, os, argparse, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not installed — skipping matplotlib heat-maps.")

# ── Storage paths (driven by PGCN_* env vars; same convention as main) ───────
USER    = os.environ.get("USER", "user")
JOB_ID  = os.environ.get("SLURM_JOB_ID", "0")
LOCAL   = os.environ.get("PGCN_DATA_ROOT",
          os.environ.get("LOCAL_SCRATCH", f"/local_scratch/{JOB_ID}"))
HEAVY   = os.environ.get("PGCN_WEIGHTS_ROOT",
          os.environ.get("HEAVY_DIR", os.getcwd()))

COCO_OPT = {
    "type":                   "COCO",
    "phase":                  "val",            # val → no dropouts
    "dataroot_H":             f"{LOCAL}/data/coco_dataset_2017/train2017",
    "coco_annotation_path":   f"{LOCAL}/data/coco_dataset_2017/annotations/instances_train2017.json",
    "coco_caption_path":      f"{LOCAL}/data/coco_dataset_2017/annotations/captions_train2017.json",
    "H_size":                 512,
    "pca_path":               f"{HEAVY}/weights/pca_model_33x33_128comp.pkl",
    "motion_ker_path":        f"{HEAVY}/weights/custom_blur_centered.mat",
    "sigma":                  [0, 0],           # no noise → clean comparison
    "use_raw_kernels":        False,
    "kernel_zoom_in_prob":    0.5,
    "p_drop_psf":             0.0,
    "p_drop_image":           0.0,
    "no_aug_prob":            0.0,              # 0 = always apply blur (no identity kernels)
}

GOPRO_OPT = {
    "type":     "GOPRO",
    "phase":    "val",
    "dataroot_H": f"{LOCAL}/data/RealWorld/GoPro/train",
    "pca_dir":    f"{HEAVY}/data/GoPro_pca_maps",
    "H_size":   512,
    "pca_path": f"{HEAVY}/weights/pca_model_33x33_128comp.pkl",
    "p_drop_psf":   0.0,
    "p_drop_image": 0.0,
    "p_drop_desc":  0.0,
}

OUT_DIR = Path(HEAVY) / "validation_visuals" / f"gpu_assembly_{time.strftime('%Y%m%d_%H%M%S')}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--idx", type=int, default=None,
                    help="Fixed dataset index to use (default: random)")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*60}")
print(f"  validate_gpu_assembly.py")
print(f"  device : {DEVICE}")
print(f"  output : {OUT_DIR}")
print(f"{'='*60}\n")


# ── Image helpers ──────────────────────────────────────────────────────────────
def to_u8(t, vmin=None, vmax=None):
    """(C,H,W) or (H,W) tensor → H×W×3 uint8 numpy array."""
    a = t.float().cpu()
    vmin = a.min().item() if vmin is None else vmin
    vmax = a.max().item() if vmax is None else vmax
    a = ((a - vmin) / (vmax - vmin + 1e-8)).clamp(0, 1).numpy()
    if a.ndim == 3:
        if   a.shape[0] == 3: a = a.transpose(1, 2, 0)
        else:                  a = np.stack([a[0]]*3, -1)
    else:
        a = np.stack([a]*3, -1)
    return (a * 255).astype(np.uint8)

def label(arr, text, bg=(20,20,20), fg=(255,230,0)):
    pil = Image.fromarray(arr)
    d   = ImageDraw.Draw(pil)
    w   = max(len(text) * 7, 4)
    d.rectangle([0, 0, w, 17], fill=bg)
    d.text((2, 2), text, fill=fg)
    return np.array(pil)

def hstack(*imgs, gap=4):
    h = max(i.shape[0] for i in imgs)
    out = np.full((h, sum(i.shape[1]+gap for i in imgs)-gap, 3), 180, dtype=np.uint8)
    x = 0
    for img in imgs:
        out[:img.shape[0], x:x+img.shape[1]] = img; x += img.shape[1] + gap
    return out

def vstack(*rows, gap=4):
    w = max(r.shape[1] for r in rows)
    out = np.full((sum(r.shape[0]+gap for r in rows)-gap, w, 3), 180, dtype=np.uint8)
    y = 0
    for row in rows:
        out[y:y+row.shape[0], :row.shape[1]] = row; y += row.shape[0] + gap
    return out

def heatmap(diff, amplify=1.0, cmap='hot'):
    a = diff.float().cpu().abs()
    if amplify != 1.0: a = a * amplify
    a = (a / (a.max() + 1e-8)).clamp(0, 1).numpy()
    if HAS_MPL:
        return (plt.get_cmap(cmap)(a)[:, :, :3] * 255).astype(np.uint8)
    return (np.stack([a, np.zeros_like(a), 1-a], -1) * 255).astype(np.uint8)

def save(path, arr):
    Image.fromarray(arr).save(path); print(f"  {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  COCO
# ══════════════════════════════════════════════════════════════════════════════
print("━"*60)
print("  Part 1 — COCO: CPU _assemble_blur_gpu vs GPU _assemble_blur_gpu")
print("━"*60)

coco_ok = (os.path.isdir(COCO_OPT["dataroot_H"]) and
           os.path.isfile(COCO_OPT["coco_annotation_path"]))

if not coco_ok:
    print(f"  COCO not found at {COCO_OPT['dataroot_H']}")
    print(f"      Run on the compute node with COCO on local NVMe.")
    PASS_COCO = None
else:
    from src.dataset import Dataset_COCO
    from src.models_PG_Control import PGControlNetModel

    print("  Loading Dataset_COCO...", end="", flush=True)
    ds_coco = Dataset_COCO(COCO_OPT)
    print(f" {len(ds_coco)} samples")

    idx = args.idx if args.idx is not None else random.randint(0, len(ds_coco)-1)
    print(f"  Sample index : {idx}")

    sample = ds_coco[idx]
    img_patch   = sample["img_patch"].unsqueeze(0)    # (1,3,560,560)
    blur_kernels= sample["blur_kernels"].unsqueeze(0) # (1,15,33,33)
    blur_masks  = sample["blur_masks"].unsqueeze(0)   # (1,15,560,560)
    blur_pca    = sample["blur_pca"].unsqueeze(0)     # (1,15,128)
    noise_zero  = torch.zeros(1)                      # noise OFF for comparison
    sharp_img   = sample["image"]                     # (3,512,512) — ground truth

    # ── CPU reference: _assemble_blur_gpu on CPU device ───────────────────────
    print("  Running on CPU...", end="", flush=True); t0 = time.perf_counter()
    with torch.no_grad():
        c0_cpu, c1_cpu = PGControlNetModel._assemble_blur_gpu(
            img_patch, blur_kernels, blur_masks, blur_pca, noise_zero, pad=24)
    dt_cpu = (time.perf_counter() - t0) * 1000
    c0_cpu, c1_cpu = c0_cpu.squeeze(0), c1_cpu.squeeze(0)
    print(f" {dt_cpu:.0f} ms")

    # ── GPU path: same static method, tensors moved to GPU ────────────────────
    print("  Running on GPU...", end="", flush=True); t0 = time.perf_counter()
    with torch.no_grad():
        c0_gpu_b, c1_gpu_b = PGControlNetModel._assemble_blur_gpu(
            img_patch.to(DEVICE), blur_kernels.to(DEVICE),
            blur_masks.to(DEVICE), blur_pca.to(DEVICE),
            noise_zero.to(DEVICE), pad=24)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    dt_gpu = (time.perf_counter() - t0) * 1000
    c0_gpu = c0_gpu_b.squeeze(0).cpu()
    c1_gpu = c1_gpu_b.squeeze(0).cpu()
    print(f" {dt_gpu:.0f} ms")

    # ── Numerical report ──────────────────────────────────────────────────────
    d0 = (c0_cpu - c0_gpu).abs()
    d1 = (c1_cpu - c1_gpu).abs()
    print(f"\n  condition_0 (blurred RGB):")
    print(f"    max={d0.max():.3e}  mean={d0.mean():.3e}  RMSE={d0.pow(2).mean().sqrt():.3e}")
    print(f"  condition_1 (128-ch PCA map):")
    print(f"    max={d1.max():.3e}  mean={d1.mean():.3e}  RMSE={d1.pow(2).mean().sqrt():.3e}")
    PASS_COCO = d0.max() < 1e-4 and d1.max() < 1e-4
    print(f"  {'PASS' if PASS_COCO else 'FAIL'}  (threshold 1e-4)\n")

    # ── Visual grid: [Sharp | CPU blur | GPU blur | Diff×10] ──────────────────
    row1 = hstack(
        label(to_u8(sharp_img),              "Sharp (GT)"),
        label(to_u8(c0_cpu.clamp(0,1)),      "CPU blur (condition_0)"),
        label(to_u8(c0_gpu.clamp(0,1)),      "GPU blur (condition_0)"),
        label(to_u8((d0*10).clamp(0,1)),     "Diff ×10"),
    )
    save(OUT_DIR / "coco_blurred_image.png", row1)

    # ── Visual grid: three PCA channels for CPU / GPU / diff ─────────────────
    pca_rows = []
    for ch, nm in [(0,"ch0"), (31,"ch31"), (63,"ch63"), (127,"ch127")]:
        mn = min(c1_cpu[ch].min(), c1_gpu[ch].min()).item()
        mx = max(c1_cpu[ch].max(), c1_gpu[ch].max()).item()
        diff_ch = (c1_cpu[ch] - c1_gpu[ch]).abs()
        amp = 1.0 / (diff_ch.max().item() + 1e-8) if diff_ch.max() > 0 else 1.0
        amp = min(amp, 1e5)
        pca_rows.append(hstack(
            label(to_u8(c1_cpu[ch], mn, mx), f"CPU PCA {nm}"),
            label(to_u8(c1_gpu[ch], mn, mx), f"GPU PCA {nm}"),
            label(to_u8((diff_ch * amp).clamp(0,1)),
                  f"Diff ×{amp:.0e}"),
        ))
    save(OUT_DIR / "coco_pca_map.png", vstack(*pca_rows))

    # ── Matplotlib figures (every subplot gets a colorbar) ────────────────────
    if HAS_MPL:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        def cb(fig, ax, mappable):
            """Attach a colorbar to ax using mappable."""
            return fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)

        def rgb_cb(fig, ax):
            """Dummy [0,1] colorbar for an RGB subplot."""
            sm = ScalarMappable(norm=Normalize(0, 1), cmap='gray')
            sm.set_array([])
            return cb(fig, ax, sm)

        # ── Figure 1: blurred RGB comparison (2 rows × 4 cols) ───────────────
        fig, axes = plt.subplots(2, 4, figsize=(22, 10))
        fig.suptitle("COCO — condition_0 (blurred image): CPU vs GPU", fontsize=13)

        # Row 0: RGB images
        for col, (img_t, ttl) in enumerate([
            (sharp_img,          "Sharp GT"),
            (c0_cpu.clamp(0,1),  "CPU blur"),
            (c0_gpu.clamp(0,1),  "GPU blur"),
        ]):
            axes[0, col].imshow(img_t.permute(1,2,0).numpy())
            axes[0, col].set_title(ttl); axes[0, col].axis('off')
            rgb_cb(fig, axes[0, col])

        # top-right: per-channel error overlay
        d0_rgb = d0.permute(1,2,0).numpy()   # (H,W,3)
        im = axes[0, 3].imshow(d0_rgb * 20, cmap=None)   # ×20 for visibility
        axes[0, 3].set_title(f"|CPU−GPU| RGB diff ×20\nmax={d0.max():.2e}")
        axes[0, 3].axis('off')
        rgb_cb(fig, axes[0, 3])

        # Row 1: per-channel luminance maps with real colorbars
        for col, (ch_t, ttl) in enumerate([
            (sharp_img.mean(0),         "Sharp luma"),
            (c0_cpu.clamp(0,1).mean(0), "CPU blur luma"),
            (c0_gpu.clamp(0,1).mean(0), "GPU blur luma"),
        ]):
            mn_l, mx_l = ch_t.min().item(), ch_t.max().item()
            im = axes[1, col].imshow(ch_t.numpy(), cmap='gray', vmin=mn_l, vmax=mx_l)
            axes[1, col].set_title(f"{ttl}\n[{mn_l:.3f}, {mx_l:.3f}]")
            axes[1, col].axis('off')
            cb(fig, axes[1, col], im)

        # bottom-right: abs error heatmap
        err_mean = d0.mean(0).numpy()
        im = axes[1, 3].imshow(err_mean, cmap='hot')
        axes[1, 3].set_title(f"Abs error (mean RGB channels)\nmax={err_mean.max():.2e}  mean={err_mean.mean():.2e}")
        axes[1, 3].axis('off')
        cb(fig, axes[1, 3], im)

        plt.tight_layout()
        fig.savefig(OUT_DIR / "coco_blur_comparison.png", dpi=110)
        plt.close(); print(f"  {OUT_DIR / 'coco_blur_comparison.png'}")

        # ── Figure 2: PCA map comparison (2 rows × 4 cols) ───────────────────
        channels_show = [0, 31, 63, 127]
        fig, axes = plt.subplots(2, 4, figsize=(22, 10))
        fig.suptitle("COCO — condition_1 (128-ch PCA map): CPU vs GPU", fontsize=13)

        # Row 0: CPU PCA channel maps
        for col, ch in enumerate(channels_show):
            mn_c, mx_c = c1_cpu[ch].min().item(), c1_cpu[ch].max().item()
            im = axes[0, col].imshow(c1_cpu[ch].numpy(), cmap='RdBu_r', vmin=mn_c, vmax=mx_c)
            axes[0, col].set_title(f"CPU PCA ch{ch}\n[{mn_c:.3f}, {mx_c:.3f}]")
            axes[0, col].axis('off')
            cb(fig, axes[0, col], im)

        # Row 1: GPU PCA channel maps
        for col, ch in enumerate(channels_show):
            mn_c, mx_c = c1_gpu[ch].min().item(), c1_gpu[ch].max().item()
            im = axes[1, col].imshow(c1_gpu[ch].numpy(), cmap='RdBu_r', vmin=mn_c, vmax=mx_c)
            axes[1, col].set_title(f"GPU PCA ch{ch}\n[{mn_c:.3f}, {mx_c:.3f}]")
            axes[1, col].axis('off')
            cb(fig, axes[1, col], im)

        plt.tight_layout()
        fig.savefig(OUT_DIR / "coco_pca_channels.png", dpi=110)
        plt.close(); print(f"  {OUT_DIR / 'coco_pca_channels.png'}")

        # ── Figure 3: PCA error + energy (1 row × 4 cols) ────────────────────
        fig, axes = plt.subplots(1, 4, figsize=(22, 5))
        fig.suptitle("COCO — PCA map errors & energy", fontsize=13)

        err_ch0 = (c1_cpu[0] - c1_gpu[0]).abs().numpy()
        im = axes[0].imshow(err_ch0, cmap='hot')
        axes[0].set_title(f"ch0 abs error\nmax={err_ch0.max():.2e}")
        axes[0].axis('off'); cb(fig, axes[0], im)

        err_mean_pca = d1.mean(0).numpy()
        im = axes[1].imshow(err_mean_pca, cmap='hot')
        axes[1].set_title(f"Mean abs error (all 128 ch)\nmax={err_mean_pca.max():.2e}  mean={err_mean_pca.mean():.2e}")
        axes[1].axis('off'); cb(fig, axes[1], im)

        energy_cpu = (c1_cpu**2).sum(0).sqrt().numpy()
        im = axes[2].imshow(energy_cpu, cmap='viridis')
        axes[2].set_title(f"CPU PCA L2 energy\nmax={energy_cpu.max():.3f}")
        axes[2].axis('off'); cb(fig, axes[2], im)

        energy_gpu = (c1_gpu**2).sum(0).sqrt().numpy()
        im = axes[3].imshow(energy_gpu, cmap='viridis')
        axes[3].set_title(f"GPU PCA L2 energy\nmax={energy_gpu.max():.3f}")
        axes[3].axis('off'); cb(fig, axes[3], im)

        plt.tight_layout()
        fig.savefig(OUT_DIR / "coco_pca_comparison.png", dpi=110)
        plt.close(); print(f"  {OUT_DIR / 'coco_pca_comparison.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# 2.  GoPro — PCA reconstruction only
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "━"*60)
print("  Part 2 — GoPro: einsum reconstruction vs numpy reference")
print("━"*60)

gopro_blur_dir = Path(GOPRO_OPT["dataroot_H"]) / "blur"
gopro_pca_dir  = Path(GOPRO_OPT["pca_dir"])
gopro_ok = gopro_blur_dir.is_dir() and gopro_pca_dir.is_dir()

if not gopro_ok:
    print(f"  GoPro data not found.")
    print(f"      blur: {gopro_blur_dir}")
    print(f"      pca : {gopro_pca_dir}")
    PASS_GP = None
else:
    pngs = sorted(gopro_blur_dir.glob("*.png"))
    candidates = [f for f in pngs if (gopro_pca_dir / (f.stem+".pt")).exists()]
    if not candidates:
        print(f"  No .png files with matching .pt factor files in {gopro_pca_dir}"); PASS_GP = None
    else:
        gp_choice = candidates[args.idx % len(candidates)] if args.idx else random.choice(candidates)
        print(f"  Image: {gp_choice.name}")

        blur_img  = torch.from_numpy(
            np.array(Image.open(gopro_blur_dir / gp_choice.name).convert("RGB"))).permute(2,0,1).float()/255.
        sharp_path = Path(GOPRO_OPT["dataroot_H"]) / "sharp" / gp_choice.name
        sharp_img  = torch.from_numpy(
            np.array(Image.open(sharp_path).convert("RGB"))).permute(2,0,1).float()/255.

        factors = torch.load(gopro_pca_dir / (gp_choice.stem+".pt"), weights_only=False)
        masks_full  = factors['masks'].float()   # (25, H, W)
        basis       = factors['basis'].float()   # (25, 128)

        _, H, W = blur_img.shape
        PATCH = GOPRO_OPT["H_size"]
        rnd_h = random.randint(0, max(0, H - PATCH))
        rnd_w = random.randint(0, max(0, W - PATCH))

        blur_p  = blur_img[:,  rnd_h:rnd_h+PATCH, rnd_w:rnd_w+PATCH]
        sharp_p = sharp_img[:, rnd_h:rnd_h+PATCH, rnd_w:rnd_w+PATCH]
        masks_p = masks_full[:, rnd_h:rnd_h+PATCH, rnd_w:rnd_w+PATCH]  # (25, 512, 512)

        print(f"  masks shape: {masks_p.shape}, basis shape: {basis.shape}")
        print(f"  masks sum (should be ≈1 per pixel): "
              f"min={masks_p.sum(0).min():.3f}  max={masks_p.sum(0).max():.3f}")

        # ── CPU einsum reference (mask-weighted PCA reconstruction) ───────────
        print("  CPU einsum...", end="", flush=True); t0=time.perf_counter()
        pca_cpu = torch.einsum('chw,cd->dhw', masks_p, basis)     # (128, 512, 512)
        print(f" {(time.perf_counter()-t0)*1000:.2f} ms")

        # ── numpy matmul reference (independent implementation) ───────────────
        print("  numpy matmul reference...", end="", flush=True); t0=time.perf_counter()
        flat   = masks_p.numpy().reshape(25, -1).T     # (H*W, 25)
        pca_np = torch.from_numpy(
            (flat @ basis.numpy()).T.reshape(128, PATCH, PATCH).astype(np.float32))
        print(f" {(time.perf_counter()-t0)*1000:.2f} ms")

        # ── GPU einsum ────────────────────────────────────────────────────────
        print("  GPU einsum...", end="", flush=True); t0=time.perf_counter()
        pca_gpu = torch.einsum(
            'chw,cd->dhw', masks_p.to(DEVICE), basis.to(DEVICE)).cpu()
        if DEVICE.type=="cuda": torch.cuda.synchronize()
        print(f" {(time.perf_counter()-t0)*1000:.2f} ms")

        # ── Numerical report ──────────────────────────────────────────────────
        d_en = (pca_cpu - pca_np).abs()
        d_eg = (pca_cpu - pca_gpu).abs()
        print(f"\n  einsum vs numpy matmul:")
        print(f"    max={d_en.max():.3e}  mean={d_en.mean():.3e}")
        print(f"  CPU einsum vs GPU einsum:")
        print(f"    max={d_eg.max():.3e}  mean={d_eg.mean():.3e}")
        PASS_GP = d_en.max() < 1e-5 and d_eg.max() < 1e-5
        print(f"  {'PASS' if PASS_GP else 'FAIL'}  (threshold 1e-5)\n")

        # ── Visual grid ────────────────────────────────────────────────────────
        mask_energy = masks_p.sum(0, keepdim=True)    # spatial sum of all 25 masks

        top = hstack(
            label(to_u8(blur_p),         "Blur input"),
            label(to_u8(sharp_p),        "Sharp GT"),
            label(to_u8(mask_energy),    "Mask energy (sum 25)"),
        )

        pca_rows_gp = []
        for ch, nm in [(0,"ch0"), (32,"ch32"), (63,"ch63")]:
            mn = min(pca_cpu[ch].min(), pca_np[ch].min()).item()
            mx = max(pca_cpu[ch].max(), pca_np[ch].max()).item()
            diff_ch = (pca_cpu[ch] - pca_np[ch]).abs()
            amp = 1.0 / (diff_ch.max().item() + 1e-8) if diff_ch.max() > 0 else 1.0
            amp = min(amp, 1e6)
            pca_rows_gp.append(hstack(
                label(to_u8(pca_cpu[ch], mn, mx), f"CPU einsum {nm}"),
                label(to_u8(pca_np[ch],  mn, mx), f"numpy ref  {nm}"),
                label(to_u8(pca_gpu[ch], mn, mx), f"GPU einsum {nm}"),
                label(to_u8((diff_ch*amp).clamp(0,1)), f"Diff ×{amp:.0e}"),
            ))
        save(OUT_DIR / "gopro_pca_map.png", vstack(top, *pca_rows_gp))

        if HAS_MPL:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize

            def cb(fig, ax, mappable):
                return fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)

            def rgb_cb(fig, ax):
                sm = ScalarMappable(norm=Normalize(0, 1), cmap='gray')
                sm.set_array([]); return cb(fig, ax, sm)

            # ── Figure 1: images + PCA energy + mask energy (1 row × 4 cols) ─
            fig, axes = plt.subplots(1, 4, figsize=(22, 5))
            fig.suptitle("GoPro — input images and spatial maps", fontsize=13)

            axes[0].imshow(blur_p.permute(1,2,0).numpy())
            axes[0].set_title("Blur input"); axes[0].axis('off')
            rgb_cb(fig, axes[0])

            axes[1].imshow(sharp_p.permute(1,2,0).numpy())
            axes[1].set_title("Sharp GT"); axes[1].axis('off')
            rgb_cb(fig, axes[1])

            energy_map = (pca_cpu**2).sum(0).sqrt().numpy()
            im = axes[2].imshow(energy_map, cmap='viridis')
            axes[2].set_title(f"PCA L2 energy (CPU einsum)\nmax={energy_map.max():.3f}")
            axes[2].axis('off'); cb(fig, axes[2], im)

            mask_e = masks_p.sum(0).numpy()
            im = axes[3].imshow(mask_e, cmap='plasma')
            axes[3].set_title(f"Mask energy (sum 25 slots)\nmin={mask_e.min():.3f} max={mask_e.max():.3f}")
            axes[3].axis('off'); cb(fig, axes[3], im)

            plt.tight_layout()
            fig.savefig(OUT_DIR / "gopro_inputs.png", dpi=110)
            plt.close(); print(f"  {OUT_DIR / 'gopro_inputs.png'}")

            # ── Figure 2: PCA channels — CPU / numpy / GPU (2 rows × 4 cols) ─
            channels_gp = [0, 32, 63, 127]
            fig, axes = plt.subplots(2, 4, figsize=(22, 10))
            fig.suptitle("GoPro — PCA channels: CPU einsum vs numpy matmul vs GPU einsum", fontsize=13)

            for col, ch in enumerate(channels_gp):
                mn_c = min(pca_cpu[ch].min(), pca_np[ch].min(), pca_gpu[ch].min()).item()
                mx_c = max(pca_cpu[ch].max(), pca_np[ch].max(), pca_gpu[ch].max()).item()
                im = axes[0, col].imshow(pca_cpu[ch].numpy(), cmap='RdBu_r', vmin=mn_c, vmax=mx_c)
                axes[0, col].set_title(f"CPU einsum  ch{ch}\n[{mn_c:.3f}, {mx_c:.3f}]")
                axes[0, col].axis('off'); cb(fig, axes[0, col], im)

                im = axes[1, col].imshow(pca_gpu[ch].numpy(), cmap='RdBu_r', vmin=mn_c, vmax=mx_c)
                axes[1, col].set_title(f"GPU einsum  ch{ch}\n[{mn_c:.3f}, {mx_c:.3f}]")
                axes[1, col].axis('off'); cb(fig, axes[1, col], im)

            plt.tight_layout()
            fig.savefig(OUT_DIR / "gopro_pca_channels.png", dpi=110)
            plt.close(); print(f"  {OUT_DIR / 'gopro_pca_channels.png'}")

            # ── Figure 3: error maps + numpy reference (1 row × 4 cols) ──────
            fig, axes = plt.subplots(1, 4, figsize=(22, 5))
            fig.suptitle("GoPro — PCA reconstruction errors", fontsize=13)

            mn_c0, mx_c0 = pca_np[0].min().item(), pca_np[0].max().item()
            im = axes[0].imshow(pca_np[0].numpy(), cmap='RdBu_r', vmin=mn_c0, vmax=mx_c0)
            axes[0].set_title(f"numpy matmul  ch0 (reference)\n[{mn_c0:.3f}, {mx_c0:.3f}]")
            axes[0].axis('off'); cb(fig, axes[0], im)

            err_en_0 = (pca_cpu[0] - pca_np[0]).abs().numpy()
            im = axes[1].imshow(err_en_0, cmap='hot')
            axes[1].set_title(f"einsum vs numpy  ch0 error\nmax={err_en_0.max():.2e}")
            axes[1].axis('off'); cb(fig, axes[1], im)

            err_en_mean = d_en.mean(0).numpy()
            im = axes[2].imshow(err_en_mean, cmap='hot')
            axes[2].set_title(f"einsum vs numpy  mean error (128ch)\nmax={err_en_mean.max():.2e}  mean={err_en_mean.mean():.2e}")
            axes[2].axis('off'); cb(fig, axes[2], im)

            err_eg_mean = d_eg.mean(0).numpy()
            im = axes[3].imshow(err_eg_mean, cmap='hot')
            axes[3].set_title(f"CPU vs GPU einsum  mean error (128ch)\nmax={err_eg_mean.max():.2e}  mean={err_eg_mean.mean():.2e}")
            axes[3].axis('off'); cb(fig, axes[3], im)

            plt.tight_layout()
            fig.savefig(OUT_DIR / "gopro_pca_comparison.png", dpi=110)
            plt.close(); print(f"  {OUT_DIR / 'gopro_pca_comparison.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "━"*60)
print("  SUMMARY")
print("━"*60)
if PASS_COCO is not None:
    print(f"  COCO  GPU vs CPU  : {'PASS' if PASS_COCO else 'FAIL'}")
else:
    print(f"  COCO              : ⏭  skipped (COCO not on local NVMe)")
if PASS_GP is not None:
    print(f"  GoPro PCA         : {'PASS' if PASS_GP else 'FAIL'}")
else:
    print(f"  GoPro             : ⏭  skipped")
print(f"\n  All visuals saved to:\n    {OUT_DIR}/")
print("━"*60 + "\n")
