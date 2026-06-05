# PG-ControlNet

[![Paper](https://img.shields.io/badge/CVPR--W%202026-NTIRE-blue)](https://hakkimotorcu.github.io/pg-controlnet-website/)
[![Project page](https://img.shields.io/badge/Project-Page-success)](https://hakkimotorcu.github.io/pg-controlnet-website/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reference implementation for *"PG-ControlNet: A Physics-Guided ControlNet
for Generative Spatially Varying Image Deblurring"* (Motorcu & Cetin,
CVPR 2026 Workshop — NTIRE). Project page:
<https://hakkimotorcu.github.io/pg-controlnet-website/>.

PG-ControlNet is a non-blind deblurring model. It pairs a frozen Stable
Diffusion 1.5 backbone with a 131-channel ControlNet whose hint encoder
takes the blurry RGB image stacked channel-wise with a 128-dimensional
PCA-compressed map of the spatially varying blur kernel. Training is on
COCO 2017 with synthetic spatially varying blur; the paper additionally
reports zero-shot results on RealBlur-J using an off-the-shelf kernel
estimator as the front end.

## Contents
- [Installation](#installation)
- [Inference](#inference)
- [Training](#training)
- [Repo layout](#repo-layout)
- [Paths and modes](#paths-and-modes)
- [Datasets](#datasets)
- [Pretrained weights](#pretrained-weights)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Installation

The code is tested on Linux + CUDA 11.8 with an NVIDIA GPU (≥24 GB VRAM
recommended). You'll need [Miniforge](https://github.com/conda-forge/miniforge#install)
or another conda distribution.

```bash
git clone https://github.com/HakkiMotorcu/PG_ControlNet.git
cd PG_ControlNet
bash setup.sh
```

`setup.sh` creates `./pgcn_env` from `environment.yml`, downloads the
shared assets (PCA projection matrix, blur-kernel bank, channel-expanded
ControlNet skeleton), prepares the COCO 2017 dataset (~20 GB), and runs
a smoke test. Expect the first run to be dominated by the dataset
download. Subsequent invocations fast-path through a lock file.

Training pulls Stable Diffusion 1.5 from HuggingFace and logs to Weights
& Biases. Authenticate once before training:

```bash
huggingface-cli login
wandb login
```

Inference only needs the HuggingFace token (for the SD-1.5 download on
first run).

### HPC / SLURM

For cluster use, set the path variables below explicitly (typically in a
sourced env file) and invoke with `MODE=hpc`. The launcher then redirects
caches under `$PGCN_WEIGHTS_ROOT`, uses `/local_scratch/$SLURM_JOB_ID`
for per-job data, and `module load`s the cluster's conda.

```bash
export PGCN_WEIGHTS_ROOT=/scratch/<lab>/$USER/PG_ControlNet_assets
export PGCN_EXP_DIR=/scratch/$USER/Experiments_PG_Control
export PGCN_PRETRAINED_CTRL=$PGCN_WEIGHTS_ROOT/weights/pretrained_controlnet
export PGCN_ENV_DIR=/scratch/$USER/pgcn_env
MODE=hpc bash setup.sh
```

See [Paths and modes](#paths-and-modes) for the full variable list.

## Inference

`inference.py` is the deblurring CLI; `infer.sh` activates the env and
forwards arguments. 512×512 is the recommended resolution (matches
training); the pipeline accepts any input whose height and width are
multiples of 64, but quality and speed both degrade away from the
training resolution. A typical invocation is the COCO demo, which
pulls a random sample from COCO val along with its caption and
pre-computed kernel and reports PSNR/SSIM against the ground truth:

```bash
bash infer.sh --coco --sample-idx 7 --output out/coco7.png --save-condition
```

For your own image, pass `--input <img> --psf <descriptor>` where
`<descriptor>` is a precomputed 3D PSF descriptor field of shape
`(128, H, W)` — the per-pixel, PCA-compressed kernel encoding the
model was trained on. Accepted formats: `.npy`, `.pt`. See the
[project page](https://hakkimotorcu.github.io/pg-controlnet-website/)
for example runs and `inference.py --help` for the full flag list.

**Flags**

| Flag | Default | Notes |
|---|---|---|
| `--prompt` | `"a high quality image"` | short scene-specific captions usually beat the default |
| `--scheduler` | `dpm` | also: `dpm-single`, `unipc`, `ddim`, `ddpm`, `euler`, `euler-a`, `heun`, `lms`, `pndm` |
| `--steps` | 28 | denoising steps |
| `--guidance` | 3.5 | classifier-free guidance scale |
| `--seed` | 42 | |
| `--ckpt` | `$PGCN_WEIGHTS_ROOT/weights/pg_controlnet.ckpt` | trained checkpoint (see [Pretrained weights](#pretrained-weights)) |
| `--device` | `cuda:0` | |
| `--save-condition` | off | also write `<name>_blur.png` (the blurry input) |
| `--reference` | none | clean reference for PSNR/SSIM |

## Training

```bash
bash train.sh
```

`train.sh` activates the env and runs `src/main_PG_Control.py`. Training
configuration (dataset list, learning rate, batch size, checkpoint
cadence) lives at the top of that file. Defaults match the paper: COCO
2017 train (~118k captioned images), 20% prompt dropout for
classifier-free guidance, cosine LR at `5e-5`, gradient accumulation
to an effective batch of 42, 1000 diffusion timesteps, ~6 days on a
single A100.

Optional knobs (set as environment variables before `bash train.sh`):

| Variable | Effect |
|---|---|
| `PGCN_PROFILE=simple` | Lightning `SimpleProfiler` (per-stage table) |
| `PGCN_PROFILE=pytorch` | full `torch.profiler` trace on rank 0 |
| `PGCN_PROFILE_STEPS=1` | per-step component timing logged to wandb |
| `VALIDATE_ONLY=1` | run `scripts/validate_gpu_assembly.py` and exit |
| `VALIDATE=1` | validate first, then train |

`safe_run.sh` chains `setup.sh` and `train.sh` if you want a single
invocation from a fresh checkout.

## Repo layout

```
PG_ControlNet/
├── setup.sh                  env install, asset download, dataset prep
├── train.sh                  training launcher
├── infer.sh                  inference launcher (wraps inference.py)
├── safe_run.sh               setup + train, single invocation
├── inference.py              deblurring CLI
├── environment.yml           pinned conda env
├── scripts/
│   ├── _pgcn_env.sh          shared MODE-aware env resolution
│   ├── prepare_dataset.py    COCO 2017 download
│   └── validate_gpu_assembly.py
├── src/
│   ├── main_PG_Control.py    training entry point
│   ├── trainer_PG_Control.py
│   ├── models_PG_Control.py
│   ├── _models_base.py
│   ├── dataset.py
│   └── utils.py
└── notebooks/
    └── pg_control_demo.ipynb
```

## Paths and modes

Every launcher reads the same `PGCN_*` variables. Defaults depend on
`MODE`:

| Variable | `MODE=local` (default) | `MODE=hpc` |
|---|---|---|
| `PGCN_DATA_ROOT` | repo root | `/local_scratch/$SLURM_JOB_ID` |
| `PGCN_WEIGHTS_ROOT` | repo root | required, set explicitly |
| `PGCN_EXP_DIR` | `./experiments` | required, set explicitly |
| `PGCN_PRETRAINED_CTRL` | `./weights/pretrained_controlnet` | required, set explicitly |
| `PGCN_ENV_DIR` | `./pgcn_env` | required, set explicitly |

Override any of them inline, e.g. `PGCN_DATA_ROOT=/big/disk/coco bash setup.sh`.

## Datasets

**COCO 2017** (train + val + annotations, ~20 GB) is downloaded
automatically by `scripts/prepare_dataset.py` during `setup.sh`.
Training uses the 118k train2017 images and their captions; inference's
`--coco` mode samples from val2017.

## Pretrained weights

`setup.sh` fetches the architecture prerequisites — the channel-expanded
ControlNet skeleton, the PCA matrix (`pca_model_33x33_128comp.pkl`), and
the blur-kernel bank (`custom_blur_centered.mat`) — into
`$PGCN_WEIGHTS_ROOT/weights/`.

The trained model itself is hosted separately:

```bash
gdown 1y6q6K7pmjCaeadFs6SToBiVvesppzogk \
    -O "$PGCN_WEIGHTS_ROOT/weights/pg_controlnet.ckpt"
```

That path is what `inference.py` uses by default. Point `--ckpt` at any
other file if you've trained your own (e.g.
`$PGCN_EXP_DIR/<run>/checkpoints/last.ckpt`).

## Citation

```bibtex
@inproceedings{motorcu2026pgcontrolnet,
  title     = {{PG-ControlNet}: A Physics-Guided {ControlNet} for Generative
               Spatially Varying Image Deblurring},
  author    = {Motorcu, Hakki and Cetin, Mujdat},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
               Pattern Recognition (CVPR) Workshops},
  year      = {2026},
  note      = {NTIRE Workshop}
}
```

## Acknowledgments

This work builds on Stable Diffusion 1.5 (Rombach et al., 2022),
ControlNet (Zhang et al., 2023), [HuggingFace Diffusers](https://github.com/huggingface/diffusers),
[PyTorch Lightning](https://lightning.ai/), and kernel-synthesis
utilities from [DMBSR](https://github.com/claroche-r/DMBSR) (credited
inline in the source). The real-life evaluation in the paper uses
[Carbajal et al.](https://github.com/GuillermoCarbajal/NonUniformBlurKernelEstimation)
as the kernel estimator. Thanks to the COCO authors for the captioned
image set used in training. Partially funded by a grant from the Arnold
and Mabel Beckman Foundation.

## License

[MIT](LICENSE). Stable Diffusion 1.5 weights retain their own
[CreativeML Open RAIL-M license](https://huggingface.co/runwayml/stable-diffusion-v1-5/blob/main/LICENSE).
