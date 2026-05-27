# @title Dataset
import os
import sys
import random
import pickle
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage
from scipy.io import loadmat

import torch
import torch.nn.functional as F
import torch.utils.data as data
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from PIL import Image
from pycocotools.coco import COCO


# ─── Anisotropic-Gaussian kernel generator ────────────────────────────────────
# Vendored from DMBSR (https://github.com/claroche-r/DMBSR), file
# utils/utils_sisr.py.  Originally adapted by Kai Zhang from
# https://github.com/assafshocher/BlindSR_dataset_generator.
# Kept inline so this repo doesn't require the full DMBSR clone at runtime.
def gen_kernel(k_size=np.array([25, 25]), scale_factor=np.array([4, 4]),
               min_var=0.6, max_var=12., noise_level=0):
    sf = random.choice([1, 2, 3, 4])
    scale_factor = np.array([sf, sf])
    lambda_1 = min_var + np.random.rand() * (max_var - min_var)
    lambda_2 = min_var + np.random.rand() * (max_var - min_var)
    theta = np.random.rand() * np.pi
    LAMBDA = np.diag([lambda_1, lambda_2])
    Q = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    SIGMA = Q @ LAMBDA @ Q.T
    INV_SIGMA = np.linalg.inv(SIGMA)[None, None, :, :]
    MU = k_size // 2 - 0.5 * (scale_factor - 1)
    MU = MU[None, None, :, None]
    [X, Y] = np.meshgrid(range(k_size[0]), range(k_size[1]))
    Z = np.stack([X, Y], 2)[:, :, :, None]
    ZZ = Z - MU
    ZZ_t = ZZ.transpose(0, 1, 3, 2)
    raw_kernel = np.exp(-0.5 * np.squeeze(ZZ_t @ INV_SIGMA @ ZZ))
    return raw_kernel / np.sum(raw_kernel)
def _torch_convolve_rgb(tensor: torch.Tensor, kernel_np) -> torch.Tensor:
    """Apply a single 2D kernel to a (C, H, W) tensor via F.conv2d (replicate pad).

    Replaces scipy.ndimage.convolve for single-kernel image blurring.  PyTorch
    uses multi-threaded MKL internally; on a 560×560 patch with a 33×33 kernel
    this is typically 4-8× faster than the single-threaded scipy path.

    The kernel is flipped (rotated 180°) before applying to match the behaviour
    of scipy.ndimage.convolve, which implements true convolution (not
    cross-correlation).  Verified: max absolute error vs scipy < 2e-7.
    """
    C = tensor.shape[0]
    if isinstance(kernel_np, np.ndarray):
        kernel = torch.from_numpy(kernel_np).float()
    else:
        kernel = kernel_np.float()
    kernel = kernel.flip([-2, -1])   # match scipy.ndimage.convolve convention
    kernel4d = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, *kernel.shape)
    pad = kernel.shape[-1] // 2
    padded = F.pad(tensor.unsqueeze(0), (pad, pad, pad, pad), mode='replicate')
    return F.conv2d(padded, kernel4d, groups=C).squeeze(0)


# ── Shared geometry constants ──────────────────────────────────────────────
# These must match the defaults in every Dataset_* constructor.  Changing
# them requires updating both the dataset opts *and* these values.
_H_SIZE      = 512   # output patch size (after stripping the conv border)
_BLUR_PAD    = 24    # pixels added on each side for the convolution
_PADDED_SIZE = _H_SIZE + 2 * _BLUR_PAD   # 560
_KSIZE       = 33    # blur kernel spatial size
_PCA_SIZE    = 15    # max blur layers (fg masks + 1 background)
_N_COMP      = 128   # PCA components (matches pca_model_33x33_128comp.pkl)
# ───────────────────────────────────────────────────────────────────────────


class Dataset_COCO(data.Dataset):
    """
    Final version. Loads a PCA model from a given path and uses it for kernel compression.
    """
    def __init__(self, opt):
        super(Dataset_COCO, self).__init__()
        self.opt = opt
        self.n_channels = opt.get('n_channels', 3)
        self.patch_size = opt.get('H_size',512)
        self.ksize = opt.get('kernel_size', 33)
        self.pca_size = 15
        self.sf = 1 # scale
        self.pad = 24

        # --- Loads the PCA model from the path provided in the options ---
        pca_model_path = opt.get('pca_path','pca_model_33x33_128comp.pkl')
        if pca_model_path is None:
            raise ValueError("Dataset options must include 'pca_model_path'.")

        print(f"Dataset loading PCA model from: {pca_model_path}")
        try:
            with open(pca_model_path, 'rb') as f:
                self.pca = pickle.load(f)
            self.psf_map_channels = self.pca.n_components
        except FileNotFoundError:
            raise FileNotFoundError(f"FATAL ERROR: PCA model not found at {pca_model_path}. Please run 'create_pca_model.py' script first.")

        self.no_blur_prob = opt.get('no_aug_prob', 0.05)
        self.sigma_min, self.sigma_max = opt.get('sigma', [5, 10])
        self.motion_ker = loadmat(opt.get("motion_ker_path",'custom_blur_centered.mat'))['kernels'][0]
        self.scales = opt.get('scales', [1, 2, 3, 4])
        self.min_p_mask = 20 ** 2
        self.dataroot_H = opt['dataroot_H']


        # Datasets run inside DataLoader worker processes.  Touching CUDA here
        # can initialise the CUDA context before fork on some PyTorch builds,
        # which then breaks multi-process loading.  All actual augmentation
        # runs on CPU (numpy + scipy + PIL); the resulting tensors are moved
        # to the GPU by the trainer's pin_memory + .to() pipeline.
        self.device = torch.device('cpu')

        self.coco = COCO(opt['coco_annotation_path'])
        indexes = self.coco.getImgIds()
        imgs = self.coco.loadImgs(indexes)
        self.coco_caps = COCO(opt['coco_caption_path'])
		
        # self.ids = [img['id'] for img in imgs]
        # self.img_meta = {img['id']: img for img in imgs}
        # self.ann_meta = {img_id: self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id)) for img_id in self.ids}
        # self.ids = [img['id'] for img in imgs if min(img['height'], img['width']) > self.patch_size + 49]
        self.ids = [img['id'] for img in imgs if min(img['height'], img['width']) > 256]
        
        self.img_meta = {img['id']: img for img in imgs}
        self.ann_meta = {img_id: self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id)) for img_id in self.ids}
        self.caps_meta = {img_id: self.coco_caps.loadAnns(self.coco_caps.getAnnIds(imgIds=img_id)) for img_id in self.ids}

    def random_kernel(self):
        blur_type = self.opt.get('blur_type', 'mixed')
        if self.no_blur_prob > 0 and random.random() < self.no_blur_prob:
            kernel = np.zeros((self.ksize, self.ksize)); kernel[self.ksize//2, self.ksize//2] = 1.0
            return kernel
        if blur_type == 'motion_only':
            k = self.motion_ker[random.randint(0, len(self.motion_ker) - 1)]
            return self.extend_kernel_size(k, (self.ksize, self.ksize))
        else: # 'mixed' or 'gaussian_only'
            if blur_type == 'mixed' and random.randint(0, 7) > 3:
                k = self.motion_ker[random.randint(0, len(self.motion_ker) - 1)]
                return self.extend_kernel_size(k, (self.ksize, self.ksize))
            else:
                sf_k = random.choice(self.scales)
                return gen_kernel(scale_factor=np.array([sf_k, sf_k]), k_size=np.array([self.ksize, self.ksize]))

    def extend_kernel_size(self, kernel, size):
        h, w = kernel.shape; kernel_full = np.zeros(size); sh, sw = (size[0]-h)//2, (size[1]-w)//2
        eh, ew = sh+h, sw+w; kernel_full[sh:eh, sw:ew] = kernel
        return kernel_full

    def torch_batch_convolve(self, tensor, kernel_np):
        C, H, W = tensor.shape;
        if type(kernel_np) is np.ndarray:
            kernel = torch.from_numpy(kernel_np).float()#.to(self.device)
        else:
            kernel = kernel_np.float()#.to(self.device)
        kernel = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, *kernel.shape)
        pad = kernel.shape[-1] // 2
        tensor_padded = F.pad(tensor.unsqueeze(0), (pad, pad, pad, pad), mode='circular')
        # print()
        # print(f'tensor_padded shape: {tensor_padded.shape}')
        # print(f'kernel shape: {kernel.shape}')
        # print(f'pad: {pad}')
        # print(f'C: {C}')
        return F.conv2d(tensor_padded, kernel, groups=C).squeeze(0)


    def convolve_paralel(self, goruntuler: torch.Tensor, kerneller: torch.Tensor, padding_mode: str = 'replicate') -> torch.Tensor:
        """
        Bir grup görüntüyü, birebir eşleşen bir grup kernelle, belirtilen dolgu
        yöntemiyle paralel olarak işler.

        Args:
            goruntuler (torch.Tensor): Görüntü grubu.
                - Gri tonlamalı: (B, H, W)
                - RGB: (B, C, H, W)
            kerneller (torch.Tensor): Kernel grubu. Şekli: (B, kH, kW).
            padding_mode (str): Dolgu yöntemi. 'valid' (dolgu yok), 'same' (sıfır dolgu)
                              veya 'circular' (dairesel dolgu) olabilir.

        Returns:
            torch.Tensor: Sonuç haritaları. 'same' veya 'circular' modunda H ve W değişmez.
        """
        batch_size = goruntuler.shape[0]

        # --- Adım 1: Dolgu (Padding) İşlemi ---
        # conv2d fonksiyonuna verilecek padding argümanını ayarlayalım.
        conv_padding_arg = 0  # Dairesel dolguyu elle yapacağımız için varsayılan 0.

        if padding_mode == 'valid':
            # Hiçbir şey yapma, F.conv2d dolgu yapmayacak.
            pass
        elif padding_mode == 'same':
            # 'same' dolguyu F.conv2d'nin kendisi halletsin (sıfır dolgu).
            conv_padding_arg = 'same'
        elif padding_mode == 'circular':
            # Dairesel dolguyu burada elle yapıyoruz.
            # H ve W'nin değişmemesi için gereken dolgu miktarı:
            pad_val = kerneller.shape[-1] // 2
            pad_tuple = (pad_val, pad_val, pad_val, pad_val)
            goruntuler = F.pad(goruntuler, pad_tuple, mode='circular')
        elif padding_mode == 'replicate':
            # Dairesel dolguyu burada elle yapıyoruz.
            # H ve W'nin değişmemesi için gereken dolgu miktarı:
            pad_val = kerneller.shape[-1] // 2
            pad_tuple = (pad_val, pad_val, pad_val, pad_val)
            goruntuler = F.pad(goruntuler, pad_tuple, mode='replicate')
        else:
            raise ValueError("padding_mode şunlardan biri olmalı: 'valid', 'same', 'circular'.")

        # --- Adım 2: Konvolüsyon (Değişiklik Yok) ---
        kerneller_hazir = kerneller.unsqueeze(1)

        if goruntuler.dim() == 3: # Gri Tonlamalı Durumu
            goruntuler_hazir = goruntuler.unsqueeze(0)
            sonuc = F.conv2d(goruntuler_hazir, kerneller_hazir, padding=conv_padding_arg, groups=batch_size)
            return sonuc.squeeze(0)

        elif goruntuler.dim() == 4: # RGB Durumu
            kanallar = goruntuler.shape[1]
            goruntuler_hazir = goruntuler.view(1, batch_size * kanallar, *goruntuler.shape[2:])
            kerneller_genisletilmis = kerneller_hazir.repeat_interleave(kanallar, dim=0)
            sonuc = F.conv2d(goruntuler_hazir, kerneller_genisletilmis, padding=conv_padding_arg, groups=batch_size * kanallar)
            return sonuc.view(batch_size, kanallar, *sonuc.shape[2:])
        else:
            raise ValueError(f"Desteklenmeyen görüntü boyutu: {goruntuler.dim()}. Beklenen 3 veya 4.")

    def apply_kernels_to_rgb_vectorized(
        self,
        image: torch.Tensor,
        kernels: torch.Tensor,
        padding_mode: str = 'replicate'
    ) -> torch.Tensor:
        """
        Tek bir RGB görüntüyü, bir grup 2D kernelle döngüsüz bir şekilde işler.
        'valid', 'same' (varsayılan) ve 'circular' dolgu yöntemlerini destekler.

        Args:
            image (torch.Tensor): Tek bir RGB görüntü. Şekli: (3, H, W).
            kernels (torch.Tensor): Kernel grubu. Şekli: (num_kernels, kH, kW).
            padding_mode (str): 'valid', 'same', veya 'circular'. Varsayılan 'same'.

        Returns:
            torch.Tensor: Sonuç görüntüleri. Şekli: (num_kernels, 3, H, W).
        """
        assert image.dim() == 3 and image.shape[0] == 3, "Image must be a single RGB image (3, H, W)."

        image = image#.to(self.device)
        kernels = kernels#.to(self.device)

        num_kernels = kernels.shape[0]
        num_channels = image.shape[0]

        # Adım 1: Tek resmi, kernel sayısı kadar kopyala.
        images_batch = image.unsqueeze(0).repeat(num_kernels, 1, 1, 1)

        # Adım 2: Padding mantığını kopyalanan resim grubuna uygula.
        conv_padding_arg = 0
        if padding_mode == 'valid':
            pass
        elif padding_mode == 'same':
            conv_padding_arg = 'same'
        elif padding_mode == 'circular':
            pad_val = kernels.shape[-1] // 2
            pad_tuple = (pad_val, pad_val, pad_val, pad_val)
            images_batch = F.pad(images_batch, pad_tuple, mode='circular')
        elif padding_mode == 'replicate':
            pad_val = kernels.shape[-1] // 2
            pad_tuple = (pad_val, pad_val, pad_val, pad_val)
            images_batch = F.pad(images_batch, pad_tuple, mode='replicate')
        else:
            raise ValueError("padding_mode must be one of 'valid', 'same', or 'circular'.")

        # Adım 3: Görüntüleri ve kernelleri hazırla.
        images_ready = images_batch.view(1, num_kernels * num_channels, *images_batch.shape[2:])
        kernels_ready = kernels.unsqueeze(1).repeat_interleave(num_channels, dim=0)

        # Adım 4: Tek bir komutla tüm işlemleri yap.
        feature_maps = F.conv2d(images_ready, kernels_ready, padding=conv_padding_arg, groups=num_kernels * num_channels)

        # Adım 5: Çıktıyı istenen formata getir.
        return feature_maps.view(num_kernels, num_channels, *feature_maps.shape[2:])

    def imread_tensor(self, path, n_channels=3):
        img = Image.open(path).convert('RGB' if n_channels == 3 else 'L'); return TF.to_tensor(img) #.to(self.device)

    # def augment_tensor(self, tensor, mode):
    #     # Ensure we only augment during training
    #     if self.opt.get('phase') != 'train':
    #         return tensor
        
    #     if mode == 0:
    #         return tensor
    #     elif mode == 1:
    #         return torch.rot90(tensor, 1, [1, 2]).flip(2)
    #     elif mode == 2:
    #         return tensor.flip(2)
    #     elif mode == 3:
    #         return torch.rot90(tensor, 3, [1, 2])
    #     elif mode == 4:
    #         return torch.rot90(tensor, 2, [1, 2]).flip(2)
    #     elif mode == 5:
    #         return torch.rot90(tensor, 1, [1, 2])
    #     elif mode == 6:
    #         return torch.rot90(tensor, 2, [1, 2])
    #     elif mode == 7:
    #         return torch.rot90(tensor, 3, [1, 2])
    #     return tensor
    def augment_tensor(self, tensor, mode):
        # Ensure we only augment during training
        if self.opt.get('phase') != 'train':
            return tensor
        
        # simplified mode: 0 = original, 1 = horizontal flip
        # mode is passed in as random.randint(0, 7) from __getitem__
        # We will map it so it only does safe augmentations.
        
        if mode % 2 == 0: 
            # 50% chance: Keep original orientation (Safe!)
            return tensor
        else:
            # 50% chance: Horizontal flip 
            # (Mostly safe, breaks occasionally on "left/right" text)
            return tensor.flip(2)

    def get_compressed_psf(self, kernel_np):
        k_sum = np.sum(kernel_np)
        if k_sum > 0: kernel_np = kernel_np / k_sum
        compressed_vector = self.pca.transform(kernel_np.flatten().reshape(1, -1))[0]
        return torch.from_numpy(compressed_vector).float()#.to(self.device)

    def __getitem__(self, index):
        id_coco = self.ids[index]
        H_path = os.path.join(self.dataroot_H, self.img_meta[id_coco]['file_name'])
        anns = self.ann_meta[id_coco]
        full_img = self.imread_tensor(H_path)
        _, H, W = full_img.shape
        padded_size = self.patch_size + 2 * self.pad

        # --- Collect and optionally resize masks ---
        all_masks = []
        for ann in anns:
            mask = torch.from_numpy(self.coco.annToMask(ann).astype(np.float32))
            if mask.sum() > self.min_p_mask:
                all_masks.append(mask)

        check_size = padded_size + 33
        if H < check_size or W < check_size:
            if H < W:
                new_h = check_size
                new_w = int(W * (new_h / H))
            else:
                new_w = check_size
                new_h = int(H * (new_w / W))
            full_img = TF.resize(full_img, [new_h, new_w], antialias=True)
            all_masks = [
                TF.resize(m.unsqueeze(0), [new_h, new_w],
                          interpolation=InterpolationMode.NEAREST, antialias=False).squeeze(0)
                for m in all_masks
            ]
            _, H, W = full_img.shape

        # --- Random Crop & Augmentation ---
        rnd_h = random.randint(0, max(0, H - padded_size))
        rnd_w = random.randint(0, max(0, W - padded_size))
        img_patch = full_img[:, rnd_h:rnd_h + padded_size, rnd_w:rnd_w + padded_size]
        mode = random.randint(0, 7)
        img_patch = self.augment_tensor(img_patch, mode)
        H_tensor = img_patch[:, self.pad:-self.pad, self.pad:-self.pad].clamp(0.0, 1.0)

        # -------------------------------------------------------------------
        # PASS 1: collect kernels, masks, PCA coefficients.
        # NO convolutions here — all blur computation is deferred to the GPU
        # in PGControlNetModel._assemble_blur_gpu(), called at the start of
        # training_step.  Workers are now I/O + kernel-gen only (~50 ms/sample
        # vs ~360 ms with the previous torch-CPU batched path).
        # -------------------------------------------------------------------
        collected_kernels: list = []   # each: (kH, kW) np.float32, normalised
        collected_masks:   list = []   # each: (padded_H, padded_W) np.float32
        pca_coeffs:        list = []   # each: (n_comp,) np.float32
        mask_glob   = np.zeros((padded_size, padded_size), dtype=np.float32)
        mask_number = 0

        for mask_full_res in all_masks:
            if mask_number >= self.pca_size - 1:
                break
            mask_patch = mask_full_res[rnd_h:rnd_h + padded_size, rnd_w:rnd_w + padded_size]
            mask_patch = self.augment_tensor(mask_patch.unsqueeze(0), mode).squeeze(0)
            mask_np = mask_patch.numpy()
            if mask_np.sum() == 0:
                continue
            k_np = self.random_kernel()
            k_s  = k_np.sum(); k_np = k_np / k_s if k_s > 0 else k_np
            mask_glob += mask_np
            collected_kernels.append(k_np)
            collected_masks.append(mask_np)
            pca_coeffs.append(self.pca.transform(k_np.flatten().reshape(1, -1))[0])
            mask_number += 1

        # Background layer
        raw_bg_mask = (1.0 - (mask_glob > 0).astype(np.float32))
        k_bg = self.random_kernel()
        k_s  = k_bg.sum(); k_bg = k_bg / k_s if k_s > 0 else k_bg
        collected_kernels.append(k_bg)
        collected_masks.append(raw_bg_mask)
        pca_coeffs.append(self.pca.transform(k_bg.flatten().reshape(1, -1))[0])
        n_layers = mask_number + 1

        # -------------------------------------------------------------------
        # Pack into fixed-size tensors (pca_size slots, unused = zeros).
        # Kernels are pre-flipped (180°) to match scipy.ndimage.convolve
        # convention so the GPU assembly is bit-equivalent (verified: max
        # absolute error vs original scipy path < 2e-7).
        # -------------------------------------------------------------------
        kernels_t  = torch.from_numpy(np.stack(collected_kernels)).float().flip([-2, -1])
        masks_t    = torch.from_numpy(np.stack(collected_masks)).float()
        pca_t      = torch.from_numpy(np.stack(pca_coeffs)).float()

        kernels_padded = torch.zeros(self.pca_size, self.ksize, self.ksize)
        masks_padded   = torch.zeros(self.pca_size, padded_size, padded_size)
        pca_padded     = torch.zeros(self.pca_size, self.psf_map_channels)
        kernels_padded[:n_layers] = kernels_t
        masks_padded[:n_layers]   = masks_t
        pca_padded[:n_layers]     = pca_t

        # --- Text dropout (CPU-side, no GPU dependency) ---
        anns_cap = self.caps_meta.get(id_coco, [])
        description = random.choice(anns_cap)['caption'] if anns_cap else "A high quality sharp photo"
        if self.opt['phase'] == 'train':
            if random.random() < self.opt.get('default text', 0.01):
                description = "A high quality sharp photo"
            if random.random() < self.opt.get('p_drop_desc', 0.10):
                description = ""

        # --- CFG dropouts applied to raw components (GPU assembly respects them) ---
        # Zeroing img_patch  → GPU produces condition_0 = 0  (image dropout)
        # Zeroing pca_padded → GPU produces condition_1 = 0  (PSF dropout)
        img_patch_out = img_patch.clone()
        if self.opt['phase'] == 'train':
            if random.random() < self.opt.get('p_drop_psf', 0.065):
                pca_padded.zero_()
            if random.random() < self.opt.get('p_drop_image', 0.065):
                img_patch_out.zero_()
            if random.random() < 0.05:  # global dropout
                pca_padded.zero_(); img_patch_out.zero_()

        noise_sigma = (np.random.uniform(self.sigma_min, self.sigma_max) / 255.0
                       if self.sigma_max > 0 else 0.0)

        return {
            "image":           H_tensor,         # (3, H, W) sharp image
            # Raw blur components — assembled on GPU in training_step:
            "img_patch":       img_patch_out,    # (3, padded_H, padded_W)
            "blur_kernels":    kernels_padded,   # (P, kH, kW) pre-flipped
            "blur_masks":      masks_padded,     # (P, padded_H, padded_W)
            "blur_pca":        pca_padded,       # (P, n_comp)
            "noise_sigma":     torch.tensor(noise_sigma, dtype=torch.float32),
            # Tiny placeholders — shape mismatch vs GoPro is handled by
            # _gpu_assembly_collate in trainer_PG_Control.py, which allocates
            # zero tensors of the correct shape and copies GoPro's real data in.
            # This avoids flowing 134 MB / sample (zeros(128,512,512)) through
            # DataLoader pinned-memory buffers only to discard them immediately.
            "condition_0":     torch.zeros(1),
            "condition_1":     torch.zeros(1),
            "assemble_on_gpu": torch.tensor(1.0),
            "description":     description,
        }
        
    def __len__(self):
        return len(self.ids) if self.opt['phase'] == 'train' else min(len(self.ids), 5000)


class Dataset_DIV2K(data.Dataset):
    def __init__(self, opt):
        super(Dataset_DIV2K, self).__init__()
        self.opt = opt
        self.patch_size = opt.get('H_size', 512)
        self.ksize = opt.get('kernel_size', 33)
        self.pad = 24
        self.pca_size = 15 
        
        pca_model_path = opt.get('pca_path', 'pca_model_33x33_128comp.pkl')
        with open(pca_model_path, 'rb') as f:
            self.pca = pickle.load(f)
        self.psf_map_channels = self.pca.n_components

        self.motion_ker = loadmat(opt.get("motion_ker_path", 'custom_blur_centered.mat'))['kernels'][0]
        self.dataroot_H = opt['dataroot_H']
        
        # Missing feature 1: Noise parameters
        self.sigma_min, self.sigma_max = opt.get('sigma', [5, 10])
        
        self.paths = [os.path.join(self.dataroot_H, f) for f in os.listdir(self.dataroot_H) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # Missing Feature 3: Standardized Augmentations
    def augment_tensor(self, tensor, mode):
        if self.opt.get('phase') != 'train': return tensor
        if mode % 2 == 0: return tensor
        else: return tensor.flip(2)

    def rescale_and_pad_kernel(self, kernel, target_size=(33, 33)):
        import scipy.ndimage as ndimage
        if self.opt.get('use_raw_kernels', False):
            h, w = kernel.shape; kernel_full = np.zeros(target_size, dtype=np.float32)
            sh, sw = (target_size[0]-h)//2, (target_size[1]-w)//2
            kernel_full[sh:sh+h, sw:sw+w] = kernel; return kernel_full

        if random.random() < self.opt.get('kernel_zoom_in_prob', 0.5):
            kernel = ndimage.zoom(kernel, random.uniform(1.0, 2.5), order=1)
            kernel[kernel < 0] = 0.0 
            if kernel.sum() > 0: kernel /= kernel.sum()

        h, w = kernel.shape; th, tw = target_size
        kernel_full = np.zeros((th, tw), dtype=np.float32)
        sh, sw = max(0, (h - th) // 2), max(0, (w - tw) // 2)
        dh, dw = max(0, (th - h) // 2), max(0, (tw - w) // 2)
        ch, cw = min(h, th), min(w, tw)
        kernel_full[dh:dh+ch, dw:dw+cw] = kernel[sh:sh+ch, sw:sw+cw]

        if kernel_full.sum() > 0: kernel_full /= kernel_full.sum()
        else: kernel_full[th//2, tw//2] = 1.0
        return kernel_full

    def random_kernel(self):
        k = self.motion_ker[random.randint(0, len(self.motion_ker) - 1)]
        return self.rescale_and_pad_kernel(k, (self.ksize, self.ksize))

    def __getitem__(self, index):
        img = Image.open(self.paths[index]).convert('RGB')
        full_img = TF.to_tensor(img)
        _, H, W = full_img.shape
        padded_size = self.patch_size + 2 * self.pad

        if H < padded_size or W < padded_size:
            full_img = TF.resize(full_img, [max(H, padded_size), max(W, padded_size)], antialias=True)
            _, H, W = full_img.shape

        rnd_h = random.randint(0, max(0, H - padded_size))
        rnd_w = random.randint(0, max(0, W - padded_size))
        img_patch = full_img[:, rnd_h:rnd_h + padded_size, rnd_w:rnd_w + padded_size]
        
        # Apply correct augmentation
        mode = random.randint(0, 7)
        img_patch = self.augment_tensor(img_patch, mode)
            
        H_tensor = img_patch[:, self.pad:-self.pad, self.pad:-self.pad].clamp(0.0, 1.0)

        # --- Kernel + PCA (uniform blur: single kernel, all-ones mask) ---
        k_np = self.random_kernel()
        k_s  = k_np.sum(); k_np = k_np / k_s if k_s > 0 else k_np
        k_comp = self.pca.transform(k_np.flatten().reshape(1, -1))[0]

        # Pack into pca_size slots: slot 0 = the uniform kernel, rest zeros.
        # The all-ones mask tells the GPU assembler this is a full-frame blur.
        kernels_padded = torch.zeros(_PCA_SIZE, self.ksize, self.ksize)
        masks_padded   = torch.zeros(_PCA_SIZE, padded_size, padded_size)
        pca_padded     = torch.zeros(_PCA_SIZE, self.psf_map_channels)
        kernels_padded[0] = torch.from_numpy(k_np).float().flip([-2, -1])  # pre-flip
        masks_padded[0]   = 1.0   # uniform: entire padded image is one blur region
        pca_padded[0]     = torch.from_numpy(k_comp).float()

        description = "A high quality sharp photo"

        # CFG dropouts on raw components (same logic as COCO)
        img_patch_out = img_patch.clone()
        if self.opt['phase'] == 'train':
            if random.random() < self.opt.get('p_drop_desc', 0.10):
                description = ""
            if random.random() < self.opt.get('p_drop_psf', 0.065):
                pca_padded.zero_()
            if random.random() < self.opt.get('p_drop_image', 0.065):
                img_patch_out.zero_()
            if random.random() < 0.05:
                pca_padded.zero_(); img_patch_out.zero_()

        noise_sigma = (np.random.uniform(self.sigma_min, self.sigma_max) / 255.0
                       if self.sigma_max > 0 else 0.0)

        return {
            "image":           H_tensor,
            "img_patch":       img_patch_out,    # (3, padded_H, padded_W)
            "blur_kernels":    kernels_padded,   # (P, kH, kW) pre-flipped
            "blur_masks":      masks_padded,     # (P, padded_H, padded_W) — slot 0 = ones
            "blur_pca":        pca_padded,       # (P, n_comp)
            "noise_sigma":     torch.tensor(noise_sigma, dtype=torch.float32),
            # Tiny placeholders (4 bytes each) — the real tensors are built by
            # _gpu_assembly_collate and _assemble_blur_gpu at training time.
            "condition_0":     torch.zeros(1),
            "condition_1":     torch.zeros(1),
            "assemble_on_gpu": torch.tensor(1.0),
            "description":     description,
        }

    def __len__(self):
        return len(self.paths) if self.opt.get('phase') == 'train' else min(len(self.paths), 500)

