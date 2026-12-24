# GPSTFDiff: Gaussian Pyramid Guided Progressive Diffusion for Remote Sensing Spatiotemporal Fusion

![Status](https://img.shields.io/badge/Status-Under%20Review-orange?style=flat-square)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Data-Google%20Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1cJWPX89Gpmn_aepAIRdEmXuflTwtkOUH/view?usp=drive_link)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Official repository for the PyTorch implementation of **GPSTFDiff**.

> **Status:** The manuscript is currently under review. The progressive Gaussian pyramid sampler and benchmark datasets are available now; the complete codebase will be released upon acceptance.

## 🛰️ Overview

**GPSTFDiff** is a Gaussian pyramid-guided conditional diffusion framework for remote sensing spatiotemporal fusion. It reconstructs a fine-resolution surface reflectance image at a target date from coarse-resolution observations at the reference and target dates together with a fine-resolution image at the reference date.

The Adaptive Dual-Stream U-Net (`Ada-UNet`) encodes the noisy target image and observation conditions separately and uses feature-wise linear modulation (FiLM) to inject temporal-change information across scales, while Adaptive Multiscale Detail Refiner (`AdaMDR`) blocks in the decoder sharpen structural boundaries and recover fine textures. During inference, the Gaussian pyramid-guided progressive sampler (`GaussianPyramidDiffusion`) executes early denoising steps at lower resolutions ($1/4 \rightarrow 1/2$) and reserves full-resolution computation for final detail recovery, transferring clean-image estimates across scales while reusing a single denoiser trained at full resolution.

## 📦 Release Status

- [x] Progressive Gaussian pyramid inference sampler: [`src/progressive_diffusion.py`](src/progressive_diffusion.py)
- [x] Benchmark datasets (Google Drive)
- [ ] `Ada-UNet` & `AdaMDR` network implementation (to be released upon acceptance)

## 🚀 Progressive Sampler Usage

```python
import torch
from src.progressive_diffusion import GaussianPyramidDiffusion

# `denoiser` takes (noisy_x, t, condition) -> predicted x0,
# where `condition = torch.cat([coarse_img_01, coarse_img_02, fine_img_01], dim=1)`.
sampler = GaussianPyramidDiffusion(
    model=denoiser,
    num_train_timesteps=100,
    sampling_timesteps=100,
    tau_1=10,
    tau_2=15,
    ddim_sampling_eta=1.0,
    cache_condition=True,
).eval().cuda()

# Inputs normalized to [-1, 1], shape: (B, C, H, W)
pred_fine_02 = sampler.sample(coarse_img_01, coarse_img_02, fine_img_01)
```

## 📂 Datasets

- `CIA`: Coleambally Irrigation Area benchmark.
- `LGC`: Lower Gwydir Catchment benchmark.
- `ML`: Mixed-agricultural dataset covering McLean County, Illinois.

Download the prepared datasets via [Google Drive](https://drive.google.com/file/d/1cJWPX89Gpmn_aepAIRdEmXuflTwtkOUH/view?usp=drive_link).

## 📝 Citation

If you find this work helpful in your research, please consider citing our paper once it is published.

```bibtex
@article{zhao2026gpstfdiff,
  title   = {GPSTFDiff: Gaussian Pyramid Guided Progressive Diffusion for Remote Sensing Spatiotemporal Fusion},
  author  = {Zhao, Jiazhen and Huang, He and He, Wei},
  journal = {TBD},
  year    = {2026}
}
```

## 📄 License

This repository is released under the [MIT License](LICENSE).
