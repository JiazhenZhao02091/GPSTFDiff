# GPSTFDiff: Gaussian Pyramid Guided Progressive Diffusion for Remote Sensing Spatiotemporal Fusion

![Status](https://img.shields.io/badge/Status-Under%20Review-orange?style=flat-square)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Data-Google%20Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1cJWPX89Gpmn_aepAIRdEmXuflTwtkOUH/view?usp=drive_link)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Official repository for the PyTorch implementation of **GPSTFDiff**.

> **Status:** The manuscript is currently under review. The complete code and documentation will be released upon acceptance.

## 🛰️ Overview

**GPSTFDiff** is a Gaussian pyramid-guided conditional diffusion framework for remote sensing spatiotemporal fusion. It reconstructs a fine-resolution surface reflectance image at a target date from coarse-resolution observations at the reference and target dates and a fine-resolution image at the reference date. The Adaptive Dual-Stream U-Net (`Ada-UNet`) encodes the noisy image and the observation conditions separately and uses feature-wise linear modulation (FiLM) to inject temporal-change information at multiple scales. Adaptive Multiscale Detail Refiner (`AdaMDR`) blocks in the decoder sharpen structural boundaries and recover fine textures. During inference, a Gaussian pyramid-guided sampler runs early denoising steps at lower resolutions and reserves full-resolution computation for final detail recovery. It transfers clean-image estimates between scales and reuses a single denoiser trained at full resolution.

## 📂 Datasets

- `CIA`: Coleambally Irrigation Area benchmark.
- `LGC`: Lower Gwydir Catchment benchmark.
- `ML`: Mixed-agricultural dataset covering McLean County, Illinois.

[Data download](https://drive.google.com/file/d/1cJWPX89Gpmn_aepAIRdEmXuflTwtkOUH/view?usp=drive_link)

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
