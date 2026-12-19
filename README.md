# GPSTFDiff

Official repository for the PyTorch implementation of **GPSTFDiff**.

> **Status:** The manuscript is currently under review.

## Overview

**GPSTFDiff** is a Gaussian pyramid-guided conditional diffusion framework for remote sensing spatiotemporal fusion. It reconstructs a fine-resolution surface reflectance image at a target date from coarse-resolution observations at the reference and target dates and a fine-resolution image at the reference date.

The Adaptive Dual-Stream U-Net (`Ada-UNet`) encodes the noisy image and the observation conditions separately and uses feature-wise linear modulation (FiLM) to inject temporal-change information at multiple scales. Adaptive Multiscale Detail Refiner (`AdaMDR`) blocks in the decoder sharpen structural boundaries and recover fine textures. During inference, a Gaussian pyramid-guided sampler runs early denoising steps at lower resolutions and reserves full-resolution computation for final detail recovery. It transfers clean-image estimates between scales and reuses a single denoiser trained at full resolution.

## Citation

If you find this work helpful in your research, please consider citing our paper once it is published.

```bibtex
@article{gpstfdiff2026,
  title   = {{GPSTFDiff}: Gaussian Pyramid Guided Progressive Diffusion for Remote Sensing Spatiotemporal Fusion},
  author  = {Zhao, Jiazhen},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  note    = {Under review}
}
```
