import math
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn

ModelPrediction = namedtuple("ModelPrediction", ["pred_noise", "pred_x_start"])


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


_PYRDOWN_KERNEL_CACHE = {}


def pyrdown_nchw(x: torch.Tensor) -> torch.Tensor:
    _, c, _, _ = x.shape
    key = (x.device, x.dtype, c)
    kernel = _PYRDOWN_KERNEL_CACHE.get(key)
    if kernel is None:
        # The shared kernel can also be reused outside inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            k1d = (
                torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype)
                / 16.0
            )
            k2d = torch.outer(k1d, k1d)
            kernel = k2d.view(1, 1, 5, 5).repeat(c, 1, 1, 1)
        _PYRDOWN_KERNEL_CACHE[key] = kernel
    x_pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(x_pad, kernel, stride=2, groups=c)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class GaussianPyramidDiffusion(nn.Module):
    stage_model_names = {
        "S3": "model_s3",
        "S2": "model_s2",
        "S1": "model_s1",
    }

    def __init__(
        self,
        model=None,
        *,
        model_s3=None,
        model_s2=None,
        model_s1=None,
        num_train_timesteps=100,
        sampling_timesteps=100,
        mode="S1",
        tau_1=None,
        tau_2=None,
        ddim_sampling_eta=1.0,
        cache_condition=True,
    ):
        super().__init__()

        if sampling_timesteps > num_train_timesteps:
            raise ValueError(
                f"sampling_timesteps ({sampling_timesteps}) cannot exceed "
                f"num_train_timesteps ({num_train_timesteps})."
            )
        if model is None and (model_s3 is None or model_s2 is None or model_s1 is None):
            raise ValueError("Pass a shared model or all three stage models.")

        self._mode = self._validate_mode(mode)
        self.shared_model = model
        self.model_s3 = model_s3
        self.model_s2 = model_s2
        self.model_s1 = model_s1
        self.cache_condition = cache_condition

        self.tau_1 = 0.10 * sampling_timesteps if tau_1 is None else tau_1
        self.tau_2 = 0.15 * sampling_timesteps if tau_2 is None else tau_2
        self.ddim_sampling_eta = ddim_sampling_eta
        self.num_train_timesteps = num_train_timesteps
        self.sampling_timesteps = sampling_timesteps

        self._init_schedule()

    @classmethod
    def _validate_mode(cls, mode):
        if mode not in cls.stage_model_names:
            raise ValueError(
                f"Unknown pyramid stage {mode!r}; expected one of {sorted(cls.stage_model_names)}."
            )
        return mode

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        self._mode = self._validate_mode(value)

    @property
    def model(self):
        stage_model = getattr(self, self.stage_model_names[self._mode])
        return self.shared_model if stage_model is None else stage_model

    def named_denoisers(self):
        if self.shared_model is not None:
            yield "model", self.shared_model
        for attr_name in self.stage_model_names.values():
            stage_model = getattr(self, attr_name)
            if stage_model is not None:
                yield attr_name, stage_model

    def _init_schedule(self):
        betas = cosine_beta_schedule(self.num_train_timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

        self.register_buffer("alphas_cumprod", alphas_cumprod.to(torch.float32))
        self.register_buffer(
            "sqrt_recip_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod).to(torch.float32),
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod - 1.0).to(torch.float32),
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def model_predictions(
        self,
        noisy_fine_img_02,
        t,
        *,
        condition=None,
        encoded_condition=None,
        clip_x_start=False,
    ):
        if encoded_condition is not None:
            model_output = self.model(
                noisy_fine_img_02,
                t,
                encoded_condition=encoded_condition,
            )
        else:
            model_output = self.model(noisy_fine_img_02, t, condition)

        x_start = model_output.to(noisy_fine_img_02.dtype)
        if clip_x_start:
            x_start = x_start.clamp(-1.0, 1.0)
        pred_noise = self.predict_noise_from_start(noisy_fine_img_02, t, x_start)
        return ModelPrediction(pred_noise, x_start)

    def build_condition_pyramid(self, coarse_img_01, coarse_img_02, fine_img_01):
        cond_s1 = torch.cat([coarse_img_01, coarse_img_02, fine_img_01], dim=1)
        cond_s2 = pyrdown_nchw(cond_s1)
        cond_s3 = pyrdown_nchw(cond_s2)
        return {
            "S1": cond_s1,
            "S2": cond_s2,
            "S3": cond_s3,
        }

    @torch.inference_mode()
    def _sample_loop(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        clip_denoised=True,
    ):
        batch = noisy_fine_img_02.shape[0]
        device = self.alphas_cumprod.device
        total_timesteps = self.num_train_timesteps
        sampling_timesteps = self.sampling_timesteps
        eta = self.ddim_sampling_eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = zip(times[:-1], times[1:])

        switch_s2 = int(round(self.tau_2))
        switch_s1 = int(round(self.tau_1))

        # AMP is for the denoiser, not the Gaussian pyramid or diffusion state.
        with torch.amp.autocast(device.type, enabled=False):
            cond_pyramid = self.build_condition_pyramid(
                coarse_img_01, coarse_img_02, fine_img_01
            )

        i = sampling_timesteps
        cached_mode = None
        encoded_condition = None
        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            cur_cond = cond_pyramid[self._mode]
            if cached_mode != self._mode:
                # Retain only the current stage's features, never across input batches.
                encoded_condition = None
                cached_mode = self._mode
                model = self.model
                encode = getattr(model, "encode_condition", None)
                if self.cache_condition and not model.training and callable(encode):
                    encoded_condition = encode(cur_cond)

            pred_noise, x_start = self.model_predictions(
                noisy_fine_img_02,
                time_cond,
                condition=cur_cond,
                encoded_condition=encoded_condition,
                clip_x_start=clip_denoised,
            )

            if time_next < 0:
                noisy_fine_img_02 = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = (
                eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            )
            c = (1 - alpha_next - sigma**2).clamp(min=0.0).sqrt()

            # Complete the reverse update on the current grid, including at a switch.
            noise = torch.randn_like(noisy_fine_img_02)
            noisy_fine_img_02 = (
                x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
            )

            i -= 1
            if i == switch_s2 or i == switch_s1:
                # The grid changes at fixed time_next: estimate x0 from the boundary
                # state with the outgoing denoiser and its condition, not from time.
                boundary = self.model_predictions(
                    noisy_fine_img_02,
                    torch.full_like(time_cond, time_next),
                    condition=cur_cond,
                    encoded_condition=encoded_condition,
                    clip_x_start=clip_denoised,
                )
                x_start = F.interpolate(
                    boundary.pred_x_start,
                    scale_factor=2,
                    mode="bilinear",
                    align_corners=False,
                )
                noisy_fine_img_02 = alpha_next.sqrt() * x_start + (
                    1 - alpha_next
                ).sqrt() * torch.randn_like(x_start)
                self._mode = "S2" if i == switch_s2 else "S1"

        return noisy_fine_img_02

    @torch.inference_mode()
    def sample(self, coarse_img_01, coarse_img_02, fine_img_01):
        b, c, h, w = fine_img_01.shape
        noisy_fine_img_02 = torch.randn(b, c, h // 4, w // 4).to(fine_img_01.device)
        self._mode = "S3"
        return self._sample_loop(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
        )

