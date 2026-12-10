from __future__ import annotations

import math
from typing import Any

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover - compatibility for older installs
    import pytorch_lightning as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F


DEFAULT_LATENT_SAMPLING_SIGMA = 0.0125
DEFAULT_LATENT_VARIANCE_SCALE = 0.20
DEFAULT_LATENT_FLOW_ALPHA = 1.0


def l2_normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def sinusoidal_time_embedding(t: Tensor, dim: int = 128) -> Tensor:
    device = t.device
    half = dim // 2
    freqs = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), half, device=device))
    angles = 2 * math.pi * t * freqs
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class FiLMBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.to_gamma = nn.Linear(cond_dim, dim)
        self.to_beta = nn.Linear(cond_dim, dim)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.norm(x)
        h = h * (1 + self.to_gamma(cond)) + self.to_beta(cond)
        h = F.silu(self.fc1(h))
        return x + self.fc2(h)


class ClipLatentFlowNet(nn.Module):
    """Velocity field in CLIP latent space."""

    def __init__(
        self,
        dim: int = 1024,
        width: int = 1024,
        depth: int = 10,
        time_dim: int = 128,
        sigma_dim: int = 128,
    ):
        super().__init__()
        self.time_dim = int(time_dim)
        self.sigma_dim = int(sigma_dim)
        self.input_proj = nn.Linear(dim, width)
        self.time_proj = nn.Sequential(nn.Linear(time_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.cond_proj = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width))
        self.sigma_proj = nn.Sequential(
            nn.Linear(sigma_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList([FiLMBlock(width, width) for _ in range(depth)])
        self.output_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, x: Tensor, t: Tensor, cond: Tensor, sigma: Tensor) -> Tensor:
        time_emb = self.time_proj(sinusoidal_time_embedding(t, self.time_dim))
        cond_emb = self.cond_proj(cond)
        log_sigma = torch.log(sigma.clamp_min(1e-8))
        sigma_emb = self.sigma_proj(sinusoidal_time_embedding(log_sigma, self.sigma_dim))
        h = self.input_proj(x) + time_emb
        film = time_emb + cond_emb + sigma_emb
        for block in self.blocks:
            h = block(h, film)
        return self.output_proj(h)


class ClipLatentFlow(pl.LightningModule):
    """Flow matching from text CLIP latents to image/SVG CLIP latents.

    The source distribution is a text-centered Gaussian mixture: each text CLIP
    feature defines one Gaussian component. The target is the paired image CLIP
    feature used by the existing SVG generator.
    """

    def __init__(
        self,
        dim: int = 1024,
        width: int = 1024,
        depth: int = 10,
        t_eps: float = 0.02,
        sigma_txt: float = 0.02,
        sigma_img: float = 0.001,
        sigma_perturb_std: float = 0.0,
        flow_l2: float = 1e-6,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        warmup_steps: int = 0,
        clip_basis_sha256: str | None = None,
        clip_model_family: str | None = None,
        clip_open_clip_version: str | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.flow = ClipLatentFlowNet(dim=dim, width=width, depth=depth)

    def forward(self, x: Tensor, t: Tensor, sigma: Tensor) -> Tensor:
        return self.flow(x, t, cond=x, sigma=sigma)

    def _effective_sigma(self, batch_size: int, device: torch.device) -> Tensor:
        sigma = torch.full((batch_size, 1), float(self.hparams.sigma_txt), device=device)
        if self.training and float(self.hparams.sigma_perturb_std) > 0:
            sigma = sigma * torch.exp(
                torch.randn(batch_size, 1, device=device) * float(self.hparams.sigma_perturb_std)
            )
        return sigma

    def loss_components(self, image_clip: Tensor, text_clip: Tensor) -> dict[str, Tensor]:
        image_clip = l2_normalize(image_clip.float())
        text_clip = l2_normalize(text_clip.float())
        batch_size = image_clip.shape[0]
        sigma = self._effective_sigma(batch_size, image_clip.device)
        x0 = text_clip + sigma * torch.randn_like(text_clip)
        x1 = image_clip + float(self.hparams.sigma_img) * torch.randn_like(image_clip)
        t = torch.rand(batch_size, 1, device=image_clip.device).clamp(
            float(self.hparams.t_eps),
            1.0 - float(self.hparams.t_eps),
        )
        x_t = (1 - t) * x0 + t * x1
        target_v = x1 - x0
        pred_v = self.flow(x_t, t, cond=x_t, sigma=sigma)
        flow_mse = F.mse_loss(pred_v, target_v)
        flow_l2 = float(self.hparams.flow_l2) * pred_v.pow(2).mean()
        loss = flow_mse + flow_l2
        with torch.no_grad():
            shifted = l2_normalize(x_t + (1 - t) * pred_v)
            cosine_before = F.cosine_similarity(text_clip, image_clip, dim=-1).mean()
            cosine_after = F.cosine_similarity(shifted, image_clip, dim=-1).mean()
        return {
            "loss": loss,
            "flow_mse": flow_mse,
            "flow_l2": flow_l2,
            "cosine_text_image": cosine_before,
            "cosine_shifted_image": cosine_after,
        }

    @staticmethod
    def _batch_to_inputs(batch: Any) -> tuple[Tensor, Tensor]:
        if not isinstance(batch, dict):
            raise TypeError("ClipLatentFlow expects dict batches.")
        return batch["image_clip_feature"], batch["text_clip_feature"]

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        image_clip, text_clip = self._batch_to_inputs(batch)
        losses = self.loss_components(image_clip, text_clip)
        for name, value in losses.items():
            self.log(
                f"train/{name}",
                value,
                on_step=True,
                on_epoch=True,
                prog_bar=name == "loss",
                sync_dist=True,
            )
        return losses["loss"]

    def validation_step(self, batch: Any, batch_idx: int) -> Tensor:
        image_clip, text_clip = self._batch_to_inputs(batch)
        losses = self.loss_components(image_clip, text_clip)
        for name, value in losses.items():
            self.log(
                f"val/{name}",
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=name == "loss",
                sync_dist=True,
            )
        return losses["loss"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.hparams.lr),
            weight_decay=float(self.hparams.weight_decay),
        )
        warmup_steps = int(self.hparams.warmup_steps)
        if warmup_steps <= 0:
            return optimizer

        def schedule(step: int) -> float:
            return min(1.0, float(step + 1) / float(warmup_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    @torch.no_grad()
    def shift(
        self,
        text_clip: Tensor,
        *,
        steps: int = 30,
        variance_scale: float = DEFAULT_LATENT_VARIANCE_SCALE,
        flow_alpha: float = DEFAULT_LATENT_FLOW_ALPHA,
        sigma_txt_override: float | None = DEFAULT_LATENT_SAMPLING_SIGMA,
    ) -> Tensor:
        text_clip = l2_normalize(text_clip.float().to(self.device))
        batch_size = text_clip.shape[0]
        sigma_value = float(self.hparams.sigma_txt if sigma_txt_override is None else sigma_txt_override)
        sigma = torch.full((batch_size, 1), sigma_value, device=text_clip.device)
        x0 = text_clip + sigma * torch.randn_like(text_clip) * float(variance_scale)
        if flow_alpha <= 0:
            return l2_normalize(x0)
        x1 = self._ode_solve_euler(x0, sigma=sigma, steps=steps)
        if flow_alpha < 1:
            x1 = (1 - flow_alpha) * x0 + flow_alpha * x1
        return l2_normalize(x1)

    @torch.no_grad()
    def _ode_solve_euler(self, x0: Tensor, *, sigma: Tensor, steps: int) -> Tensor:
        x = x0
        t = torch.zeros(x0.shape[0], 1, device=x0.device)
        dt = 1.0 / int(steps)
        for _ in range(int(steps)):
            velocity = self.flow(
                x,
                t.clamp(float(self.hparams.t_eps), 1.0 - float(self.hparams.t_eps)),
                cond=x,
                sigma=sigma,
            )
            x = x + dt * velocity
            t = (t + dt).clamp(0, 1)
        return x
