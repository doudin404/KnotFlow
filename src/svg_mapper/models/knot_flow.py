"""The 13-channel, RoPE-conditioned knot flow used for SVG generation."""

from __future__ import annotations

import math

import lightning.pytorch as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))

    def forward(self, t: Tensor) -> Tensor:
        half = self.width // 2
        freqs = torch.exp(
            -math.log(10_000) * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        phase = t[:, None] * freqs
        return self.net(F.pad(torch.cat((phase.sin(), phase.cos()), dim=-1), (0, self.width % 2)))


def rotate(x: Tensor, phase: Tensor) -> Tensor:
    d = phase.shape[-1] * 2
    even, odd = x[..., :d:2], x[..., 1:d:2]
    c, s = phase.cos(), phase.sin()
    rotated = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(-2)
    return rotated if d == x.shape[-1] else torch.cat((rotated, x[..., d:]), dim=-1)


class AdaLNBlock(nn.Module):
    def __init__(self, width: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, width)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: Tensor, cond: Tensor, phase: Tensor) -> Tensor:
        a_shift, a_scale, a_gate, m_shift, m_scale, m_gate = self.modulation(cond)[:, None].chunk(6, -1)
        h = self.norm1(x) * (1.0 + a_scale) + a_shift
        batch, length, width = h.shape
        heads = self.attn.num_heads
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = (p.reshape(batch, length, heads, -1).transpose(1, 2) for p in qkv.chunk(3, -1))
        h = F.scaled_dot_product_attention(rotate(q, phase), rotate(k, phase), v)
        h = self.attn.out_proj(h.transpose(1, 2).contiguous().view(batch, length, width))
        if x.dtype == torch.float32:
            h, a_gate, m_gate = h.float(), a_gate.float(), m_gate.float()
        x = x + (1.0 + a_gate) * h
        h = self.mlp(self.norm2(x) * (1.0 + m_scale) + m_shift)
        return x + (1.0 + m_gate) * h.to(x.dtype)


def geometry_losses(pred: Tensor, target: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
    chamfer, moment = [], []
    with torch.autocast(device_type=pred.device.type, enabled=False):
        for a, b, mask in zip(pred, target, active, strict=True):
            a, b = a[mask, :2].float(), b[mask, :2].float()
            if a.shape[0] == 0:
                continue
            d = torch.cdist(a, b).square()
            chamfer.append(0.5 * (d.amin(0).mean() + d.amin(1).mean()))
            ma, mb = a.mean(0), b.mean(0)
            ac, bc = a - ma, b - mb
            cov = (ac.T @ ac) / len(a) - (bc.T @ bc) / len(b)
            moment.append((ma - mb).square().mean() + cov.square().mean())
    if not chamfer:
        return pred.new_zeros(()), pred.new_zeros(())
    return torch.stack(chamfer).mean(), torch.stack(moment).mean()


class KnotFlow(pl.LightningModule):
    def __init__(
        self,
        max_segments: int = 256,
        d_model: int = 512,
        num_layers: int = 18,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        condition_dim: int = 1024,
        rope_base: float = 10_000.0,
        rope_dim: int | None = None,
        flag_value: float = 0.1,
        flow_prior_channel_mean: list[float] | None = None,
        flow_prior_channel_std: list[float] | None = None,
        clean_chamfer_weight: float = 0.2,
        clean_moment_weight: float = 0.08,
        clip_noise_std: float = 0.02,
        clip_noise_probability: float = 0.5,
        clip_feature_dropout: float = 0.0,
        clip_feature_dropout_probability: float = 1.0,
        lr: float = 1.5e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
    ):
        super().__init__()
        self.save_hyperparameters()
        head_dim = d_model // num_heads
        rotary_dim = min(rope_dim or head_dim, head_dim)
        rotary_dim -= rotary_dim % 2
        if d_model % num_heads or rotary_dim < 2:
            raise ValueError("RoPE requires evenly divided attention heads with at least two channels.")
        freqs = rope_base ** (-torch.arange(0, rotary_dim, 2).float() / rotary_dim)
        self.register_buffer("phase", torch.arange(max_segments).float()[:, None] * freqs, persistent=False)
        if (flow_prior_channel_mean is None) != (flow_prior_channel_std is None):
            raise ValueError("Specify both prior mean and scale, or neither.")
        mean = torch.tensor(flow_prior_channel_mean if flow_prior_channel_mean is not None else [0.] * 13)
        std = torch.tensor(flow_prior_channel_std if flow_prior_channel_std is not None else [1.] * 13)
        if mean.shape != (13,) or std.shape != (13,) or not bool(torch.isfinite(std).all() & (std > 0).all()):
            raise ValueError("Expected 13 finite prior means and positive scales.")
        if not bool(torch.isfinite(mean).all()):
            raise ValueError("Expected finite prior means.")
        self.register_buffer("prior_mean", mean, persistent=False)
        self.register_buffer("prior_std", std, persistent=False)
        self.register_buffer("loss_weight", torch.tensor([2.] * 2 + [1.] * 4 + [0.5] * 3 + [0.3] * 4), persistent=False)
        self.input_proj = nn.Linear(13, d_model)
        self.time_embed = TimestepEmbedding(d_model)
        self.condition_proj = nn.Linear(condition_dim, d_model, bias=False)
        self.blocks = nn.ModuleList(AdaLNBlock(d_model, num_heads, mlp_ratio) for _ in range(num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, 13)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: Tensor, t: Tensor, condition: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != 13 or x.shape[1] > self.hparams.max_segments:
            raise ValueError("Expected [batch, knots, 13] within the model's knot capacity.")
        if condition.shape != (x.shape[0], self.hparams.condition_dim):
            raise ValueError("CLIP image conditions must have shape [batch, condition_dim].")
        h = self.input_proj(x)
        phase = self.phase[:x.shape[1]].to(h.dtype)
        embedding = self.time_embed(t.to(x)) + self.condition_proj(condition.to(x))
        for block in self.blocks:
            h = block(h, embedding, phase)
        return self.output_proj(self.norm(h))

    def encode_target(self, rows: Tensor) -> Tensor:
        x = rows.float().clone()
        x[..., 6:9] = torch.where(x[..., 6:9] > 0.5, self.hparams.flag_value, -self.hparams.flag_value)
        return x

    @staticmethod
    def decode_sample(x: Tensor) -> Tensor:
        return torch.cat((x[..., :6].clamp(-1, 1), (x[..., 6:9] > 0).to(x.dtype), x[..., 9:].clamp(0, 1)), -1)

    def draw_noise(self, shape: tuple[int, ...]) -> Tensor:
        return torch.randn(shape, device=self.device) * self.prior_std + self.prior_mean

    @torch.no_grad()
    def sample(self, condition: Tensor, steps: int = 60) -> Tensor:
        if steps < 1:
            raise ValueError("The number of Euler steps must be positive.")
        n = condition.shape[0]
        x = self.draw_noise((n, self.hparams.max_segments, 13))
        dt = 1.0 / steps
        for i in range(steps):
            t = x.new_full((n,), i / steps)
            x = x + dt * self(x, t, condition)
        return self.decode_sample(x)

    def loss(self, rows: Tensor, condition: Tensor) -> Tensor:
        x1 = self.encode_target(rows)
        x0 = self.draw_noise(x1.shape)
        v = x1 - x0
        t = torch.rand(len(x1), device=self.device)
        x = x0 + t[:, None, None] * v
        velocity = self(x, t, condition)
        loss = ((velocity.float() - v).square() * self.loss_weight).sum(-1).mean() / self.loss_weight.sum()
        if self.hparams.clean_chamfer_weight or self.hparams.clean_moment_weight:
            clean = x + (1 - t[:, None, None]) * velocity
            ch, mo = geometry_losses(clean, x1, rows[..., 6] > 0.5)
            loss = loss + self.hparams.clean_chamfer_weight * ch + self.hparams.clean_moment_weight * mo
        return loss

    def _step(self, batch, stage: str) -> Tensor:
        condition = batch["clip_feature"].float()
        if stage == "train":
            gate = torch.rand(len(condition), 1, device=self.device)
            perturbed = F.normalize(condition + self.hparams.clip_noise_std * torch.randn_like(condition), dim=-1)
            condition = torch.where(gate < self.hparams.clip_noise_probability, perturbed, condition)
            if self.hparams.clip_feature_dropout:
                drop = torch.rand_like(condition) < self.hparams.clip_feature_dropout
                apply = torch.rand(len(condition), 1, device=self.device) < self.hparams.clip_feature_dropout_probability
                condition = torch.where(apply, F.normalize(condition.masked_fill(drop, 0), dim=-1), condition)
        loss = self.loss(batch["segments"], condition)
        self.log(stage + "/loss", loss, on_step=stage == "train", on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        if self.hparams.warmup_steps <= 0:
            return optimizer
        warmup = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min((step + 1) / self.hparams.warmup_steps, 1.0)
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": warmup, "interval": "step"}}
