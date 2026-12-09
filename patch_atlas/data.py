"""Procedurally render several textures for the same held-out geometry."""

from dataclasses import dataclass

import torch


SIDE = 24
SHAPES = ("Ring", "Diamond", "Cross", "Twin bars")
TEXTURES = ("Horizontal bands", "Vertical bands", "Diagonal bands", "Checkerboard")


@dataclass(frozen=True)
class Geometry:
    labels: torch.Tensor
    foreground: torch.Tensor
    brightness: torch.Tensor


def geometry(labels: torch.Tensor, rng: torch.Generator) -> Geometry:
    count = len(labels)
    jitter = torch.rand(count, 5, generator=rng)[:, :, None, None]
    axis = torch.arange(SIDE, dtype=torch.float32) - (SIDE - 1) / 2
    x = axis[None, None, :] + 4 * (jitter[:, 0] - 0.5)
    y = axis[None, :, None] + 4 * (jitter[:, 1] - 0.5)
    angle = 0.6 * (jitter[:, 2] - 0.5)
    radius = 5 + jitter[:, 3] * 2.2
    u = x * angle.cos() + y * angle.sin()
    v = -x * angle.sin() + y * angle.cos()
    distance = (u.square() + v.square()).sqrt()
    ring = (distance <= radius) & (distance >= 0.61 * radius)
    diamond = u.abs() + v.abs() <= 1.22 * radius
    cross = ((u.abs() <= 1.7) & (v.abs() <= radius)) | ((v.abs() <= 1.7) & (u.abs() <= radius))
    bars = ((u.abs() - 0.55 * radius).abs() <= 1.3) & (v.abs() <= radius)
    masks = torch.stack((ring, diamond, cross, bars), dim=1)
    return Geometry(labels, masks[torch.arange(count), labels], 0.58 + jitter[:, 4] * 0.19)


def background_field(count: int, rng: torch.Generator) -> torch.Tensor:
    """Make nuisance fields shared across the test-time interventions."""
    phase = 6.283 * torch.rand(count, 1, 1, generator=rng)
    scale = 0.77 + 0.40 * torch.rand(count, 1, 1, generator=rng)
    pattern = torch.arange(SIDE, dtype=torch.float32) * scale[:, 0]
    x = pattern[:, None, :].expand(-1, SIDE, -1)
    y = pattern[:, :, None].expand(-1, -1, SIDE)
    stripes = torch.stack(((y + phase).sin(), (x + phase).sin(), (0.75 * (x + y) + phase).sin(),
                           (x + phase).sin() * (y - phase).sin()), dim=1)
    noise = 0.028 * torch.randn(count, 1, SIDE, SIDE, generator=rng)
    return (0.24 + 0.19 * stripes + noise).clamp(0, 1)


def render(sample: Geometry, styles: torch.Tensor, fields: torch.Tensor) -> torch.Tensor:
    background = fields[torch.arange(len(styles)), styles]
    return torch.where(sample.foreground, sample.brightness, background)


def pretrain_batch(count: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    sample = geometry(torch.randint(len(SHAPES), (count,), generator=rng), rng)
    style_a = torch.randint(len(TEXTURES), (count,), generator=rng)
    style_b = torch.randint(len(TEXTURES), (count,), generator=rng)
    return render(sample, style_a, background_field(count, rng)), render(sample, style_b, background_field(count, rng))


def all_views(per_shape: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(len(SHAPES)).repeat_interleave(per_shape)
    sample = geometry(labels, rng)
    fields = background_field(len(labels), rng)
    views = [render(sample, torch.full_like(labels, style), fields) for style in range(len(TEXTURES))]
    return torch.stack(views, dim=1), labels
