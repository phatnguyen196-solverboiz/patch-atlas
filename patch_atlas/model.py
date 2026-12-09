"""Asymmetric MAE whose encoder receives only visible image patches."""

import torch
from torch import nn

from .data import SIDE


PATCH = 6
GRID = SIDE // PATCH
TOKENS = GRID * GRID


def patchify(images: torch.Tensor) -> torch.Tensor:
    return images.reshape(-1, GRID, PATCH, GRID, PATCH).permute(0, 1, 3, 2, 4).reshape(-1, TOKENS, PATCH * PATCH)


def unpatchify(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.reshape(-1, GRID, GRID, PATCH, PATCH).permute(0, 1, 3, 2, 4).reshape(-1, SIDE, SIDE)


def mask_positions(count: int, keep: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    if not 1 <= keep < TOKENS:
        raise ValueError(f"Visible patch count must be between 1 and {TOKENS - 1}.")
    order = torch.rand(count, TOKENS, generator=rng).argsort(dim=1)
    return order[:, :keep], order[:, keep:]


def gather(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return sequence.gather(1, indices[:, :, None].expand(-1, -1, sequence.size(2)))


def transformer(width: int, depth: int) -> nn.TransformerEncoder:
    block = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(block, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)


class MaskedAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(PATCH * PATCH, 40)
        self.position = nn.Parameter(torch.randn(1, TOKENS, 40) * .025)
        self.encoder = transformer(40, 2)
        self.project = nn.Linear(40, 32)
        self.decoder_position = nn.Parameter(torch.randn(1, TOKENS, 32) * .025)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 32) * .025)
        self.decoder = transformer(32, 1)
        self.prediction = nn.Linear(32, PATCH * PATCH)

    def encode(self, patches: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
        if visible is None:
            return self.encoder(self.patch_embed(patches) + self.position)
        selected_patches = gather(patches, visible)
        selected_positions = gather(self.position.expand(len(patches), -1, -1), visible)
        return self.encoder(self.patch_embed(selected_patches) + selected_positions)

    def forward(self, patches: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        latent = self.project(self.encode(patches, visible))
        initial = self.mask_token.expand(len(patches), TOKENS, -1)
        decoder_input = initial.scatter(1, visible[:, :, None].expand_as(latent), latent)
        return self.prediction(self.decoder(decoder_input + self.decoder_position))

    def representation(self, patches: torch.Tensor, readout: str) -> torch.Tensor:
        tokens = self.encode(patches)
        return tokens.flatten(1) if readout == "spatial" else tokens.mean(dim=1)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return (gather(prediction, hidden) - gather(target, hidden)).square().mean()
