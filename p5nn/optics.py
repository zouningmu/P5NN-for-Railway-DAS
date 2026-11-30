import json
from math import prod
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import OpticalConfig
from .data import CLASSES


PORTS = 8
MZIS = 28


def load_reference(path: str | Path) -> torch.Tensor:
    path = Path(path)
    if path.suffix.lower() == ".json":
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        return torch.tensor(np.stack((values["theta0"], values["phi0"]), axis=-1), dtype=torch.float32)
    with np.load(path, allow_pickle=False) as values:
        return torch.tensor(np.stack((values["theta0"], values["phi0"]), axis=-1), dtype=torch.float32)


def mzm_fields(patches: torch.Tensor) -> torch.Tensor:
    a = patches.clamp(0, 1)
    square = a.square()
    interior = square < 1
    radicand = torch.where(interior, 1 - square, 1.0)
    imaginary = (a * radicand.sqrt()).masked_fill(~interior, 0)
    return torch.complex(square, imaginary)


def clements_transfer(phases: torch.Tensor) -> torch.Tensor:
    theta, phi = phases.unbind(-1)
    half_theta = theta / 2
    factor = 1j * torch.exp(1j * half_theta)
    upper = factor * torch.exp(1j * phi)
    sin_half, cos_half = half_theta.sin(), half_theta.cos()
    blocks = torch.stack(
        (upper * sin_half, upper * cos_half, factor * cos_half, -factor * sin_half), dim=-1
    ).reshape(-1, MZIS, 2, 2)

    n_meshes = phases.shape[0]
    matrix = torch.eye(PORTS, dtype=blocks.dtype, device=phases.device).expand(n_meshes, -1, -1)
    offset = 0
    for start, count in [(0, 4), (1, 3)] * 4:
        stop = start + 2 * count
        rows = matrix[:, start:stop].reshape(n_meshes, count, 2, PORTS)
        mixed = (blocks[:, offset : offset + count] @ rows).reshape(n_meshes, 2 * count, PORTS)
        matrix = torch.cat((matrix[:, :start], mixed, matrix[:, stop:]), dim=1)
        offset += count
    return matrix


class OpticalCNN(nn.Module):

    def __init__(self, cfg: OpticalConfig = OpticalConfig(), reference: torch.Tensor | None = None):
        super().__init__()
        if (
            len(cfg.patch_size) != 2
            or min(cfg.patch_size) < 1
            or prod(cfg.patch_size) != PORTS
            or min(cfg.patch_stride, cfg.pool_kernel, cfg.pool_stride, cfg.layer1_meshes) < 1
            or len(cfg.readout_pool) != 2
            or min(cfg.readout_pool) < 1
            or cfg.feature_floor <= 0
        ):
            raise ValueError("Invalid optical dimensions or feature normalization floor")
        self.cfg = cfg
        channels = cfg.layer1_meshes * PORTS
        shape = (cfg.layer1_meshes + channels, MZIS, 2)
        if reference is None:
            rng = torch.Generator().manual_seed(cfg.phase_reference_seed)
            reference = torch.empty(shape).uniform_(
                -cfg.phase_reference_half_range, cfg.phase_reference_half_range, generator=rng
            )
        reference = torch.as_tensor(reference, dtype=torch.float32).detach().clone()
        if tuple(reference.shape) != shape or not torch.isfinite(reference).all():
            raise ValueError(f"Expected finite reference phases with shape {shape}")
        self.register_buffer("reference", reference)
        self.phases = nn.Parameter(reference.clone())
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(PORTS)
        self.readout = nn.Linear(PORTS * prod(cfg.readout_pool), len(CLASSES))

    def _patch_fields(self, maps: torch.Tensor) -> torch.Tensor:
        height, width = self.cfg.patch_size
        stride = self.cfg.patch_stride
        patches = maps.unfold(2, height, stride).unfold(3, width, stride).flatten(-2)
        return mzm_fields(patches)

    def optical_first(self, waveforms: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        time_space = waveforms.transpose(1, 2).unsqueeze(1)
        fields = self._patch_fields(time_space)[:, 0]
        transfer = clements_transfer(phases[: self.cfg.layer1_meshes])
        detected = torch.einsum("mij,bhwj->bmihw", transfer, fields)
        return (detected.real.square() + detected.imag.square()).flatten(1, 2)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(F.relu(x), self.cfg.pool_kernel, self.cfg.pool_stride)

    def normalize_first(self, detected: torch.Tensor) -> torch.Tensor:
        features = self._pool(self.bn1(detected))
        return features / features.amax(dim=(-1, -2), keepdim=True).clamp_min(self.cfg.feature_floor)

    def optical_second(self, features: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        fields = self._patch_fields(features)
        transfer = clements_transfer(phases[self.cfg.layer1_meshes :])
        detected = torch.einsum("cij,bchwj->bcihw", transfer, fields)
        return (detected.real.square() + detected.imag.square()).sum(dim=1)

    def forward(self, waveforms: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        phases = self.phases if mask is None else torch.where(mask, self.phases, self.reference)
        first = self.normalize_first(self.optical_first(waveforms, phases))
        second = self._pool(self.bn2(self.optical_second(first, phases)))
        features = F.adaptive_max_pool2d(second, self.cfg.readout_pool)
        return self.readout(features.flatten(1))
