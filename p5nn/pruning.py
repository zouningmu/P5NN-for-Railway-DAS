from dataclasses import dataclass
from math import tau

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .config import BackboneConfig, PowerConfig
from .optics import OpticalCNN


@dataclass(frozen=True)
class Profiles:
    ratios: tuple[float, ...]
    masks: torch.Tensor
    total_watts: torch.Tensor


def loader(dataset: Dataset, batch_size: int, seed: int | None = None) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None, generator=generator)


def _rank_mask(score: torch.Tensor, candidates: torch.Tensor, count: int) -> torch.Tensor:
    active = candidates.flatten().nonzero().flatten()
    order = score.flatten()[active].argsort(descending=True, stable=True)
    result = torch.zeros_like(candidates).flatten()
    result[active[order[:count]]] = True
    return result.view_as(candidates)


@torch.no_grad()
def predict_fixed(model: OpticalCNN, data: DataLoader, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device = model.phases.device
    predictions, targets = [], []
    for x, y in data:
        predictions.append(model(x.to(device), mask).argmax(1).cpu())
        targets.append(y.cpu())
    return torch.cat(predictions), torch.cat(targets)


@torch.no_grad()
def recalibrate_bn(model: OpticalCNN, data: DataLoader, mask: torch.Tensor) -> None:
    model.eval()
    phases = torch.where(mask, model.phases, model.reference)
    for stage, norm in enumerate((model.bn1, model.bn2), start=1):
        total = torch.zeros_like(norm.running_mean, dtype=torch.float64)
        squared = torch.zeros_like(total)
        count = 0
        for x, _ in data:
            detected = model.optical_first(x.to(phases.device), phases)
            if stage == 2:
                detected = model.optical_second(model.normalize_first(detected), phases)
            detected = detected.double()
            total += detected.sum(dim=(0, 2, 3))
            squared += detected.square().sum(dim=(0, 2, 3))
            count += detected.numel() // detected.shape[1]
        mean = total / count
        norm.running_mean.copy_(mean)
        norm.running_var.copy_((squared / count - mean.square()).clamp_min(0))


def _post_scores(model: OpticalCNN, data: DataLoader, base: torch.Tensor, smoothing: float) -> torch.Tensor:
    model.eval()
    phases = model.phases.detach()
    displacement = (phases - model.reference + tau / 2).remainder(tau) - tau / 2

    def loss_one(phases: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = torch.func.functional_call(model, {"phases": phases}, (x.unsqueeze(0), base))
        return F.cross_entropy(logits, y.unsqueeze(0), label_smoothing=smoothing)

    per_waveform_grad = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0))
    scores = torch.zeros_like(phases)
    count = 0
    with torch.no_grad():
        for x, y in data:
            gradients = per_waveform_grad(phases, x.to(phases.device), y.to(phases.device))
            scores += (gradients * displacement).abs().sum(dim=0)
            count += len(y)
    return scores / count


@torch.no_grad()
def heater_watts_per_cycle(
    phases: torch.Tensor, heater_resistance_ohms, cfg: PowerConfig
) -> torch.Tensor:
    resistance = torch.as_tensor(heater_resistance_ohms, device=phases.device)
    if resistance.is_complex() or resistance.dtype == torch.bool:
        raise ValueError("Heater resistance must contain real numeric values in ohms")
    resistance = resistance.to(dtype=torch.float64)
    if resistance.ndim == 1 and resistance.numel() == phases.shape[1:].numel():
        resistance = resistance.reshape(phases.shape[1:])
    if resistance.ndim == 1 and resistance.numel() == phases.numel():
        resistance = resistance.reshape(phases.shape)
    if resistance.ndim and resistance.shape not in (phases.shape[1:], phases.shape):
        raise ValueError(
            f"Expected scalar resistance, one value per chip heater {tuple(phases.shape[1:])}, "
            f"or one value per logical phase {tuple(phases.shape)}"
        )
    if not torch.isfinite(resistance).all() or not (resistance > 0).all():
        raise ValueError("Heater resistance must be finite and positive")
    return resistance * cfg.full_cycle_current_amps() ** 2


@torch.no_grad()
def model_power_watts(
    model: OpticalCNN, masks: torch.Tensor, watts_per_cycle: torch.Tensor
) -> torch.Tensor:
    cycle_fraction = (model.phases - model.reference).remainder(tau) / tau
    power = cycle_fraction.double() * watts_per_cycle
    return torch.where(masks, power, 0.0).sum(dim=(1, 2, 3))


def train_backbone(
    model: OpticalCNN,
    train: Dataset,
    calibration: Dataset,
    cfg: BackboneConfig,
    *,
    track: str,
    watts_per_cycle: torch.Tensor,
    progress=print,
) -> Profiles:
    ratios = tuple(cfg.pruning_ratios)
    if not ratios or tuple(sorted(set(ratios))) != ratios or not 0 <= ratios[0] <= ratios[-1] <= 1:
        raise ValueError("Pruning ratios must be unique, increasing, and in [0, 1]")
    if cfg.warmup_epochs < 1 or cfg.masked_epochs < 1 or min(cfg.batch_size, cfg.score_batch_size) < 1:
        raise ValueError("Training epoch counts and batch sizes must be positive")
    device = model.phases.device
    train_batches = loader(train, cfg.batch_size, cfg.seed)
    cal_batches = loader(calibration, cfg.batch_size)
    phase_lr = {"up": cfg.up_phase_lr, "down": cfg.down_phase_lr}[track]
    electronic = list(model.bn1.parameters()) + list(model.bn2.parameters()) + list(model.readout.parameters())
    optimizer = torch.optim.Adam(
        [{"params": [model.phases], "lr": phase_lr}, {"params": electronic, "lr": cfg.electronic_lr}],
        weight_decay=cfg.weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    all_active = torch.ones_like(model.phases, dtype=torch.bool)
    sensitivity = torch.zeros_like(model.phases)
    counts = [round((1 - ratio) * model.phases.numel()) for ratio in ratios]

    def epoch(mask: torch.Tensor, warmup: bool) -> None:
        model.train()
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            if cfg.input_noise_std:
                x = (x + cfg.input_noise_std * torch.randn_like(x)).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, mask), y)
            if not warmup:
                delta = torch.where(mask, model.phases - model.reference, 0.0)
                loss = loss + cfg.phase_penalty * delta.square().mean()
            loss.backward()
            if warmup:
                sensitivity.add_(model.phases.grad.detach().abs())
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
            with torch.no_grad():
                model.phases.copy_(torch.where(mask, model.phases, model.reference))

    for index in range(cfg.warmup_epochs):
        epoch(all_active, warmup=True)
        progress(f"Warm-up {index + 1}/{cfg.warmup_epochs}")

    base = _rank_mask(sensitivity, all_active, counts[0])
    with torch.no_grad():
        model.phases.copy_(torch.where(base, model.phases, model.reference))
    best, best_correct = None, -1
    for index in range(cfg.masked_epochs):
        epoch(base, warmup=False)
        predictions, labels = predict_fixed(model, cal_batches, base)
        correct = int((predictions == labels).sum())
        if correct > best_correct:
            best_correct = correct
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        progress(f"Masked {index + 1}/{cfg.masked_epochs}  calibration={correct / len(labels):.4f}")

    model.load_state_dict(best)
    recalibrate_bn(model, cal_batches, base)
    model.requires_grad_(False)
    masks = [base]
    if len(counts) > 1:
        scores = _post_scores(model, loader(train, cfg.score_batch_size), base, cfg.label_smoothing)
        masks.extend(_rank_mask(scores, base, count) for count in counts[1:])
    masks = torch.stack(masks)
    return Profiles(ratios, masks, model_power_watts(model, masks, watts_per_cycle))
