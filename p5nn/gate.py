from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import TensorDataset

from .config import GateConfig
from .data import stratified_indices
from .optics import OpticalCNN
from .pruning import Profiles, loader, predict_fixed


class TemporalGate(nn.Module):
    def __init__(self, routes: int, cfg: GateConfig = GateConfig()):
        super().__init__()
        channels = 5
        layers = []
        for width, kernel, stride, padding in cfg.blocks:
            layers.extend(
                (nn.Conv1d(channels, width, kernel, stride, padding), nn.BatchNorm1d(width), nn.ReLU())
            )
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.readout = nn.Linear(channels, routes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encoder(x).mean(dim=-1))


@dataclass(frozen=True)
class FittedGate:
    model: TemporalGate
    beta: float
    epoch: int
    tuning_eta: float
    tuning_accuracy: float
    tuning_total_watts: float


def eta(accuracy, total_watts, fully_pruned_accuracy: float, unpruned_total_watts: float):
    return (
        accuracy
        * (accuracy - fully_pruned_accuracy)
        / (1 - fully_pruned_accuracy)
        * (1 - total_watts / unpruned_total_watts)
    )


def relative_power(watts: torch.Tensor) -> torch.Tensor:
    peak = watts.max()
    return watts / torch.where(peak > 0, peak, 1)


def fit_gates(
    backbone: OpticalCNN,
    calibration: TensorDataset,
    profiles: Profiles,
    cfg: GateConfig,
    *,
    power_references: tuple[float, float],
    progress=print,
) -> list[FittedGate]:
    if len(cfg.initialization_seeds) != len(cfg.split_seeds) or not cfg.split_seeds:
        raise ValueError("Provide one initialization seed and one split seed per gate repeat")
    if min(cfg.epochs, cfg.beta_steps, cfg.batch_size) < 1 or cfg.beta_min > cfg.beta_max:
        raise ValueError("Invalid gate epoch count, batch size or beta grid")
    if not 0 <= power_references[0] < 1 or power_references[1] <= 0:
        raise ValueError("Invalid accuracy or power reference for eta")

    device = backbone.phases.device
    cal_batches = loader(calibration, cfg.batch_size)
    predictions = torch.stack([predict_fixed(backbone, cal_batches, mask)[0] for mask in profiles.masks], dim=1)
    waves, classes = calibration.tensors
    classes = classes.cpu()
    correct = predictions.eq(classes[:, None])
    watts = profiles.total_watts.detach().cpu().double()
    targets = torch.where(correct, watts[None, :], torch.inf).argmin(dim=1)
    betas = torch.linspace(cfg.beta_min, cfg.beta_max, cfg.beta_steps, dtype=torch.float64)
    adjustments = betas[:, None, None] * relative_power(watts)[None, None, :]
    results = []

    for repeat, (init_seed, split_seed) in enumerate(zip(cfg.initialization_seeds, cfg.split_seeds), start=1):
        fit_idx, tune_idx = stratified_indices(classes.numpy(), cfg.fit_fraction, split_seed)
        if not len(fit_idx) or not len(tune_idx):
            raise ValueError("Gate fitting and tuning both require calibration samples")
        fit_batches = loader(TensorDataset(waves[fit_idx], targets[fit_idx]), cfg.batch_size, init_seed)
        tune_waves = waves[tune_idx]
        tune_correct = correct[tune_idx]
        torch.manual_seed(init_seed)
        gate = TemporalGate(len(profiles.ratios), cfg).to(device)
        optimizer = torch.optim.Adam(gate.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        best_key, best_state = None, None
        for epoch in range(1, cfg.epochs + 1):
            gate.train()
            for x, y in fit_batches:
                optimizer.zero_grad(set_to_none=True)
                loss_fn(gate(x.to(device)), y.to(device)).backward()
                nn.utils.clip_grad_norm_(gate.parameters(), cfg.gradient_clip)
                optimizer.step()
            gate.eval()
            with torch.no_grad():
                probabilities = torch.cat([
                    gate(x.to(device)).softmax(dim=1).cpu() for x in tune_waves.split(cfg.batch_size)
                ])
                routes = (probabilities.unsqueeze(0) - adjustments).argmax(dim=-1)
                accuracy = tune_correct.unsqueeze(0).expand(len(betas), -1, -1)
                accuracy = accuracy.gather(dim=2, index=routes.unsqueeze(2)).squeeze(2).double().mean(dim=1)
                power = watts[routes].mean(dim=1)
                score = eta(accuracy, power, *power_references)
                keys = list(zip(score.tolist(), accuracy.tolist(), (-power).tolist()))
                index = max(range(len(keys)), key=keys.__getitem__)
                if best_key is None or keys[index] > best_key:
                    best_key = keys[index]
                    best_epoch, best_beta = epoch, float(betas[index])
                    best_state = {key: param.detach().cpu().clone() for key, param in gate.state_dict().items()}
        gate.load_state_dict(best_state)
        gate.eval().requires_grad_(False)
        results.append(FittedGate(gate, best_beta, best_epoch, best_key[0], best_key[1], -best_key[2]))
        progress(f"Gate {repeat}/{len(cfg.split_seeds)}  epoch={best_epoch}  beta={best_beta:.3f}  eta={best_key[0]:.4f}")
    return results


@torch.inference_mode()
def predict_adaptive(
    backbone: OpticalCNN, gate: FittedGate, profiles: Profiles, waveforms: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    gate.model.eval()
    x = waveforms.to(backbone.phases.device)
    power = relative_power(profiles.total_watts.double())
    routes = (gate.model(x).softmax(dim=1) - gate.beta * power).argmax(dim=1)
    prediction = torch.empty_like(routes)
    for profile, mask in enumerate(profiles.masks):
        members = torch.where(routes == profile)[0]
        if members.numel():
            prediction[members] = backbone(x[members], mask).argmax(dim=1)
    return prediction, routes
