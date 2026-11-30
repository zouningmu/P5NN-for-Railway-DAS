from dataclasses import dataclass, field, replace
import json
from math import isfinite, pi, sqrt
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    train_fraction: float = 0.70
    calibration_fraction_of_holdout: float = 0.50
    split_seed: int = 0
    calibration_seed: int = 41
    raw_time_points: int = 3001
    time_points: int = 751
    percentile_low: float = 5.0
    percentile_high: float = 95.0


@dataclass(frozen=True)
class OpticalConfig:
    layer1_meshes: int = 4
    patch_size: tuple[int, int] = (4, 2)
    patch_stride: int = 1
    pool_kernel: int = 2
    pool_stride: int = 1
    readout_pool: tuple[int, int] = (128, 1)
    feature_floor: float = 1e-8
    phase_reference_seed: int = 0
    phase_reference_half_range: float = pi


@dataclass(frozen=True)
class BackboneConfig:
    seed: int = 0
    warmup_epochs: int = 10
    masked_epochs: int = 200
    batch_size: int = 128
    up_phase_lr: float = 0.03
    down_phase_lr: float = 0.01
    electronic_lr: float = 0.004
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    phase_penalty: float = 0.1
    label_smoothing: float = 0.05
    input_noise_std: float = 0.05
    pruning_ratios: tuple[float, ...] = (0.80, 0.85, 0.90)
    score_batch_size: int = 8


@dataclass(frozen=True)
class GateConfig:
    blocks: tuple[tuple[int, int, int, int], ...] = ((16, 15, 5, 7), (32, 9, 3, 4), (32, 5, 2, 2))
    epochs: int = 60
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    gradient_clip: float = 1.0
    fit_fraction: float = 0.70
    initialization_seeds: tuple[int, ...] = (300, 301, 302)
    split_seeds: tuple[int, ...] = (200, 201, 202)
    beta_min: float = -0.6
    beta_max: float = 0.6
    beta_steps: int = 49


@dataclass(frozen=True)
class PowerConfig:
    milliwatts_per_cycle: float = 36.0
    calibration_resistance_ohms: float = 500.0
    full_cycle_current_ma: float | None = None
    up_fully_pruned_accuracy: float = 0.716
    down_fully_pruned_accuracy: float = 0.573
    up_unpruned_total_watts: float = 18.2440
    down_unpruned_total_watts: float = 17.6035

    def full_cycle_current_amps(self) -> float:
        if self.full_cycle_current_ma is not None:
            if not isfinite(self.full_cycle_current_ma) or self.full_cycle_current_ma <= 0:
                raise ValueError("Full-cycle current must be finite and positive")
            return self.full_cycle_current_ma / 1000
        if not isfinite(self.milliwatts_per_cycle) or self.milliwatts_per_cycle <= 0:
            raise ValueError("Reference full-cycle power must be finite and positive")
        if not isfinite(self.calibration_resistance_ohms) or self.calibration_resistance_ohms <= 0:
            raise ValueError("Calibration resistance must be finite and positive")
        return sqrt(self.milliwatts_per_cycle / (1000 * self.calibration_resistance_ohms))

    def references(self, track: str) -> tuple[float, float]:
        if track == "up":
            return self.up_fully_pruned_accuracy, self.up_unpruned_total_watts
        if track == "down":
            return self.down_fully_pruned_accuracy, self.down_unpruned_total_watts
        raise ValueError(f"Unknown track: {track}")


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    optical: OpticalConfig = field(default_factory=OpticalConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    power: PowerConfig = field(default_factory=PowerConfig)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        defaults = cls()
        sections = {}
        for name, overrides in values.items():
            if name not in cls.__dataclass_fields__:
                raise ValueError(f"Unknown configuration section: {name}")
            sections[name] = replace(getattr(defaults, name), **overrides)
        return replace(defaults, **sections)

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))
