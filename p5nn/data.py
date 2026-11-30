from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .config import DataConfig


CLASSES = ("digging", "knocking", "rockfall", "train", "wind")
PAPER_OUTER_COUNTS = {
    "up": ((728, 358, 154, 262, 771), (510, 251, 108, 183, 541)),
    "down": ((718, 465, 104, 450, 486), (503, 327, 73, 317, 341)),
}


@dataclass(frozen=True)
class PercentileScaler:
    low: float
    high: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not np.isfinite([self.low, self.high]).all() or self.high <= self.low:
            raise ValueError("The training percentiles must be finite and strictly increasing")
        return np.clip((x - self.low) / (self.high - self.low), 0, 1).astype(np.float32)


@dataclass(frozen=True)
class Splits:
    train: TensorDataset
    calibration: TensorDataset
    test: TensorDataset
    scaler: PercentileScaler | None


def channel_first(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 3:
        raise ValueError(f"Expected [samples, 5, time] or [samples, time, 5], got {x.shape}")
    if x.shape[1] == 5:
        return x
    if x.shape[2] == 5:
        return x.transpose(0, 2, 1)
    raise ValueError(f"Expected five DAS channels, got {x.shape}")


def prepare_waveforms(x: np.ndarray, cfg: DataConfig, *, normalized: bool = False) -> np.ndarray:
    x = channel_first(x)
    if x.dtype.kind not in "fiub" or not np.isfinite(x).all():
        raise ValueError("Waveforms must contain finite real values")
    if not normalized and x.shape[-1] == cfg.raw_time_points and cfg.raw_time_points != cfg.time_points:
        if not 1 <= cfg.time_points <= cfg.raw_time_points:
            raise ValueError("The downsampled time length must be between one and the raw length")
        edges = np.linspace(0, cfg.raw_time_points, cfg.time_points + 1).astype(np.int64)
        sums = np.add.reduceat(x.astype(np.float64, copy=False), edges[:-1], axis=-1)
        x = sums / np.diff(edges)
    if x.shape[-1] != cfg.time_points:
        raise ValueError(f"Expected {cfg.time_points} prepared time points, got {x.shape[-1]}")
    if normalized and (x.min(initial=0) < 0 or x.max(initial=1) > 1):
        raise ValueError("Pre-normalized waveforms must lie in [0, 1]")
    return x.astype(np.float32, copy=False)


def stratified_indices(
    labels: np.ndarray, fraction: float, seed: int, counts: tuple[int, ...] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < fraction < 1:
        raise ValueError("A split fraction must lie between zero and one")
    rng = np.random.default_rng(seed)
    first, second = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        size = int(counts[label]) if counts is not None else round(len(indices) * fraction)
        if len(indices) >= 2 and counts is None:
            size = min(max(size, 1), len(indices) - 1)
        first.extend(indices[:size])
        second.extend(indices[size:])
    return rng.permutation(first).astype(np.int64), rng.permutation(second).astype(np.int64)


def _labeled(data: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x, y = data
    y = np.asarray(y).reshape(-1)
    if len(x) != len(y) or len(y) == 0:
        raise ValueError("Each split needs aligned, nonempty waveforms and labels")
    if not np.isin(y, np.arange(len(CLASSES))).all():
        raise ValueError("Labels must be integers 0–4 in the order defined by CLASSES")
    return np.asarray(x), y.astype(np.int64, copy=False)


def make_splits(
    data: tuple[np.ndarray, np.ndarray],
    cfg: DataConfig = DataConfig(),
    *,
    track: str = "up",
    holdout: tuple[np.ndarray, np.ndarray] | None = None,
    calibration: tuple[np.ndarray, np.ndarray] | None = None,
    normalized: bool = False,
) -> Splits:
    if track not in PAPER_OUTER_COUNTS:
        raise ValueError(f"Unknown track: {track}")
    x, y = _labeled(data)
    if holdout is None:
        if calibration is not None:
            raise ValueError("Explicit calibration requires an explicit test split")
        totals, train_counts = PAPER_OUTER_COUNTS[track]
        matches_table = tuple(np.bincount(y, minlength=len(CLASSES))) == totals
        counts = train_counts if matches_table and cfg.train_fraction == 0.70 else None
        train_idx, held_idx = stratified_indices(y, cfg.train_fraction, cfg.split_seed, counts)
        held_x, held_y = x[held_idx], y[held_idx]
        x, y = x[train_idx], y[train_idx]
    else:
        held_x, held_y = _labeled(holdout)

    if calibration is None:
        cal_idx, test_idx = stratified_indices(
            held_y, cfg.calibration_fraction_of_holdout, cfg.calibration_seed
        )
        cal_x, cal_y = held_x[cal_idx], held_y[cal_idx]
        test_x, test_y = held_x[test_idx], held_y[test_idx]
    else:
        cal_x, cal_y = _labeled(calibration)
        test_x, test_y = held_x, held_y

    if not len(y):
        raise ValueError("Training must contain samples")
    train_x = prepare_waveforms(x, cfg, normalized=normalized)
    scaler = None
    if not normalized:
        if not 0 <= cfg.percentile_low < cfg.percentile_high <= 100:
            raise ValueError("Expected ordered training percentiles in [0, 100]")
        low, high = np.percentile(train_x, [cfg.percentile_low, cfg.percentile_high])
        scaler = PercentileScaler(float(low), float(high))
        train_x = scaler.transform(train_x)

    def dataset(waves: np.ndarray, labels: np.ndarray) -> TensorDataset:
        if not len(labels):
            raise ValueError("Calibration and test must both contain samples")
        waves = prepare_waveforms(waves, cfg, normalized=normalized)
        if scaler is not None:
            waves = scaler.transform(waves)
        return TensorDataset(torch.from_numpy(np.ascontiguousarray(waves)), torch.from_numpy(labels))

    train = TensorDataset(torch.from_numpy(np.ascontiguousarray(train_x)), torch.from_numpy(y))
    return Splits(train, dataset(cal_x, cal_y), dataset(test_x, test_y), scaler)


def load_npz(path: str | Path, cfg: DataConfig, *, track: str, normalized: bool = False) -> Splits:
    with np.load(path, allow_pickle=False) as arrays:
        if "x" in arrays:
            return make_splits((arrays["x"], arrays["y"]), cfg, track=track, normalized=normalized)
        calibration = (arrays["x_cal"], arrays["y_cal"]) if "x_cal" in arrays else None
        return make_splits(
            (arrays["x_train"], arrays["y_train"]), cfg, track=track,
            holdout=(arrays["x_test"], arrays["y_test"]), calibration=calibration, normalized=normalized,
        )
