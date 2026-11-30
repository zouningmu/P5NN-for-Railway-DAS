import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import CLASSES, PercentileScaler, load_npz, prepare_waveforms
from .gate import FittedGate, TemporalGate, eta, fit_gates, predict_adaptive
from .optics import OpticalCNN, load_reference
from .pruning import Profiles, heater_watts_per_cycle, loader, predict_fixed, train_backbone


def _device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def _progress(message: str) -> None:
    print(message, flush=True)


def _read_resistance_file(path: Path):
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    raise ValueError("Heater resistance file must be a JSON number or array, or an NPY array")


def train(args: argparse.Namespace) -> None:
    cfg = Config.from_json(args.config) if args.config else Config()
    splits = load_npz(args.data, cfg.data, track=args.track, normalized=args.normalized)
    device = _device(args.device)
    reference = load_reference(args.phase_reference) if args.phase_reference else None
    torch.manual_seed(cfg.backbone.seed)
    model = OpticalCNN(cfg.optical, reference).to(device)
    resistance = args.heater_resistance_ohms
    if args.heater_resistance_file is not None:
        resistance = _read_resistance_file(args.heater_resistance_file)
    watts_per_cycle = heater_watts_per_cycle(model.phases, resistance, cfg.power)
    refs = cfg.power.references(args.track)
    args.out.mkdir(parents=True, exist_ok=False)
    _progress(f"{args.track}: train={len(splits.train)}, calibration={len(splits.calibration)}, test={len(splits.test)}")

    profiles = train_backbone(
        model, splits.train, splits.calibration, cfg.backbone, track=args.track,
        watts_per_cycle=watts_per_cycle, progress=_progress,
    )
    gates = fit_gates(model, splits.calibration, profiles, cfg.gate, power_references=refs, progress=_progress)
    test_batches = loader(splits.test, cfg.gate.batch_size)
    fixed, labels = predict_fixed(model, test_batches, profiles.masks[0])
    fixed_acc = float(fixed.eq(labels).double().mean())
    watts = profiles.total_watts.cpu().double()
    mesh_count = model.phases.shape[0]

    report = {
        "track": args.track,
        "classes": CLASSES,
        "power_calibration": {
            "full_cycle_current_ma": cfg.power.full_cycle_current_amps() * 1000,
            "resistance_scope": {0: "average", 2: "physical_heaters", 3: "logical_phases"}[watts_per_cycle.ndim],
        },
        "splits": {"train": len(splits.train), "calibration": len(splits.calibration), "test": len(splits.test)},
        "profiles": [
            {
                "ratio": ratio, "retained_phases": int(mask.sum()),
                "total_watts": float(power), "mean_mesh_milliwatts": float(1000 * power / mesh_count),
            }
            for ratio, mask, power in zip(profiles.ratios, profiles.masks, watts)
        ],
        "fixed_base_test": {
            "accuracy": fixed_acc,
            "mean_mesh_milliwatts": float(1000 * watts[0] / mesh_count),
            "eta": float(eta(fixed_acc, watts[0], *refs)),
        },
        "gate_repeats": [],
    }
    gate_states, test_predictions, test_routes = [], [], []
    for gate in gates:
        predictions, routes = zip(*(predict_adaptive(model, gate, profiles, x) for x, _ in test_batches))
        predictions, routes = torch.cat(predictions).cpu(), torch.cat(routes).cpu()
        acc = float(predictions.eq(labels).double().mean())
        power = float(watts[routes].mean())
        selection = {key: value for key, value in vars(gate).items() if key != "model"}
        gate_states.append({**selection, "state": gate.model.cpu().state_dict()})
        report["gate_repeats"].append({
            **selection,
            "test_accuracy": acc,
            "test_gain_percentage_points": (acc - fixed_acc) * 100,
            "test_mean_mesh_milliwatts": 1000 * power / mesh_count,
            "test_eta": eta(acc, power, *refs),
            "test_route_fractions": (routes.bincount(minlength=len(watts)) / len(routes)).tolist(),
        })
        test_predictions.append(predictions)
        test_routes.append(routes)

    report["gate_test_means"] = {
        metric: float(np.mean([repeat[metric] for repeat in report["gate_repeats"]]))
        for metric in (
            "test_accuracy", "test_gain_percentage_points", "test_mean_mesh_milliwatts", "test_eta",
        )
    }
    torch.save({
        "config": asdict(cfg),
        "track": args.track,
        "normalization": asdict(splits.scaler) if splits.scaler else None,
        "backbone": model.cpu().state_dict(),
        "masks": profiles.masks.cpu(),
        "ratios": profiles.ratios,
        "total_watts": watts,
        "watts_per_cycle": watts_per_cycle.cpu(),
        "gates": gate_states,
    }, args.out / "model.pt")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.out / "test_predictions.npz",
        labels=labels.numpy(), fixed_predictions=fixed.numpy(),
        adaptive_predictions=torch.stack(test_predictions).numpy(),
        route_indices=torch.stack(test_routes).numpy(), pruning_ratios=np.asarray(profiles.ratios),
    )
    _progress(f"Saved results to {args.out.resolve()}")


def predict(args: argparse.Namespace) -> None:
    device = _device(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(saved["config"])
    if not 1 <= args.repeat <= len(saved["gates"]):
        raise ValueError(f"Gate repeat must be between 1 and {len(saved['gates'])}")
    model = OpticalCNN(cfg.optical, saved["backbone"]["reference"])
    model.load_state_dict(saved["backbone"])
    model.eval().requires_grad_(False).to(device)
    profiles = Profiles(saved["ratios"], saved["masks"].to(device), saved["total_watts"].to(device))
    gate = TemporalGate(len(profiles.ratios), cfg.gate).to(device)
    gate_state = saved["gates"][args.repeat - 1]
    gate.load_state_dict(gate_state["state"])
    fit = FittedGate(gate, **{key: value for key, value in gate_state.items() if key != "state"})
    if args.data.suffix.lower() == ".npy":
        waveform = np.load(args.data, allow_pickle=False)
    else:
        with np.load(args.data, allow_pickle=False) as data:
            waveform = data["x"]
    waveform = prepare_waveforms(waveform, cfg.data, normalized=args.normalized)
    if not args.normalized:
        if saved["normalization"] is None:
            raise ValueError("This checkpoint requires pre-normalized inputs. Supply --normalized.")
        waveform = PercentileScaler(**saved["normalization"]).transform(waveform)
    if not len(waveform):
        raise ValueError("Prediction requires at least one waveform")

    batches = torch.from_numpy(np.ascontiguousarray(waveform)).split(cfg.gate.batch_size)
    predictions, routes = zip(*(predict_adaptive(model, fit, profiles, batch) for batch in batches))
    labels = torch.cat(predictions).cpu().numpy()
    route_indices = torch.cat(routes).cpu().numpy()
    np.savez_compressed(
        args.out, labels=labels, classes=np.asarray(CLASSES)[labels], route_indices=route_indices,
        pruning_ratios=np.asarray(profiles.ratios)[route_indices],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Train and run the reference P5NN pipeline with portable NumPy inputs.')
    commands = parser.add_subparsers(dest="command", required=True)
    defaults = commands.add_parser("defaults", help="Print the default JSON configuration")
    defaults.set_defaults(run=lambda _: print(json.dumps(asdict(Config()), indent=2)))
    train_parser = commands.add_parser("train", help="Fit the backbone, nested profiles and temporal gates")
    train_parser.add_argument("--track", choices=("up", "down"), required=True)
    train_parser.add_argument("--config", type=Path, help="JSON overrides printed by the defaults command")
    train_parser.add_argument("--phase-reference", type=Path, help="Calibrated theta0/phi0 JSON or NPZ")
    resistance = train_parser.add_mutually_exclusive_group(required=True)
    resistance.add_argument("--heater-resistance-ohms", type=float, help="Measured mean heater resistance in ohms")
    resistance.add_argument("--heater-resistance-file", type=Path, help="Measured heater resistances in JSON or NPY")
    train_parser.add_argument("--out", type=Path, required=True, help="New output directory")
    train_parser.set_defaults(run=train)
    predict_parser = commands.add_parser("predict", help="Classify waveforms using adaptive routing")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--repeat", type=int, default=1, help="One-based gate repeat to deploy")
    predict_parser.add_argument("--out", type=Path, required=True, help="Output NPZ")
    predict_parser.set_defaults(run=predict)
    for command in (train_parser, predict_parser):
        command.add_argument("--data", type=Path, required=True, help="Waveform data file")
        command.add_argument("--normalized", action="store_true", help="Input is already normalized to [0,1]")
        command.add_argument("--device", default="auto", help="PyTorch device, e.g. cpu or cuda:0")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
