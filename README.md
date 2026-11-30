# P5NN for Railway DAS Event Recognition

Implements the two-layer MZI optical convolution, phase pruning, and three-profile adaptive gate described in Algorithms 1–3 of the supplementary information. Keep datasets, calibrated phases, model weights, and predictions local.

## Usage

```powershell
python -m pip install -r requirements.txt
python -m p5nn defaults
python -m p5nn train --track up --data "D:\private\up.npz" --normalized --heater-resistance-ohms 520 --out "D:\private\run_up"
python -m p5nn predict --checkpoint "D:\private\run_up\model.pt" --data "D:\private\waveforms.npy" --normalized --out "D:\private\predictions.npz"
```

Use `--track down` for ROI-Down. Training creates a new output directory containing `model.pt`, `metrics.json`, and `test_predictions.npz`. Prediction accepts a `.npy` array or a `.npz` file with an `x` key. Use `--repeat` to select a gate training repeat, starting at 1.

## Data

Waveforms have shape `N×5×T` or `N×T×5`. Labels `0–4` represent digging, knocking, rockfall, train, and wind, respectively. The Python interface is `p5nn.data.make_splits()`.

| Training NPZ keys | Splits |
| --- | --- |
| `x`, `y` | Stratify by class into training, calibration, and test sets |
| `x_train`, `y_train`, `x_test`, `y_test` | Keep the training set and divide the holdout into calibration and test sets |
| The preceding keys plus `x_cal`, `y_cal` | Use the three supplied splits |

For each channel, the loader averages 3,001 samples into 751 bins using evenly spaced boundaries rounded down to integer indices. It also accepts unscaled 751-point waveforms. All splits use the training set's 5th and 95th percentiles for scaling and clipping to `[0, 1]`. Pass `--normalized` whenever the inputs are already normalized. For an unsplit track whose class counts match Table 1, the default outer split uses the counts in Table S1.

## Reference phases and tuning power

**When calibrated phases are unavailable, the code samples reference phases uniformly from `[-π, π]` rad with a fixed seed.** Use `--phase-reference` to load `theta0` and `phi0` from JSON or NPZ. Both arrays have shape `36×28` by default, ordered by network layer, mesh, Clements column, and coupled port.

Training requires measured heater resistance in ohms. Use `--heater-resistance-ohms` for a measured average and replace the example value of 520 with your measurement. Use `--heater-resistance-file` for per-phase values in a JSON array or NPY file. Supply `28×2` values for the physical chip shared across all meshes or `36×28×2` values for individual logical phases. The last axis is ordered `θ, φ`. Flattened arrays of 56 or 2,016 values in the same order are also accepted.

The incremental power per phase is estimated as `I₂π² × R × (Δφ mod 2π)/(2π)`. The default `I₂π ≈ 8.49 mA` is derived from the paper's `36 mW` full-cycle power and a `500 Ω` calibration reference. Set `power.full_cycle_current_ma` in the JSON configuration if you measured the full-cycle current. The η metric uses the total power across all meshes. If you recalibrate the unpruned baseline, update `power.up_unpruned_total_watts` or `power.down_unpruned_total_watts` accordingly.

## Configuration and implementation

- **Configuration** (`config.py`). Run `python -m p5nn defaults` to see the defaults. Use `--config` to pass partial JSON overrides, such as `{"backbone":{"batch_size":32}}`.
- **Optical convolution** (`optics.py`). The first and second optical layers use 4 and 32 meshes, respectively.
- **Phase pruning** (`pruning.py`). Warm up for 10 epochs, train with a fixed mask for 200 epochs, then recalibrate batch normalization in layer order. The three profiles retain 403, 302, and 202 phases. Post-pruning ranks phases by the mean absolute product of the per-waveform gradient and the shortest angular displacement from the reference phase. Use `score_batch_size` to control how many waveforms are scored together. A PyTorch batching fallback warning for `aten::unfold_backward` may indicate slower post-pruning.
- **Adaptive gate** (`gate.py`). Fit three gates independently for 60 epochs each. The target is the lowest-power profile that predicts correctly, with the base profile as the fallback. Inference runs only the selected profile. Entries in `gate.blocks` specify output channels, kernel size, stride, and padding, in that order.
