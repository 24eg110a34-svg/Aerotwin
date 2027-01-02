# AeroTwin Week 3 comparison

Generated (UTC): 2027-01-02 11:42:19

Constraints kept: physics formulas, SI/Kelvin units, normalization math, w_data = 0.0, and pinn_temperature_training_ready = false are unchanged. The locked baseline in outputs/runs/baseline/ is not re-trained or overwritten.

Run provenance (active rerun of the winning config): config = `{'hidden_dim': 64, 'num_hidden_layers': 4, 'activation': 'tanh', 'n_interior': 2048, 'n_initial': 512, 'n_boundary': 1024, 'near_surface_fraction': 0.0, 'near_surface_offset_m': 0.003, 'resample_every': 0, 'seed': 42, 'device': 'cpu', 'adam_steps': 4000, 'adam_lr': 0.0005, 'lr_schedule': 'none', 'log_every': 50, 'lbfgs_iterations': 300, 'lbfgs_lr': 0.5, 'lbfgs_history_size': 20, 'w_pde': 5.0, 'w_ic': 1.0, 'w_bc': 0.5, 'w_data': 0.0}`; git commit in summary = `03be821`.

## Baseline vs Ablation A / B / C vs active run

| Run | Best total loss | Final total loss | Wall time [s] | Probe T_hat min / max [K] | Out of [300, 1588.669] K | Probe |r| median / p99 / max [K/s] | Slice |r| median / max [K/s] | Probe NaN / Inf | Slice NaN / Inf | Total NaN / Inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (locked) | 7.3484e-02 | 1.6092e-01 | 558.7 | -709.7 / 2174.3 | 33.40 % | 64.72 / 444.43 / 1041.67 | 91.04 / 1036.52 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ablation A | 6.2100e-02 | 1.2134e-01 | 3917.2 | -1022.9 / 2244.4 | 40.44 % | 52.65 / 373.80 / 951.38 | 91.55 / 858.72 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ablation B (winner) | 3.3052e-02 | 9.0561e-02 | 3937.7 | -839.8 / 2421.2 | 37.74 % | 27.32 / 285.61 / 980.07 | 48.27 / 672.24 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ablation C | 1.2143e-01 | 1.5085e-01 | 4234.8 | -474.5 / 1899.7 | 36.25 % | 57.35 / 294.12 / 921.08 | 95.89 / 407.79 | 0 / 0 | 0 / 0 | 0 / 0 |
| Active outputs/ (rerun of Ablation B) | 3.3567e-02 | 8.8636e-02 | 1182.5 | -1123.3 / 2466.3 | 36.93 % | 28.20 / 275.47 / 1038.47 | 56.94 / 667.68 | 0 / 0 | 0 / 0 | 0 / 0 |

Probe: 20,000 uniform random points in the axis-aligned geometry box at t = t_final (seed 0), reporting T_hat min/max, % outside [T_initial, T_gas] = [300, 1588.669] K, and |r| median/p99/max. Some box points lie outside the solid blade.

## Configurations

- **Baseline (locked)**: n_int=1024, n_ic=256, n_bc=512, w=(1.0/1.0/1.0/0.0), resample=0, adam=2000 @ lr=0.0005, lbfgs=100 (h=20), lr_schedule=none, near_surface=0.50 @ 3.0 mm
- **Ablation A**: n_int=2048, n_ic=512, n_bc=1024, w=(1.0/1.0/1.0/0.0), resample=0, adam=4000 @ lr=0.0005, lbfgs=300 (h=20), lr_schedule=none, near_surface=off; seed = 42, device = cpu, L-BFGS closures = 305
- **Ablation B**: n_int=2048, n_ic=512, n_bc=1024, w=(5.0/1.0/0.5/0.0), resample=0, adam=4000 @ lr=0.0005, lbfgs=300 (h=20), lr_schedule=none, near_surface=off; seed = 42, device = cpu, L-BFGS closures = 302
- **Ablation C**: n_int=4096, n_ic=1024, n_bc=2048, w=(1.0/1.0/1.0/0.0), resample=200, adam=3000 @ lr=0.0005, lbfgs=200 (h=20), lr_schedule=none, near_surface=0.50 @ 3.0 mm; seed = 42, device = cpu, L-BFGS closures = 203
- **Active rerun**: n_int=2048, n_ic=512, n_bc=1024, w=(5.0/1.0/0.5/0.0), resample=0, adam=4000 @ lr=0.0005, lbfgs=300 (h=20), lr_schedule=none, near_surface=off; wall time = 1182.5 s; best checkpoint row = lbfgs step 4305

## Non-finite residual handling

The diagnostics magnitude floor now masks NaN/Inf cells explicitly and counts them instead of silently clamping them to the floor with np.where. The slice plot title reports the NaN and Inf cell counts and the gaps stay uncolored. The 20,000-point probe also counts non-finite |r| values. Counts from this build:

- Baseline: probe NaN=0 / Inf=0 of 20000 points; slice NaN=0 / Inf=0 of 9216 cells; finite below floor=0; nonfinite_masked=True
- Active run: probe NaN=0 / Inf=0 of 20000 points; slice NaN=0 / Inf=0 of 9216 cells; finite below floor=0; nonfinite_masked=True
- Ablation A: probe NaN=0 / Inf=0 of 20000 points; slice NaN=0 / Inf=0 of 9216 cells; finite below floor=0; nonfinite_masked=True
- Ablation B: probe NaN=0 / Inf=0 of 20000 points; slice NaN=0 / Inf=0 of 9216 cells; finite below floor=0; nonfinite_masked=True
- Ablation C: probe NaN=0 / Inf=0 of 20000 points; slice NaN=0 / Inf=0 of 9216 cells; finite below floor=0; nonfinite_masked=True

## Winning configuration rerun

Winning config by lowest best weighted total loss: **Ablation B**. The active pipeline was re-run with this config: train -> diagnostics -> export_surface -> week2_report.

- Exported surface T_hat at t = 1.0 s: min -40.59 K, max 1754.91 K, mean 1074.31 K over 18981 surface points.
- Viewer mesh: 19000 vertices, 30000 triangles, 9 frames in [0.0, 1.0] s; data_limited=True, prediction_validated=False, pinn_temperature_training_ready=False.
- Export paths: data/processed/pinn_surface_temperature.csv, data/processed/pinn_surface_temperature_summary.json, viewer/public/pinn_surface_heatmap.json.

## Convergence sweep (5k / 20k / 50k probe)

| Points | Probe T_hat min / max [K] | Out of range [%] | |r| median / p99 / max [K/s] | NaN / Inf |
| ---: | ---: | ---: | ---: | ---: |
| 5000 | -798.8 / 2245.1 | 36.94 | 28.97 / 286.35 / 675.18 | 0 / 0 |
| 20000 | -1123.3 / 2466.3 | 36.93 | 28.20 / 275.47 / 1038.47 | 0 / 0 |
| 50000 | -1211.3 / 2571.3 | 36.72 | 28.93 / 274.07 / 931.39 | 0 / 0 |

## Boundary zone residuals at t_final

- Baseline: boundary zone stats missing
- Active run: tip median=121229.03 max=2073130.61 K/s; root_platform median=177931.79 max=1797730.29 K/s; leading_edge median=160900.49 max=2209134.74 K/s; trailing_edge median=281645.75 max=2604982.16 K/s; pressure_side median=176329.37 max=2005316.80 K/s; suction_side median=159925.36 max=1697311.61 K/s

## Temporal residual profile

- Baseline: temporal profile missing
- Active run: t=0.00 s median=32.12 p99=331.44 max=558.42 K/s; t=0.25 s median=28.53 p99=310.89 max=618.60 K/s; t=0.50 s median=27.29 p99=298.57 max=641.01 K/s; t=0.75 s median=27.38 p99=286.67 max=629.03 K/s; t=1.00 s median=28.97 p99=286.35 max=675.18 K/s

## Global energy balance

- Baseline: energy balance missing
- Active run: d/dt int rho*cp*T dV = 3.5730e+04 W, int k*grad(T).n dA = -3.9153e+03 W, relative error = 1.1096e+00 (axis-aligned geometry bounding box, grid 8^3)

## GPU benchmark (Ablation D, optional)

- Status: skipped: CUDA is not available in this PyTorch build (torch 2.16.0+cpu, cuda_available=False).

## Artifact locations and status (Part 1)

- `outputs/runs/baseline/` holds the locked baseline snapshot: `train_log.csv`, `train_summary.json`, `final_model.pt`, `train_loss_curve.png`, `diagnostics_summary.json`, `manifest.json`.
- `outputs/logs/train_log.csv` and `outputs/logs/train_summary.json` are written by `src/pinn/train.py`.
- `outputs/checkpoints/final_model.pt` and ignored `outputs/checkpoints/best_model.pt` are written by `src/pinn/train.py`; `best_model.pt` is the lowest weighted total loss checkpoint and is never tracked in git.
- `data/processed/pinn_surface_temperature.csv`, `data/processed/pinn_surface_temperature_summary.json`, and `viewer/public/pinn_surface_heatmap.json` are written by `src/pinn/export_surface.py`.
- `outputs/plots/*` are written by `src/pinn/train.py` and `src/pinn/diagnostics.py`.
- `outputs/logs/diagnostics_summary.json` is written by `src/pinn/diagnostics.py`. It contains the residual slice statistics and the 20,000-point probe result.
- Manifest: missing artifacts = none; untracked artifacts = ['outputs/checkpoints/best_model.pt'].
