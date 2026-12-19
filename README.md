# AeroTwin

2D Physics-Informed Neural Network (PINN) prototype for High-Pressure Turbine (HPT) flow geometry using **DeepXDE** (PyTorch backend).

## Summary of Progress

### 14-12-2026

- **DeepXDE Setup (`src/verify_deepxde.py`)**: Installed `deepxde==1.15.1` with PyTorch (`2.6.0+cpu` on CPU) and verified PDE autograd + training with a 20-line 1D Poisson sanity check.
- **2D Domain Locked (`src/geometry_domain.py`)**: Selected the 2D meridional `(x, r)` passage from `data/processed/hub_geometry.csv` (1,000 pts) and `data/processed/shroud_geometry.csv` (100 pts), separating the boundary into **hub**, **shroud**, **inlet**, and **outlet** edges and building a `deepxde.geometry.Polygon`.
- **Coordinate Normalization (`CoordinateScaler`)**: Scaled `(x, r)` into `[0, 1]^2` and saved physical min/max bounds (`x: [247.00003, 258.0]`, `r: [12.053736, 15.715928]`) to `data/processed/meridional_domain_bounds.json` for converting predictions back to physical units (`0.000e+00` round-trip error).
- **Checkpoint Plot (`src/visualization.py`)**: Generated `data/processed/normalizl̥ed_meridional_domain.png` showing the normalized `[0, 1]^2` fluid domain with clearly separated hub, shroud, inlet, and outlet edges.

### 16-12-2026

- **Spatial & Space-Time Domain (`src/geometry_domain.py`)**: Built closed 2D passage geometry via `PassagePolygon` (`dde.geometry.Polygon` subclass fixing multi-segment stepping in `random_boundary_points` for dense wall curves) and added `to_deepxde_spacetime` (`dde.geometry.TimeDomain` + `GeometryXTime`) for unsteady flow.
- **Point Sampling Verification (`sample_and_verify`)**: Sampled and verified `1,200` interior points (`random_points`, all inside) and `600` boundary points (`random_boundary_points`, `186` hub / `176` shroud / `111` inlet / `127` outlet, `2.644e-08` max edge distance), plus `GeometryXTime` space-time sampling (`(200, 3)` interior, `(100, 3)` boundary).
- **Sampling Overlay Checkpoint (`src/visualization.py`)**: Generated `data/processed/sampled_meridional_domain.png` confirming interior collocation points stay inside the passage and boundary points align cleanly with hub, shroud, inlet, and outlet.

### 18-12-2026

- **Physics Equations (`src/pinn_model.py`)**: Implemented steady 2D incompressible Navier–Stokes residuals (`continuity`, `x_momentum`, `r_momentum`, plus optional `axisymmetric` terms) via `dde.grad.jacobian` and `dde.grad.hessian` in `make_navier_stokes_pde`.
- **Non-Dimensionalization (`FlowConfig`)**: Parameterized viscosity via Reynolds number (`Re = 100.0`) and chain-rule coordinate scaling from `CoordinateScaler` (`L_ref = sqrt(x_span * r_span)`), keeping all residual terms around `10^0`.
- **Residual Checkpoint (`verify_residual_checkpoint`)**: Verified on a `(64, 2)` dummy tensor (3 residual arrays, shape `(64, 1)`, zero NaNs/Infs, RMS `4.93e-02` to `4.90e-01`) and ran a 5-step DeepXDE `PassagePolygon` + `dde.data.PDE` training smoke test.

### 19-12-2026

- **Full Model Wired (`src/pinn_model.py`, `src/train_pinn.py`)**: Combined `PassagePolygon`, steady 2D non-dimensional Navier–Stokes PDE (`Re = 100.0`), and 5 Dirichlet BCs (`inlet_ux` parabolic peak `1.0`, `inlet_ur = 0`, no-slip `wall_ux = wall_ur = 0`, `outlet_p = 0`) into `dde.data.PDE` with `FNN([2, 50, 50, 50, 50, 3], "tanh", "Glorot normal")`.
- **5,000-Iteration Adam Baseline (`lr=1e-3`)**: Completed cleanly on CPU (`torch.set_num_threads(1)`, `num_domain=200`, `num_boundary=100`, `num_test=80`) with zero NaNs/Infs; total train loss dropped from `6.22e-01` to `2.10e-02` (test `2.35e-02`) in `1128.25 s` (`225.65 s` per 1,000 steps).
- **Checkpoints & Outputs (`outputs/baseline_pinn/`)**: Saved checkpoints every 1,000 steps (`pinn_ckpt-1000.pt`..`pinn_ckpt-5000.pt`, `pinn_final-5000.pt`), DeepXDE logs (`loss.dat`, `train.dat`, `test.dat`), `training_summary.json`, `loss_history.png`, and `flow_field.png`.

## Quick Commands

```powershell
# 1. Verify DeepXDE + PyTorch backend
python src/verify_deepxde.py

# 2. Normalize domain, save bounds, and generate checkpoint plot
$env:DDE_BACKEND="pytorch"
python -m src.geometry_domain

# 3. Verify non-dimensional Navier-Stokes PDE residuals and DeepXDE model smoke test
python -m src.pinn_model

# 4. Run 5,000-iteration baseline PINN training (Adam, lr=1e-3)
python -u -m src.train_pinn --iterations 5000 --lr 1e-3 --num-domain 200 --num-boundary 100 --num-test 80 --threads 1
```

## Key Files

- `src/data_inspection.py`, `src/data_preprocessing.py` — CFD file discovery and geometry CSV cleaning
- `src/verify_deepxde.py` — 20-line DeepXDE sanity check
- `src/geometry_domain.py` — Meridional domain loader, `[0, 1]^2` `CoordinateScaler`, and DeepXDE polygon builder
- `src/pinn_model.py` — Non-dimensional steady 2D Navier–Stokes PDE residual, BCs, and FNN builders
- `src/train_pinn.py` — End-to-end Adam training script with checkpointing, timing, and summary/plot export
- `src/visualization.py` — Blade, domain, sampling, loss history, and flow-field plotting helpers
- `outputs/baseline_pinn/` — 5,000-step baseline checkpoints, `loss.dat`/`train.dat`/`test.dat`, `training_summary.json`, and plots
- `data/processed/meridional_domain_bounds.json` — Saved physical coordinate bounds
- `data/processed/normalized_meridional_domain.png` — Normalized domain checkpoint plot
- `data/processed/sampled_meridional_domain.png` — Interior & boundary point sampling overlay checkpoint plot
