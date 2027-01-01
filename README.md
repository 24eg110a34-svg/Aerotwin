# AeroTwin

Turbine-blade digital twin project for the GE EEE two-stage high-pressure turbine (HPT).

Branch: `mohit-week1`

## Project status

Done:
- HPT geometry and CFD files inspected and preprocessed into `data/processed/`.
- Geometry mapped from `(x, rtheta, r)` to 3D Cartesian `(x, y, z)`.
- Transient 3D heat equation, initial condition, and blade-surface convection BC in `src/pinn/physics.py`.
- Baseline PyTorch network `(x, y, z, t) -> T_hat` in `src/pinn/model.py`.
- Samplers and separate PINN loss terms in `src/pinn/samplers.py` and `src/pinn/losses.py`.
- Two-stage Adam + L-BFGS training in `src/pinn/train.py` with separate `pde_loss`, `ic_loss`, `bc_loss`, and `data_loss` logs.
- Diagnostic plots in `src/pinn/diagnostics.py` (`outputs/plots/`).
- Surface export in `src/pinn/export_surface.py` and React + Three.js viewer in `viewer/` with a transient time slider and Kelvin legend.
- Readiness report in `week1_report.json` and Week 2 verification report in
  `week2_report.json`.

Not ready yet:
- `pinn_temperature_training_ready` is `False`. The processed data has no time
  samples `t` and no blade wall temperature labels `T`. Do not add fake values
  to make the check pass. `WallTemperature[K]` is `0.0` at every raw point and
  no transient `t` exists, so `w_data` stays `0.0` and `data_loss` stays inactive.
- The PINN prediction is a physics-only baseline. It is not validated against
  measured blade temperature and its range can exceed `T_gas`.

## Project layout

```
data/processed/              # geometry and summary CSV files
data/processed/hpt_geometry_xyz.csv  # mapped 3D Cartesian geometry (inch)
outputs/logs/                # train_log.csv and train_summary.json
outputs/plots/               # loss curves and PDE residual slice
outputs/checkpoints/         # final_model.pt in repo; best_model.pt is written by training and ignored by git
src/schema_mapping.py        # (x, rtheta, r) -> (x, y, z) and readiness report
src/extract_surface_temperature.py  # raw SURFDATA -> data/processed/hpt_surface_flow.csv
src/pinn/physics.py          # heat PDE, units, IC, BC, torch residual
src/pinn/model.py            # baseline PyTorch MLP (tanh or SiLU)
src/pinn/deepxde_verify.py   # DeepXDE PyTorch backend smoke check
src/pinn/samplers.py         # interior, initial, boundary samplers
src/pinn/losses.py           # multi-term PINN loss with separate weights
src/pinn/stage3_check.py     # stage 3 smoke check and autograd Laplacian check
src/pinn/autograd_check.py   # analytical PDE residual check with negative control
src/pinn/train.py            # two-stage Adam + optional L-BFGS training
src/pinn/diagnostics.py      # residual slice and loss component plots
src/pinn/export_surface.py   # T_hat export and viewer heatmap data
src/pinn/week2_report.py     # Week 2 verification report builder
viewer/                      # React + Three.js + OrbitControls viewer
viewer/aerotwin_dashboard.html  # standalone Week 3 dashboard (one file, CDN scripts only)
week1_report.json            # Week 1 readiness report
week2_report.json            # Week 2 verification report
```

## 1. Setup

Python environment (Windows):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On Linux/macOS use `.venv/bin/python`.

Viewer environment:

```bash
cd viewer
npm install
```

## 2. Coordinate and schema mapping

Source coordinates are unwrapped cylindrical coordinates in inches:
- `x`: axial position in inch
- `rtheta`: unwrapped circumferential arc length `r * theta` in inch
- `r`: radius in inch

Conversion (see `src/schema_mapping.py`):

```
theta_rad = rtheta / r
x_cart = x
y_cart = r * cos(theta_rad)
z_cart = r * sin(theta_rad)
```

Assumption check: `rtheta` is an arc length, not an angle. At `r = 12.731 in`,
the rotor `rtheta` span is about 1.07 in while the axial chord is about 1.13 in.
Treating `rtheta` as an angle would give an impossible 16 in wrap for a 1.13 in chord.

Run the mapping and refresh the report:

```bash
python -m src.schema_mapping
```

Outputs:
- `data/processed/hpt_geometry_xyz.csv` with `x, y, z, r, theta_rad, rtheta, component, stage, profile`.
- `week1_report.json` with `pinn_temperature_training_ready`.

The geometry is converted from inch to meter with `1 inch = 0.0254 m`. The PINN
physics modules work in SI units. `t` and `T` stay under `missing_fields` until
real transient time and blade wall temperature data are extracted.

## 3. Heat equation and conditions

Defined in `src/pinn/physics.py` (`HeatPDEConfig`). Print the setup summary:

```bash
python -m src.pinn.physics
```

Equation in SI units:

```
dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)
```

Units:
- `T`: K
- `x, y, z`: m
- `t`: s
- `alpha`: m^2/s
- `k`: W/(m*K)
- `rho`: kg/m^3
- `cp`: J/(kg*K)
- `h_conv`: W/(m^2*K)

Baseline properties (nickel-based superalloy, near 800 K):
- `k = 11.4 W/(m*K)`
- `rho = 8190 kg/m^3`
- `cp = 435 J/(kg*K)`
- `alpha = k / (rho * cp) = 3.2e-6 m^2/s`

Initial condition at `t = 0`:

```
T(x, y, z, 0) = 300 K
```

Boundary conditions:
- Blade surface (convection): `-k * dT/dn = h_conv * (T - T_gas)`
  with `h_conv = 1500 W/(m^2*K)` and `T_gas = 1588.669 K`
  (max total temperature at inlet from `EEE-HPT-0.INOUT`).
- Hub and shroud ends (baseline): adiabatic, `dT/dn = 0`.
- Circumferential faces for a full-annulus model: `T(theta + 2*pi) = T(theta)`.

These values are baseline assumptions for setup. They are not calibrated data.

## 4. Samplers, loss terms, and physics checks

Extract the real surface flow fields from the raw Tecplot `SURFDATA.plt` files:

```bash
python -m src.extract_surface_temperature
```

Outputs:
- `data/processed/hpt_surface_flow.csv` with mapped surface points and
  `static_temperature_k`, `wall_temperature_k`, `source_file`, `blade_row`.
- `data/processed/hpt_surface_flow_summary.json` with the data limits.

`WallTemperature[K]` is `0.0` at every raw point. `StaticTemperature[K]` is real
CFD gas-side fluid temperature, not blade metal temperature. No transient `t`
exists. The PINN data loss term stays inactive and readiness stays `False`.

Separate loss weights live in `src/pinn/losses.py`:

```
total = w_pde * L_pde + w_ic * L_ic + w_bc * L_bc + w_data * L_data
```

Each term is a mean squared residual normalized by a characteristic scale.
`w_data` defaults to `0.0`. A non-zero `w_data` with no real data batch raises
an error.

Validation checks (run from the repo root):

```bash
python -m src.pinn.stage3_check
python -m src.pinn.autograd_check
```

Expected result:
- Both checks print `RESULT: PASS` and exit with code 0.

`stage3_check` checks the samplers, the four loss terms, gradient flow, the
`w_data` guard, scaler save/load, and the analytical Laplacian residual.
`autograd_check` compares `heat_residual` with an exact sinusoid solution and
a negative control with the wrong decay rate.

## 5. Training and diagnostic plots

Train the network with Adam and optional L-BFGS refinement:

```bash
python -m src.pinn.train
python -m src.pinn.train --adam-steps 50 --lbfgs-iterations 0
```

Defaults: 1000 Adam steps and 50 L-BFGS iterations, with periodic resampling of
interior, initial, and boundary points. During training, every log step prints
and saves `total`, `pde_loss`, `ic_loss`, `bc_loss`, and `data_loss` separately.
After the run, a validation line shows the same split terms on the last batch.

- `outputs/logs/train_log.csv` and `outputs/logs/train_summary.json`
- `outputs/plots/train_loss_curve.png`
- `outputs/checkpoints/best_model.pt` and `outputs/checkpoints/final_model.pt`
  (written by training; only `final_model.pt` is tracked and `best_model.pt` is ignored by git)

Generate diagnostic plots (after training):

```bash
python -m src.pinn.diagnostics
```

Outputs:
- `outputs/plots/pde_residual_slice.png`: 2D x-z slice of the PDE residual
  magnitude at mid-y and `t = t_final` on the saved checkpoint.
- `outputs/plots/loss_components.png`: log-scale curves for `PDE`, `IC`, `BC`,
  and `data` from `outputs/logs/train_log.csv`. The data term is shown as
  inactive (zero) because `w_data = 0.0`.

The residual slice is a physics diagnostic on the axis-aligned geometry box. It
is not a validation against measured blade temperature. The run is a baseline
physics-only demonstration, and its output range can exceed `T_gas`.

Build the Week 2 verification report:

```bash
python -m src.pinn.week2_report
```

Output: `week2_report.json` with the separate loss logs, training summary,
artifact checks, viewer heatmap metrics, and both physics check results.

## 6. Surface export and viewer heatmap data

Export `T_hat` on the real processed surface:

```bash
python -m src.pinn.export_surface
```

Outputs:
- `data/processed/pinn_surface_temperature.csv` with `T_hat_K` per processed
  surface point at `t = t_final`.
- `data/processed/pinn_surface_temperature_summary.json` with the data limits.
- `viewer/public/pinn_surface_heatmap.json` with a mesh built from the real
  processed blade profile loops, per-vertex `T_hat` at `t = t_final`, and nine
  baseline time frames in `[0, t_final]` for the viewer time slider.

`T_hat` is a PINN prediction from physics, initial condition, and surface
convection only. It is not measured blade temperature. Real wall temperature and
transient time are still missing, so readiness stays `False`. The time frames
are baseline samples; `t_final` is an assumption, not measured time.

## 7. React + Three.js blade viewer

Start the viewer:

```bash
cd viewer
npm run dev
```

Open `http://127.0.0.1:5173`.

The viewer loads `viewer/public/hpt.stl` and uses `OrbitControls`. Buttons:
reset view, auto-rotate, wireframe, heatmap, and four surface finishes (steel,
titanium, chrome, gold). Keys: `R` reset, `A` auto-rotate, `W` wireframe, `H`
heatmap.

Heatmap mode loads `viewer/public/pinn_surface_heatmap.json`. It shows the PINN
prediction on a mesh built from the real processed blade profiles. The Kelvin
legend shows the global temperature range with `min K` and `max K`, and states
that this is a PINN prediction, not measured wall temperature. The time slider
moves between the exported time frames. The metallic finishes are a visual
preview only.

Production build check:

```bash
cd viewer
npm run build
```

The component is `viewer/src/BladeViewer.jsx`.

## 8. Standalone Week 3 dashboard

Open `viewer/aerotwin_dashboard.html` in a browser. It is one static file and
loads Three.js 0.128 and Chart.js 3.9.1 from a CDN. It does not need `npm`.

The dashboard is an engineering console with three tabs and no presentation
slides or Q&A content:

1. **3D Blade Viewer**: the real exported surface payload (`viewer/public/pinn_surface_heatmap.json`)
   with time scrubber over `[0, t_final]`, slice plane, mesh grid, steel /
   titanium / chrome / gold finishes, colormap and annulus blade count, Kelvin
   legend, and compact KPIs from the active run.
2. **Diagnostics & Losses**: real loss chart from `outputs/logs/train_log.csv`,
   the saved plots (`train_loss_curve.png`, `loss_components.png`,
   `pde_residual_slice.png`), the 20,000-point probe table, and the Baseline vs.
   Ablation A / B / C table.
3. **Mesh & Config Inspector**: domain bounds in SI units, `HeatPDEConfig`
   constants, surface point count, thermal penetration depth
   `sqrt(alpha * t_final)` (~1.8 mm), active run metadata (commit, device, seed,
   optimizer steps), and the artifact manifest.

The dashboard embeds a snapshot of real artifacts built by
`python viewer/scripts/build_dashboard.py`. Re-run that script after new
training or diagnostic outputs. `w_data = 0.0` and
`pinn_temperature_training_ready = false` stay visible on every tab.

## 9. Week 3 ablations, diagnostics, and artifact snapshot

Snapshot the locked baseline (does not re-train it):

```bash
python scripts/snapshot_baseline.py
```

This copies `train_log.csv`, `train_summary.json`, `final_model.pt`, and
`train_loss_curve.png` into `outputs/runs/baseline/` and writes
`manifest.json` with where each artifact is written, whether it exists, and
whether git tracks it. Existing baseline copies are never overwritten.
`outputs/checkpoints/best_model.pt` is written by every training run and is
ignored by git; the baseline snapshot keeps `final_model.pt`.

Training flags added for Week 3:

- `--device cpu|cuda` (default `cpu`; model and batches move to the device,
  checkpoint tensors are saved on CPU)
- `--lbfgs-history-size` (default 10)
- `--resample-every 0` means no resampling
- `--lr-schedule none|cosine|step` (default `none`; baseline stays reproducible)
- `--near-surface-fraction` and `--near-surface-offset-m` (default off, offset 3 mm)
- `--w-pde`, `--w-ic`, `--w-bc`, `--w-data` (keep `w_data = 0.0`)

`best_model.pt` is saved at the lowest weighted total loss and
`train_summary.json` records the matching `best_checkpoint_row` (phase, step,
losses).

Diagnostics (`python -m src.pinn.diagnostics`) now mask and count non-finite
residual cells instead of clamping them to the plot floor, run a 20,000-point
probe at `t_final` in the geometry box (T_hat min/max, % outside
`[300, 1588.669] K`, |r| median/p99/max), and write
`outputs/logs/diagnostics_summary.json`.

Run the deterministic ablations (seed 42):

```bash
python scripts/run_week3_ablations.py --only a
python scripts/run_week3_ablations.py --only b
python scripts/run_week3_ablations.py --only c
```

Each run archives `train_log.csv`, `train_summary.json`, `final_model.pt`,
`diagnostics_summary.json`, and `run_meta.json` in `outputs/runs/ablation_<x>/`
and writes plots to `outputs/plots/ablation_<x>/`. The locked baseline files in
`outputs/logs/` and `outputs/checkpoints/` are not touched by the ablations.
Ablation D (GPU benchmark) is recorded only when a CUDA PyTorch build is
installed.

Re-run the winning config through the full pipeline:

```bash
python scripts/run_week3_winner.py
```

This runs train -> diagnostics -> export_surface -> week2_report -> baseline
manifest -> `outputs/runs/week3_comparison.md` -> dashboard rebuild.
