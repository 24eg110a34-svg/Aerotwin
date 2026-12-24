# AeroTwin

Turbine-blade digital twin project for the GE EEE two-stage high-pressure turbine (HPT).

Branch: `mohit-week1`

## Week 1 status

Done:
- HPT geometry and CFD files inspected and preprocessed into `data/processed/`.
- 2D Matplotlib geometry plots in `outputs/plots/`.
- Geometry mapped from `(x, rtheta, r)` to 3D Cartesian `(x, y, z)`.
- Readiness report in `week1_report.json`.
- Transient heat equation, initial condition, and boundary conditions defined in `src/pinn/physics.py`.
- Baseline PyTorch network `(x, y, z, t) -> T_hat` in `src/pinn/model.py`.
- DeepXDE PyTorch backend check script in `src/pinn/deepxde_verify.py`.
- React + Three.js blade viewer scaffold in `viewer/`.

Not ready yet:
- `pinn_temperature_training_ready` is `False`. The processed data has no time
  samples `t` and no blade wall temperature labels `T`. Do not add fake values
  to make the check pass. Real surface flow data are extracted to
  `data/processed/hpt_surface_flow.csv`, but `WallTemperature[K]` is `0.0` at
  every raw point and `StaticTemperature[K]` is gas-side fluid temperature, not
  solid blade temperature.

## Project layout

```
data/processed/              # geometry and summary CSV files
data/processed/hpt_geometry_xyz.csv  # mapped 3D Cartesian geometry (inch)
outputs/                     # plots, logs, checkpoints
src/data_inspection.py       # raw CFD/CAD file discovery
src/data_preprocessing.py    # geometry parsing and cleaning
src/visualization.py         # 2D Matplotlib plots
src/schema_mapping.py        # (x, rtheta, r) -> (x, y, z) and readiness report
src/pinn/physics.py          # heat PDE, units, IC, BC, torch residual
src/pinn/model.py            # baseline PyTorch MLP (tanh or SiLU)
src/pinn/deepxde_verify.py   # DeepXDE PyTorch backend smoke check
src/pinn/samplers.py         # interior, initial, boundary samplers
src/pinn/losses.py           # multi-term PINN loss with separate weights
src/pinn/train.py            # two-stage Adam + optional L-BFGS training
src/pinn/export_surface.py   # T_hat export and viewer heatmap data
viewer/                      # React + Three.js + OrbitControls viewer
week1_report.json            # Week 1 readiness report
```

## Python setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On Linux/macOS use `.venv/bin/python`.

## 1. Coordinate and schema mapping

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

Handling `t` and `T` without fake labels:
- `t` is the transient time coordinate in seconds.
- `T` is the temperature target in kelvin.
- Both are listed under `missing_fields` until real data is extracted.
- The network input schema is `(x, y, z, t)` and the target is `T`.
- Raw CFD files `data/raw/EEE-HPT-2_Stage/ads_results/EEE-HPT-*-SURFDATA.plt`
  contain `StaticTemperature[K]` and `WallTemperature[K]` with `X, Y, Z`.
  Use those as the source for `T`; record real transient time levels for `t`.

If the model uses SI units, convert geometry from inch to meter with
`1 inch = 0.0254 m`. The PINN physics modules work in SI units.

## 2. Heat equation and conditions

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

## 3. Baseline PyTorch and DeepXDE network

PyTorch MLP demo (inputs: physical `x, y, z` in m and `t` in s; output: `T_hat` in K):

```bash
python -m src.pinn.model
```

DeepXDE PyTorch backend check and forward pass:

```bash
python -m src.pinn.deepxde_verify
```

The DeepXDE script builds a `TimePDE` on a normalized box, compiles it, and checks
the forward pass output shape and finiteness. It does not train the network.

## 4. Stage 3: samplers and multi-term PINN loss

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

Samplers live in `src/pinn/samplers.py`:
- Interior collocation points: uniform in the axis-aligned box that bounds the
  processed blade geometry and in `t` in `[0, t_final]`. No solid volume mesh
  exists, so some points can lie outside the blade.
- Initial-condition points: same spatial box at `t = 0`, target `T_initial`.
- Boundary-condition points: real processed blade surface points with outward
  unit normals estimated per blade profile. Only the blade-surface convection
  Robin BC is sampled.
- Data reference: reads real wall temperature only if it is positive and a time
  column exists. It reports the current limits honestly.

Separate loss weights live in `src/pinn/losses.py`:

```
total = w_pde * L_pde + w_ic * L_ic + w_bc * L_bc + w_data * L_data
```

Each term is a mean squared residual normalized by a characteristic scale.
`w_data` defaults to `0.0`. A non-zero `w_data` with no real data batch raises
an error.

Run the samplers and loss smoke check:

```bash
python -m src.pinn.samplers
python -m src.pinn.stage3_check
```

## 5. Stage 4: two-stage PINN training

Train the network with Adam and optional L-BFGS refinement:

```bash
python -m src.pinn.train
python -m src.pinn.train --adam-steps 50 --lbfgs-iterations 0
```

Defaults: 1000 Adam steps and 50 L-BFGS iterations, with periodic resampling of
interior, initial, and boundary points. The data weight is `0.0` because real
blade wall temperature and transient time are missing.

Outputs:
- `outputs/logs/train_log.csv` and `outputs/logs/train_summary.json`.
- `outputs/plots/train_loss_curve.png`.
- `outputs/checkpoints/best_model.pt` and `outputs/checkpoints/final_model.pt`.

The run is a baseline physics-only demonstration. It is not a validated thermal
prediction. Its output range can exceed `T_gas` because training is short and
data-free.

## 6. Stage 5: export T_hat and viewer heatmap

Export `T_hat` on the real processed surface at `t = t_final`:

```bash
python -m src.pinn.export_surface
```

Outputs:
- `data/processed/pinn_surface_temperature.csv` with `T_hat_K` per processed
  surface point.
- `data/processed/pinn_surface_temperature_summary.json` with the data limits.
- `viewer/public/pinn_surface_heatmap.json` with a mesh built from the real
  processed blade profile loops and per-vertex `T_hat` values.

`T_hat` is a PINN prediction from physics, initial condition, and surface
convection only. It is not measured blade temperature. Real wall temperature and
transient time are still missing, so readiness stays `False`.

## 7. React + Three.js blade viewer

The viewer loads `viewer/public/hpt.stl` (copied from the raw CAD STL) and renders
it on a dark stage with studio lighting, a shadow floor, a glowing dial ring,
floating dust, an axis marker, and `OrbitControls`. It has buttons for reset
view, auto-rotate, wireframe, heatmap, and four surface finishes (steel,
titanium, chrome, gold). Keys: `R` reset, `A` auto-rotate, `W` wireframe,
`H` heatmap.

The Heatmap mode loads `viewer/public/pinn_surface_heatmap.json` and shows
`T_hat` on a mesh built from the real processed blade profiles. The legend and
note state that this is a PINN prediction, not measured wall temperature. The
metallic finishes are a visual preview only.

```bash
cd viewer
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Production build check:

```bash
npm run build
```

The component is `viewer/src/BladeViewer.jsx`.

## 8. Git cleanup on `mohit-week1`

Rename the README typo:

```bash
git mv RREADME.md README.md
```

Stage the new Week 1 files and commit:

```bash
git add .gitignore requirements.txt README.md week1_report.json \
        data/processed/hpt_geometry_xyz.csv \
        src/schema_mapping.py src/pinn \
        viewer
git status
git commit -m "Close out Week 1 deliverables for geometry mapping, PINN setup, and 3D viewer"
```

Do not push until the team review is done.
