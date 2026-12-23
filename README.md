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
  samples `t` and no temperature labels `T`. Do not add fake values to make the
  check pass. The raw CFD surface files contain real temperature fields
  (`StaticTemperature[K]`, `WallTemperature[K]`); extract them in the next step.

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

## 4. React + Three.js blade viewer

The viewer loads `viewer/public/hpt.stl` (copied from the raw CAD STL) and renders
it on a dark stage with studio lighting, a shadow floor, a glowing dial ring,
floating dust, an axis marker, and `OrbitControls`. It has buttons for reset
view, auto-rotate, wireframe, and four surface finishes (steel, titanium,
chrome, gold). Keys: `R` reset, `A` auto-rotate, `W` wireframe.

These finishes are a visual preview only. They do not show temperature data.

```bash
cd viewer
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Production build check:

```bash
npm run build
```

The component is `viewer/src/BladeViewer.jsx`. Week 2 can add temperature heatmap
coloring on top of this mesh scaffold.

## 5. Git cleanup on `mohit-week1`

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
