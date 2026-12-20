# AeroTwin — Detailed Daily Progress Log

A day-by-day record of the setup, architecture decisions, bugs caught, fixes applied, commands executed, verified metrics, and generated artifacts for the 2D High-Pressure Turbine (HPT) Physics-Informed Neural Network (PINN) prototype.

---

## Day 1 — `14-12-2026`: DeepXDE Setup, Domain Lock & Coordinate Normalization

### Goals
- Install and verify DeepXDE with a PyTorch backend on the local machine.
- Lock a single 2D prototype domain from the processed HPT geometry CSVs.
- Normalize physical coordinates into `[0, 1]^2` while saving min/max bounds for later denormalization.
- Generate a visual checkpoint plot with all four passage boundaries clearly separated.

### Work Completed
1. **Environment & DeepXDE Verification (`src/verify_deepxde.py`)**
   - Identified the active Python environment as Python 3.11.9 (`torch 2.6.0+cpu`, CUDA unavailable — CPU execution).
   - Installed `deepxde==1.15.1` via `pip` (`pyaml-26.7.0`, `scikit-optimize-0.10.2` dependencies).
   - Wrote a 20-line sanity script (`src/verify_deepxde.py`) that sets `DDE_BACKEND=pytorch`, builds a 1D `dde.geometry.Interval(0, 1)`, solves the Poisson equation $-u'' = \pi^2 \sin(\pi x)$ with Dirichlet BCs $u(0) = u(1) = 0$ using `dde.grad.hessian` and `FNN([1, 32, 32, 1], "tanh", "Glorot normal")`.
   - **Observed result**:
     - `DeepXDE 1.15.1 | backend=pytorch | torch=2.6.0+cpu | device=cpu`
     - Step `0` train loss `4.60e+01` (PDE) / `1.32e-02` (BC) → Step `200` `1.34e+00` / `3.02e-01` (`final_loss=1.644e+00`, `u(0.5)=1.2410`, train time `6.51 s`).

2. **Locked 2D Prototype Domain (`src/geometry_domain.py`)**
   - Selected the **2D meridional `(x, r)` passage** from `data/processed/hub_geometry.csv` (`1,000` points, `theta = 0.0`) and `data/processed/shroud_geometry.csv` (`100` points, `theta = 0.0`).
   - **Data quirk caught**: Both CSVs contained leading AppleDouble metadata header columns (`mac os x ... com.apple.provenance`) followed by `source_file, # x, r, theta`. Implemented `read_xr_csv` with `_find_coord_column` to locate `# x` / `x` and `r` safely, coerce to numeric, drop NaNs/duplicates, and sort ascending by `x`.
   - Built `MeridionalDomain` separating the boundary into four distinct edges:
     - **Hub wall**: `1,000` points, physical `x ∈ [247.000030, 258.000000]`, `r ∈ [12.053736, 12.825025]`
     - **Shroud wall**: `100` points, physical `x ∈ [247.000080, 258.000000]`, `r ∈ [14.400299, 15.715928]`
     - **Inlet**: straight segment connecting `hub[0]` to `shroud[0]` (`x` gap `0.00005` between hub & shroud start)
     - **Outlet**: straight segment connecting `hub[-1]` to `shroud[-1]` (both at `x = 258.0`)

3. **Coordinate Normalization & Bounds Persistence (`CoordinateScaler`)**
   - Implemented `CoordinateScaler` with `fit`, `to_normalized` (`transform`), `to_physical` (`inverse_transform`), `save`, and `load` methods.
   - Mapped `(x, r)` linearly into `[0, 1]^2` and saved physical min/max bounds to `data/processed/meridional_domain_bounds.json`:
     - `x`: `min = 247.00003`, `max = 258.0`
     - `r`: `min = 12.053736`, `max = 15.715928`
   - Verified round-trip inverse scaling (`CoordinateScaler.load(...).to_physical(norm_hub)`) with **`0.000e+00`** max absolute error.
   - Verified DeepXDE polygon construction (`dde.geometry.Polygon`) and sampled 100 interior points cleanly.

4. **Normalized Domain Checkpoint Plot (`src/visualization.py`)**
   - Added `plot_normalized_domain(...)` (preserving existing `plot_geometry(...)`) and generated `data/processed/normalized_meridional_domain.png` showing the shaded fluid domain and clearly separated **Hub**, **Shroud**, **Inlet**, and **Outlet** edges in `[0, 1]^2`.

### Commands Run
```powershell
python src/verify_deepxde.py
$env:DDE_BACKEND="pytorch"
python -m src.geometry_domain
```

### Artifacts Created / Updated
- `src/verify_deepxde.py`
- `src/geometry_domain.py`
- `src/visualization.py`
- `data/processed/meridional_domain_bounds.json`
- `data/processed/normalized_meridional_domain.png`
- `README.md` (concise bulleted summary)

---

## Day 2 — `16-12-2026`: Closed Spatial & Space-Time Domain + Sampling Verification

### Goals
- Build the closed 2D DeepXDE spatial domain using `dde.geometry.Polygon` and add unsteady support via `TimeDomain` + `GeometryXTime`.
- Sample interior collocation points (`random_points`) and boundary points (`random_boundary_points`).
- Visually and numerically verify that interior points stay strictly inside the passage and boundary points align cleanly with all four edges.

### Bug Caught & Root Cause
- On our 1,100-vertex meridional polygon (`1,000` hub points + `100` shroud points), DeepXDE 1.15.1's built-in `Polygon.random_boundary_points(200)` returned **165 / 200 points OFF the boundary** (even in `float64`: 153 / 200 failed `on_boundary`).
- **Root cause**: DeepXDE's implementation uses `if l > l1:` instead of `while l > l1:` when stepping through polygon segments. When consecutive sorted arc-length samples jump by more than one tiny hub segment (`~0.001`), the cursor only advances by one edge and extrapolates `(l - l0) * v + vertices[i]` straight off the wall into space.

### Work Completed
1. **`PassagePolygon` Subclass (`src/geometry_domain.py`)**
   - Subclassed `dde.geometry.Polygon` inside `MeridionalDomain.to_deepxde_polygon()` and overrode `random_boundary_points` with `while length > l1 and i < self.nvertices - 2:` so multi-segment jumps stay exact without downsampling or losing wall fidelity.
   - Confirmed **`400 / 400`** boundary points pass `poly.on_boundary(...)` after the fix.

2. **Unsteady Space-Time Support**
   - Added `MeridionalDomain.to_deepxde_spacetime(t_bounds=(0.0, 1.0), normalized=True)` wrapping `PassagePolygon` with `dde.geometry.TimeDomain` and `dde.geometry.GeometryXTime`.

3. **Edge Classification & Verification (`sample_and_verify`)**
   - Added `_min_distance_to_polyline(points, polyline)` and `MeridionalDomain.classify_boundary_points(points, normalized=True)`.
   - Ran `sample_and_verify(n_domain=1200, n_boundary=600, time_bounds=(0.0, 1.0))` (seed `42`):
     - **Interior points**: `1,200 / 1,200` strictly passed `poly.inside(...)`.
     - **Boundary points**: `600 / 600` passed `poly.on_boundary(...)`, distributed across edges as: `hub: 186`, `shroud: 176`, `inlet: 111`, `outlet: 127`.
     - **Max distance to assigned edge**: **`2.644e-08`** (float32 machine precision).
     - **`GeometryXTime` check**: interior shape `(200, 3)`, boundary shape `(100, 3)`, `t_range: (0.01277, 0.99890)`.

4. **Sampling Overlay Checkpoint Plot (`src/visualization.py`)**
   - Added `plot_sampled_domain(...)` and generated `data/processed/sampled_meridional_domain.png`, overlaying 1,200 interior samples and color-coded boundary markers for Hub, Shroud, Inlet, and Outlet. Visually inspected and confirmed clean alignment with zero overlap.

5. **Git Commit & Push**
   - Committed and pushed to `origin/feature/pc-branch` as commit **`5ac2b4b`** (`Build spatial/space-time domain and verify DeepXDE sampling`).
   - Note: Configured push with `git -c http.sslBackend=openssl push origin feature/pc-branch` so Git honors the environment CA bundle (`GIT_SSL_CAINFO`).

### Commands Run
```powershell
$env:DDE_BACKEND="pytorch"
python -m src.geometry_domain
git add README.md src/geometry_domain.py src/visualization.py data/processed/sampled_meridional_domain.png
git commit -m "Build spatial/space-time domain and verify DeepXDE sampling"
git -c http.sslBackend=openssl push origin feature/pc-branch
```

### Artifacts Created / Updated
- `src/geometry_domain.py` (`PassagePolygon`, `to_deepxde_spacetime`, `_min_distance_to_polyline`, `classify_boundary_points`, `sample_and_verify`)
- `src/visualization.py` (`plot_sampled_domain`)
- `data/processed/sampled_meridional_domain.png`
- `README.md` (`16-12-2026` entry)

---

## Day 3 — `18-12-2026`: Non-Dimensional Navier–Stokes PDE Residual & Checkpoint

### Goals
- Implement the governing PDE residual function in `src/pinn_model.py` using `dde.grad.jacobian` and `dde.grad.hessian`.
- Non-dimensionalize viscosity and coordinate derivatives so all residual terms sit on a similar order of magnitude (`~10^0`).
- Verify the residual runs cleanly on a dummy tensor input with the expected output count and zero `NaN`s/`Inf`s, plus smoke-test inside `dde.data.PDE`.

### Work Completed
1. **Physics & Non-Dimensionalization (`src/pinn_model.py`)**
   - Defined `FlowConfig` dataclass holding Reynolds number (`reynolds = 100.0`), coordinate spans loaded from `CoordinateScaler`, and `axisymmetric: bool = False` toggle for future cylindrical curvature terms.
   - Chose geometric-mean reference length $L_{\text{ref}} = \sqrt{L_x L_r} \approx 6.3470$ to balance chain-rule factors near $O(1)$:
     - `inv_scale_x = L_ref / x_span ≈ 0.5770`
     - `inv_scale_r = L_ref / r_span ≈ 1.7331`
   - Implemented `make_navier_stokes_pde(config)` returning `[r_cont, r_mom_x, r_mom_r]` for steady 2D incompressible Navier–Stokes with outputs `[u_x, u_r, p]`:
     - Continuity: $\partial u_x / \partial \tilde{x} + \partial u_r / \partial \tilde{r} = 0$
     - $x$-momentum: $u_x \partial_{\tilde{x}} u_x + u_r \partial_{\tilde{r}} u_x + \partial_{\tilde{x}} p - \frac{1}{\mathrm{Re}}(\partial_{\tilde{x}\tilde{x}} u_x + \partial_{\tilde{r}\tilde{r}} u_x) = 0$
     - $r$-momentum: $u_x \partial_{\tilde{x}} u_r + u_r \partial_{\tilde{r}} u_r + \partial_{\tilde{r}} p - \frac{1}{\mathrm{Re}}(\partial_{\tilde{x}\tilde{x}} u_r + \partial_{\tilde{r}\tilde{r}} u_r) = 0$
     - Optional `axisymmetric=True` adds cylindrical $1/\tilde{r}$ terms (safe since physical $r \ge 12.05$).

2. **Dtype Mismatch Bug Caught & Fixed (`src/geometry_domain.py`)**
   - When integrating `PassagePolygon` into `dde.data.PDE` + `dde.Model`, training raised:
     `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float`
   - **Root cause**: Python float arithmetic (`l0 = 0.0`) inside `PassagePolygon.random_boundary_points` promoted the returned boundary array to `float64`, causing `dde.data.PDE` to upcast the stacked `train_x` to `Double` while `dde.nn.FNN` weights were `float32`.
   - **Fix**: Cast returned points with `.astype(dde.config.real(np), copy=False)` in `PassagePolygon.random_boundary_points`, and set `x_dummy` in `verify_residual_checkpoint` to `torch.get_default_dtype()`.

3. **Residual & DeepXDE Checkpoint (`verify_residual_checkpoint`)**
   - Tested on dummy input `(64, 2)` (`requires_grad=True`) through `FNN([2, 32, 32, 32, 3], "tanh", "Glorot normal")`:
     - Returned 3 arrays, each shape `(64, 1)`, zero `NaN`s / `Inf`s:
       - `continuity`: `rms = 1.9279e-01`, `max_abs = 2.2846e-01`
       - `x_momentum`: `rms = 4.9326e-02`, `max_abs = 7.1976e-02`
       - `r_momentum`: `rms = 4.8991e-01`, `max_abs = 5.3938e-01`
   - Ran a 5-step DeepXDE `PassagePolygon` + `dde.data.PDE` smoke test cleanly (`train_losses`: `[2.32e-03, 3.04e-03, 1.62e-03, 6.18e-03]`, total `1.32e-02`).
   - Re-ran `python -m src.geometry_domain` after the dtype fix — all assertions passed (`max edge dist: 5.183e-08`).

4. **Git Commit**
   - Committed locally to `feature/pc-branch` as commit **`e59d515`** (`Add non-dimensional Navier-Stokes PDE residual and checkpoint`).

### Commands Run
```powershell
$env:DDE_BACKEND="pytorch"
python -m src.pinn_model
python -m src.geometry_domain
git add README.md src/geometry_domain.py src/pinn_model.py
git commit -m "Add non-dimensional Navier-Stokes PDE residual and checkpoint"
```

### Artifacts Created / Updated
- `src/pinn_model.py` (`FlowConfig`, `make_navier_stokes_pde`, `build_pinn_net`, `verify_residual_checkpoint`)
- `src/geometry_domain.py` (dtype cast fix in `PassagePolygon.random_boundary_points`)
- `README.md` (`18-12-2026` entry)

---

## Day 4 — `19-12-2026`: Full Model Wiring & 5,000-Iteration Adam Baseline

### Goals
- Push commit `e59d515` to `origin/feature/pc-branch`.
- Combine geometry, PDE residual, and boundary conditions into `dde.data.PDE` with a 4–6 hidden layer, 50–64 neuron `tanh` FNN (`Glorot normal`).
- Create `src/train_pinn.py`, train 5,000 iterations with Adam (`lr = 1e-3`), verify stability (no NaNs), measure runtime per 1,000 steps, save checkpoints, and export `losshistory` + `train_state`.

### Work Completed
1. **Pushed Day 3 Commit**
   - Pushed `e59d515` to `origin/feature/pc-branch` (`5ac2b4b..e59d515`).

2. **Full Model & Boundary Conditions (`src/pinn_model.py`)**
   - Added `build_boundary_conditions(domain, edge_tol=1e-5)` defining 5 Dirichlet BCs over the normalized passage:
     - `inlet_ux`: parabolic profile $4 s (1 - s)$ peaking at `1.0` (matches zero velocity at hub/shroud corners)
     - `inlet_ur`: `0.0`
     - `wall_ux`: `0.0` (no-slip on hub and shroud)
     - `wall_ur`: `0.0` (no-slip on hub and shroud)
     - `outlet_p`: `0.0` (reference gauge pressure)
   - Added `build_pinn_data(...)` wiring `PassagePolygon`, `make_navier_stokes_pde`, and BCs into `dde.data.PDE`.
   - Updated `build_pinn_net(hidden_layers=4, width=50)` default to `FNN([2, 50, 50, 50, 50, 3], "tanh", "Glorot normal")`.

3. **CPU Thread Scaling Benchmark & Training Script (`src/train_pinn.py`)**
   - Benchmarked 20 steps with `num_domain=300, num_boundary=160` (`train_x: (749, 2)`):
     - Default `4` threads: `10.01 s` (`500.7 s/1k`)
     - **`1` thread** (`torch.set_num_threads(1)`): **`6.89 s` (`344.4 s/1k`) — `1.45×` faster** (eliminated OpenMP thread-sync overhead on small `50×50` matmuls).
   - Built `src/train_pinn.py` with:
     - CLI flags (`--iterations`, `--lr`, `--reynolds`, `--hidden-layers`, `--width`, `--num-domain`, `--num-boundary`, `--num-test`, `--threads`, `--checkpoint-period`, `--display-every`, `--seed`, `--axisymmetric`, `--output-dir`).
     - BC anchor count validation (asserts every edge predicate receives `> 0` points).
     - `StepTimerCallback` logging elapsed wall time & `s/1k steps` with `flush=True`.
     - `dde.callbacks.ModelCheckpoint` saving every 1,000 steps + final `model.save(...)`.
     - Finite-loss assertions checking all train/test losses for `NaN`/`Inf`.
     - `dde.saveplot(losshistory, train_state, issave=True, isplot=False, output_dir=...)` exporting `loss.dat`, `train.dat`, `test.dat`.
     - JSON summary export (`training_summary.json`) and plot generation (`loss_history.png`, `flow_field.png` via `src/visualization.py`).

4. **5,000-Iteration Baseline Run Results (`outputs/baseline_pinn/`)**
   - Config: `device=cpu`, `threads=1`, `layers=[2, 50, 50, 50, 50, 3]`, `Re=100.0`, `num_domain=200`, `num_boundary=100`, `num_test=80`, Adam `lr=1e-3`, BC anchors `{'inlet': 38, 'wall': 118, 'outlet': 22}`.
   - **Stability**: **0 NaNs / Infs** across all iterations.
   - **Runtime**: compile `23.25 s`, total train **`1128.25 s`** (`~18m 48s`), average **`225.65 s` per 1,000 steps**:
     - `0–1k`: `238.11 s` | `1k–2k`: `250.88 s` | `2k–3k`: `193.45 s` | `3k–4k`: `184.45 s` | `4k–5k`: `261.14 s`
   - **Loss progression** (total train loss reduced **~30×** from `6.22e-01` → `2.10e-02`):

| Step | Continuity | `x`-Mom | `r`-Mom | Inlet `u_x` | Inlet `u_r` | Wall `u_x` | Wall `u_r` | Outlet `p` | Total Train | Total Test |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `2.83e-02` | `1.48e-02` | `2.83e-03` | `4.88e-01` | `5.97e-03` | `1.39e-02` | `2.55e-02` | `4.34e-02` | `6.22e-01` | `6.23e-01` |
| 1000 | `1.69e-03` | `8.17e-04` | `1.01e-03` | `3.11e-03` | `9.61e-04` | `9.18e-03` | `1.12e-02` | `2.59e-06` | `2.80e-02` | `2.87e-02` |
| 2000 | `1.08e-03` | `1.00e-03` | `7.05e-04` | `1.82e-03` | `4.58e-04` | `5.13e-03` | `1.30e-02` | `3.10e-06` | `2.32e-02` | `2.52e-02` |
| 3000 | `9.21e-04` | `8.24e-04` | `3.39e-04` | `1.31e-03` | `3.41e-04` | `5.00e-03` | `1.32e-02` | `4.26e-07` | `2.20e-02` | `2.39e-02` |
| 4000 | `1.10e-03` | `7.96e-04` | `2.55e-04` | `1.26e-03` | `3.89e-04` | `4.72e-03` | `1.29e-02` | `1.02e-06` | `2.14e-02` | `2.39e-02` |
| 5000 | `1.01e-03` | `9.13e-04` | `2.63e-04` | `1.23e-03` | `4.13e-04` | `4.67e-03` | `1.25e-02` | `9.76e-07` | `2.10e-02` | `2.35e-02` |

5. **Post-Run Bug Fix & End-to-End Verification**
   - After the 5,000-step run finished saving all checkpoints, logs, and plots, `src/train_pinn.py` hit `TypeError: 'numpy.float32' object is not iterable` when formatting `train_state.best_loss_train` (DeepXDE stores it as a scalar sum rather than a list).
   - Fixed with `float(np.sum(train_state.best_loss_train))` / `best_loss_test`, wrote `outputs/baseline_pinn/training_summary.json` from the completed run logs, and verified the patched script exits `0` via a 2-step smoke test in scratch storage.

6. **Diagnostic Findings from Plots (`loss_history.png`, `flow_field.png`)**
   - With equal `1:1` loss weights, `wall_ur` (`1.25e-02`) and `wall_ux` (`4.67e-03`) account for **~82%** of the final total loss, while the PDE residual sum sits at `2.19e-03`.
   - Near the contracting inlet throat, radial velocity `u_r` leaks across the hub/shroud walls and `u_x` decays downstream.
   - **Recommended next steps**: Upweight wall/inlet BCs (`loss_weights`), add an L-BFGS polish stage after Adam, check mass-flux conservation ($\int r u_x \, dr$) from inlet to outlet, and optionally integrate real CFD operating conditions / `PointSetBC` anchors.

### Commands Run
```powershell
git -c http.sslBackend=openssl push origin feature/pc-branch
$env:DDE_BACKEND="pytorch"
python -u -m src.train_pinn --iterations 5000 --lr 1e-3 --num-domain 200 --num-boundary 100 --num-test 80 --threads 1 --display-every 1000 --checkpoint-period 1000
```

### Artifacts Created / Updated
- `src/pinn_model.py` (`build_boundary_conditions`, `build_pinn_data`, `4×50` default `build_pinn_net`)
- `src/train_pinn.py`
- `src/visualization.py` (`plot_loss_history`, `plot_flow_field`)
- `outputs/baseline_pinn/checkpoints/pinn_ckpt-1000.pt` … `pinn_ckpt-5000.pt`, `pinn_final-5000.pt`
- `outputs/baseline_pinn/loss.dat`, `train.dat`, `test.dat`
- `outputs/baseline_pinn/training_summary.json`
- `outputs/baseline_pinn/loss_history.png`, `flow_field.png`
- `README.md` (`19-12-2026` entry)
