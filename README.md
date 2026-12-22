# Project AeroTwin — DeepXDE Heat Transfer Modeling & IC/BC Parameter Tuning

## 1. DeepXDE Task Scope
This module implements a **Physics-Informed Neural Network (PINN)** using **DeepXDE** to solve transient 2D/3D heat conduction across a turbine blade cross-section while performing **inverse parameter estimation (tuning)** using Initial Conditions (IC), Boundary Conditions (BC), and sparse sensor observations.

---

## 2. Governing PDE & Tunable Parameters

### 2.1 Transient Heat Conduction Equation
\[\rho c_p \frac{\partial T}{\partial t} = k \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right)\]

### 2.2 Learnable / Tunable Physical Parameters (`dde.Variable`)
In inverse mode, unknown thermal parameters are declared as trainable variables optimized alongside network weights:
* **k (`thermal_conductivity`):** Effective blade alloy / Thermal Barrier Coating (TBC) conductivity (\(\text{W/(m}\cdot\text{K)}\)).
* **\(h_{\text{gas}}\) (`h_outer`):** Convective heat transfer coefficient along the hot combustion gas airfoil surface (\(\text{W/(m}^2\cdot\text{K)}\)).
* **\(h_{\text{cool}}\) (`h_inner`):** Convective heat transfer coefficient inside internal cooling channels (\(\text{W/(m}^2\cdot\text{K)}\)).

---

## 3. IC/BC & Sensor Input Definitions

### 3.1 Spatiotemporal Geometry (`GeometryXTime`)
* **Spatial Domain (Ω):** `dde.geometry.CSGDifference` subtracting internal cooling hole circles (`dde.geometry.Disk`) from the outer blade airfoil polygon (`dde.geometry.Polygon`).
* **Time Domain (\([0, t_{\text{max}}]\)):** `dde.geometry.TimeDomain(0.0, T_max)`.
* **Combined Domain:** `geomtime = dde.geometry.GeometryXTime(blade_geom, timedomain)`.

### 3.2 Boundary Conditions (`dde.icbc.RobinBC` & `DirichletBC`)
* **Outer Airfoil Surface (Hot Gas Convection — Robin BC):**
  \[-k \frac{\partial T}{\partial n} = h_{\text{gas}} (T - T_{\text{gas}})\]
  Implemented via `dde.icbc.RobinBC(geomtime, lambda x, T: -(h_gas / k) * (T - T_gas), boundary_outer)`.
* **Internal Cooling Channels (Film/Impingement Cooling — Robin BC):**
  \[-k \frac{\partial T}{\partial n} = h_{\text{cool}} (T - T_{\text{cool}})\]
  Implemented via `dde.icbc.RobinBC(geomtime, lambda x, T: -(h_cool / k) * (T - T_cool), boundary_cooling)`.
* **Blade Root / Hub Interface (Fixed Temperature — Dirichlet BC):**
  \[T(x, y, t) = T_{\text{hub}}\]
  Implemented via `dde.icbc.DirichletBC(geomtime, lambda x: T_hub, boundary_hub)`.

### 3.3 Initial Condition (`dde.icbc.IC`)
* **Uniform or Pre-heated Startup State (t = 0):**
  \[T(x, y, 0) = T_0(x, y)\]
  Implemented via `dde.icbc.IC(geomtime, lambda x: T_init, lambda _, on_initial: on_initial)`.

### 3.4 Sparse Sensor Observations (`dde.icbc.PointSetBC`)
* **Thermocouple / IR Calibration Points:**
  Enforces agreement with measured sensor data \((x_i, y_i, t_i, T_{\text{obs}, i})\) to drive inverse parameter tuning:
  `observe_T = dde.icbc.PointSetBC(sensor_xyt, sensor_T, component=0)`

---

## 4. DeepXDE Implementation & Parameter Tuning Workflow

```python
import deepxde as dde
import numpy as np

# 1. Define trainable parameters (initial guesses)
k = dde.Variable(15.0)        # W/(m·K)
h_gas = dde.Variable(1200.0)  # W/(m²·K)
h_cool = dde.Variable(800.0)  # W/(m²·K)

rho = 8200.0  # kg/m³ (e.g., Inconel 718)
cp = 435.0    # J/(kg·K)
T_gas = 1400.0
T_cool = 600.0
T_init = 300.0

# 2. Define transient heat PDE residual
def heat_pde(x, T):
    dT_t = dde.grad.jacobian(T, x, i=0, j=2)
    dT_xx = dde.grad.hessian(T, x, i=0, j=0)
    dT_yy = dde.grad.hessian(T, x, i=1, j=1)
    return rho * cp * dT_t - k * (dT_xx + dT_yy)

# 3. Geometry & Time Domain (placeholder polygon + cooling hole)
airfoil = dde.geometry.Polygon([[0.0, 0.0], [0.1, 0.02], [0.1, -0.02]])
cooling_hole = dde.geometry.Disk([0.04, 0.0], 0.008)
blade_geom = dde.geometry.CSGDifference(airfoil, cooling_hole)
timedomain = dde.geometry.TimeDomain(0.0, 10.0)
geomtime = dde.geometry.GeometryXTime(blade_geom, timedomain)

# 4. Boundary selectors
def on_outer(x, on_boundary):
    return on_boundary and airfoil.on_boundary(x[:2])

def on_cooling(x, on_boundary):
    return on_boundary and cooling_hole.on_boundary(x[:2])

# 5. IC, BCs, and Sparse Sensor PointSetBC
ic = dde.icbc.IC(geomtime, lambda x: T_init, lambda _, on_initial: on_initial)
bc_outer = dde.icbc.RobinBC(
    geomtime, lambda x, T: -(h_gas / k) * (T - T_gas), on_outer
)
bc_cool = dde.icbc.RobinBC(
    geomtime, lambda x, T: -(h_cool / k) * (T - T_cool), on_cooling
)

# Example sparse sensor array: columns [x, y, t] and [T_measured]
# sensor_xyt = np.array(...)
# sensor_T = np.array(...)
# observe_T = dde.icbc.PointSetBC(sensor_xyt, sensor_T, component=0)

# 6. Assemble TimePDE problem
data = dde.data.TimePDE(
    geomtime,
    heat_pde,
    [ic, bc_outer, bc_cool],  # Append observe_T when sensor data is loaded
    num_domain=4000,
    num_boundary=800,
    num_initial=400,
)

# 7. Network architecture (Fourier features / Tanh MLP)
net = dde.nn.FNN([3] + [64] * 4 +, "tanh", "Glorot normal")
model = dde.Model(data, net)

# 8. Two-stage optimization & parameter tracking
variable_logger = dde.callbacks.VariableValue(
    [k, h_gas, h_cool], period=500, filename="tuned_params.dat"
)

# Stage 1: Adam with loss weights balancing PDE, IC, BCs, and Sensor data
loss_weights = [1.0, 10.0, 1.0, 1.0]
model.compile(
    "adam",
    lr=1e-3,
    loss_weights=loss_weights,
    external_trainable_variables=[k, h_gas, h_cool],
)
model.train(iterations=10000, callbacks=[variable_logger])

# Stage 2: L-BFGS fine-tuning for high-precision convergence
model.compile(
    "L-BFGS",
    loss_weights=loss_weights,
    external_trainable_variables=[k, h_gas, h_cool],
)
losshistory, train_state = model.train(callbacks=[variable_logger])
```

---

## 5. Parameter & Hyperparameter Tuning Strategy

| Tuning Lever | Configuration / Method | Purpose in Turbine Heat Transfer |
| :--- | :--- | :--- |
| **Loss Weights ($w_i$)** | `[w_pde, w_ic, w_bc_outer, w_bc_cool, w_sensor]` | Prevents stiff convective Robin BCs or large temperature scales ($300\text{ K} - 1400\text{ K}$) from dominating PDE residuals. |
| **Non-Dimensionalization** | Scale $T^* = \frac{T - T_{\text{cool}}}{T_{\text{gas}} - T_{\text{cool}}} \in [0, 1]$ | Stabilizes gradients and accelerates convergence of `dde.Variable` parameters ($k, h_{\text{gas}}, h_{\text{cool}}$). |
| **Collocation Sampling** | Residual-based Adaptive Refinement (`RAR`) | Concentrates training points near steep thermal gradients (leading edge and cooling hole walls). |
| **Optimizer Schedule** | `Adam` ($10^{-3} \rightarrow 10^{-4}$) $\rightarrow$ `L-BFGS` | Escapes local minima early, then locks in accurate inverse parameter estimates. |
| **Variable Tracking** | `dde.callbacks.VariableValue(..., period=500)` | Logs convergence trajectories of $k$, $h_{\text{gas}}$, and $h_{\text{cool}}$ across training steps. |

---

## 6. Meridional Flow Prototype Progress (Implemented)

- **Baseline & Tuned Training CLI (`src/train_pinn.py`)**: Added `--loss-weights`, `--lbfgs` (`--lbfgs-maxiter`), and `compute_mass_flux_conservation` (inlet vs. outlet axial flux integral) alongside `dde.data.PDE` (`PassagePolygon`, steady 2D Navier–Stokes at `Re = 100.0`, `FNN([2, 50, 50, 50, 50, 3], "tanh", "Glorot normal")`).
- **Baseline Run (`outputs/baseline_pinn/`, equal weights)**: `5,000` Adam steps (`lr=1e-3`, `threads=1`) reduced total train loss `6.22e-01 → 2.10e-02` (`2.35e-02` test, `225.65 s/1k`, `0` NaNs), with wall BCs accounting for ~82% of final loss.
- **Weighted + L-BFGS Tuned Run (`outputs/tuned_pinn/`, `22-12-2026`)**:
  - Command: `python -u -m src.train_pinn --iterations 5000 --lr 1e-3 --loss-weights 1 1 1 10 10 20 20 5 --lbfgs --lbfgs-maxiter 500 --num-domain 200 --num-boundary 120 --num-test 80 --threads 1 --display-every 1000 --checkpoint-period 1000 --output-dir outputs/tuned_pinn`
  - **Metrics**: `6.16e+00 → 3.40e-02` (Adam 5k, `428.40 s/1k`) → `2.31e-03` train / `2.85e+01` test (L-BFGS step 6000, `507.28 s`), `0` NaNs; `inlet_flux = 1.7903`, `outlet_flux = 0.1260` (`rel_err = 92.96%`).
  - **Diagnostic**: Wall no-slip (`wall_ux = 4.81e-04`, `wall_ur = 5.34e-04`) and throat acceleration improved sharply, while L-BFGS overfit the `200` static interior points (test loss spiked to `28.5`), indicating the next step should increase `num_domain` or enable `PDEPointResampler`.