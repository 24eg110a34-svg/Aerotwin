"""Verify the DeepXDE + PyTorch backend and run a forward pass.

Run from the repo root:
    python -m src.pinn.deepxde_verify

The script:
1. Selects the PyTorch backend and prints library versions.
2. Builds a DeepXDE TimePDE for the heat equation on a normalized box.
3. Compiles the model and runs a forward pass on (x, y, z, t) test points.
4. Checks output shape and finiteness.  It does not train the network.
"""

from __future__ import annotations

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import torch

import deepxde as dde

from src.pinn.physics import HeatPDEConfig


def build_network() -> dde.nn.FNN:
    return dde.nn.FNN([4, 64, 64, 64, 1], "tanh", "Glorot normal")


def pde_residual(x, y, config: HeatPDEConfig, length_scale: float):
    """Normalized-coordinate heat residual used only to verify DeepXDE autograd.

    Inputs are normalized: x_n = (x_si - center) / length_scale, t_n = t / t_final.
    For T(x_n, t_n), the heat equation becomes:
        dT/dt_n * (1/t_final) = alpha / length_scale^2 * laplacian_n(T)
    so the residual is:
        dT/dt_n - alpha * t_final / length_scale^2 * laplacian_n(T)
    """
    dT_dt = dde.grad.jacobian(y, x, i=0, j=3)
    dT_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
    dT_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
    dT_zz = dde.grad.hessian(y, x, component=0, i=2, j=2)
    alpha_norm = config.alpha * config.t_final / (length_scale ** 2)
    return dT_dt - alpha_norm * (dT_xx + dT_yy + dT_zz)


def main() -> None:
    config = HeatPDEConfig()
    backend = getattr(dde.backend, "backend_name", "unknown")
    print(f"torch: {torch.__version__}")
    print(f"deepxde: {dde.__version__}")
    print(f"deepxde backend: {backend}")
    if backend != "pytorch":
        raise RuntimeError(
            "DeepXDE did not select the PyTorch backend. "
            "Set DDE_BACKEND=pytorch before importing deepxde."
        )

    # Normalized unit cube in space and unit time interval.
    space = dde.geometry.Cuboid([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    time_domain = dde.geometry.TimeDomain(0.0, 1.0)
    geom_time = dde.geometry.GeometryXTime(space, time_domain)

    length_scale = 0.5 * (
        config.bounds_si()["x"][1] - config.bounds_si()["x"][0]
    )
    data = dde.data.TimePDE(
        geom_time,
        lambda x, y: pde_residual(x, y, config, length_scale),
        [],
        num_domain=64,
        num_boundary=0,
        num_initial=8,
    )
    net = build_network()
    # Map raw network output to a Kelvin range around the operating window.
    net.apply_output_transform(
        lambda x, y: config.t_initial + (config.t_gas - config.t_initial) * y
    )
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)

    rng = np.random.default_rng(0)
    x_test = rng.uniform(-1.0, 1.0, size=(8, 4)).astype(np.float32)
    prediction = model.predict(x_test)
    prediction = np.asarray(prediction).reshape(-1, 1)

    print("input shape:", x_test.shape)
    print("output shape:", prediction.shape)
    print("T_hat sample [K]:", [round(float(v), 3) for v in prediction[:4, 0]])
    if prediction.shape != (8, 1) or not np.isfinite(prediction).all():
        raise RuntimeError("DeepXDE forward pass returned an invalid output shape or values.")
    print("DeepXDE PyTorch backend and forward pass OK.")


if __name__ == "__main__":
    main()
