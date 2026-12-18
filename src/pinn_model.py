from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch

from src.geometry_domain import CoordinateScaler, build_meridional_domain


@dataclass(frozen=True)
class FlowConfig:
    """Non-dimensional flow and coordinate scaling parameters for the 2D meridional PINN."""

    reynolds: float = 100.0
    x_span: float = 10.99997
    r_span: float = 3.662192
    r_min: float = 12.053736
    ref_length: float | None = None
    axisymmetric: bool = False

    def __post_init__(self) -> None:
        if self.reynolds <= 0.0:
            raise ValueError(f"reynolds must be positive, got {self.reynolds}")
        if self.x_span <= 0.0 or self.r_span <= 0.0:
            raise ValueError("Coordinate spans must be positive.")

    @property
    def l_ref(self) -> float:
        # Geometric mean keeps scaled derivatives d/dx_tilde and d/dr_tilde balanced near O(1).
        return float(self.ref_length) if self.ref_length is not None else float(np.sqrt(self.x_span * self.r_span))

    @property
    def inv_scale_x(self) -> float:
        """Chain-rule factor L_ref / x_span mapping d/dx_norm -> d/dx_tilde."""
        return self.l_ref / self.x_span

    @property
    def inv_scale_r(self) -> float:
        """Chain-rule factor L_ref / r_span mapping d/dr_norm -> d/dr_tilde."""
        return self.l_ref / self.r_span

    @classmethod
    def from_scaler(
        cls,
        scaler: CoordinateScaler,
        reynolds: float = 100.0,
        ref_length: float | None = None,
        axisymmetric: bool = False,
    ) -> FlowConfig:
        """Build FlowConfig directly from a fitted CoordinateScaler."""
        spans = scaler.spans
        return cls(
            reynolds=reynolds,
            x_span=float(spans[0]),
            r_span=float(spans[1]),
            r_min=float(scaler.mins[1]),
            ref_length=ref_length,
            axisymmetric=axisymmetric,
        )


def make_navier_stokes_pde(config: FlowConfig) -> Callable[[torch.Tensor, torch.Tensor], list[torch.Tensor]]:
    """Build steady non-dimensional 2D incompressible Navier-Stokes residual function.

    Inputs:
        x: normalized coordinates (N, 2) with columns [x_norm, r_norm] in [0, 1]^2.
        y: dimensionless fields (N, 3) with columns [u_x, u_r, p].

    Returns:
        List of 3 residual tensors [continuity, x_momentum, r_momentum], each (N, 1).
    """
    sx = config.inv_scale_x
    sr = config.inv_scale_r
    inv_re = 1.0 / config.reynolds
    r_min_tilde = config.r_min / config.l_ref
    alpha_r = config.r_span / config.l_ref

    def pde(x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
        ux = y[:, 0:1]
        ur = y[:, 1:2]

        # First-order derivatives wrt physical dimensionless coordinates (x_tilde, r_tilde)
        dux_dx = sx * dde.grad.jacobian(y, x, i=0, j=0)
        dux_dr = sr * dde.grad.jacobian(y, x, i=0, j=1)
        dur_dx = sx * dde.grad.jacobian(y, x, i=1, j=0)
        dur_dr = sr * dde.grad.jacobian(y, x, i=1, j=1)
        dp_dx = sx * dde.grad.jacobian(y, x, i=2, j=0)
        dp_dr = sr * dde.grad.jacobian(y, x, i=2, j=1)

        # Second-order viscous terms via dde.grad.hessian
        d2ux_dx2 = (sx * sx) * dde.grad.hessian(y, x, component=0, i=0, j=0)
        d2ux_dr2 = (sr * sr) * dde.grad.hessian(y, x, component=0, i=1, j=1)
        d2ur_dx2 = (sx * sx) * dde.grad.hessian(y, x, component=1, i=0, j=0)
        d2ur_dr2 = (sr * sr) * dde.grad.hessian(y, x, component=1, i=1, j=1)

        r_cont = dux_dx + dur_dr
        r_mom_x = ux * dux_dx + ur * dux_dr + dp_dx - inv_re * (d2ux_dx2 + d2ux_dr2)
        r_mom_r = ux * dur_dx + ur * dur_dr + dp_dr - inv_re * (d2ur_dx2 + d2ur_dr2)

        if config.axisymmetric:
            r_tilde = r_min_tilde + alpha_r * x[:, 1:2]
            inv_r = 1.0 / r_tilde
            r_cont = r_cont + ur * inv_r
            r_mom_x = r_mom_x - inv_re * (dux_dr * inv_r)
            r_mom_r = r_mom_r - inv_re * (dur_dr * inv_r - ur * (inv_r * inv_r))

        return [r_cont, r_mom_x, r_mom_r]

    return pde


def build_pinn_net(hidden_layers: int = 3, width: int = 32) -> dde.nn.FNN:
    """Construct an FNN mapping (x_norm, r_norm) -> (u_x, u_r, p)."""
    layer_sizes = [2] + [width] * hidden_layers + [3]
    return dde.nn.FNN(layer_sizes, "tanh", "Glorot normal")


def verify_residual_checkpoint(
    bounds_path: str | Path = Path("data/processed/meridional_domain_bounds.json"),
    reynolds: float = 100.0,
    n_points: int = 64,
    seed: int = 42,
) -> dict:
    """Run PDE residual on a dummy tensor input and verify DeepXDE PDE integration."""
    torch.manual_seed(seed)
    dde.config.set_random_seed(seed)

    bounds_file = Path(bounds_path)
    if bounds_file.exists():
        scaler = CoordinateScaler.load(bounds_file)
    else:
        scaler = build_meridional_domain(bounds_out=bounds_file).scaler

    config = FlowConfig.from_scaler(scaler, reynolds=reynolds)
    pde_fn = make_navier_stokes_pde(config)
    net = build_pinn_net()

    # 1. Dummy tensor checkpoint
    x_dummy = torch.rand((n_points, 2), dtype=torch.get_default_dtype(), requires_grad=True)
    y_dummy = net(x_dummy)
    residuals = pde_fn(x_dummy, y_dummy)
    dde.grad.clear()

    if len(residuals) != 3:
        raise AssertionError(f"Expected 3 residual arrays, got {len(residuals)}")

    names = ("continuity", "x_momentum", "r_momentum")
    stats = {}
    for name, res in zip(names, residuals):
        if res.shape != (n_points, 1):
            raise AssertionError(f"Residual {name} expected shape {(n_points, 1)}, got {tuple(res.shape)}")
        if torch.isnan(res).any() or torch.isinf(res).any():
            raise AssertionError(f"Residual {name} contains NaN or Inf values.")
        abs_res = res.detach().abs()
        stats[name] = {
            "shape": tuple(res.shape),
            "rms": float(torch.sqrt(torch.mean(res.detach() ** 2))),
            "max_abs": float(abs_res.max()),
        }

    # 2. Verify integration with DeepXDE PassagePolygon + dde.data.PDE + dde.Model
    domain = build_meridional_domain(bounds_out=None)
    geom = domain.to_deepxde_polygon(normalized=True)
    bc = dde.icbc.DirichletBC(geom, lambda x: 0.0, lambda _, on_b: on_b, component=0)
    data = dde.data.PDE(geom, pde_fn, [bc], num_domain=128, num_boundary=64)
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    losshistory, _ = model.train(iterations=5, display_every=5)

    return {
        "config": {
            "reynolds": config.reynolds,
            "l_ref": config.l_ref,
            "inv_scale_x": config.inv_scale_x,
            "inv_scale_r": config.inv_scale_r,
            "axisymmetric": config.axisymmetric,
        },
        "residual_stats": stats,
        "train_losses": [float(v) for v in losshistory.loss_train[-1]],
    }


def main() -> None:
    report = verify_residual_checkpoint()
    print("Flow config:", report["config"])
    print("Dummy tensor residual check (no NaNs/Infs):")
    for name, info in report["residual_stats"].items():
        print(f"  - {name}: shape={info['shape']}, rms={info['rms']:.4e}, max_abs={info['max_abs']:.4e}")
    print("DeepXDE 5-step smoke losses:", report["train_losses"])


if __name__ == "__main__":
    main()
