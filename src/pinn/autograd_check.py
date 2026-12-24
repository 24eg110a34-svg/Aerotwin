"""Analytical autograd check for the transient heat-equation residual.

Use a smooth function that solves the heat equation exactly:

    T(x, y, z, t) = T0 + A * exp(-alpha * k^2 * t)
                    * sin(kx * x) * sin(ky * y) * sin(kz * z)

    k^2 = kx^2 + ky^2 + kz^2

Then dT/dt = alpha * laplacian(T), so the PDE residual

    r = dT/dt - alpha * (dT_xx + dT_yy + dT_zz)

must be close to zero.  A second function with the wrong decay rate gives a
clearly non-zero residual.  This negative control proves the check detects a
broken physics residual.

Run from the repo root:
    python -m src.pinn.autograd_check
"""

from __future__ import annotations

import sys

import torch
from torch import nn

from src.pinn.physics import HeatPDEConfig, heat_residual

SEED = 0
NUM_POINTS = 512
REL_TOL = 1e-8
NEGATIVE_MIN_REL = 1e-2

# Spatial wave numbers [rad/m] and amplitude [K].
KX, KY, KZ = 25.0, 15.0, 20.0
AMPLITUDE = 200.0


class ExactHeatSolution(nn.Module):
    """Smooth analytical solution of the 3D transient heat equation.

    decay_scale multiplies alpha*k^2.  A value of 1.0 solves the PDE exactly;
    other values are used for the negative control.
    """

    def __init__(self, config: HeatPDEConfig, decay_scale: float = 1.0):
        super().__init__()
        self.t_initial = float(config.t_initial)
        self.amplitude = float(AMPLITUDE)
        self.kx = float(KX)
        self.ky = float(KY)
        self.kz = float(KZ)
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.decay = float(config.alpha) * self.k2 * float(decay_scale)

    def forward(self, x, y, z, t):
        spatial = (
            torch.sin(self.kx * x)
            * torch.sin(self.ky * y)
            * torch.sin(self.kz * z)
        )
        return self.t_initial + self.amplitude * torch.exp(-self.decay * t) * spatial


def _sample_points(config: HeatPDEConfig) -> tuple[torch.Tensor, ...]:
    bounds = config.bounds_si()
    generator = torch.Generator().manual_seed(SEED)
    coords = []
    for key in ("x", "y", "z", "t"):
        low, high = bounds[key]
        values = torch.rand(NUM_POINTS, 1, generator=generator, dtype=torch.float64)
        coords.append((low + (high - low) * values).requires_grad_(True))
    return tuple(coords)


def _max_residual(model: nn.Module, config: HeatPDEConfig) -> tuple[float, float]:
    """Return (max abs residual, max relative residual) over sample points."""
    x, y, z, t = _sample_points(config)
    residual = heat_residual(model, x, y, z, t, config.alpha).detach()

    # Characteristic scale of dT/dt for the exact solution.
    scale = AMPLITUDE * config.alpha * (KX**2 + KY**2 + KZ**2)
    max_abs = float(residual.abs().max())
    max_rel = max_abs / scale
    return max_abs, max_rel


def main() -> int:
    config = HeatPDEConfig()
    print(f"alpha = {config.alpha:.6e} m^2/s")
    print(f"k^2   = {KX**2 + KY**2 + KZ**2:.1f} 1/m^2")
    print(f"points = {NUM_POINTS} (float64, autograd with create_graph=True)")

    exact = ExactHeatSolution(config, decay_scale=1.0).double()
    max_abs, max_rel = _max_residual(exact, config)
    print(f"exact solution:   max |residual| = {max_abs:.3e} K/s, relative = {max_rel:.3e}")
    exact_pass = max_rel < REL_TOL

    wrong = ExactHeatSolution(config, decay_scale=1.25).double()
    neg_abs, neg_rel = _max_residual(wrong, config)
    print(f"negative control: max |residual| = {neg_abs:.3e} K/s, relative = {neg_rel:.3e}")
    negative_pass = neg_rel > NEGATIVE_MIN_REL

    ok = exact_pass and negative_pass
    print(f"exact residual near zero: {exact_pass}")
    print(f"negative control detected: {negative_pass}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
