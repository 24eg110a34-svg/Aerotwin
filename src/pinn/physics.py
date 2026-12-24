"""Transient heat equation setup for the AeroTwin HPT blade.

Physical model (SI units throughout the PINN residual):

    dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

    T      temperature                    [K]
    x,y,z  Cartesian position             [m]
    t      time                           [s]
    alpha  thermal diffusivity = k/(rho*cp) [m^2/s]
    k      thermal conductivity           [W/(m*K)]
    rho    density                        [kg/m^3]
    cp     specific heat capacity         [J/(kg*K)]

Initial condition (t = 0):
    T(x, y, z, 0) = T_initial                    [K]

Boundary conditions:
    Blade surface (convection / Robin):
        -k * dT/dn = h_conv * (T - T_gas)        [W/m^2]
        with n the outward unit normal.
    Hub and shroud ends (baseline assumption, adiabatic):
        dT/dn = 0
    Periodic circumferential faces (full-annulus model):
        T(theta + 2*pi) = T(theta), used when the sector wraps the annulus.

The material properties below are typical nickel-based superalloy values.
They are baseline assumptions for setup, not calibrated data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

INCH_TO_M = 0.0254

# Domain around the processed HPT blade geometry.  x, y, z are in inches.
DEFAULT_BOUNDS_IN = {
    "x": (248.25, 255.82),
    "y": (12.07, 15.02),
    "z": (-2.43, 0.49),
}


@dataclass(frozen=True)
class HeatPDEConfig:
    """Configuration for the transient heat equation and its conditions."""

    # Representative IN718-class properties near 800 K.
    k: float = 11.4              # W/(m*K)
    rho: float = 8190.0          # kg/m^3
    cp: float = 435.0            # J/(kg*K)
    alpha: float = 3.200e-6      # m^2/s  (= k/(rho*cp) = 3.200e-6)

    # Initial condition.
    t_initial: float = 300.0     # K

    # Blade-surface convection boundary condition.
    # t_gas comes from EEE-HPT-0.INOUT: MAX. TOTAL TEMP. AT INLET = 1588.669 K.
    t_gas: float = 1588.669      # K
    h_conv: float = 1500.0       # W/(m^2*K)

    # Time window for the transient problem.
    t_final: float = 1.0         # s

    bounds_in: dict = field(default_factory=lambda: dict(DEFAULT_BOUNDS_IN))

    def __post_init__(self) -> None:
        expected = self.k / (self.rho * self.cp)
        if abs(self.alpha - expected) / expected > 0.05:
            raise ValueError(
                f"alpha={self.alpha} does not match k/(rho*cp)={expected:.6e}"
            )

    def bounds_si(self) -> dict:
        """Return bounds in SI units: x, y, z in meters and t in seconds."""
        return {
            "x": tuple(v * INCH_TO_M for v in self.bounds_in["x"]),
            "y": tuple(v * INCH_TO_M for v in self.bounds_in["y"]),
            "z": tuple(v * INCH_TO_M for v in self.bounds_in["z"]),
            "t": (0.0, float(self.t_final)),
        }

    def as_dict(self) -> dict:
        """JSON-friendly summary of the PDE setup."""
        return {
            "equation": "dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)",
            "units": {
                "T": "K",
                "x, y, z": "m",
                "t": "s",
                "alpha": "m^2/s",
                "k": "W/(m*K)",
                "rho": "kg/m^3",
                "cp": "J/(kg*K)",
                "h_conv": "W/(m^2*K)",
            },
            "material": {
                "k": self.k,
                "rho": self.rho,
                "cp": self.cp,
                "alpha": self.alpha,
            },
            "initial_condition": f"T(x, y, z, 0) = {self.t_initial} K",
            "boundary_conditions": {
                "blade_surface": (
                    "-k * dT/dn = h_conv * (T - T_gas), "
                    f"h_conv={self.h_conv} W/(m^2*K), T_gas={self.t_gas} K"
                ),
                "hub_and_shroud": "dT/dn = 0 (adiabatic baseline)",
                "circumferential": "T(theta + 2*pi) = T(theta) for a full-annulus model",
            },
            "time_window": [0.0, self.t_final],
            "bounds_si": {k: list(v) for k, v in self.bounds_si().items()},
            "assumptions": [
                "Isotropic, constant material properties (homogeneous blade).",
                "No internal heat generation and no cooling holes in the baseline.",
                "Gas temperature and heat transfer coefficient are spatially uniform.",
            ],
        }


def _torch():
    import torch

    return torch


class InputNormalizer:
    """Scale physical (x, y, z, t) into a centered box for neural networks."""

    def __init__(self, bounds_si: dict):
        self.bounds = bounds_si

    def normalize_numpy(self, coords):
        """coords: array-like with columns (x, y, z, t) in SI units."""
        import numpy as np

        arr = np.asarray(coords, dtype=float)
        low = np.array([self.bounds[k][0] for k in ("x", "y", "z", "t")])
        high = np.array([self.bounds[k][1] for k in ("x", "y", "z", "t")])
        center = 0.5 * (low + high)
        half_range = 0.5 * (high - low)
        return 2.0 * (arr - center) / (high - low + 1e-30), center, half_range

    def denormalize_torch(self, coords_norm):
        """Inverse map for normalized torch coords (x, y, z, t)."""
        torch = _torch()
        center = torch.tensor(
            [0.5 * sum(self.bounds[k]) for k in ("x", "y", "z", "t")],
            dtype=coords_norm.dtype,
            device=coords_norm.device,
        )
        half_range = torch.tensor(
            [0.5 * (self.bounds[k][1] - self.bounds[k][0]) for k in ("x", "y", "z", "t")],
            dtype=coords_norm.dtype,
            device=coords_norm.device,
        )
        return coords_norm * half_range + center


def heat_residual(model, x, y, z, t, alpha: float):
    """Compute dT/dt - alpha * laplacian(T) with autograd (physical SI units).

    x, y, z, t must be leaf tensors with requires_grad=True and shape [N, 1].
    The model must accept (x, y, z, t) and return T_hat with shape [N, 1].
    """
    torch = _torch()
    for name, tensor in (("x", x), ("y", y), ("z", z), ("t", t)):
        if not tensor.requires_grad:
            raise ValueError(
                f"Input '{name}' must have requires_grad=True for PDE autograd "
                "derivatives."
            )
        if tensor.ndim != 2 or tensor.shape[1] != 1:
            raise ValueError(f"Input '{name}' must have shape [N, 1].")
    temp = model(x, y, z, t)
    if temp.ndim == 1:
        temp = temp.unsqueeze(-1)
    ones = torch.ones_like(temp)

    temp_t = torch.autograd.grad(temp, t, ones, create_graph=True)[0]
    temp_x = torch.autograd.grad(temp, x, ones, create_graph=True)[0]
    temp_y = torch.autograd.grad(temp, y, ones, create_graph=True)[0]
    temp_z = torch.autograd.grad(temp, z, ones, create_graph=True)[0]

    temp_xx = torch.autograd.grad(temp_x, x, ones, create_graph=True)[0]
    temp_yy = torch.autograd.grad(temp_y, y, ones, create_graph=True)[0]
    temp_zz = torch.autograd.grad(temp_z, z, ones, create_graph=True)[0]

    laplacian = temp_xx + temp_yy + temp_zz
    return temp_t - alpha * laplacian


def initial_condition_residual(temp_pred, t_initial: float):
    """Residual T(x, y, z, 0) - T_initial [K]."""
    return temp_pred - t_initial


def convection_bc_residual(dT_dn, temp_surface, config: HeatPDEConfig):
    """Residual for -k * dT/dn - h_conv * (T_surface - T_gas) [W/m^2]."""
    return -config.k * dT_dn - config.h_conv * (temp_surface - config.t_gas)


if __name__ == "__main__":
    import json

    print(json.dumps(HeatPDEConfig().as_dict(), indent=2))
