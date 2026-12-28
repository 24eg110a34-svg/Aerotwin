"""Multi-term PINN loss for the transient 3D heat equation.

The total dimensionless loss is:

    total = w_pde * L_pde + w_ic * L_ic + w_bc * L_bc + w_data * L_data

Each term is a mean squared residual normalized by a characteristic scale so
that the separate weights act on comparable magnitudes:

    L_pde  : (dT/dt - alpha * laplacian(T))^2 / (delta_T / t_final)^2
    L_ic   : (T(x, y, z, 0) - T_initial)^2 / delta_T^2
    L_bc   : (-k * dT/dn - h_conv * (T - T_gas))^2 / (h_conv * delta_T)^2
    L_data : (T_hat - T_reference)^2 / delta_T^2

delta_T = T_gas - T_initial.

The data term needs a real wall-temperature reference batch.  If it is missing
and w_data is not zero, compute_pinn_losses raises an error instead of
silently training on invented labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.pinn.physics import (
    HeatPDEConfig,
    convection_bc_residual,
    heat_residual,
    initial_condition_residual,
)
from src.pinn.samplers import PointBatch


@dataclass(frozen=True)
class LossWeights:
    """Separate weights for each loss term."""

    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc: float = 1.0
    w_data: float = 0.0


@dataclass
class LossInputs:
    """Point batches for each loss term."""

    interior: PointBatch
    initial: PointBatch
    boundary: PointBatch
    data: PointBatch | None = None


def characteristic_scales(config: HeatPDEConfig) -> dict[str, float]:
    """Return residual normalization scales for each loss term."""
    delta_t = max(config.t_gas - config.t_initial, 1.0)
    return {
        "pde": delta_t / max(config.t_final, 1e-12),
        "ic": delta_t,
        "bc": max(config.h_conv * delta_t, 1.0),
        "data": delta_t,
    }


def _temperature_prediction(model, batch: PointBatch) -> torch.Tensor:
    temp = model(batch.x, batch.y, batch.z, batch.t)
    if temp.ndim == 1:
        temp = temp.unsqueeze(-1)
    return temp


def pde_loss(
    model, batch: PointBatch, config: HeatPDEConfig, scales: dict[str, float]
) -> torch.Tensor:
    residual = heat_residual(model, batch.x, batch.y, batch.z, batch.t, config.alpha)
    return torch.mean((residual / scales["pde"]) ** 2)


def initial_loss(
    model, batch: PointBatch, config: HeatPDEConfig, scales: dict[str, float]
) -> torch.Tensor:
    temp = _temperature_prediction(model, batch)
    residual = initial_condition_residual(temp, config.t_initial)
    return torch.mean((residual / scales["ic"]) ** 2)


def _surface_normal_gradient(
    model, batch: PointBatch
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch.normals is None:
        raise ValueError("Boundary batch needs outward unit normals for the Robin BC")
    temp = _temperature_prediction(model, batch)
    ones = torch.ones_like(temp)
    # Keep the derivative graph so the boundary loss can backpropagate through
    # dT/dn into the network weights.
    grad_x = torch.autograd.grad(temp, batch.x, ones, create_graph=True)[0]
    grad_y = torch.autograd.grad(temp, batch.y, ones, create_graph=True)[0]
    grad_z = torch.autograd.grad(temp, batch.z, ones, create_graph=True)[0]
    normals = batch.normals
    dT_dn = (
        grad_x * normals[:, 0:1]
        + grad_y * normals[:, 1:2]
        + grad_z * normals[:, 2:3]
    )
    return dT_dn, temp


def boundary_loss(
    model, batch: PointBatch, config: HeatPDEConfig, scales: dict[str, float]
) -> torch.Tensor:
    dT_dn, temp = _surface_normal_gradient(model, batch)
    residual = convection_bc_residual(dT_dn, temp, config)
    return torch.mean((residual / scales["bc"]) ** 2)


def data_loss(
    model, batch: PointBatch, config: HeatPDEConfig, scales: dict[str, float]
) -> torch.Tensor:
    if batch.temperature is None:
        raise ValueError("Data batch needs a temperature target")
    temp = _temperature_prediction(model, batch)
    residual = temp - batch.temperature
    return torch.mean((residual / scales["data"]) ** 2)


def compute_pinn_losses(
    model,
    inputs: LossInputs,
    config: HeatPDEConfig,
    weights: LossWeights,
) -> dict[str, torch.Tensor]:
    """Compute all loss terms and the weighted total."""
    scales = characteristic_scales(config)

    if inputs.data is None and weights.w_data != 0.0:
        raise ValueError(
            "w_data is non-zero but no real wall-temperature data batch is "
            "available. Extract real blade wall temperature and transient "
            "time, or keep w_data at 0."
        )

    l_pde = pde_loss(model, inputs.interior, config, scales)
    l_ic = initial_loss(model, inputs.initial, config, scales)
    l_bc = boundary_loss(model, inputs.boundary, config, scales)

    if inputs.data is not None:
        l_data = data_loss(model, inputs.data, config, scales)
    else:
        l_data = torch.zeros(
            (),
            dtype=inputs.interior.x.dtype,
            device=inputs.interior.x.device,
        )

    total = (
        weights.w_pde * l_pde
        + weights.w_ic * l_ic
        + weights.w_bc * l_bc
        + weights.w_data * l_data
    )
    return {
        "L_pde": l_pde,
        "L_ic": l_ic,
        "L_bc": l_bc,
        "L_data": l_data,
        "total": total,
    }


def loss_values(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    """Convert a loss dictionary to Python floats for logging."""
    return {name: float(value.detach().cpu()) for name, value in losses.items()}
