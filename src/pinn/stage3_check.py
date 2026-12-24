"""Smoke check for the stage 3 samplers and multi-term PINN loss.

Run from the repo root:
    python -m src.pinn.stage3_check

Checks:
1. Seeded samplers return finite points inside the SI box with proper shapes.
2. Real blade surface geometry loads with unit outward normals.
3. All four loss terms run; L_pde, L_ic, L_bc are finite and positive for an
   untrained model; L_data is zero because real wall temperature data is
   missing and w_data is zero.
4. Changing the separate weights changes the total loss as expected.
5. Backpropagation reaches the network parameters.
6. A non-zero w_data with no data batch raises an error.
7. Input/output scalers are finite with expected shapes, and a state-dict
   save/load round trip keeps them and the model output unchanged.
"""

from __future__ import annotations

import sys

import torch

from src.pinn.losses import (
    LossInputs,
    LossWeights,
    characteristic_scales,
    compute_pinn_losses,
)
from src.pinn.model import TemperatureMLP
from src.pinn.physics import HeatPDEConfig, InputNormalizer
from src.pinn.samplers import (
    SamplerConfig,
    load_data_reference,
    sample_boundary,
    sample_initial,
    sample_interior,
    surface_geometry_summary,
)


def _check_normalization(config: HeatPDEConfig, dtype, batch) -> bool:
    """Check input/output scalers: finite, shapes, and save/load persistence."""
    import tempfile
    from pathlib import Path

    import numpy as np

    model = TemperatureMLP(config=config).to(dtype=dtype)
    bounds = config.bounds_si()
    keys = ("x", "y", "z", "t")
    center = np.array([0.5 * (bounds[k][0] + bounds[k][1]) for k in keys])
    half_range = np.array([0.5 * (bounds[k][1] - bounds[k][0]) for k in keys])

    center_buf = model.center.detach().cpu().numpy()
    half_buf = model.half_range.detach().cpu().numpy()
    if center_buf.shape != (4,) or half_buf.shape != (4,):
        print("FAIL: input scaler buffers must have shape (4,)")
        return False
    if not (np.isfinite(center_buf).all() and np.isfinite(half_buf).all()):
        print("FAIL: input scaler buffers contain NaN or Inf")
        return False
    if not (
        np.isfinite(float(model.t_ref)) and np.isfinite(float(model.t_scale))
    ):
        print("FAIL: output scaler buffers contain NaN or Inf")
        return False
    if (half_buf <= 0).any() or not float(model.t_scale) > 0:
        print("FAIL: scaler scale values must be positive")
        return False
    if not (
        np.allclose(center_buf, center, rtol=1e-5, atol=1e-6)
        and np.allclose(half_buf, half_range, rtol=1e-5, atol=1e-6)
    ):
        print("FAIL: input scaler buffers do not match bounds_si()")
        return False

    coords = (
        torch.cat([batch.x, batch.y, batch.z, batch.t], dim=-1)
        .detach()
        .cpu()
        .numpy()
    )
    normalized, _, _ = InputNormalizer(bounds).normalize_numpy(coords)
    if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 1.0 + 1e-9:
        print("FAIL: normalized inputs are non-finite or outside [-1, 1]")
        return False

    x, y, z, t = (
        batch.x.to(dtype),
        batch.y.to(dtype),
        batch.z.to(dtype),
        batch.t.to(dtype),
    )
    with torch.no_grad():
        temp = model(x, y, z, t)
    if tuple(temp.shape) != (len(batch), 1) or not torch.isfinite(temp).all():
        print("FAIL: model output has wrong shape or non-finite values")
        return False

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scaler_roundtrip.pt"
        torch.save({"model_state_dict": model.state_dict()}, path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        reloaded = TemperatureMLP(config=config).to(dtype=dtype)
        reloaded.load_state_dict(payload["model_state_dict"])
    for name in ("center", "half_range", "t_ref", "t_scale"):
        if not torch.equal(getattr(reloaded, name), getattr(model, name)):
            print(f"FAIL: scaler buffer '{name}' changed after save/load")
            return False
    with torch.no_grad():
        if not torch.allclose(model(x, y, z, t), reloaded(x, y, z, t)):
            print("FAIL: save/load round trip changed model output")
            return False
    print("normalization: finite, shapes OK, scaler round trip OK")
    return True


def main() -> int:
    torch.manual_seed(0)
    config = HeatPDEConfig()
    sampler = SamplerConfig(
        n_interior=128,
        n_initial=64,
        n_boundary=128,
        seed=0,
    )
    dtype = torch.float64

    interior = sample_interior(config, sampler, dtype=dtype)
    initial = sample_initial(config, sampler, dtype=dtype)
    boundary, surface_meta = sample_boundary(config, sampler, dtype=dtype)
    reference = load_data_reference(dtype=dtype)
    inputs = LossInputs(
        interior=interior,
        initial=initial,
        boundary=boundary,
        data=reference.batch,
    )

    print("surface geometry:", surface_meta)
    print("interior points:", len(interior))
    print("initial points:", len(initial))
    print("boundary points:", len(boundary))
    print("data reference available:", reference.available)
    print("data reference reason:", reference.reason)

    bounds = config.bounds_si()
    for name, batch in (
        ("interior", interior),
        ("initial", initial),
        ("boundary", boundary),
    ):
        for axis in ("x", "y", "z"):
            values = getattr(batch, axis).detach().numpy()
            low, high = bounds[axis]
            if values.min() < low - 1e-9 or values.max() > high + 1e-9:
                print(f"FAIL: {name} {axis} is outside domain bounds")
                return 1
        t_values = batch.t.detach().numpy()
        if t_values.min() < bounds["t"][0] - 1e-9 or t_values.max() > bounds["t"][1] + 1e-9:
            print(f"FAIL: {name} t is outside [0, t_final]")
            return 1

    if not torch.allclose(
        torch.linalg.norm(boundary.normals, dim=1),
        torch.ones(len(boundary), dtype=dtype),
        atol=1e-6,
    ):
        print("FAIL: boundary normals are not unit length")
        return 1

    model = TemperatureMLP(config=config).to(dtype=dtype)
    if not _check_normalization(config, dtype, interior):
        return 1
    weights = LossWeights(w_pde=1.0, w_ic=1.0, w_bc=1.0, w_data=0.0)
    losses = compute_pinn_losses(model, inputs, config, weights)
    values = {name: float(value.detach()) for name, value in losses.items()}
    print("losses:", {name: round(value, 6) for name, value in values.items()})
    print(
        "characteristic scales:",
        {k: round(v, 4) for k, v in characteristic_scales(config).items()},
    )

    finite = all(torch.isfinite(value).all() for value in losses.values())
    if not finite:
        print("FAIL: non-finite loss value")
        return 1
    positive = values["L_pde"] > 0 and values["L_ic"] > 0 and values["L_bc"] > 0
    if not positive:
        print("FAIL: expected positive physics/IC/BC losses for untrained model")
        return 1
    if values["L_data"] != 0.0:
        print("FAIL: L_data should be zero when no real data are available")
        return 1

    expected_total = (
        weights.w_pde * values["L_pde"]
        + weights.w_ic * values["L_ic"]
        + weights.w_bc * values["L_bc"]
        + weights.w_data * values["L_data"]
    )
    if abs(values["total"] - expected_total) > 1e-12:
        print("FAIL: total loss does not equal the weighted sum")
        return 1

    # Backpropagation reaches the model parameters (including BC autograd).
    losses["total"].backward()
    grad_params = [
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None and torch.isfinite(parameter.grad).all()
    ]
    if len(grad_params) != len(list(model.parameters())):
        print("FAIL: not all model parameters received finite gradients")
        return 1

    # Separate weights must act on the separate terms.
    weighted = LossWeights(w_pde=2.0, w_ic=3.0, w_bc=5.0, w_data=0.0)
    model.zero_grad(set_to_none=True)
    losses_weighted = compute_pinn_losses(model, inputs, config, weighted)
    weighted_values = {
        name: float(value.detach()) for name, value in losses_weighted.items()
    }
    expected_weighted = (
        weighted.w_pde * weighted_values["L_pde"]
        + weighted.w_ic * weighted_values["L_ic"]
        + weighted.w_bc * weighted_values["L_bc"]
    )
    if abs(weighted_values["total"] - expected_weighted) > 1e-12:
        print("FAIL: weighted total loss mismatch")
        return 1
    if abs(weighted_values["total"] - values["total"]) < 1e-15:
        print("FAIL: weight change did not change total loss")
        return 1
    print(
        "weighted losses:",
        {name: round(value, 6) for name, value in weighted_values.items()},
    )

    # Data guard must reject non-zero w_data with no real data batch.
    try:
        compute_pinn_losses(
            model,
            inputs,
            config,
            LossWeights(w_pde=1.0, w_ic=1.0, w_bc=1.0, w_data=1.0),
        )
    except ValueError as error:
        print("data guard:", error)
    else:
        print("FAIL: w_data > 0 with no data batch did not raise")
        return 1

    print("surface summary:", surface_geometry_summary())
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
