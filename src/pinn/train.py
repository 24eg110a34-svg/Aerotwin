"""Stage 4: train the transient heat-equation PINN.

Two stages:
1. Adam optimization with periodic resampling of collocation, initial-condition,
   and boundary-condition points.
2. Optional L-BFGS refinement (set --lbfgs-iterations 0 to disable).

The data loss term stays inactive while no real blade wall temperature and no
transient time exist.  Training uses physics, initial condition, and blade
surface convection boundary condition only.

The loss terms pde_loss, ic_loss, bc_loss, and data_loss are printed and
saved separately in the training and validation logs.

All artifact paths are built with pathlib.Path under outputs/ (created on
demand), and the run ends with a short list of saved file paths.

Outputs:
    outputs/logs/train_log.csv
    outputs/logs/train_summary.json
    outputs/checkpoints/best_model.pt
    outputs/checkpoints/final_model.pt
    outputs/plots/train_loss_curve.png

Run from the repo root:
    python -m src.pinn.train
    python -m src.pinn.train --adam-steps 50 --lbfgs-iterations 0
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.pinn.losses import (
    LossInputs,
    LossWeights,
    compute_pinn_losses,
    loss_values,
)
from src.pinn.model import TemperatureMLP
from src.pinn.physics import HeatPDEConfig
from src.pinn.samplers import (
    DataReference,
    PointBatch,
    SamplerConfig,
    load_data_reference,
    sample_boundary,
    sample_initial,
    sample_interior,
)

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "outputs" / "logs"
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
PLOT_DIR = ROOT / "outputs" / "plots"

DTYPE = torch.float64

LOSS_COLUMNS = ("total", "pde_loss", "ic_loss", "bc_loss", "data_loss")
LOSS_SOURCE_KEYS = (
    ("L_pde", "pde_loss"),
    ("L_ic", "ic_loss"),
    ("L_bc", "bc_loss"),
    ("L_data", "data_loss"),
)


def _git_commit() -> str | None:
    """Return the short git commit hash of the working tree, if available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _split_losses(losses: dict[str, float]) -> dict[str, float]:
    """Rename the loss dictionary to the explicit per-term log names."""
    split = {"total": float(losses["total"])}
    for source, name in LOSS_SOURCE_KEYS:
        split[name] = float(losses[source])
    return split


def _relative_path(path: Path) -> str:
    """Return a POSIX-style path relative to the repo root when possible."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _print_saved_paths(paths: dict[str, Path]) -> None:
    """Print one concise CLI summary of saved file paths."""
    print("Saved file paths:")
    for label, path in paths.items():
        print(f"  {label}: {_relative_path(path)}")


def _format_losses(values: dict[str, float]) -> str:
    """Format the separate loss terms for one concise console line."""
    return (
        f"total={values['total']:.6e} "
        f"pde_loss={values['pde_loss']:.6e} "
        f"ic_loss={values['ic_loss']:.6e} "
        f"bc_loss={values['bc_loss']:.6e} "
        f"data_loss={values['data_loss']:.6e}"
    )

@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for the two-stage PINN training run."""

    hidden_dim: int = 64
    num_hidden_layers: int = 4
    activation: str = "tanh"

    n_interior: int = 256
    n_initial: int = 64
    n_boundary: int = 128
    near_surface_fraction: float = 0.0
    near_surface_offset_m: float = 0.003
    resample_every: int = 25
    seed: int = 42
    device: str = "cpu"

    adam_steps: int = 1000
    adam_lr: float = 1.0e-3
    lr_schedule: str = "none"
    log_every: int = 50

    lbfgs_iterations: int = 50
    lbfgs_lr: float = 0.5
    lbfgs_history_size: int = 10

    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc: float = 1.0
    w_data: float = 0.0


def _move_batch(batch: PointBatch, device: torch.device) -> PointBatch:
    """Move one point batch to device and keep its leaf autograd flags."""
    def move(tensor: torch.Tensor | None, requires_grad: bool | None = None) -> torch.Tensor | None:
        if tensor is None:
            return None
        wants_grad = tensor.requires_grad if requires_grad is None else requires_grad
        return tensor.detach().to(device).requires_grad_(wants_grad)

    return PointBatch(
        x=move(batch.x),
        y=move(batch.y),
        z=move(batch.z),
        t=move(batch.t),
        normals=move(batch.normals, False),
        temperature=move(batch.temperature, False),
    )


def _build_inputs(
    pde_config: HeatPDEConfig,
    train_config: TrainingConfig,
    epoch: int,
    reference: DataReference,
    device: torch.device,
) -> LossInputs:
    sampler = SamplerConfig(
        n_interior=train_config.n_interior,
        n_initial=train_config.n_initial,
        n_boundary=train_config.n_boundary,
        seed=train_config.seed + 100 * epoch,
        near_surface_fraction=train_config.near_surface_fraction,
        near_surface_offset_m=train_config.near_surface_offset_m,
    )
    interior = _move_batch(sample_interior(pde_config, sampler, dtype=DTYPE), device)
    initial = _move_batch(sample_initial(pde_config, sampler, dtype=DTYPE), device)
    boundary, _ = sample_boundary(pde_config, sampler, dtype=DTYPE)
    boundary = _move_batch(boundary, device)
    data_batch = (
        _move_batch(reference.batch, device)
        if reference.available and reference.batch is not None
        else None
    )
    return LossInputs(
        interior=interior,
        initial=initial,
        boundary=boundary,
        data=data_batch,
    )


def _record(
    rows: list[dict],
    phase: str,
    step: int,
    losses: dict[str, float],
    elapsed: float,
) -> None:
    split = _split_losses(losses)
    rows.append(
        {
            "phase": phase,
            "step": int(step),
            "total": split["total"],
            "pde_loss": split["pde_loss"],
            "ic_loss": split["ic_loss"],
            "bc_loss": split["bc_loss"],
            "data_loss": split["data_loss"],
            "elapsed_s": float(elapsed),
        }
    )


def _checkpoint_payload(
    model: TemperatureMLP,
    pde_config: HeatPDEConfig,
    train_config: TrainingConfig,
    weights: LossWeights,
    reference: DataReference,
    phase: str,
    step: int,
    losses: dict[str, float],
) -> dict:
    return {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "architecture": {
            "hidden_dim": train_config.hidden_dim,
            "num_hidden_layers": train_config.num_hidden_layers,
            "activation": train_config.activation,
        },
        "normalization": {
            "inputs": {
                "columns": ["x_m", "y_m", "z_m", "t_s"],
                "center": [float(v) for v in model.center.detach().cpu()],
                "half_range": [float(v) for v in model.half_range.detach().cpu()],
                "formula": "(coords - center) / half_range",
            },
            "output": {
                "units": "K",
                "t_ref_k": float(model.t_ref.detach().cpu()),
                "t_scale_k": float(model.t_scale.detach().cpu()),
                "formula": "T_hat = t_ref_k + t_scale_k * raw",
            },
            "persisted_in": (
                "model_state_dict buffers center, half_range, t_ref, t_scale"
            ),
        },
        "pde_config": asdict(pde_config),
        "seed": int(train_config.seed),
        "training_config": asdict(train_config),
        "loss_weights": asdict(weights),
        "training": {
            "phase": phase,
            "step": int(step),
            "losses": {k: float(v) for k, v in losses.items()},
        },
        "dtype": "float64",
        "seed": int(train_config.seed),
        "git_commit": _git_commit(),
        "t_final": float(pde_config.t_final),
        "data_reference_status": reference.status,
        "data_reference_reason": reference.reason,
        "pinn_temperature_training_ready": False,
        "note": (
            "PINN trained with physics, initial-condition, and blade-surface "
            "convection BC losses only. The data loss is inactive because real "
            "blade wall temperature and transient time are missing. Interior "
            "points are sampled in the bounding box; no solid volume mesh exists."
        ),
    }


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _write_plot(rows: list[dict], path: Path, adam_steps: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [row["step"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    series = [
        ("total", "total", "#0f172a", 2.0),
        ("pde_loss", "pde_loss", "#2563eb", 1.2),
        ("ic_loss", "ic_loss", "#059669", 1.2),
        ("bc_loss", "bc_loss", "#d97706", 1.2),
    ]
    for key, label, color, width in series:
        values = [max(row[key], 1e-12) for row in rows]
        ax.semilogy(steps, values, label=label, color=color, linewidth=width)
    if any(row["data_loss"] > 0.0 for row in rows):
        values = [max(row["data_loss"], 1e-12) for row in rows]
        ax.semilogy(steps, values, label="data_loss", color="#dc2626", linewidth=1.2)
    if adam_steps > 0 and any(row["phase"] == "lbfgs" for row in rows):
        ax.axvline(adam_steps, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax.text(
            adam_steps,
            ax.get_ylim()[1],
            "  L-BFGS",
            color="#64748b",
            fontsize=8,
            va="top",
        )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized loss (mean squared residual)")
    ax.set_title("AeroTwin PINN training loss (physics + IC + BC; data_loss inactive)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _energy_balance(model: TemperatureMLP, pde_config: HeatPDEConfig, grid: int = 8) -> dict:
    bounds = pde_config.bounds_si()
    axes = [
        bounds[key][0]
        + (bounds[key][1] - bounds[key][0])
        * (torch.arange(grid, dtype=DTYPE) + 0.5)
        / grid
        for key in ("x", "y", "z")
    ]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    shape = (grid, grid, grid)
    x = gx.reshape(-1, 1).clone().requires_grad_(True)
    y = gy.reshape(-1, 1).clone().requires_grad_(True)
    z = gz.reshape(-1, 1).clone().requires_grad_(True)
    t = torch.full_like(x, float(pde_config.t_final)).requires_grad_(True)
    model.eval()
    with torch.enable_grad():
        temp = model(x, y, z, t)
    ones = torch.ones_like(temp)
    temp_t = torch.autograd.grad(temp, t, ones, retain_graph=True)[0]
    temp_x = torch.autograd.grad(temp, x, ones, retain_graph=True)[0]
    temp_y = torch.autograd.grad(temp, y, ones, retain_graph=True)[0]
    temp_z = torch.autograd.grad(temp, z, ones, retain_graph=True)[0]
    volume = 1.0
    for key in ("x", "y", "z"):
        volume *= bounds[key][1] - bounds[key][0]
    cell_volume = volume / (grid**3)
    lhs = pde_config.rho * pde_config.cp * float(temp_t.detach().sum()) * cell_volume
    area_x = (bounds["y"][1] - bounds["y"][0]) * (bounds["z"][1] - bounds["z"][0])
    area_y = (bounds["x"][1] - bounds["x"][0]) * (bounds["z"][1] - bounds["z"][0])
    area_z = (bounds["x"][1] - bounds["x"][0]) * (bounds["y"][1] - bounds["y"][0])
    face_cell = 1.0 / (grid**2)
    gx_arr = temp_x.detach().reshape(shape)
    gy_arr = temp_y.detach().reshape(shape)
    gz_arr = temp_z.detach().reshape(shape)
    rhs = (
        area_x * face_cell * float((gx_arr[0].sum() - gx_arr[-1].sum()))
        + area_y * face_cell * float((gy_arr[:, 0].sum() - gy_arr[:, -1].sum()))
        + area_z * face_cell * float((gz_arr[:, :, 0].sum() - gz_arr[:, :, -1].sum()))
    ) * pde_config.k
    lhs_value = float(lhs)
    rhs_value = float(rhs)
    finite = bool(torch.isfinite(torch.tensor([lhs_value, rhs_value])).all())
    relative_error = (
        abs(lhs_value - rhs_value) / (max(abs(lhs_value), abs(rhs_value)) + 1e-30)
        if finite
        else float("nan")
    )
    return {
        "time_s": float(pde_config.t_final),
        "grid_per_axis": int(grid),
        "lhs_storage_rate_w": lhs_value,
        "rhs_boundary_flux_w": rhs_value,
        "relative_error": float(relative_error),
        "finite": finite,
        "domain": "axis-aligned geometry bounding box",
    }


def train(
    train_config: TrainingConfig | None = None,
    pde_config: HeatPDEConfig | None = None,
) -> dict:
    """Run the two-stage training and write logs, plots, and checkpoints."""
    train_config = train_config or TrainingConfig()
    pde_config = pde_config or HeatPDEConfig()
    weights = LossWeights(
        w_pde=train_config.w_pde,
        w_ic=train_config.w_ic,
        w_bc=train_config.w_bc,
        w_data=train_config.w_data,
    )

    if train_config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "device 'cuda' requested but CUDA is not available in this PyTorch build"
        )
    device = torch.device(train_config.device)

    torch.manual_seed(train_config.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("device:", device)

    reference = load_data_reference(dtype=DTYPE)
    print("data reference available:", reference.available)
    print("data reference reason:", reference.reason)

    model = TemperatureMLP(
        hidden_dim=train_config.hidden_dim,
        num_hidden_layers=train_config.num_hidden_layers,
        activation=train_config.activation,
        config=pde_config,
    ).to(device=device, dtype=DTYPE)
    print("model parameters:", model.count_parameters())

    rows: list[dict] = []
    start_time = time.perf_counter()
    steps_since_start = 0

    optimizer = torch.optim.Adam(model.parameters(), lr=train_config.adam_lr)
    scheduler = None
    if train_config.adam_steps > 0:
        if train_config.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, train_config.adam_steps),
                eta_min=train_config.adam_lr * 0.05,
            )
        elif train_config.lr_schedule == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=max(1, train_config.adam_steps // 4),
                gamma=0.5,
            )
    best_total = float("inf")
    best_payload: dict | None = None
    best_row: dict | None = None
    inputs = _build_inputs(
        pde_config, train_config, epoch=0, reference=reference, device=device
    )
    resample_note = (
        str(train_config.resample_every)
        if train_config.resample_every > 0
        else "disabled"
    )
    print(
        f"Adam stage: steps={train_config.adam_steps}, lr={train_config.adam_lr}, "
        f"lr_schedule={train_config.lr_schedule}, resample_every={resample_note}, "
        f"near_surface_fraction={train_config.near_surface_fraction}"
    )
    for step in range(1, train_config.adam_steps + 1):
        if (
            step > 1
            and train_config.resample_every > 0
            and (step - 1) % train_config.resample_every == 0
        ):
            epoch = (step - 1) // train_config.resample_every
            inputs = _build_inputs(
                pde_config,
                train_config,
                epoch=epoch,
                reference=reference,
                device=device,
            )

        optimizer.zero_grad(set_to_none=True)
        losses = compute_pinn_losses(model, inputs, pde_config, weights)
        total = losses["total"]
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite total loss at Adam step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        steps_since_start += 1

        elapsed = time.perf_counter() - start_time
        finite_total = float(total.detach())
        if finite_total < best_total:
            best_total = finite_total
            current_values = loss_values(losses)
            best_payload = _checkpoint_payload(
                model,
                pde_config,
                train_config,
                weights,
                reference,
                "adam",
                step,
                current_values,
            )
            best_row = {
                "phase": "adam",
                "step": step,
                **_split_losses(current_values),
                "elapsed_s": elapsed,
            }

        if step == 1 or step % train_config.log_every == 0 or step == train_config.adam_steps:
            values = loss_values(losses)
            _record(rows, "adam", step, values, elapsed)
            print(f"  adam step {step:4d} {_format_losses(_split_losses(values))}")

    lbfgs_closure_calls = 0
    lbfgs_note = "disabled"
    if train_config.lbfgs_iterations > 0:
        print(
            f"L-BFGS stage: max_iter={train_config.lbfgs_iterations}, "
            f"lr={train_config.lbfgs_lr}, history_size={train_config.lbfgs_history_size}"
        )
        lbfgs_inputs = _build_inputs(
            pde_config,
            train_config,
            epoch=900000,
            reference=reference,
            device=device,
        )
        lbfgs_optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=train_config.lbfgs_lr,
            max_iter=train_config.lbfgs_iterations,
            history_size=train_config.lbfgs_history_size,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
        )
        lbfgs_best = float("inf")

        def closure() -> torch.Tensor:
            nonlocal lbfgs_closure_calls, lbfgs_best, best_total, best_payload, best_row
            lbfgs_optimizer.zero_grad(set_to_none=True)
            closure_losses = compute_pinn_losses(
                model, lbfgs_inputs, pde_config, weights
            )
            closure_total = closure_losses["total"]
            if not torch.isfinite(closure_total):
                raise RuntimeError("Non-finite loss during L-BFGS closure")
            closure_total.backward()
            lbfgs_closure_calls += 1
            values = loss_values(closure_losses)
            elapsed = time.perf_counter() - start_time
            _record(
                rows, "lbfgs", train_config.adam_steps + lbfgs_closure_calls, values, elapsed
            )
            if values["total"] < lbfgs_best:
                lbfgs_best = values["total"]
            if values["total"] < best_total:
                best_total = values["total"]
                best_payload = _checkpoint_payload(
                    model,
                    pde_config,
                    train_config,
                    weights,
                    reference,
                    "lbfgs",
                    train_config.adam_steps + lbfgs_closure_calls,
                    values,
                )
                best_row = {
                    "phase": "lbfgs",
                    "step": train_config.adam_steps + lbfgs_closure_calls,
                    **_split_losses(values),
                    "elapsed_s": elapsed,
                }
            print(
                f"  lbfgs closure {lbfgs_closure_calls:3d} "
                f"{_format_losses(_split_losses(values))}"
            )
            return closure_total

        try:
            lbfgs_optimizer.step(closure)
            lbfgs_note = f"ran {lbfgs_closure_calls} closure evaluations"
        except RuntimeError as error:
            lbfgs_note = f"stopped early after {lbfgs_closure_calls} closures: {error}"
            print("WARNING:", lbfgs_note)

        with torch.enable_grad():
            final_lbfgs_losses = compute_pinn_losses(
                model, lbfgs_inputs, pde_config, weights
            )
            final_lbfgs_values = loss_values(final_lbfgs_losses)
        if final_lbfgs_values["total"] < best_total:
            best_total = final_lbfgs_values["total"]
            best_payload = _checkpoint_payload(
                model,
                pde_config,
                train_config,
                weights,
                reference,
                "lbfgs",
                train_config.adam_steps + lbfgs_closure_calls,
                final_lbfgs_values,
            )
            best_row = {
                "phase": "lbfgs",
                "step": train_config.adam_steps + lbfgs_closure_calls,
                **_split_losses(final_lbfgs_values),
                "elapsed_s": time.perf_counter() - start_time,
            }

    elapsed = time.perf_counter() - start_time

    # Evaluate the final model on the last training batch for a consistent log.
    model.eval()
    with torch.enable_grad():
        final_losses = compute_pinn_losses(model, inputs, pde_config, weights)
        final_values = loss_values(final_losses)
    final_step = rows[-1]["step"] if rows else 0
    final_phase = rows[-1]["phase"] if rows else "none"
    validation_values = _split_losses(final_values)
    print(
        f"validation ({final_phase} step {final_step}) "
        f"{_format_losses(validation_values)}"
    )
    final_payload = _checkpoint_payload(
        model,
        pde_config,
        train_config,
        weights,
        reference,
        final_phase,
        final_step,
        final_values,
    )

    log_path = LOG_DIR / "train_log.csv"
    summary_path = LOG_DIR / "train_summary.json"
    best_path = CHECKPOINT_DIR / "best_model.pt"
    final_path = CHECKPOINT_DIR / "final_model.pt"
    plot_path = PLOT_DIR / "train_loss_curve.png"
    for path in (log_path, summary_path, best_path, final_path, plot_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["phase", "step", *LOSS_COLUMNS, "elapsed_s"],
        )
        writer.writeheader()
        writer.writerows(rows)

    if best_payload is not None:
        _save_checkpoint(best_path, best_payload)
    else:
        _save_checkpoint(best_path, final_payload)
    _save_checkpoint(final_path, final_payload)

    _write_plot(rows, plot_path, train_config.adam_steps)

    summary = {
        "training_config": asdict(train_config),
        "loss_weights": asdict(weights),
        "pde_config": asdict(pde_config),
        "data_reference": {
            "available": reference.available,
            "reason": reference.reason,
            "status": reference.status,
        },
        "adam_steps": train_config.adam_steps,
        "adam_steps_completed": min(steps_since_start, train_config.adam_steps),
        "lbfgs_iterations_requested": train_config.lbfgs_iterations,
        "lbfgs_closure_calls": lbfgs_closure_calls,
        "lbfgs_status": lbfgs_note,
        "initial_losses": (
            {
                "phase": rows[0]["phase"],
                "step": rows[0]["step"],
                **{key: rows[0][key] for key in LOSS_COLUMNS},
            }
            if rows
            else None
        ),
        "final_losses": validation_values,
        "validation_losses": validation_values,
        "validation": {
            "phase": final_phase,
            "step": int(final_step),
            "losses": validation_values,
            "note": "Validation uses the last training batch after the run ends.",
        },
        "best_total_loss": (
            best_row["total"]
            if best_row is not None
            else (best_total if best_total < float("inf") else final_values["total"])
        ),
        "best_checkpoint_row": best_row,
        "best_checkpoint_metadata": {
            "path": _relative_path(best_path),
            "phase": best_payload.get("training", {}).get("phase") if best_payload else None,
            "step": best_payload.get("training", {}).get("step") if best_payload else None,
            "total": best_payload.get("training", {}).get("losses", {}).get("total")
            if best_payload
            else None,
        },
        "energy_balance": _energy_balance(model, pde_config),
        "git_commit": _git_commit(),
        "wall_time_s": elapsed,
        "outputs": {
            "log_csv": _relative_path(log_path),
            "plot_png": _relative_path(plot_path),
            "best_checkpoint": _relative_path(best_path),
            "final_checkpoint": _relative_path(final_path),
            "summary_json": _relative_path(summary_path),
        },
        "pinn_temperature_training_ready": False,
        "limits": [
            "No real blade wall temperature exists (WallTemperature[K] is 0.0 at all raw points); L_data stays inactive.",
            "No transient time t exists in the raw CFD data; the time window [0, 1] s is a baseline assumption.",
            "No solid volume mesh exists; interior and initial points are sampled in the axis-aligned geometry box.",
            "Boundary normals are estimated per profile; hub and shroud faces are not in the processed geometry.",
            "This run is a baseline physics-only training demonstration, not a validated thermal prediction.",
            "The prediction range is not physically validated and can exceed T_gas because training is short and data-free.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _print_saved_paths(
        {
            "log_csv": log_path,
            "summary_json": summary_path,
            "loss_plot": plot_path,
            "best_checkpoint": best_path,
            "final_checkpoint": final_path,
        }
    )
    print(
        "final losses:",
        {k: round(v, 6) for k, v in validation_values.items()},
    )
    print("wall time [s]:", round(elapsed, 2))
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AeroTwin heat PINN.")
    defaults = TrainingConfig()
    parser.add_argument("--adam-steps", type=int, default=defaults.adam_steps)
    parser.add_argument("--adam-lr", type=float, default=defaults.adam_lr)
    parser.add_argument(
        "--lr-schedule",
        choices=["none", "cosine", "step"],
        default=defaults.lr_schedule,
    )
    parser.add_argument("--lbfgs-iterations", type=int, default=defaults.lbfgs_iterations)
    parser.add_argument("--lbfgs-lr", type=float, default=defaults.lbfgs_lr)
    parser.add_argument(
        "--lbfgs-history-size", type=int, default=defaults.lbfgs_history_size
    )
    parser.add_argument("--n-interior", type=int, default=defaults.n_interior)
    parser.add_argument("--n-initial", type=int, default=defaults.n_initial)
    parser.add_argument("--n-boundary", type=int, default=defaults.n_boundary)
    parser.add_argument(
        "--resample-every", type=int, default=defaults.resample_every
    )
    parser.add_argument(
        "--near-surface-fraction",
        type=float,
        default=defaults.near_surface_fraction,
    )
    parser.add_argument(
        "--near-surface-offset-m",
        type=float,
        default=defaults.near_surface_offset_m,
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default=defaults.device)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--num-hidden-layers", type=int, default=defaults.num_hidden_layers)
    parser.add_argument("--activation", choices=["tanh", "silu"], default=defaults.activation)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--w-pde", type=float, default=defaults.w_pde)
    parser.add_argument("--w-ic", type=float, default=defaults.w_ic)
    parser.add_argument("--w-bc", type=float, default=defaults.w_bc)
    parser.add_argument("--w-data", type=float, default=defaults.w_data)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config = TrainingConfig(
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        activation=args.activation,
        n_interior=args.n_interior,
        n_initial=args.n_initial,
        n_boundary=args.n_boundary,
        near_surface_fraction=min(max(args.near_surface_fraction, 0.0), 1.0),
        near_surface_offset_m=max(0.0, args.near_surface_offset_m),
        resample_every=max(0, args.resample_every),
        log_every=max(1, args.log_every),
        seed=args.seed,
        device=args.device,
        adam_steps=max(0, args.adam_steps),
        adam_lr=args.adam_lr,
        lr_schedule=args.lr_schedule,
        lbfgs_iterations=max(0, args.lbfgs_iterations),
        lbfgs_lr=args.lbfgs_lr,
        lbfgs_history_size=max(1, args.lbfgs_history_size),
        w_pde=args.w_pde,
        w_ic=args.w_ic,
        w_bc=args.w_bc,
        w_data=args.w_data,
    )
    try:
        train(config)
    except ValueError as error:
        print("ERROR:", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
