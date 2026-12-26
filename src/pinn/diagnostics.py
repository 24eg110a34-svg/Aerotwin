"""Stage 4 diagnostics: PDE residual slice and loss component curves.

Generates two Matplotlib plots under outputs/plots/:

1. pde_residual_slice.png: 2D slice of the PINN PDE residual magnitude in the
   x-z plane at mid-y and t = t_final, evaluated on the saved checkpoint.
2. loss_components.png: log-scale curves for the PDE, IC, BC, and data loss
   terms read from outputs/logs/train_log.csv.

The residual slice is a diagnostic of the physics residual only. It is not a
validation against measured blade temperature.

Run from the repo root after training:
    python -m src.pinn.diagnostics
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.pinn.export_surface import DEFAULT_CHECKPOINT, _load_model
from src.pinn.physics import HeatPDEConfig, heat_residual

ROOT = Path(__file__).resolve().parents[2]
LOG_CSV = ROOT / "outputs" / "logs" / "train_log.csv"
PLOT_DIR = ROOT / "outputs" / "plots"
RESIDUAL_PNG = PLOT_DIR / "pde_residual_slice.png"
LOSS_PNG = PLOT_DIR / "loss_components.png"

LOSS_SERIES = (
    ("pde_loss", "PDE", "#2563eb"),
    ("ic_loss", "IC", "#059669"),
    ("bc_loss", "BC", "#d97706"),
    ("data_loss", "data", "#dc2626"),
)


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_residual_slice(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    out_path: Path = RESIDUAL_PNG,
    time_s: float | None = None,
    grid_size: int = 96,
) -> dict:
    """Save a 2D |x-z| slice of the PDE residual magnitude at mid-y."""
    plt = _pyplot()
    model, checkpoint = _load_model(checkpoint_path)
    config = HeatPDEConfig(**dict(checkpoint["pde_config"]))
    time_value = float(config.t_final if time_s is None else time_s)
    bounds = config.bounds_si()

    x_values = np.linspace(bounds["x"][0], bounds["x"][1], grid_size)
    z_values = np.linspace(bounds["z"][0], bounds["z"][1], grid_size)
    y_mid = 0.5 * (bounds["y"][0] + bounds["y"][1])
    grid_x, grid_z = np.meshgrid(x_values, z_values)

    x = torch.as_tensor(grid_x.reshape(-1, 1), dtype=torch.float64).requires_grad_(True)
    y = torch.full_like(x, y_mid).requires_grad_(True)
    z = torch.as_tensor(grid_z.reshape(-1, 1), dtype=torch.float64).requires_grad_(True)
    t = torch.full_like(x, time_value).requires_grad_(True)
    model.eval()
    residual = heat_residual(model, x, y, z, t, config.alpha)
    magnitude = residual.detach().abs().cpu().numpy().reshape(grid_size, grid_size)

    finite_max = float(magnitude[np.isfinite(magnitude)].max()) if np.isfinite(magnitude).any() else 0.0
    floor = max(finite_max * 1e-6, 1e-12)
    plotted = np.where(magnitude > floor, magnitude, floor)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    image = ax.pcolormesh(
        grid_x,
        grid_z,
        plotted,
        shading="auto",
        cmap="inferno",
        norm=plt.matplotlib.colors.LogNorm(vmin=floor, vmax=max(finite_max, floor * 10)),
    )
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("|PDE residual| [K/s] (log scale)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(
        "PINN PDE residual magnitude | r |\n"
        f"slice y = {y_mid:.4f} m, t = {time_value:.2f} s (physics-only baseline)"
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    median = float(np.median(magnitude))
    return {
        "path": _relative_path(out_path),
        "grid_size": int(grid_size),
        "time_s": time_value,
        "y_m": y_mid,
        "max_residual_k_per_s": finite_max,
        "median_residual_k_per_s": median,
    }


def plot_loss_components(
    log_csv: Path = LOG_CSV,
    out_path: Path = LOSS_PNG,
) -> dict:
    """Save log-scale curves for the separate loss terms from the train log."""
    if not log_csv.exists():
        raise FileNotFoundError(
            f"Training log not found: {log_csv}. Run python -m src.pinn.train first."
        )
    with log_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Training log is empty: {log_csv}")

    plt = _pyplot()
    steps = [int(row["step"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    inactive: list[str] = []
    floor = 1e-12
    for key, label, color in LOSS_SERIES:
        raw = [float(row.get(key, 0.0) or 0.0) for row in rows]
        if any(value > 0.0 for value in raw):
            ax.semilogy(
                steps,
                [max(value, floor) for value in raw],
                label=label,
                color=color,
                linewidth=1.3,
            )
        else:
            inactive.append(label)
            ax.semilogy(
                steps,
                [floor] * len(steps),
                label=f"{label} (inactive: 0)",
                color=color,
                linewidth=1.0,
                linestyle="--",
                alpha=0.55,
            )

    phases = [row.get("phase", "") for row in rows]
    if "adam" in phases and "lbfgs" in phases:
        first_lbfgs = phases.index("lbfgs")
        if first_lbfgs > 0:
            boundary = steps[first_lbfgs]
            ax.axvline(boundary, color="#94a3b8", linestyle="--", linewidth=1.0)
            ax.text(
                boundary,
                ax.get_ylim()[1],
                "  L-BFGS",
                color="#64748b",
                fontsize=8,
                va="top",
            )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized loss (mean squared residual, log scale)")
    ax.set_title("AeroTwin PINN loss components")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    last = rows[-1]
    return {
        "path": _relative_path(out_path),
        "log_csv": _relative_path(log_csv),
        "rows": len(rows),
        "inactive_terms": inactive,
        "last_step": int(last["step"]),
    }


def generate_diagnostics(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    log_csv: Path = LOG_CSV,
    out_dir: Path = PLOT_DIR,
    time_s: float | None = None,
    grid_size: int = 96,
) -> dict:
    """Generate both diagnostic plots and print the saved paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    residual = plot_residual_slice(
        checkpoint_path=checkpoint_path,
        out_path=out_dir / RESIDUAL_PNG.name,
        time_s=time_s,
        grid_size=grid_size,
    )
    losses = plot_loss_components(log_csv=log_csv, out_path=out_dir / LOSS_PNG.name)
    summary = {
        "residual_slice": residual,
        "loss_components": losses,
        "note": (
            "Residual slice is a PINN physics diagnostic on the axis-aligned "
            "geometry box, not a validation against measured blade temperature."
        ),
    }
    print("Saved file paths:")
    print(f"  residual_slice_plot: {residual['path']}")
    print(f"  loss_components_plot: {losses['path']}")
    print(
        f"residual slice: max={residual['max_residual_k_per_s']:.3f} K/s, "
        f"median={residual['median_residual_k_per_s']:.3f} K/s at t={residual['time_s']:.2f} s"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PINN diagnostic plots.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--log-csv", type=Path, default=LOG_CSV)
    parser.add_argument("--out-dir", type=Path, default=PLOT_DIR)
    parser.add_argument("--t", type=float, default=None, dest="time_s")
    parser.add_argument("--grid-size", type=int, default=96)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    checkpoint = args.checkpoint
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    log_csv = args.log_csv
    if not log_csv.is_absolute():
        log_csv = ROOT / log_csv
    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    try:
        generate_diagnostics(
            checkpoint_path=checkpoint,
            log_csv=log_csv,
            out_dir=out_dir,
            time_s=args.time_s,
            grid_size=max(8, args.grid_size),
        )
    except (FileNotFoundError, ValueError) as error:
        print("ERROR:", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
