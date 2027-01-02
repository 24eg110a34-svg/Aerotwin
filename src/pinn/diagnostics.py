"""Stage 4 diagnostics: PDE residual slice, probe, and loss component curves.

Generates two Matplotlib plots under outputs/plots/:

1. pde_residual_slice.png: 2D slice of the PINN PDE residual magnitude in the
   x-z plane at mid-y and t = t_final, evaluated on the saved checkpoint.
2. loss_components.png: log-scale curves for the PDE, IC, BC, and data loss
   terms read from outputs/logs/train_log.csv.

Also runs a random probe of n points (default 20,000) in the geometry box at

t = t_final and writes outputs/logs/diagnostics_summary.json.

Non-finite residuals (NaN or Inf) are masked in the slice plot and counted in
the summary; they are never silently clamped to the plotting floor.

The residual slice is a diagnostic of the physics residual only. It is not a
validation against measured blade temperature.

Run from the repo root after training:
    python -m src.pinn.diagnostics
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn.export_surface import DEFAULT_CHECKPOINT, _load_model, _relative_path
from src.pinn.physics import HeatPDEConfig, INCH_TO_M, heat_residual
from src.pinn.samplers import GEOMETRY_CSV, load_blade_surface

ROOT = Path(__file__).resolve().parents[2]
LOG_CSV = ROOT / "outputs" / "logs" / "train_log.csv"
PLOT_DIR = ROOT / "outputs" / "plots"
RESIDUAL_PNG = PLOT_DIR / "pde_residual_slice.png"
LOSS_PNG = PLOT_DIR / "loss_components.png"
SUMMARY_JSON = ROOT / "outputs" / "logs" / "diagnostics_summary.json"

LOSS_SERIES = (
    ("pde_loss", "PDE", "#2563eb"),
    ("ic_loss", "IC", "#059669"),
    ("bc_loss", "BC", "#d97706"),
    ("data_loss", "data", "#dc2626"),
)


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

    nan_count = int(np.isnan(magnitude).sum())
    inf_count = int(np.isinf(magnitude).sum())
    nonfinite_mask = ~np.isfinite(magnitude)
    finite_values = magnitude[~nonfinite_mask]
    finite_max = float(finite_values.max()) if finite_values.size else 0.0
    floor = max(finite_max * 1e-6, 1e-12)
    below_floor_count = (
        int((finite_values < floor).sum()) if finite_values.size else 0
    )
    # Valid finite values below the floor are raised to the floor for LogNorm.
    # NaN and Inf cells stay NaN (masked, shown as gaps) and are counted above.
    plotted = np.where(nonfinite_mask, np.nan, np.maximum(magnitude, floor))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    image = ax.pcolormesh(
        grid_x,
        grid_z,
        np.ma.masked_invalid(plotted),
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
        f"slice y = {y_mid:.4f} m, t = {time_value:.2f} s "
        f"(non-finite cells masked: nan={nan_count}, inf={inf_count})"
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    median = float(np.median(finite_values)) if finite_values.size else float("nan")
    return {
        "path": _relative_path(out_path),
        "grid_size": int(grid_size),
        "time_s": time_value,
        "y_m": y_mid,
        "max_residual_k_per_s": finite_max,
        "median_residual_k_per_s": median,
        "floor_k_per_s": floor,
        "total_points": int(magnitude.size),
        "finite_points": int(finite_values.size),
        "nonfinite_nan_count": nan_count,
        "nonfinite_inf_count": inf_count,
        "below_floor_count": below_floor_count,
        "nonfinite_masked": True,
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


def residual_probe(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    n_points: int = 20000,
    time_s: float | None = None,
    seed: int = 0,
) -> dict:
    """Evaluate T_hat and |r| on random box points at t = t_final."""
    model, checkpoint = _load_model(checkpoint_path)
    config = HeatPDEConfig(**dict(checkpoint["pde_config"]))
    time_value = float(config.t_final if time_s is None else time_s)
    bounds = config.bounds_si()
    rng = np.random.default_rng(seed)
    count = int(n_points)
    xyz = np.column_stack(
        [rng.uniform(bounds[key][0], bounds[key][1], size=count) for key in ("x", "y", "z")]
    )

    x = torch.as_tensor(xyz[:, 0:1], dtype=torch.float64)
    y = torch.as_tensor(xyz[:, 1:2], dtype=torch.float64)
    z = torch.as_tensor(xyz[:, 2:3], dtype=torch.float64)
    t = torch.full((count, 1), time_value, dtype=torch.float64)

    model.eval()
    with torch.no_grad():
        temperature = model(x, y, z, t).detach().cpu().numpy().reshape(-1)

    x_grad = x.clone().requires_grad_(True)
    y_grad = y.clone().requires_grad_(True)
    z_grad = z.clone().requires_grad_(True)
    t_grad = t.clone().requires_grad_(True)
    with torch.enable_grad():
        residual = heat_residual(
            model, x_grad, y_grad, z_grad, t_grad, config.alpha
        )
    residual_values = residual.detach().abs().cpu().numpy().reshape(-1)

    low, high = float(config.t_initial), float(config.t_gas)
    outside = (temperature < low) | (temperature > high)
    finite_residual = residual_values[np.isfinite(residual_values)]
    if finite_residual.size:
        r_median = float(np.median(finite_residual))
        r_p99 = float(np.percentile(finite_residual, 99.0))
        r_max = float(finite_residual.max())
    else:
        r_median = r_p99 = r_max = float("nan")
    return {
        "points": count,
        "seed": int(seed),
        "time_s": time_value,
        "t_min_k": float(np.nanmin(temperature)),
        "t_max_k": float(np.nanmax(temperature)),
        "t_mean_k": float(np.nanmean(temperature)),
        "range_low_k": low,
        "range_high_k": high,
        "outside_range_points": int(outside.sum()),
        "outside_range_percent": float(100.0 * outside.mean()),
        "below_range_points": int((temperature < low).sum()),
        "above_range_points": int((temperature > high).sum()),
        "residual_median_k_per_s": r_median,
        "residual_p99_k_per_s": r_p99,
        "residual_max_k_per_s": r_max,
        "residual_nan_count": int(np.isnan(residual_values).sum()),
        "residual_inf_count": int(np.isinf(residual_values).sum()),
        "residual_finite_points": int(finite_residual.size),
        "temperature_nan_count": int(np.isnan(temperature).sum()),
        "temperature_inf_count": int(np.isinf(temperature).sum()),
        "nonfinite_flagged": True,
        "note": (
            "Random uniform points in the axis-aligned geometry box at t = t_final. "
            "Some points lie outside the solid blade; this is a residual probe, "
            "not a validation against measured blade temperature."
        ),
    }


def _residual_stats(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    if finite.size == 0:
        return {
            "count": int(values.size),
            "finite_count": 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "median_k_per_s": float("nan"),
            "p99_k_per_s": float("nan"),
            "max_k_per_s": float("nan"),
        }
    return {
        "count": int(values.size),
        "finite_count": int(finite.size),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "median_k_per_s": float(np.median(finite)),
        "p99_k_per_s": float(np.percentile(finite, 99.0)),
        "max_k_per_s": float(finite.max()),
    }


def boundary_zone_residuals(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    time_s: float | None = None,
    chunk_size: int = 4096,
) -> dict:
    model, checkpoint = _load_model(checkpoint_path)
    config = HeatPDEConfig(**dict(checkpoint["pde_config"]))
    time_value = float(config.t_final if time_s is None else time_s)
    points, normals, _ = load_blade_surface()
    frame = pd.read_csv(GEOMETRY_CSV)
    radius = np.sqrt(points[:, 1] ** 2 + points[:, 2] ** 2)
    r_min = float(radius.min())
    r_max = float(radius.max())
    span = max(r_max - r_min, 1e-12)
    zones = np.empty(len(points), dtype=object)
    cursor = 0
    for _, group in frame.groupby(["stage", "component", "profile"], sort=True):
        count = len(group)
        x_m = group["x"].to_numpy(dtype=float) * INCH_TO_M
        s_m = group["rtheta"].to_numpy(dtype=float) * INCH_TO_M
        u = (x_m - x_m.min()) / max(float(x_m.max() - x_m.min()), 1e-12)
        if count >= 3:
            coefficients = np.polyfit(x_m, s_m, 2)
            camber = np.polyval(coefficients, x_m)
        else:
            camber = np.full(count, float(s_m.mean()))
        side = s_m - camber
        local_r = radius[cursor : cursor + count]
        local_zones = np.where(
            local_r <= r_min + 0.12 * span,
            "root_platform",
            np.where(
                local_r >= r_max - 0.12 * span,
                "tip",
                np.where(
                    u < 0.15,
                    "leading_edge",
                    np.where(
                        u > 0.85,
                        "trailing_edge",
                        np.where(side >= 0.0, "pressure_side", "suction_side"),
                    ),
                ),
            ),
        )
        zones[cursor : cursor + count] = local_zones
        cursor += count
    model.eval()
    residual_values = np.empty(len(points), dtype=float)
    with torch.enable_grad():
        for start in range(0, len(points), chunk_size):
            stop = min(len(points), start + chunk_size)
            xyz = torch.as_tensor(points[start:stop], dtype=torch.float64)
            n = torch.as_tensor(normals[start:stop], dtype=torch.float64)
            x = xyz[:, 0:1].clone().requires_grad_(True)
            y = xyz[:, 1:2].clone().requires_grad_(True)
            z = xyz[:, 2:3].clone().requires_grad_(True)
            t = torch.full_like(x, time_value).requires_grad_(True)
            temp = model(x, y, z, t)
            ones = torch.ones_like(temp)
            temp_x = torch.autograd.grad(temp, x, ones, retain_graph=True)[0]
            temp_y = torch.autograd.grad(temp, y, ones, retain_graph=True)[0]
            temp_z = torch.autograd.grad(temp, z, ones, retain_graph=True)[0]
            dT_dn = temp_x * n[:, 0:1] + temp_y * n[:, 1:2] + temp_z * n[:, 2:3]
            residual = -config.k * dT_dn - config.h_conv * (temp - config.t_gas)
            residual_values[start:stop] = (
                residual.detach().abs().cpu().numpy().reshape(-1)
            )
    result = {}
    for zone in (
        "tip",
        "root_platform",
        "leading_edge",
        "trailing_edge",
        "pressure_side",
        "suction_side",
    ):
        result[zone] = _residual_stats(residual_values[zones == zone])
    return {
        "time_s": time_value,
        "points": int(len(points)),
        "zones": result,
        "overall": _residual_stats(residual_values),
        "nonfinite_flagged": True,
    }


def temporal_residual_profile(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    times: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    n_points: int = 5000,
    seed: int = 0,
) -> list[dict]:
    rows = []
    for time_value in times:
        probe = residual_probe(
            checkpoint_path=checkpoint_path,
            n_points=n_points,
            time_s=float(time_value),
            seed=seed,
        )
        rows.append(
            {
                "time_s": float(time_value),
                "points": int(probe["points"]),
                "residual_median_k_per_s": probe["residual_median_k_per_s"],
                "residual_p99_k_per_s": probe["residual_p99_k_per_s"],
                "residual_max_k_per_s": probe["residual_max_k_per_s"],
                "residual_nan_count": probe["residual_nan_count"],
                "residual_inf_count": probe["residual_inf_count"],
                "residual_finite_points": probe["residual_finite_points"],
            }
        )
    return rows


def generate_diagnostics(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    log_csv: Path = LOG_CSV,
    out_dir: Path = PLOT_DIR,
    time_s: float | None = None,
    grid_size: int = 96,
    n_probe: int = 20000,
    probe_seed: int = 0,
    summary_json: Path = SUMMARY_JSON,
) -> dict:
    """Generate both diagnostic plots, the probe, and the summary JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    residual = plot_residual_slice(
        checkpoint_path=checkpoint_path,
        out_path=out_dir / RESIDUAL_PNG.name,
        time_s=time_s,
        grid_size=grid_size,
    )
    losses = plot_loss_components(log_csv=log_csv, out_path=out_dir / LOSS_PNG.name)
    probe = residual_probe(
        checkpoint_path=checkpoint_path,
        n_points=max(1, int(n_probe)),
        time_s=time_s,
        seed=probe_seed,
    )
    zones = boundary_zone_residuals(
        checkpoint_path=checkpoint_path,
        time_s=time_s,
    )
    temporal = temporal_residual_profile(
        checkpoint_path=checkpoint_path,
        times=tuple(
            float(t)
            for t in np.linspace(0.0, float(HeatPDEConfig().t_final), 5)
        ),
        n_points=5000,
        seed=probe_seed,
    )
    summary = {
        "checkpoint": _relative_path(checkpoint_path),
        "residual_slice": residual,
        "loss_components": losses,
        "probe": probe,
        "boundary_zones": zones,
        "temporal_residual_profile": temporal,
        "nonfinite_flagged": True,
        "note": (
            "Residual slice is a PINN physics diagnostic on the axis-aligned "
            "geometry box, not a validation against measured blade temperature."
        ),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved file paths:")
    print(f"  residual_slice_plot: {residual['path']}")
    print(f"  loss_components_plot: {losses['path']}")
    print(f"  diagnostics_summary: {_relative_path(summary_json)}")
    print(
        f"residual slice: max={residual['max_residual_k_per_s']:.3f} K/s, "
        f"median={residual['median_residual_k_per_s']:.3f} K/s at t={residual['time_s']:.2f} s, "
        f"non-finite nan={residual['nonfinite_nan_count']} inf={residual['nonfinite_inf_count']}"
    )
    print("boundary zones |r| median [K/s]:", {k: round(v["median_k_per_s"], 3) if np.isfinite(v["median_k_per_s"]) else "nan" for k, v in zones["zones"].items()})
    print("temporal |r| median [K/s]:", {row["time_s"]: round(row["residual_median_k_per_s"], 3) if np.isfinite(row["residual_median_k_per_s"]) else "nan" for row in temporal})
    print(
        f"probe ({probe['points']} points, t={probe['time_s']:.2f} s): "
        f"T_hat={probe['t_min_k']:.2f}..{probe['t_max_k']:.2f} K, "
        f"outside [{probe['range_low_k']:.1f}, {probe['range_high_k']:.3f}] K="
        f"{probe['outside_range_percent']:.2f}%, "
        f"|r| median={probe['residual_median_k_per_s']:.3f}, "
        f"p99={probe['residual_p99_k_per_s']:.3f}, "
        f"max={probe['residual_max_k_per_s']:.3f} K/s, "
        f"non-finite nan={probe['residual_nan_count']} inf={probe['residual_inf_count']}"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PINN diagnostic plots.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--log-csv", type=Path, default=LOG_CSV)
    parser.add_argument("--out-dir", type=Path, default=PLOT_DIR)
    parser.add_argument("--t", type=float, default=None, dest="time_s")
    parser.add_argument("--grid-size", type=int, default=96)
    parser.add_argument("--n-probe", type=int, default=20000)
    parser.add_argument("--probe-seed", type=int, default=0)
    parser.add_argument("--summary-json", type=Path, default=SUMMARY_JSON)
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
    summary_json = args.summary_json
    if not summary_json.is_absolute():
        summary_json = ROOT / summary_json
    try:
        generate_diagnostics(
            checkpoint_path=checkpoint,
            log_csv=log_csv,
            out_dir=out_dir,
            time_s=args.time_s,
            grid_size=max(8, args.grid_size),
            n_probe=max(1, args.n_probe),
            probe_seed=args.probe_seed,
            summary_json=summary_json,
        )
    except (FileNotFoundError, ValueError) as error:
        print("ERROR:", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
