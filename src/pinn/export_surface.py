"""Stage 5: export T_hat on the real processed surface and viewer heatmap data.

Outputs:
    data/processed/pinn_surface_temperature.csv
    data/processed/pinn_surface_temperature_summary.json
    viewer/public/pinn_surface_heatmap.json

The exported T_hat values are PINN predictions.  They are not measured blade
temperatures.  The viewer JSON builds a mesh from the real processed blade
profile loops (original loop order from the raw CSV files) and colors each
vertex by T_hat at t = t_final.

All output paths are built with pathlib.Path, every parent directory is
created on demand, and the run ends with a short list of saved file paths.

Run from the repo root:
    python -m src.pinn.export_surface
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn.model import TemperatureMLP
from src.pinn.physics import HeatPDEConfig, INCH_TO_M

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_CSV = ROOT / "data" / "processed" / "hpt_geometry_xyz.csv"
PROFILE_DIR = ROOT / "data" / "raw" / "EEE-HPT-2_Stage" / "ads_results" / "csv"
DEFAULT_CHECKPOINT = ROOT / "outputs" / "checkpoints" / "final_model.pt"
OUT_CSV = ROOT / "data" / "processed" / "pinn_surface_temperature.csv"
OUT_SUMMARY = ROOT / "data" / "processed" / "pinn_surface_temperature_summary.json"
OUT_VIEWER = ROOT / "viewer" / "public" / "pinn_surface_heatmap.json"

VIEWER_MAX_DIM = 3.2
VIEWER_BASE_SCALE = 0.88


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


def _load_model(checkpoint_path: Path) -> tuple[TemperatureMLP, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pde_values = dict(checkpoint["pde_config"])
    pde_config = HeatPDEConfig(**pde_values)
    architecture = checkpoint["architecture"]
    model = TemperatureMLP(
        hidden_dim=int(architecture["hidden_dim"]),
        num_hidden_layers=int(architecture["num_hidden_layers"]),
        activation=str(architecture["activation"]),
        config=pde_config,
    ).to(dtype=torch.float64)
    model.load_state_dict(checkpoint["model_state_dict"])
    for name in ("center", "half_range", "t_ref", "t_scale"):
        if not torch.isfinite(getattr(model, name)).all():
            raise ValueError(f"Checkpoint has non-finite scaler buffer '{name}'")
    if (model.half_range <= 0).any() or not float(model.t_scale) > 0:
        raise ValueError("Checkpoint has a non-positive scaler scale")
    model.eval()
    return model, checkpoint


def _predict(
    model: TemperatureMLP, xyz_m: np.ndarray, time_value: float
) -> np.ndarray:
    coords = torch.as_tensor(xyz_m, dtype=torch.float64)
    x = coords[:, 0:1]
    y = coords[:, 1:2]
    z = coords[:, 2:3]
    t = torch.full((len(coords), 1), float(time_value), dtype=torch.float64)
    with torch.no_grad():
        temp = model(x, y, z, t)
    return temp.detach().cpu().numpy().reshape(-1)


def _profile_files() -> list[tuple[int, str, int, Path]]:
    entries: list[tuple[int, str, int, Path]] = []
    for path in sorted(PROFILE_DIR.glob("*.csv")):
        stem = path.stem.lower()
        if stem.startswith("stator"):
            component = "stator"
            rest = stem[len("stator") :]
        elif stem.startswith("rotor"):
            component = "rotor"
            rest = stem[len("rotor") :]
        else:
            continue
        try:
            stage_text, profile_text = rest.split("_", 1)
            stage = int(stage_text)
            profile = int(profile_text)
        except ValueError:
            continue
        entries.append((stage, component, profile, path))
    return entries


def _load_loops() -> list[dict]:
    loops = []
    for stage, component, profile, path in _profile_files():
        frame = pd.read_csv(
            path,
            comment="#",
            header=None,
            names=["x", "rtheta", "r"],
            sep=",",
        )
        values = frame[["x", "rtheta", "r"]].to_numpy(dtype=float)
        x_in, rtheta_in, r_in = values[:, 0], values[:, 1], values[:, 2]
        theta = rtheta_in / r_in
        xyz_m = np.column_stack(
            [
                x_in * INCH_TO_M,
                r_in * np.cos(theta) * INCH_TO_M,
                r_in * np.sin(theta) * INCH_TO_M,
            ]
        )
        loops.append(
            {
                "stage": stage,
                "component": component,
                "profile": profile,
                "file": path.name,
                "xyz_m": xyz_m,
                "r": r_in,
            }
        )
    return loops


def _build_viewer_payload(
    loops: list[dict], temperatures: dict[tuple[int, str, int], np.ndarray]
) -> dict:
    vertices: list[np.ndarray] = []
    vertex_temps: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    offsets: dict[tuple[int, str, int], tuple[int, int]] = {}

    for loop in loops:
        key = (loop["stage"], loop["component"], loop["profile"])
        start = sum(len(part) for part in vertices)
        vertices.append(loop["xyz_m"])
        vertex_temps.append(temperatures[key])
        offsets[key] = (start, len(loop["xyz_m"]))

    all_points = np.concatenate(vertices, axis=0)
    all_temps = np.concatenate(vertex_temps, axis=0)
    center = 0.5 * (all_points.min(axis=0) + all_points.max(axis=0))
    extent = all_points.max(axis=0) - all_points.min(axis=0)
    scale = VIEWER_MAX_DIM / max(float(extent.max()), 1e-12)
    positions = (all_points - center) * scale

    # Connect adjacent radial profiles of the same stage/component in loop order.
    groups: dict[tuple[int, str], list[dict]] = {}
    for loop in loops:
        groups.setdefault((loop["stage"], loop["component"]), []).append(loop)
    for group_loops in groups.values():
        ordered = sorted(group_loops, key=lambda item: (float(item["r"].mean()), item["profile"]))
        for lower, upper in zip(ordered[:-1], ordered[1:]):
            lower_key = (lower["stage"], lower["component"], lower["profile"])
            upper_key = (upper["stage"], upper["component"], upper["profile"])
            lower_start, lower_count = offsets[lower_key]
            upper_start, upper_count = offsets[upper_key]
            count = min(lower_count, upper_count)
            for index in range(count):
                next_index = (index + 1) % count
                a = lower_start + index
                b = upper_start + index
                c = lower_start + next_index
                d = upper_start + next_index
                triangles.append(np.array([[a, b, c], [c, b, d]], dtype=np.int64))

    triangle_array = (
        np.concatenate(triangles, axis=0)
        if triangles
        else np.zeros((0, 3), dtype=np.int64)
    )
    return {
        "metadata": {
            "source": "AeroTwin PINN prediction on real processed blade surface geometry",
            "positions_model": "normalized viewer coordinates (centered, max extent 3.2)",
            "viewer_base_scale": VIEWER_BASE_SCALE,
            "vertices": int(len(positions)),
            "triangles": int(len(triangle_array)),
            "min_temperature_k": float(all_temps.min()),
            "max_temperature_k": float(all_temps.max()),
            "mean_temperature_k": float(all_temps.mean()),
            "data_limited": True,
            "prediction_validated": False,
            "note": (
                "PINN prediction from physics, initial condition, and blade-surface "
                "convection BC only. The data loss is inactive because real blade "
                "wall temperature and transient time are missing. Not measured data. "
                "Not validated; values can exceed T_gas."
            ),
        },
        "positions": np.round(positions, 4).reshape(-1).tolist(),
        "temperatures_k": np.round(all_temps, 2).tolist(),
        "triangles": triangle_array.reshape(-1).tolist(),
    }


def export_surface(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    time_s: float | None = None,
    out_csv: Path = OUT_CSV,
    out_summary: Path = OUT_SUMMARY,
    out_viewer: Path = OUT_VIEWER,
    n_time_frames: int = 9,
) -> dict:
    model, checkpoint = _load_model(checkpoint_path)
    pde_config = HeatPDEConfig(**dict(checkpoint["pde_config"]))
    time_value = float(pde_config.t_final if time_s is None else time_s)

    geometry = pd.read_csv(GEOMETRY_CSV)
    xyz_m = geometry[["x", "y", "z"]].to_numpy(dtype=float) * INCH_TO_M
    temperatures = _predict(model, xyz_m, time_value)

    export_frame = geometry.copy()
    export_frame["x_m"] = xyz_m[:, 0]
    export_frame["y_m"] = xyz_m[:, 1]
    export_frame["z_m"] = xyz_m[:, 2]
    export_frame["t_s"] = time_value
    export_frame["T_hat_K"] = temperatures
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    export_frame.to_csv(out_csv, index=False, float_format="%.6f")

    loops = _load_loops()
    slices: list[tuple[tuple[int, str, int], int, int]] = []
    offset = 0
    for loop in loops:
        count = len(loop["xyz_m"])
        key = (loop["stage"], loop["component"], loop["profile"])
        slices.append((key, offset, offset + count))
        offset += count
    all_loop_xyz = np.concatenate([loop["xyz_m"] for loop in loops], axis=0)

    def _loop_map(flat: np.ndarray) -> dict[tuple[int, str, int], np.ndarray]:
        return {key: flat[start:stop] for key, start, stop in slices}

    requested_flat = _predict(model, all_loop_xyz, time_value)
    loop_temperatures = _loop_map(requested_flat)

    # Sample the PINN at baseline times in [0, t_final] for the viewer time slider.
    frame_count = max(2, int(n_time_frames))
    frame_times = np.linspace(0.0, float(pde_config.t_final), frame_count)
    frames: list[dict] = []
    global_min = float(requested_flat.min())
    global_max = float(requested_flat.max())
    for frame_time in frame_times:
        flat = _predict(model, all_loop_xyz, float(frame_time))
        global_min = min(global_min, float(flat.min()))
        global_max = max(global_max, float(flat.max()))
        frames.append(
            {
                "time_s": round(float(frame_time), 6),
                "temperatures_k": np.round(flat, 2).tolist(),
            }
        )

    viewer_payload = _build_viewer_payload(loops, loop_temperatures)
    metadata = viewer_payload["metadata"]
    metadata["time_s"] = time_value
    metadata["time_start_s"] = float(frame_times[0])
    metadata["time_end_s"] = float(frame_times[-1])
    metadata["time_frames"] = int(frame_count)
    metadata["slice_min_temperature_k"] = metadata["min_temperature_k"]
    metadata["slice_max_temperature_k"] = metadata["max_temperature_k"]
    metadata["min_temperature_k"] = float(global_min)
    metadata["max_temperature_k"] = float(global_max)
    metadata["checkpoint"] = _relative_path(checkpoint_path)
    metadata["note"] = (
        str(metadata["note"])
        + " Time frames are baseline samples in [0, t_final]; t_final is an assumption, not measured time."
    )
    viewer_payload["metadata"] = metadata
    viewer_payload["frames"] = frames
    out_viewer.parent.mkdir(parents=True, exist_ok=True)
    out_viewer.write_text(
        json.dumps(viewer_payload, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    summary = {
        "checkpoint": _relative_path(checkpoint_path),
        "git_commit": checkpoint.get("git_commit"),
        "seed": checkpoint.get("seed"),
        "t_final": float(pde_config.t_final),
        "normalization": checkpoint.get("normalization"),
        "checkpoint_training": checkpoint.get("training"),
        "time_s": time_value,
        "time_note": (
            "t_final is a baseline time window from HeatPDEConfig; no measured "
            "transient time exists in the raw data."
        ),
        "processed_csv": _relative_path(out_csv),
        "viewer_heatmap_json": _relative_path(out_viewer),
        "surface_points": int(len(geometry)),
        "temperature_k": {
            "min": float(temperatures.min()),
            "max": float(temperatures.max()),
            "mean": float(temperatures.mean()),
            "units": "K",
        },
        "viewer_mesh": viewer_payload["metadata"],
        "viewer_time_range_s": [float(frame_times[0]), float(frame_times[-1])],
        "viewer_time_frames": int(frame_count),
        "viewer_temperature_k": {
            "min": float(global_min),
            "max": float(global_max),
            "units": "K",
        },
        "pinn_temperature_training_ready": False,
        "data_limited": True,
        "prediction_validated": False,
        "note": (
            "T_hat is a PINN prediction from physics, initial condition, and "
            "blade-surface convection BC only. It is not measured blade wall "
            "temperature. Real WallTemperature[K] is 0.0 at all raw points and "
            "no transient time exists, so the data loss stayed inactive. "
            "The prediction is not validated and its range can exceed T_gas "
            "because training is short and data-free."
        ),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _print_saved_paths(
        {
            "surface_csv": out_csv,
            "surface_summary_json": out_summary,
            "viewer_heatmap_json": out_viewer,
        }
    )
    print(
        "T_hat surface [K]:",
        f"min={temperatures.min():.2f} max={temperatures.max():.2f} mean={temperatures.mean():.2f}",
    )
    print(
        "viewer mesh:",
        f"vertices={viewer_payload['metadata']['vertices']} "
        f"triangles={viewer_payload['metadata']['triangles']} "
        f"T range=[{viewer_payload['metadata']['min_temperature_k']:.2f}, "
        f"{viewer_payload['metadata']['max_temperature_k']:.2f}] K",
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PINN surface temperature.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--t", type=float, default=None, dest="time_s")
    parser.add_argument("--time-frames", type=int, default=9)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    checkpoint = args.checkpoint
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    try:
        export_surface(
            checkpoint_path=checkpoint,
            time_s=args.time_s,
            n_time_frames=args.time_frames,
        )
    except (FileNotFoundError, ValueError) as error:
        print("ERROR:", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
