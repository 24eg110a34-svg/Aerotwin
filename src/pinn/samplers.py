"""Point samplers for the stage 3 transient heat-equation PINN.

The processed data has real blade surface geometry (x, y, z in inches) but no
solid volume mesh and no transient time levels.

Sampler assumptions (documented, not hidden):
- Interior collocation points are drawn uniformly in the axis-aligned box that
  bounds the processed blade geometry (HeatPDEConfig.bounds_si).  A solid
  volume mesh is not available, so some points can lie outside the blade.
- Initial-condition points use the same spatial box at t = 0 with the baseline
  T_initial = 300 K from HeatPDEConfig.  This is a baseline assumption, not
  measured data.
- Boundary-condition points use the real processed blade surface points.
  Outward unit normals are estimated per blade profile from local surface
  geometry because a surface mesh in the processed frame is not available.
  Only the blade-surface convection (Robin) BC is sampled.  Hub and shroud
  adiabatic faces are not present in the processed geometry.
- The data loss uses real wall temperature only if a processed file has a
  positive wall temperature and a time column.  Currently WallTemperature[K]
  is zero at all raw points and no transient time exists, so the data term is
  inactive and the status is reported honestly.

Run from the repo root:
    python -m src.pinn.samplers
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn.physics import HeatPDEConfig, INCH_TO_M

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_CSV = ROOT / "data" / "processed" / "hpt_geometry_xyz.csv"
SURFACE_FLOW_CSV = ROOT / "data" / "processed" / "hpt_surface_flow.csv"

_NORMAL_NEIGHBORS = 16


@dataclass
class PointBatch:
    """Physical SI point tensors for one loss term."""

    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    t: torch.Tensor
    normals: torch.Tensor | None = None
    temperature: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.x.shape[0])


@dataclass(frozen=True)
class SamplerConfig:
    """Point counts and random seed for the samplers."""

    n_interior: int = 1024
    n_initial: int = 256
    n_boundary: int = 512
    seed: int = 0
    near_surface_fraction: float = 0.0
    near_surface_offset_m: float = 0.003


@dataclass
class DataReference:
    """Real wall-temperature reference for the data loss term, if usable."""

    available: bool
    reason: str
    batch: PointBatch | None
    status: dict


def _as_leaf(values: np.ndarray, dtype, requires_grad: bool) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=dtype).reshape(-1, 1)
    if requires_grad:
        tensor.requires_grad_(True)
    return tensor


def _uniform_spatial(
    rng: np.random.Generator, config: HeatPDEConfig, count: int
) -> np.ndarray:
    bounds = config.bounds_si()
    columns = [
        rng.uniform(bounds[key][0], bounds[key][1], size=count)
        for key in ("x", "y", "z")
    ]
    return np.column_stack(columns)


def _near_surface_spatial(
    rng: np.random.Generator,
    config: HeatPDEConfig,
    count: int,
    offset_m: float,
    points: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Sample points inside the blade near the surface by offsetting along -normal."""
    indices = rng.integers(0, len(points), size=count)
    depth = rng.uniform(0.0, max(float(offset_m), 0.0), size=count)[:, None]
    xyz = points[indices] - normals[indices] * depth
    bounds = config.bounds_si()
    for axis_index, key in enumerate(("x", "y", "z")):
        low, high = bounds[key]
        xyz[:, axis_index] = np.clip(xyz[:, axis_index], low, high)
    return xyz


def sample_interior(
    config: HeatPDEConfig,
    sampler: SamplerConfig,
    dtype=torch.float32,
) -> PointBatch:
    """Sample collocation points in the bounding box and time window.

    If near_surface_fraction is above zero, that share of the points is drawn
    near the blade surface (up to near_surface_offset_m along the inward normal)
    so the thin thermal layer near the surface is covered.
    """
    rng = np.random.default_rng(sampler.seed)
    fraction = min(max(float(sampler.near_surface_fraction), 0.0), 1.0)
    count_near = int(round(sampler.n_interior * fraction))
    count_box = sampler.n_interior - count_near
    xyz = _uniform_spatial(rng, config, count_box)
    if count_near > 0:
        points, normals, _ = load_blade_surface()
        near = _near_surface_spatial(
            rng, config, count_near, sampler.near_surface_offset_m, points, normals
        )
        xyz = np.concatenate([xyz, near], axis=0)
    bounds = config.bounds_si()
    time = rng.uniform(bounds["t"][0], bounds["t"][1], size=sampler.n_interior)
    return PointBatch(
        x=_as_leaf(xyz[:, 0], dtype, True),
        y=_as_leaf(xyz[:, 1], dtype, True),
        z=_as_leaf(xyz[:, 2], dtype, True),
        t=_as_leaf(time, dtype, True),
    )


def sample_initial(
    config: HeatPDEConfig,
    sampler: SamplerConfig,
    dtype=torch.float32,
) -> PointBatch:
    """Sample initial-condition points at t = 0 in the bounding box."""
    rng = np.random.default_rng(sampler.seed + 1)
    xyz = _uniform_spatial(rng, config, sampler.n_initial)
    time = np.full(sampler.n_initial, float(config.bounds_si()["t"][0]))
    return PointBatch(
        x=_as_leaf(xyz[:, 0], dtype, False),
        y=_as_leaf(xyz[:, 1], dtype, False),
        z=_as_leaf(xyz[:, 2], dtype, False),
        t=_as_leaf(time, dtype, False),
    )


def _profile_normals(points_2d: np.ndarray) -> np.ndarray:
    """Estimate outward unit normals for one 2D blade profile.

    points_2d has columns (x, rtheta) in metres.  The local tangent comes from
    PCA of the nearest-neighbour points.  The normal is perpendicular to that
    tangent and is flipped to point away from the profile centroid.
    """
    count = len(points_2d)
    if count < 3:
        raise ValueError("Need at least 3 points to estimate profile normals")
    squared = np.sum(points_2d**2, axis=1)
    distances = (
        squared[:, None] + squared[None, :] - 2.0 * (points_2d @ points_2d.T)
    )
    np.maximum(distances, 0.0, out=distances)
    k = min(_NORMAL_NEIGHBORS, count)
    neighbor_indices = np.argpartition(distances, k - 1, axis=1)[:, :k]
    neighbors = points_2d[neighbor_indices]
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered)
    _, eigenvectors = np.linalg.eigh(covariance)
    tangent = eigenvectors[:, :, -1]
    normals = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12

    centroid = points_2d.mean(axis=0)
    outward = points_2d - centroid
    flip = np.einsum("ij,ij->i", normals, outward) < 0.0
    normals[flip] *= -1.0
    return normals


def load_blade_surface() -> tuple[np.ndarray, np.ndarray, dict]:
    """Load real processed blade surface points and estimated normals.

    Returns (points_m [N, 3], normals [N, 3], metadata).  Normals point out
    of the blade surface and are unit length.
    """
    if not GEOMETRY_CSV.exists():
        raise FileNotFoundError(f"Processed geometry file not found: {GEOMETRY_CSV}")
    frame = pd.read_csv(GEOMETRY_CSV)
    required = {"x", "y", "z", "rtheta", "theta_rad", "component", "stage", "profile"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{GEOMETRY_CSV.name}: missing columns {sorted(missing)}")

    all_points: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    profile_count = 0
    for _, group in frame.groupby(["stage", "component", "profile"], sort=True):
        profile_count += 1
        x_m = group["x"].to_numpy(dtype=float) * INCH_TO_M
        s_m = group["rtheta"].to_numpy(dtype=float) * INCH_TO_M
        theta = group["theta_rad"].to_numpy(dtype=float)
        normal_2d = _profile_normals(np.column_stack([x_m, s_m]))

        # e_theta = (0, -sin(theta), cos(theta)) for y=r*cos(theta), z=r*sin(theta)
        normals_3d = np.column_stack(
            [
                normal_2d[:, 0],
                normal_2d[:, 1] * (-np.sin(theta)),
                normal_2d[:, 1] * np.cos(theta),
            ]
        )
        points_3d = group[["x", "y", "z"]].to_numpy(dtype=float) * INCH_TO_M
        all_points.append(points_3d)
        all_normals.append(normals_3d)

    points = np.concatenate(all_points, axis=0)
    normals = np.concatenate(all_normals, axis=0)
    norm_lengths = np.linalg.norm(normals, axis=1)
    meta = {
        "source_file": str(GEOMETRY_CSV.relative_to(ROOT)).replace("\\", "/"),
        "points": int(len(points)),
        "profiles": int(profile_count),
        "normal_unit_max_error": float(np.max(np.abs(norm_lengths - 1.0))),
        "note": (
            "Surface points are real processed geometry. Normals are estimated "
            "per profile from local point geometry because no surface mesh "
            "exists in the processed frame."
        ),
    }
    return points, normals, meta


def sample_boundary(
    config: HeatPDEConfig,
    sampler: SamplerConfig,
    dtype=torch.float32,
) -> tuple[PointBatch, dict]:
    """Sample blade-surface convection BC points with outward normals."""
    points, normals, meta = load_blade_surface()
    rng = np.random.default_rng(sampler.seed + 2)
    surface_count = len(points)
    requested = int(sampler.n_boundary)
    if requested <= 0 or requested >= surface_count:
        indices = np.arange(surface_count)
    else:
        indices = rng.choice(surface_count, size=requested, replace=False)
        indices.sort()

    selected_points = points[indices]
    selected_normals = normals[indices]
    bounds = config.bounds_si()
    time = rng.uniform(bounds["t"][0], bounds["t"][1], size=len(selected_points))
    batch = PointBatch(
        x=_as_leaf(selected_points[:, 0], dtype, True),
        y=_as_leaf(selected_points[:, 1], dtype, True),
        z=_as_leaf(selected_points[:, 2], dtype, True),
        t=_as_leaf(time, dtype, True),
        normals=torch.as_tensor(selected_normals, dtype=dtype).reshape(-1, 3),
    )
    return batch, meta


def surface_geometry_summary() -> dict:
    """Report surface geometry counts without sampling random points."""
    _, _, meta = load_blade_surface()
    return meta


def load_data_reference(dtype=torch.float32) -> DataReference:
    """Load real wall-temperature reference data if it is usable.

    The data term needs a positive blade wall temperature and a transient time
    column.  If either is missing, available is False and batch is None.
    """
    status: dict = {
        "source_file": str(SURFACE_FLOW_CSV.relative_to(ROOT)).replace("\\", "/"),
        "exists": SURFACE_FLOW_CSV.exists(),
    }
    if not SURFACE_FLOW_CSV.exists():
        reason = (
            "Processed surface flow file is missing. Run "
            "python -m src.extract_surface_temperature first."
        )
        return DataReference(False, reason, None, status)

    frame = pd.read_csv(SURFACE_FLOW_CSV)
    status["rows"] = int(len(frame))
    reasons: list[str] = []

    required = {"x_m", "y_m", "z_m", "wall_temperature_k"}
    missing = required.difference(frame.columns)
    if missing:
        return DataReference(
            False,
            f"Missing columns {sorted(missing)} in processed surface flow file.",
            None,
            status,
        )

    wall_t = frame["wall_temperature_k"].to_numpy(dtype=float)
    valid_wall = np.isfinite(wall_t) & (wall_t > 0.0)
    status["valid_wall_temperature_rows"] = int(valid_wall.sum())
    status["wall_temperature_min"] = float(np.nanmin(wall_t))
    status["wall_temperature_max"] = float(np.nanmax(wall_t))
    if "static_temperature_k" in frame.columns:
        static_t = frame["static_temperature_k"].to_numpy(dtype=float)
        status["static_temperature_min"] = float(np.nanmin(static_t))
        status["static_temperature_max"] = float(np.nanmax(static_t))
    if status["valid_wall_temperature_rows"] == 0:
        reasons.append(
            "WallTemperature[K] is zero at all extracted surface points; "
            "StaticTemperature[K] is gas-side fluid temperature, not solid "
            "blade temperature"
        )

    time_column = next(
        (column for column in ("t_s", "t", "time_s") if column in frame.columns),
        None,
    )
    status["transient_time_available"] = time_column is not None
    if time_column is None:
        reasons.append("no transient time column exists in the extracted data")

    status["ready"] = not reasons
    if reasons:
        return DataReference(False, "; ".join(reasons) + ".", None, status)

    frame = frame.loc[valid_wall].reset_index(drop=True)
    target = frame["wall_temperature_k"].to_numpy(dtype=float)
    batch = PointBatch(
        x=_as_leaf(frame["x_m"].to_numpy(dtype=float), dtype, False),
        y=_as_leaf(frame["y_m"].to_numpy(dtype=float), dtype, False),
        z=_as_leaf(frame["z_m"].to_numpy(dtype=float), dtype, False),
        t=_as_leaf(frame[time_column].to_numpy(dtype=float), dtype, False),
        temperature=_as_leaf(target, dtype, False),
    )
    return DataReference(True, "Real wall temperature and time data are usable.", batch, status)


def main() -> int:
    config = HeatPDEConfig()
    sampler = SamplerConfig()
    interior = sample_interior(config, sampler)
    initial = sample_initial(config, sampler)
    boundary, meta = sample_boundary(config, sampler)
    reference = load_data_reference()

    print("surface geometry:", meta)
    print("interior points:", len(interior))
    print("initial points:", len(initial))
    print("boundary points:", len(boundary))
    print("data reference available:", reference.available)
    print("data reference reason:", reference.reason)
    print("data reference status:", reference.status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
