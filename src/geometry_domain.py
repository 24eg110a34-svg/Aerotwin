from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


def _find_coord_column(columns: pd.Index, candidates: tuple[str, ...]) -> str:
    """Find a coordinate column matching candidate names (case-insensitive)."""
    normalized = {str(col).strip().lstrip("#").strip().lower(): str(col) for col in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    for key, original in normalized.items():
        if any(key.startswith(cand + " ") or key.startswith(cand + "(") or key.startswith(cand + "_") for cand in candidates):
            return original
    raise ValueError(f"Could not find column matching {candidates} in {list(columns)}")


def read_xr_csv(path: str | Path) -> np.ndarray:
    """Load a 2D (x, r) boundary curve from CSV, sorted by axial coordinate x."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    x_col = _find_coord_column(df.columns, ("x", "axial"))
    r_col = _find_coord_column(df.columns, ("r", "radius", "radial"))

    coords = df[[x_col, r_col]].apply(pd.to_numeric, errors="coerce").dropna()
    coords = coords.drop_duplicates().sort_values(x_col, kind="mergesort")
    arr = coords.to_numpy(dtype=np.float64)
    if arr.shape[0] < 2:
        raise ValueError(f"Expected at least 2 valid (x, r) points in {path}, got {arr.shape[0]}")
    return arr


@dataclass
class CoordinateScaler:
    """Min-max scaler mapping 2D physical coordinates (e.g. x, r or rtheta) into [0, 1]^2."""

    coord_names: tuple[str, str]
    mins: np.ndarray
    maxs: np.ndarray
    domain_type: str = "meridional_passage"

    def __post_init__(self) -> None:
        self.mins = np.asarray(self.mins, dtype=np.float64)
        self.maxs = np.asarray(self.maxs, dtype=np.float64)
        if self.mins.shape != (2,) or self.maxs.shape != (2,):
            raise ValueError("mins and maxs must have shape (2,)")
        spans = self.maxs - self.mins
        if np.any(spans <= 0.0):
            raise ValueError(f"Coordinate spans must be positive, got spans={spans}")

    @classmethod
    def fit(
        cls,
        points: np.ndarray,
        coord_names: tuple[str, str] = ("x", "r"),
        domain_type: str = "meridional_passage",
    ) -> CoordinateScaler:
        """Fit min/max bounds from an (N, 2) array of physical coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, 2) array, got shape {pts.shape}")
        return cls(
            coord_names=coord_names,
            mins=pts.min(axis=0),
            maxs=pts.max(axis=0),
            domain_type=domain_type,
        )

    @property
    def spans(self) -> np.ndarray:
        return self.maxs - self.mins

    def to_normalized(self, points: np.ndarray) -> np.ndarray:
        """Map physical coordinates into [0, 1]^2."""
        pts = np.asarray(points, dtype=np.float64)
        return (pts - self.mins) / self.spans

    def to_physical(self, norm_points: np.ndarray) -> np.ndarray:
        """Map normalized [0, 1]^2 coordinates back to physical units."""
        pts = np.asarray(norm_points, dtype=np.float64)
        return pts * self.spans + self.mins

    transform = to_normalized
    inverse_transform = to_physical

    def to_dict(self) -> dict:
        return {
            "domain_type": self.domain_type,
            "coord_names": list(self.coord_names),
            "bounds": {
                self.coord_names[0]: {"min": float(self.mins[0]), "max": float(self.maxs[0])},
                self.coord_names[1]: {"min": float(self.mins[1]), "max": float(self.maxs[1])},
            },
        }

    def save(self, path: str | Path) -> Path:
        """Save coordinate bounds to JSON for later denormalization of predictions."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> CoordinateScaler:
        """Load saved coordinate bounds from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        c0, c1 = payload["coord_names"]
        bounds = payload["bounds"]
        return cls(
            coord_names=(c0, c1),
            mins=np.array([bounds[c0]["min"], bounds[c1]["min"]], dtype=np.float64),
            maxs=np.array([bounds[c0]["max"], bounds[c1]["max"]], dtype=np.float64),
            domain_type=payload.get("domain_type", "meridional_passage"),
        )


@dataclass
class MeridionalDomain:
    """Locked 2D meridional (x, r) passage with separated hub, shroud, inlet, and outlet edges."""

    hub: np.ndarray
    shroud: np.ndarray
    inlet: np.ndarray
    outlet: np.ndarray
    scaler: CoordinateScaler

    @property
    def edges_physical(self) -> dict[str, np.ndarray]:
        return {
            "hub": self.hub,
            "shroud": self.shroud,
            "inlet": self.inlet,
            "outlet": self.outlet,
        }

    @property
    def edges_normalized(self) -> dict[str, np.ndarray]:
        return {name: self.scaler.to_normalized(pts) for name, pts in self.edges_physical.items()}

    def polygon_vertices(self, normalized: bool = True) -> np.ndarray:
        """Return ordered CCW polygon vertices (hub left->right, then shroud right->left)."""
        verts = np.vstack([self.hub, self.shroud[::-1]])
        return self.scaler.to_normalized(verts) if normalized else verts

    def to_deepxde_polygon(self, normalized: bool = True):
        """Construct a DeepXDE Polygon geometry for the 2D meridional passage."""
        import deepxde as dde

        return dde.geometry.Polygon(self.polygon_vertices(normalized=normalized))


def build_meridional_domain(
    hub_csv: str | Path = Path("data/processed/hub_geometry.csv"),
    shroud_csv: str | Path = Path("data/processed/shroud_geometry.csv"),
    bounds_out: str | Path | None = Path("data/processed/meridional_domain_bounds.json"),
) -> MeridionalDomain:
    """Load hub/shroud geometry, separate all 4 passage edges, and fit [0, 1]^2 scaler."""
    hub = read_xr_csv(hub_csv)
    shroud = read_xr_csv(shroud_csv)

    inlet = np.vstack([hub[0], shroud[0]])
    outlet = np.vstack([hub[-1], shroud[-1]])

    all_points = np.vstack([hub, shroud])
    scaler = CoordinateScaler.fit(all_points, coord_names=("x", "r"), domain_type="meridional_passage")
    if bounds_out is not None:
        scaler.save(bounds_out)

    return MeridionalDomain(
        hub=hub,
        shroud=shroud,
        inlet=inlet,
        outlet=outlet,
        scaler=scaler,
    )


def summarize_edges(edges: Mapping[str, np.ndarray]) -> dict[str, dict[str, tuple[float, float]]]:
    """Return min/max summary per edge for validation."""
    summary = {}
    for name, pts in edges.items():
        summary[name] = {
            "count": int(pts.shape[0]),
            "x_range": (float(pts[:, 0].min()), float(pts[:, 0].max())),
            "r_range": (float(pts[:, 1].min()), float(pts[:, 1].max())),
        }
    return summary


def main() -> None:
    from src.visualization import plot_normalized_domain

    domain = build_meridional_domain()
    loaded_scaler = CoordinateScaler.load("data/processed/meridional_domain_bounds.json")

    norm_edges = domain.edges_normalized
    roundtrip_hub = loaded_scaler.to_physical(norm_edges["hub"])
    max_err = float(np.max(np.abs(roundtrip_hub - domain.hub)))
    assert max_err < 1e-12, f"Round-trip scaling error too large: {max_err}"

    poly = domain.to_deepxde_polygon(normalized=True)
    interior_pts = poly.random_points(100)
    assert interior_pts.shape == (100, 2)

    plot_path = plot_normalized_domain(
        norm_edges,
        save_path="data/processed/normalized_meridional_domain.png",
        polygon_vertices=domain.polygon_vertices(normalized=True),
    )

    print("Saved bounds:", Path("data/processed/meridional_domain_bounds.json"))
    print("Saved plot:", plot_path)
    print("Round-trip max abs error:", f"{max_err:.3e}")
    print("Normalized edge ranges:", summarize_edges(norm_edges))


if __name__ == "__main__":
    main()
