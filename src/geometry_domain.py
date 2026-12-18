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


def _min_distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance from each (N, 2) point to a (M, 2) polyline."""
    pts = np.asarray(points, dtype=np.float64)
    poly = np.asarray(polyline, dtype=np.float64)
    a = poly[:-1]  # (S, 2)
    b = poly[1:]   # (S, 2)
    ab = b - a     # (S, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (S,)

    # Broadcast over (N, S, 2)
    ap = pts[:, None, :] - a[None, :, :]
    safe_len2 = np.where(ab_len2 > 0.0, ab_len2, 1.0)
    t = np.sum(ap * ab[None, :, :], axis=2) / safe_len2[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    return dists.min(axis=1)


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

        class PassagePolygon(dde.geometry.Polygon):
            """Polygon with multi-segment stepping in random_boundary_points for dense walls."""

            def random_boundary_points(self, n, random="pseudo"):
                u = np.ravel(dde.geometry.sampler.sample(n + self.nvertices, 1, random))
                l = 0.0
                for i in range(0, self.nvertices - 1):
                    l += self.diagonals[i, i + 1]
                    u = u[np.logical_not(dde.geometry.geometry_2d.isclose(u, l / self.perimeter))]
                u = u[:n] * self.perimeter
                u.sort()

                pts = []
                i = -1
                l0 = 0.0
                l1 = self.diagonals[i, i + 1]
                v = (self.vertices[i + 1] - self.vertices[i]) / self.diagonals[i, i + 1]
                for length in u:
                    while length > l1 and i < self.nvertices - 2:
                        i += 1
                        l0, l1 = l1, l1 + self.diagonals[i, i + 1]
                        v = (self.vertices[i + 1] - self.vertices[i]) / self.diagonals[i, i + 1]
                    pts.append((length - l0) * v + self.vertices[i])
                return np.vstack(pts).astype(dde.config.real(np), copy=False)

        return PassagePolygon(self.polygon_vertices(normalized=normalized))

    def to_deepxde_spacetime(self, t_bounds: tuple[float, float] = (0.0, 1.0), normalized: bool = True):
        """Wrap the 2D meridional polygon with TimeDomain + GeometryXTime for unsteady flow."""
        import deepxde as dde

        geom = self.to_deepxde_polygon(normalized=normalized)
        timedomain = dde.geometry.TimeDomain(t_bounds[0], t_bounds[1])
        return dde.geometry.GeometryXTime(geom, timedomain)

    def classify_boundary_points(
        self,
        points: np.ndarray,
        normalized: bool = True,
    ) -> tuple[dict[str, np.ndarray], float]:
        """Assign boundary points to hub, shroud, inlet, or outlet by minimum edge distance."""
        edges = self.edges_normalized if normalized else self.edges_physical
        edge_names = ("hub", "shroud", "inlet", "outlet")
        dist_matrix = np.column_stack([_min_distance_to_polyline(points, edges[name]) for name in edge_names])
        nearest_idx = np.argmin(dist_matrix, axis=1)
        min_dists = dist_matrix[np.arange(len(points)), nearest_idx]
        grouped = {name: points[nearest_idx == idx] for idx, name in enumerate(edge_names)}
        return grouped, float(min_dists.max())

    def sample_and_verify(
        self,
        n_domain: int = 1200,
        n_boundary: int = 600,
        time_bounds: tuple[float, float] | None = (0.0, 1.0),
        normalized: bool = True,
        seed: int = 42,
    ) -> dict:
        """Sample interior and boundary points from DeepXDE geometry and verify placement."""
        import deepxde as dde

        dde.config.set_random_seed(seed)
        poly = self.to_deepxde_polygon(normalized=normalized)
        interior = poly.random_points(n_domain)
        boundary = poly.random_boundary_points(n_boundary)

        if not np.all(poly.inside(interior)):
            raise AssertionError("Some sampled interior points fall outside the passage polygon.")
        if not np.all(poly.on_boundary(boundary)):
            bad = int(np.sum(~poly.on_boundary(boundary)))
            raise AssertionError(f"{bad}/{len(boundary)} boundary points failed polygon.on_boundary().")

        boundary_by_edge, max_boundary_dist = self.classify_boundary_points(boundary, normalized=normalized)
        if max_boundary_dist > 1e-5:
            raise AssertionError(f"Boundary point deviated from passage edges by {max_boundary_dist:.3e}")

        spacetime_summary = None
        if time_bounds is not None:
            gxt = self.to_deepxde_spacetime(t_bounds=time_bounds, normalized=normalized)
            xt_interior = gxt.random_points(min(200, n_domain))
            xt_boundary = gxt.random_boundary_points(min(100, n_boundary))
            if not np.all(poly.inside(xt_interior[:, :2])):
                raise AssertionError("GeometryXTime interior spatial coordinates fall outside polygon.")
            if not np.all(poly.on_boundary(xt_boundary[:, :2])):
                raise AssertionError("GeometryXTime boundary spatial coordinates are not on polygon boundary.")
            spacetime_summary = {
                "interior_shape": xt_interior.shape,
                "boundary_shape": xt_boundary.shape,
                "t_range": (float(xt_interior[:, 2].min()), float(xt_interior[:, 2].max())),
            }

        return {
            "polygon": poly,
            "interior": interior,
            "boundary": boundary,
            "boundary_by_edge": boundary_by_edge,
            "max_boundary_dist": max_boundary_dist,
            "spacetime": spacetime_summary,
        }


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
    from src.visualization import plot_normalized_domain, plot_sampled_domain

    domain = build_meridional_domain()
    loaded_scaler = CoordinateScaler.load("data/processed/meridional_domain_bounds.json")

    norm_edges = domain.edges_normalized
    roundtrip_hub = loaded_scaler.to_physical(norm_edges["hub"])
    max_err = float(np.max(np.abs(roundtrip_hub - domain.hub)))
    assert max_err < 1e-12, f"Round-trip scaling error too large: {max_err}"

    sampling = domain.sample_and_verify(n_domain=1200, n_boundary=600, time_bounds=(0.0, 1.0), normalized=True)

    domain_plot_path = plot_normalized_domain(
        norm_edges,
        save_path="data/processed/normalized_meridional_domain.png",
        polygon_vertices=domain.polygon_vertices(normalized=True),
    )
    sample_plot_path = plot_sampled_domain(
        norm_edges,
        interior_pts=sampling["interior"],
        boundary_by_edge=sampling["boundary_by_edge"],
        save_path="data/processed/sampled_meridional_domain.png",
        polygon_vertices=domain.polygon_vertices(normalized=True),
    )

    edge_counts = {name: int(len(pts)) for name, pts in sampling["boundary_by_edge"].items()}
    print("Saved bounds:", Path("data/processed/meridional_domain_bounds.json"))
    print("Saved domain plot:", domain_plot_path)
    print("Saved sampling plot:", sample_plot_path)
    print("Round-trip max abs error:", f"{max_err:.3e}")
    print("Interior samples verified:", len(sampling["interior"]))
    print("Boundary samples by edge:", edge_counts, "| max edge dist:", f"{sampling['max_boundary_dist']:.3e}")
    print("GeometryXTime check:", sampling["spacetime"])
    print("Normalized edge ranges:", summarize_edges(norm_edges))


if __name__ == "__main__":
    main()
