"""Extract real surface flow temperatures from the raw Tecplot SURFDATA files.

Raw files:
    data/raw/EEE-HPT-2_Stage/ads_results/EEE-HPT-{0,1,2,3}-SURFDATA.plt

Zone 0 ("Airfoil SurfData") holds the blade surface points.  Raw coordinates
are in millimetres with axes (X axial, Y tangential, Z radial).  They are
mapped to the processed geometry frame in inches:

    x = X / 25.4
    y = Z / 25.4
    z = Y / 25.4

This mapping matches the bounds of data/processed/hpt_geometry_xyz.csv.

Honesty notes:
- WallTemperature[K] is 0.0 at every point in all four raw files.  It is not
  a usable real blade metal temperature.
- StaticTemperature[K] is real CFD fluid static temperature on the blade
  surface zone (gas side).  It is not the solid blade temperature.
- No transient time coordinate t exists in these files.

Run from the repo root:
    python -m src.extract_surface_temperature
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tecio

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_CSV = PROCESSED_DIR / "hpt_surface_flow.csv"
OUT_SUMMARY = PROCESSED_DIR / "hpt_surface_flow_summary.json"

MM_TO_IN = 1.0 / 25.4

REQUIRED_VARIABLES = [
    "X",
    "Y",
    "Z",
    "StaticTemperature[K]",
    "WallTemperature[K]",
]


def extract_file(path: Path, blade_row: int) -> pd.DataFrame:
    """Read zone 0 (Airfoil SurfData) from one SURFDATA .plt file."""
    dataset = tecio.TecplotFile(str(path))
    names = [str(name) for name in dataset.variables]
    missing = [name for name in REQUIRED_VARIABLES if name not in names]
    if missing:
        raise ValueError(f"{path.name}: missing variables {missing}")

    zone = dataset.zones[0]
    zone_title = str(zone["title"])
    if "airfoil" not in zone_title.lower():
        raise ValueError(
            f"{path.name}: zone 0 title is '{zone_title}', expected Airfoil SurfData"
        )

    data = dataset.data[0]

    def values(name: str) -> np.ndarray:
        return np.asarray(data.data[names.index(name)], dtype=np.float64)

    x_raw, y_raw, z_raw = values("X"), values("Y"), values("Z")
    static_t = values("StaticTemperature[K]")
    wall_t = values("WallTemperature[K]")

    x_in = x_raw * MM_TO_IN
    y_in = z_raw * MM_TO_IN
    z_in = y_raw * MM_TO_IN

    return pd.DataFrame(
        {
            "x_in": x_in,
            "y_in": y_in,
            "z_in": z_in,
            "x_m": x_in * 0.0254,
            "y_m": y_in * 0.0254,
            "z_m": z_in * 0.0254,
            "static_temperature_k": static_t,
            "wall_temperature_k": wall_t,
            "source_file": path.name,
            "blade_row": blade_row,
        }
    )


def main() -> None:
    files = sorted(RAW_DIR.rglob("EEE-HPT-*-SURFDATA.plt"))
    if not files:
        raise SystemExit("No EEE-HPT-*-SURFDATA.plt files found under data/raw")

    tables = [extract_file(path, row) for row, path in enumerate(files)]
    frame = pd.concat(tables, ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_CSV, index=False, float_format="%.6f")

    static_t = frame["static_temperature_k"].to_numpy()
    wall_t = frame["wall_temperature_k"].to_numpy()
    nonzero_wall = int(np.count_nonzero(wall_t > 0.0))

    summary = {
        "processed_file": str(OUT_CSV.relative_to(ROOT)).replace("\\", "/"),
        "source_files": [
            str(path.relative_to(ROOT)).replace("\\", "/") for path in files
        ],
        "zone": "Airfoil SurfData (zone 0)",
        "coordinate_mapping": {
            "raw_units": "mm",
            "processed_units": "inch and m",
            "x": "X / 25.4",
            "y": "Z / 25.4",
            "z": "Y / 25.4",
        },
        "rows": int(len(frame)),
        "static_temperature_k": {
            "min": float(static_t.min()),
            "max": float(static_t.max()),
            "mean": float(static_t.mean()),
            "units": "K",
            "meaning": (
                "Real CFD fluid static temperature on the blade surface zone "
                "(gas side). It is not the solid blade metal temperature."
            ),
        },
        "wall_temperature_k": {
            "min": float(wall_t.min()),
            "max": float(wall_t.max()),
            "nonzero_rows": nonzero_wall,
            "usable_as_wall_temperature": bool(nonzero_wall > 0),
            "note": (
                "WallTemperature[K] is 0.0 at every point in all four raw "
                "SURFDATA files. It is not usable as a real blade temperature."
            ),
        },
        "transient_time_available": False,
        "ready_for_temperature_training": False,
        "note": (
            "Real surface gas-side static temperature is extracted. Wall metal "
            "temperature and transient time t are still missing, so "
            "pinn_temperature_training_ready stays false and the PINN data "
            "loss term must stay inactive."
        ),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {OUT_CSV.relative_to(ROOT)} ({len(frame)} rows)")
    print(f"Wrote {OUT_SUMMARY.relative_to(ROOT)}")
    print(
        "StaticTemperature[K]:",
        f"min={static_t.min():.2f} max={static_t.max():.2f} mean={static_t.mean():.2f}",
    )
    print(
        "WallTemperature[K]:",
        f"min={wall_t.min():.2f} max={wall_t.max():.2f} nonzero_rows={nonzero_wall}",
    )
    print("transient_time_available = False")
    print("ready_for_temperature_training = False")


if __name__ == "__main__":
    main()
