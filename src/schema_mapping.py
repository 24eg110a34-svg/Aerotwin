"""Map processed (x, rtheta, r) blade geometry to 3D Cartesian (x, y, z).

The source files use unwrapped cylindrical coordinates:
    x       axial position                     [inch]
    rtheta  unwrapped circumferential length   [inch]  (= r * theta)
    r       radius                             [inch]

The angle is recovered as theta = rtheta / r [rad].  Cartesian coordinates use
an x-axis that is axial, with the radial/tangential plane built from (y, z):
    y = r * cos(theta)
    z = r * sin(theta)

Time (t) and temperature (T) are NOT present in the processed geometry.  This
module never fills them with placeholder values.  It records them as missing
in week1_report.json and keeps pinn_temperature_training_ready = False until
real CFD or experimental data provides them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"

GEOMETRY_UNITS = "inch"
INPUT_FEATURES = ["x", "y", "z", "t"]
TARGET_FIELDS = ["T"]
FEATURE_UNITS = {"x": "inch", "y": "inch", "z": "inch", "t": "s", "T": "K"}


def map_geometry_to_cartesian(df: pd.DataFrame) -> pd.DataFrame:
    """Convert (x, rtheta, r) columns to Cartesian (x, y, z) in inches."""
    r = df["r"].astype(float)
    rtheta = df["rtheta"].astype(float)
    if (r <= 0).any():
        raise ValueError("Radius r must be positive to compute theta = rtheta / r")
    theta = rtheta / r
    out = df.copy()
    out["theta_rad"] = theta
    out["y"] = r * np.cos(theta)
    out["z"] = r * np.sin(theta)
    return out


def _clean_output(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["x", "y", "z", "r", "theta_rad", "rtheta", "component", "stage", "profile"]
    return df[columns].reset_index(drop=True)


def _detect_plt_variables(path: Path) -> list[str]:
    """Read variable names from the ASCII header of a Tecplot binary .plt file."""
    raw = path.read_bytes()[:4096]
    text = raw.replace(b"\x00", b"").decode("latin-1", errors="ignore")
    text = re.sub(r"[^\x20-\x7e]+", " ", text)
    names = re.findall(
        r"(?:Static|Wall|Heat|Skin|Area)[A-Za-z0-9 _/\-]*\[[A-Za-z0-9^/]+\]", text
    )
    cleaned = []
    for name in names:
        name = re.sub(r"\s+", "", name).strip()
        if name not in cleaned:
            cleaned.append(name)
    return cleaned


def _processed_has_field(name: str) -> bool:
    """Check processed CSVs for a column named x/y/z/t/T (no fabrication)."""
    for path in sorted(PROCESSED_DIR.glob("*.csv")):
        try:
            columns = list(pd.read_csv(path, nrows=0, encoding="latin-1").columns)
        except Exception:
            continue
        normalized = {str(c).strip().lower() for c in columns}
        if name.lower() in normalized:
            return True
    return False


def _detect_temperature_source() -> dict:
    files = sorted(RAW_DIR.rglob("EEE-HPT-*-SURFDATA.plt"))
    variables: list[str] = []
    for path in files:
        for name in _detect_plt_variables(path):
            if name not in variables:
                variables.append(name)
    temperature_variables = [v for v in variables if "temperature" in v.lower()]
    result = {
        "raw_surface_files": [str(p.relative_to(ROOT)).replace("\\", "/") for p in files],
        "variables_detected": variables,
        "temperature_variables_detected": temperature_variables,
        "extracted_to_processed": False,
        "note": (
            "Real temperature fields exist in the raw Tecplot surface files, "
            "but no parser has extracted them into data/processed yet. "
            "They are the correct source for T; do not use synthetic labels."
            if temperature_variables
            else "No temperature field was detected in the raw files."
        ),
    }
    summary_path = PROCESSED_DIR / "hpt_surface_flow_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = None
        if summary:
            wall = summary.get("wall_temperature_k", {})
            nonzero_wall = int(wall.get("nonzero_rows", 0))
            result.update(
                {
                    "extracted_to_processed": True,
                    "processed_file": summary.get("processed_file"),
                    "extraction_rows": summary.get("rows"),
                    "wall_temperature_nonzero_rows": nonzero_wall,
                    "wall_temperature_usable": bool(
                        wall.get("usable_as_wall_temperature", False)
                    ),
                    "transient_time_available": bool(
                        summary.get("transient_time_available", False)
                    ),
                    "note": (
                        "Real surface data are extracted to data/processed/hpt_surface_flow.csv. "
                        "WallTemperature[K] is zero at every point, so no real blade wall "
                        "temperature is available. StaticTemperature[K] is real gas-side fluid "
                        "temperature, not solid blade temperature. No transient time t exists. "
                        "Keep pinn_temperature_training_ready False and the PINN data loss inactive."
                    ),
                }
            )
    return result


def build_week1_report(geometry: pd.DataFrame) -> dict:
    time_present = _processed_has_field("t") or _processed_has_field("time")
    temp_present = _processed_has_field("T")
    geometry_ready = all(col in geometry.columns for col in ("x", "y", "z"))
    training_ready = bool(geometry_ready and time_present and temp_present)

    missing = [name for name, ok in [
        ("t", time_present),
        ("T", temp_present),
    ] if not ok]

    bounds = {
        "x": [float(geometry["x"].min()), float(geometry["x"].max())],
        "y": [float(geometry["y"].min()), float(geometry["y"].max())],
        "z": [float(geometry["z"].min()), float(geometry["z"].max())],
    }

    return {
        "week": 1,
        "pinn_temperature_training_ready": training_ready,
        "checks": {
            "geometry_xyz_coordinates_ready": geometry_ready,
            "time_coordinate_t_ready": time_present,
            "temperature_target_T_ready": temp_present,
        },
        "dataset_schema": {
            "geometry_file": "data/processed/hpt_geometry_xyz.csv",
            "input_features": INPUT_FEATURES,
            "target_fields": TARGET_FIELDS,
            "units": FEATURE_UNITS,
            "present_fields": ["x", "y", "z"] if geometry_ready else [],
            "missing_fields": missing,
            "reason_not_ready": (
                "Geometry is mapped to 3D Cartesian x, y, z. "
                "No transient time samples (t) and no temperature labels (T) are "
                "present in data/processed. Keep training_ready False until real "
                "CFD/experimental T data are extracted."
                if not training_ready else "All schema fields are present."
            ),
        },
        "coordinate_mapping": {
            "source_columns": ["x", "rtheta", "r"],
            "target_columns": ["x", "y", "z"],
            "units": GEOMETRY_UNITS,
            "theta_units": "rad",
            "source_interpretation": (
                "rtheta is the unwrapped circumferential arc length r*theta [inch], "
                "not an angle. Example: at r = 12.731 in, the rotor rtheta span is "
                "about 1.07 in for an axial chord of about 1.13 in."
            ),
            "formula": {
                "theta_rad": "rtheta / r",
                "x": "x",
                "y": "r * cos(theta_rad)",
                "z": "r * sin(theta_rad)",
            },
            "rows_mapped": int(len(geometry)),
            "bounds_inch": bounds,
        },
        "temperature_source": _detect_temperature_source(),
        "next_steps": [
            "The raw SURFDATA files have WallTemperature[K] = 0.0 at all points. "
            "Get real blade metal temperature data before using the data loss term.",
            "StaticTemperature[K] is extracted as real gas-side fluid temperature, "
            "not as solid blade temperature. Do not use it as the wall target.",
            "Add real transient time levels t [s]. If only steady CFD exists, document "
            "steady-state assumptions before any transient PINN training.",
            "Re-run python -m src.schema_mapping to refresh week1_report.json.",
        ],
    }


def main() -> None:
    source = PROCESSED_DIR / "hpt_geometry.csv"
    geometry = pd.read_csv(source)
    mapped = map_geometry_to_cartesian(geometry)
    out_path = PROCESSED_DIR / "hpt_geometry_xyz.csv"
    _clean_output(mapped).to_csv(out_path, index=False, float_format="%.6f")

    report = build_week1_report(mapped)
    report_path = ROOT / "week1_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_path.relative_to(ROOT)} ({len(mapped)} rows)")
    print(f"Wrote {report_path.relative_to(ROOT)}")
    print("pinn_temperature_training_ready =", report["pinn_temperature_training_ready"])
    print("missing fields =", report["dataset_schema"]["missing_fields"])
    print("bounds_inch =", report["coordinate_mapping"]["bounds_inch"])


if __name__ == "__main__":
    main()
