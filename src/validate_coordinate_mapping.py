import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "hpt_geometry.csv"
MAPPED = ROOT / "data" / "processed" / "blade_surface_points_m.csv"
OUTPUT = ROOT / "outputs" / "coordinate_mapping_validation.json"

with SOURCE.open("r", newline="", encoding="utf-8-sig") as file:
    source_rows = list(csv.DictReader(file))

with MAPPED.open("r", newline="", encoding="utf-8-sig") as file:
    mapped_rows = list(csv.DictReader(file))

errors = {"x": 0.0, "y": 0.0, "z": 0.0}

for source, mapped in zip(source_rows, mapped_rows):
    x = float(source["x"])
    rtheta = float(source["rtheta"])
    radius = float(source["r"])
    theta = rtheta / radius

    expected = {
        "x": x * 0.0254,
        "y": radius * math.cos(theta) * 0.0254,
        "z": radius * math.sin(theta) * 0.0254,
    }

    for axis in ("x", "y", "z"):
        actual = float(mapped[axis])
        errors[axis] = max(errors[axis], abs(actual - expected[axis]))

same_row_count = len(source_rows) == len(mapped_rows)
tolerance_m = 0.000001
result = (
    "PASS"
    if same_row_count and max(errors.values()) <= tolerance_m
    else "REVIEW"
)

summary = {
    "source_rows": len(source_rows),
    "mapped_rows": len(mapped_rows),
    "rows_checked": min(len(source_rows), len(mapped_rows)),
    "input_unit_assumption": "inches",
    "maximum_coordinate_error_m": errors,
    "tolerance_m": tolerance_m,
    "result": result,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

print("Source rows:", len(source_rows))
print("Mapped rows:", len(mapped_rows))
print("Maximum errors in metres:", errors)
print("Result:", result)
print("Saved:", OUTPUT)