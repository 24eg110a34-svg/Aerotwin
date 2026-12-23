import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "data/processed/blade_boundary_times.csv"

with source.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise SystemExit("No samples found.")

summary = {
    "status": "preliminary",
    "source": source.name,
    "sample_count": len(rows),
    "point_type": "blade_surface",
    "times_seconds": sorted({float(row["t"]) for row in rows}),
    "temperature_labels_available": False
}

output_dir = root / "outputs"
output_dir.mkdir(exist_ok=True)

output = output_dir / "collocation_summary.json"
output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("Summary saved to", output)