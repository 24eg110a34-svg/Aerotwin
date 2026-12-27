import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "hpt_surface_flow_from_team.csv"
OUTPUT = ROOT / "data" / "processed" / "gas_surface_reference.csv"
SUMMARY = ROOT / "data" / "processed" / "gas_surface_reference_summary.json"

REQUIRED_COLUMNS = ["x_m", "y_m", "z_m", "static_temperature_k"]


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Input file not found: {SOURCE}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    rows_read = 0
    rows_written = 0
    rows_skipped = 0
    min_temp = None
    max_temp = None

    with SOURCE.open("r", newline="", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)

        missing = [
            name for name in REQUIRED_COLUMNS
            if name not in (reader.fieldnames or [])
        ]
        if missing:
            raise SystemExit(f"CSV is missing columns: {missing}")

        with OUTPUT.open("w", newline="", encoding="utf-8") as outfile:
            columns = [
                "x_m", "y_m", "z_m", "T_gas_K", "source_file", "blade_row"
            ]
            writer = csv.DictWriter(outfile, fieldnames=columns)
            writer.writeheader()

            for row in reader:
                rows_read += 1
                try:
                    x = float(row["x_m"])
                    y = float(row["y_m"])
                    z = float(row["z_m"])
                    temperature = float(row["static_temperature_k"])
                except (TypeError, ValueError):
                    rows_skipped += 1
                    continue

                if not all(math.isfinite(v) for v in (x, y, z, temperature)):
                    rows_skipped += 1
                    continue

                writer.writerow({
                    "x_m": f"{x:.9f}",
                    "y_m": f"{y:.9f}",
                    "z_m": f"{z:.9f}",
                    "T_gas_K": f"{temperature:.6f}",
                    "source_file": row.get("source_file", ""),
                    "blade_row": row.get("blade_row", ""),
                })

                rows_written += 1
                min_temp = temperature if min_temp is None else min(min_temp, temperature)
                max_temp = temperature if max_temp is None else max(max_temp, temperature)

    summary = {
        "source": "data/raw/hpt_surface_flow_from_team.csv",
        "output": "data/processed/gas_surface_reference.csv",
        "rows_read": rows_read,
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
        "coordinate_units": "m",
        "temperature_column": "T_gas_K",
        "temperature_meaning": "Gas-side static temperature, not blade metal temperature",
        "transient_time_available": False,
        "usable_wall_temperature_available": False,
        "temperature_min_k": min_temp,
        "temperature_max_k": max_temp,
    }

    with SUMMARY.open("w", encoding="utf-8") as outfile:
        json.dump(summary, outfile, indent=2)
        outfile.write("\n")

    print(f"Rows read: {rows_read}")
    print(f"Rows written: {rows_written}")
    print(f"Rows skipped: {rows_skipped}")
    print(f"Saved: {OUTPUT}")
    print(f"Saved: {SUMMARY}")


if __name__ == "__main__":
    main()