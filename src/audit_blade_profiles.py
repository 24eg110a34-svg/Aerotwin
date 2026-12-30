import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "hpt_geometry.csv"
CSV_OUTPUT = ROOT / "data" / "processed" / "blade_profile_audit.csv"
JSON_OUTPUT = ROOT / "data" / "processed" / "blade_profile_audit_summary.json"

profiles = {}

with SOURCE.open("r", newline="", encoding="utf-8-sig") as source_file:
    reader = csv.DictReader(source_file)

    required = {"x", "rtheta", "r", "component", "stage", "profile"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise SystemExit(f"Geometry file is missing columns: {sorted(missing)}")

    for row in reader:
        if row["component"].strip().lower() != "rotor":
            continue
        if row["stage"].strip() != "1":
            continue

        try:
            point = {
                "x": float(row["x"]),
                "rtheta": float(row["rtheta"]),
                "r": float(row["r"]),
            }
        except ValueError:
            continue

        profiles.setdefault(row["profile"].strip(), []).append(point)

if not profiles:
    raise SystemExit("No stage-one rotor profiles found.")

audit_rows = []

for profile_name, points in sorted(profiles.items()):
    first = points[0]
    last = points[-1]
    gap = math.hypot(
        first["x"] - last["x"],
        first["rtheta"] - last["rtheta"],
    )

    audit_rows.append({
        "profile": profile_name,
        "points": len(points),
        "x_min": min(p["x"] for p in points),
        "x_max": max(p["x"] for p in points),
        "rtheta_min": min(p["rtheta"] for p in points),
        "rtheta_max": max(p["rtheta"] for p in points),
        "r_min": min(p["r"] for p in points),
        "r_max": max(p["r"] for p in points),
        "first_x": first["x"],
        "first_rtheta": first["rtheta"],
        "last_x": last["x"],
        "last_rtheta": last["rtheta"],
        "first_last_gap": gap,
    })

CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=audit_rows[0].keys())
    writer.writeheader()
    writer.writerows(audit_rows)

summary = {
    "source": "data/processed/hpt_geometry.csv",
    "selected_component": "rotor",
    "selected_stage": "1",
    "profile_count": len(audit_rows),
    "total_points": sum(row["points"] for row in audit_rows),
    "note": (
        "The first-to-last gap is a diagnostic only. "
        "It does not prove whether a profile is a closed blade boundary."
    ),
    "profiles": audit_rows,
}

with JSON_OUTPUT.open("w", encoding="utf-8") as output_file:
    json.dump(summary, output_file, indent=2)
    output_file.write("\n")

print("Profiles checked:", len(audit_rows))
print("Total points checked:", summary["total_points"])
for row in audit_rows:
    print(
        f"Profile {row['profile']}: {row['points']} points, "
        f"first-to-last gap {row['first_last_gap']:.6f}"
    )
print("Saved:", CSV_OUTPUT)
print("Saved:", JSON_OUTPUT)