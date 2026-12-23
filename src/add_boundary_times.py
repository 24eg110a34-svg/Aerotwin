import csv
import sys
import math

if len(sys.argv) < 2:
    print("Please provide the agreed time values in seconds.")
    raise SystemExit

times = [float(value) for value in sys.argv[1:]]

if not all(math.isfinite(t) for t in times):
    raise SystemExit("Time values must be finite numbers.")

with open(
    "data/processed/blade_boundary_samples_m.csv",
    newline="",
    encoding="utf-8"
) as file:
    points = list(csv.DictReader(file))

columns = ["x", "y", "z", "t", "T", "point_type",
           "component", "stage", "profile"]

count = 0

with open(
    "data/processed/blade_boundary_times.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()

    for point in points:
        for t in times:
            writer.writerow({
                **point,
                "t": t,
                "T": "",
                "point_type": "blade_surface"
            })
            count += 1

print("Saved", count, "boundary time samples")