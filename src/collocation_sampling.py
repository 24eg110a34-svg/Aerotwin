import csv
import math

INCH_TO_METER = 0.0254

with open("data/processed/hpt_geometry.csv",
          newline="", encoding="utf-8-sig") as file:
    geometry = list(csv.DictReader(file))

points = []

for row in geometry:
    x = float(row["x"])
    r = float(row["r"])
    rtheta = float(row["rtheta"])

    if r <= 0:
        continue

    theta = rtheta / r

    points.append({
        "x": x * INCH_TO_METER,
        "y": r * math.cos(theta) * INCH_TO_METER,
        "z": r * math.sin(theta) * INCH_TO_METER,
        "component": row["component"],
        "stage": row["stage"],
        "profile": row["profile"]
    })

with open("data/processed/blade_surface_points_m.csv",
          "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["x", "y", "z", "component", "stage", "profile"]
    )
    writer.writeheader()
    writer.writerows(points)

print("Saved", len(points), "3D blade surface points")
import random
from collections import defaultdict

groups = defaultdict(list)

for point in points:
    key = (point["component"], point["stage"], point["profile"])
    groups[key].append(point)

random.seed(42)
selected = []

for group in groups.values():
    selected.extend(random.sample(group, min(10, len(group))))

with open("data/processed/blade_boundary_samples_m.csv",
          "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["x", "y", "z", "component", "stage", "profile"]
    )
    writer.writeheader()
    writer.writerows(selected)

print("Saved", len(selected), "blade boundary samples")