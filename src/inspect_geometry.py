import csv

with open("data/processed/hpt_geometry.csv", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

print("Number of geometry points:", len(rows))
print("Column names:", list(rows[0].keys()))
print("First geometry point:", rows[0])
for column in ["x", "rtheta", "r"]:
    values = [float(row[column]) for row in rows]
    print(column, "minimum:", min(values), "maximum:", max(values))
from pathlib import Path

folder = Path(r"C:\Aerotwin-ZIP-Backup\AeroTwin\data\raw\EEE-HPT-2_Stage\ads_results")

for name in ["hub.csv", "shroud.csv"]:
    with (folder / name).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        points = list(reader)

    print(name, "columns:", header)
    print("Number of points:", len(points))
    print("First point:", points[0])
for name in ["hub.csv", "shroud.csv"]:
    with (folder / name).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    print("\n", name)

    for column in ["# x", "r", "theta"]:
        values = [float(row[column]) for row in rows]
        print(column, "minimum:", min(values), "maximum:", max(values))