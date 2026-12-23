import csv
from pathlib import Path

folder = Path(r"C:\Aerotwin-ZIP-Backup\AeroTwin\data\raw\EEE-HPT-2_Stage\ads_results")
samples = []

for boundary in ["hub", "shroud"]:
    with (folder / (boundary + ".csv")).open(
        newline="", encoding="utf-8-sig"
    ) as file:
        points = list(csv.DictReader(file))

    for i in range(50):
        index = round(i * (len(points) - 1) / 49)
        point = points[index]
        samples.append({
            "x": point["# x"],
            "r": point["r"],
            "theta": point["theta"],
            "boundary": boundary
        })

with open("data/processed/boundary_profile_samples.csv",
          "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=["x", "r", "theta", "boundary"])
    writer.writeheader()
    writer.writerows(samples)

print("Saved", len(samples), "boundary profile points")